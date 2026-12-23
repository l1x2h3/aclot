#!/usr/bin/env python3
"""Zero-shot LLM baseline for WiCE subclaim verification and non-supported token detection.

Model: an open-weight instruction-tuned LLM (default Qwen3-8B, non-thinking mode, greedy decoding).
Nothing is trained or tuned on the LLM; thresholds are chosen on dev like everywhere else.
With --shots K, K subclaims of the TRAINING split are put in front of every question as user / assistant turns
of the same chat template (their evidence is the pool that contains the supporting sentences).  They are picked by a
fixed rule that sees no development or test data: one supported subclaim, one partially supported one with one or
two highlighted tokens, one not supported one and one partially supported one with three or four, each between six
and twelve tokens long, as close to nine as possible, with at most 650 characters of evidence.

  claim    : one forward pass per (evidence, subclaim); the probabilities of the answer letters
             A / B / C (SUPPORTED / PARTIALLY / NOT) are the scores.
  highlight: generate the list of claim substrings that the evidence does not support (JSON list);
             an empty list means SUPPORTED.  Token predictions = tokens covered by a listed span.
  token    : one forward pass per (evidence, subclaim, content token): P(yes) to "is this word, as
             used in the claim, supported by the evidence?".  Run on the annotated partially supported
             subclaims of dev and test, i.e. the token-level evaluation set.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python llm_baseline.py [--model PATH] [--parts claim,highlight,token] [--shots K --tag _fewshot]
       python llm_baseline.py --model PATH --dump FILE [the options above]      # prompts only, for vllm_run.py
Output (next to this script): llm_<model><tag>.json and llm_<model><tag>_<R|O>.npz
--prefill TEXT is appended after the chat template's generation prompt, and the exemplar answers are opened the same
way: "</think>\n\n" lets a reasoning model without a non-thinking mode (QwQ-32B) answer at once.
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = os.path.dirname(HERE)
sys.path.insert(0, TOK)
sys.path.insert(0, os.path.join(os.path.dirname(TOK), "pivot"))
from common import rp  # noqa: E402
from data import build_examples, premise_eval  # noqa: E402
from evaluate import is_content  # noqa: E402
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT

DEFAULT = ACLOT + "/models/Qwen3-8B"
CONTEXT = """You are verifying a claim against evidence.

Evidence:
{evidence}

Claim:
{claim}
"""
CLAIM_Q = """The evidence consists of sentences from web pages cited for a related statement. Decide how the evidence supports the claim:
A - SUPPORTED: every part of the claim is supported by the evidence.
B - PARTIALLY SUPPORTED: parts of the claim are supported, but at least one detail is not.
C - NOT SUPPORTED: the claim as a whole is not supported by the evidence, or is contradicted.

Answer with exactly one letter: A, B or C."""
HIGHLIGHT_Q = """List the parts of the claim that are NOT supported by the evidence. Copy each one verbatim from the claim. A part can be a word or a short phrase; list every unsupported detail, and nothing that the evidence does support.

Answer with a JSON list of strings only, for example ["born in 1961"] or []."""
TOKEN_Q = """Consider only the word "{w}" as it is used in this claim (ignore the rest of the claim). Is the information this word contributes to the claim supported by the evidence?

Answer with exactly one word: yes or no."""
LETTER = {2: "A", 1: "B", 0: "C"}                # data labels: 0 not supported, 1 partially supported, 2 supported


def highlighted_spans(it):
    """the highlighted tokens of a training subclaim as strings, adjacent tokens merged (exact substrings of the claim)"""
    lab = np.array(it["toklab"]) > 0.5
    out, k, n = [], 0, len(lab)
    while k < n:
        if not lab[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and lab[j + 1]:
            j += 1
        out.append(it["claim"][it["tok_start"][k]:it["tok_end"][j]])
        k = j + 1
    return out


def exemplars(items, k):
    """k training subclaims by the fixed rule of the docstring, in this order: supported, partially supported with
    one or two highlighted tokens, not supported, partially supported with three or four"""
    def n_hl(it):
        return int((np.array(it["toklab"]) > 0.5).sum()) if it["toklab"] is not None else -1

    pool = [it for it in items if it["split"] == "train" and 6 <= len(it["tokens"]) <= 12 and len(premise_eval(it, "O")) <= 650]

    def pick(cond):
        return sorted([it for it in pool if cond(it)], key=lambda it: (abs(len(it["tokens"]) - 9), it["i"]))

    order = [pick(lambda it: it["label"] == 2), pick(lambda it: it["label"] == 1 and 1 <= n_hl(it) <= 2),
             pick(lambda it: it["label"] == 0), pick(lambda it: it["label"] == 1 and 3 <= n_hl(it) <= 4)]
    out = []
    for group in order[:k]:
        assert group, "no training subclaim of the required kind"
        out.append(group[0])
    return out


def exemplar_tokens(it):
    """(word, answer) pairs for the per-token question: for a supported or not supported subclaim its first content
    token, for a partially supported one the first highlighted and the first other content token"""
    want = ("yes",) if it["label"] == 2 else ("no",) if it["label"] == 0 else ("no", "yes")
    first = {}
    for w, hl in zip(it["tokens"], it["toklab"]):
        if is_content(w) and ("no" if hl else "yes") not in first:
            first["no" if hl else "yes"] = w
    return [(first[ans], ans) for ans in want]


def tune(pos, s):
    thr = np.unique(np.quantile(s, np.linspace(0, 1, 1001)))
    f1s = np.array([rp.f1(pos, s >= t) for t in thr])
    accs = np.array([float(((s >= t) == pos).mean()) for t in thr])
    return float(f1s.max()), float(thr[int(f1s.argmax())]), float(thr[int(accs.argmax())])


def macro_f3(y, pred, rows):
    return float(np.mean([rp.f1(y[rows] == c, pred[rows] == c) for c in range(3)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT)
    ap.add_argument("--parts", default="claim,highlight,token")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N evaluation subclaims")
    ap.add_argument("--shots", type=int, default=0, help="number of exemplars from the training split in front of every question (0 = zero-shot)")
    ap.add_argument("--prefill", default="", help="text appended after the generation prompt, e.g. '</think>\\n\\n' (see the docstring)")
    ap.add_argument("--dump", default="", help="write the prompts to this JSON file instead of running the model")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(8)
    name = os.path.basename(a.model.rstrip("/")) + a.tag
    items, _ = build_examples()
    shots = exemplars(items, a.shots) if a.shots else []
    evals = [it for it in items if it["split"] != "train"]
    if a.limit:                                                    # smoke test only: dev and test in order
        evals = [it for it in evals if it["split"] == "dev"][:a.limit] + [it for it in evals if it["split"] == "test"][:a.limit]
    n = len(evals)
    y = np.array([it["label"] for it in evals])                    # 0 not, 1 partially, 2 supported
    dev = np.array([r for r, it in enumerate(evals) if it["split"] == "dev"])
    test = np.array([r for r, it in enumerate(evals) if it["split"] == "test"])
    ann = np.array([r for r, it in enumerate(evals) if it["label"] == 1 and it["toklab"] is not None])
    ntok = np.array([len(evals[r]["tokens"]) for r in ann])
    base = np.concatenate([[0], np.cumsum(ntok)])
    tok_true = np.concatenate([np.array(evals[r]["toklab"]) for r in ann]) > 0.5
    content = np.concatenate([[is_content(t) for t in evals[r]["tokens"]] for r in ann])
    on_test = np.concatenate([[evals[r]["split"] == "test"] * k for r, k in zip(ann, ntok)])

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    model = None if a.dump else AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda().eval()
    if model is not None:
        print(f"loaded {a.model}: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters", flush=True)

    def chat(user):
        return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    # what the template puts between the header of an assistant turn and its first character (after the line break)
    head_ = chat("x")
    gen_prefix = head_[len(tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, enable_thinking=False)):]
    think_open = gen_prefix.partition("\n")[2]                     # "<think>\n" for a reasoning model, "" otherwise

    def encode(texts):
        return {k: v.cuda() for k, v in tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=3072).items()}

    def lengths(prompts):
        return np.array([len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]])

    def first_token_scores(prompts, candidates):
        """P(candidate) from the logits of the first generated token (softmax over the candidates)."""
        ids = [tok(c, add_special_tokens=False)["input_ids"] for c in candidates]
        assert all(len(x) == 1 for x in ids), ids
        cols = [x[0] for x in ids]
        out = np.zeros((len(prompts), len(cols)))
        order = np.argsort(lengths(prompts), kind="stable")          # length-sorted batches: little padding
        for b0 in range(0, len(order), a.batch):
            idx = order[b0:b0 + a.batch]
            with torch.inference_mode():
                # logits of the last position only: the full-vocabulary logits of a whole batch do not fit in 24 GB
                lg = model(**encode([prompts[i] for i in idx]), logits_to_keep=1, use_cache=False).logits[:, -1, :].float()
            out[idx] = torch.softmax(lg[:, cols], dim=-1).cpu().numpy()
        return out

    def generate(prompts, max_new_tokens):
        order = np.argsort(lengths(prompts), kind="stable")
        out = [None] * len(prompts)
        for b0 in range(0, len(order), a.batch):
            idx = order[b0:b0 + a.batch]
            enc = encode([prompts[i] for i in idx])
            width = enc["input_ids"].shape[1]
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            for j, i in enumerate(idx):
                out[i] = tok.decode(gen[j, width:], skip_special_tokens=True)
        return out

    def spans_to_tokens(claim, spans, starts, ends):
        cover = np.zeros(len(starts), bool)
        for s_ in spans:
            start = 0
            while s_:
                k = claim.find(s_, start)
                if k < 0:
                    break
                overlap = [min(te, k + len(s_)) - max(ts, k) > 0 for ts, te in zip(starts, ends)]
                cover |= np.array(overlap)
                start = k + 1
        return cover

    parts = a.parts.split(",")
    ex_ctx = [CONTEXT.format(evidence=premise_eval(ex, "O"), claim=ex["claim"]) for ex in shots]
    ex_hl = {ex["i"]: ([] if ex["label"] == 2 else [ex["claim"]] if ex["label"] == 0 else highlighted_spans(ex)) for ex in shots}
    report = {"model": a.model, "shots": a.shots,
              "exemplars": [{"id": ex["id"], "claim": ex["claim"], "label": ex["label"], "highlights": ex_hl[ex["i"]]} for ex in shots]}

    def with_shots(context, question, answers):
        """the question after the exemplars: for every exemplar the same question with its answer (a list of
        (question, answer) pairs), all as user / assistant turns of the chat template"""
        turns = []
        for ctx, pairs in zip(ex_ctx, answers):
            for q, ans in pairs:
                shown = think_open + a.prefill + ans if a.prefill else ans       # the exemplar answers start as the model should
                turns += [{"role": "user", "content": ctx + "\n\n" + q}, {"role": "assistant", "content": shown}]
        turns.append({"role": "user", "content": context + "\n\n" + question})
        return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False) + a.prefill

    DUMP = {"model": a.model, "shots": a.shots, "prefill": a.prefill, "protocols": {}, "exemplars": report["exemplars"]} if a.dump else None
    saved = {}
    for protocol in ("R", "O"):
        prem = [premise_eval(it, protocol) for it in evals]
        heads = [CONTEXT.format(evidence=p, claim=it["claim"]) for p, it in zip(prem, evals)]   # the shared context
        # the three prompt lists of this evidence condition
        p_claim = p_hl = None
        if "claim" in parts:
            p_claim = [with_shots(h, CLAIM_Q, [[(CLAIM_Q, LETTER[ex["label"]])] for ex in shots]) for h in heads]
        if "highlight" in parts:
            p_hl = [with_shots(h, HIGHLIGHT_Q, [[(HIGHLIGHT_Q, json.dumps(ex_hl[ex["i"]]))] for ex in shots]) for h in heads]
        rows, words, p_tok = None, None, None
        if "token" in parts:
            rows, words, p_tok = [], [], []
            for i, r in enumerate(ann):
                for k, w in enumerate(evals[r]["tokens"]):
                    if is_content(w):
                        rows.append(i)
                        words.append(k)
                        p_tok.append(with_shots(heads[r], TOKEN_Q.format(w=w), [[(TOKEN_Q.format(w=w_), ans) for w_, ans in exemplar_tokens(ex)]
                                                                               for ex in shots]))
        if DUMP is not None:
            DUMP["protocols"][protocol] = {"claim": p_claim, "highlight": p_hl, "token": p_tok}
            print(f"[{name}] {protocol}: prompts written (claim {len(p_claim)}, highlight {len(p_hl)}, token {len(p_tok)})", flush=True)
            continue
        res, out = {}, {}
        if p_claim is not None:
            t0 = time.time()
            probs = first_token_scores(p_claim, ["A", "B", "C"])
            res["claim_probs"] = probs
            s = probs[:, 0]                                           # P(A) = P(SUPPORTED)
            pred3 = 2 - probs.argmax(1)                                # data labels: 0 not, 1 partially, 2 supported
            _, thr, thr_acc = tune(y[dev] == 2, s[dev])
            yt = y[test] == 2
            out["claim (letter probabilities)"] = {
                "F1": rp.f1(yt, s[test] >= thr), "Acc": float(((s[test] >= thr_acc) == yt).mean()),
                "AUROC": float(roc_auc_score(yt, s[test])), "3-way macro-F1": macro_f3(y, pred3, test),
                "3-way Acc": float((pred3[test] == y[test]).mean())}
            print(f"[{name}] {protocol} claim: {n} prompts in {time.time()-t0:.0f}s", flush=True)
        if p_hl is not None:
            t0 = time.time()
            texts = generate(p_hl, max_new_tokens=80)
            spans = []
            for txt, it in zip(texts, evals):
                m = re.search(r"\[.*\]", txt, re.S)
                try:
                    lst = [x for x in json.loads(m.group(0)) if isinstance(x, str)] if m else []
                except json.JSONDecodeError:
                    lst = []
                spans.append([x for x in lst if x in it["claim"]])
            covered = [spans_to_tokens(it["claim"], sp, it["tok_start"], it["tok_end"]) for sp, it in zip(spans, evals)]
            res["highlight_json"] = np.array([json.dumps(sp) for sp in spans])
            flags = np.array([c.any() for c in covered])
            s = 1.0 - flags.astype(float)                           # supported iff nothing is highlighted
            _, thr, _ = tune(y[dev] == 2, s[dev])
            yt = y[test] == 2
            ts = np.concatenate([covered[r].astype(float) for r in ann])
            out["highlight -> claim"] = {
                "F1": rp.f1(yt, s[test] >= thr), "Acc": float(((s[test] >= 0.5) == yt).mean()),
                "AUROC": float(roc_auc_score(yt, s[test])),
                "highlighted: dev [not, partially, supported]": [int((flags[dev] & (y[dev] == c)).sum()) for c in range(3)],
                "highlighted: test [not, partially, supported]": [int((flags[test] & (y[test] == c)).sum()) for c in range(3)]}
            ct = on_test & content
            tsb = ts > 0.5
            out["highlight -> tokens (test, content tokens)"] = {
                "AP": float(average_precision_score(tok_true[ct], ts[ct])), "AUROC": float(roc_auc_score(tok_true[ct], ts[ct])),
                "precision": float((tsb[ct] & tok_true[ct]).sum() / max(1, tsb[ct].sum())),
                "recall": float((tsb[ct] & tok_true[ct]).sum() / max(1, tok_true[ct].sum()))}
            print(f"[{name}] {protocol} highlight: {n} prompts in {time.time()-t0:.0f}s; "
                  f"non-empty on {int(flags.sum())}/{n} subclaims", flush=True)
        if p_tok is not None:
            t0 = time.time()
            py = first_token_scores(p_tok, ["yes", "no", "Yes", "No"])
            p_yes = py[:, 0] + py[:, 2]
            res["token_rows"], res["token_words"], res["token_p_yes"] = np.array(rows), np.array(words), p_yes
            sc = np.full(len(tok_true), np.nan)
            sc[base[rows] + words] = 1 - p_yes
            ct = on_test & content
            out["per-token yes/no (test, content tokens)"] = {
                "AP": float(average_precision_score(tok_true[ct], sc[ct])), "AUROC": float(roc_auc_score(tok_true[ct], sc[ct]))}
            print(f"[{name}] {protocol} token: {len(p_tok)} prompts in {time.time()-t0:.0f}s", flush=True)
        saved[protocol] = res
        report[protocol] = out
        print(f"[{name}] {protocol}:", json.dumps(out, default=float), flush=True)
    if DUMP is not None:
        DUMP["token_rows"], DUMP["token_words"] = rows, words
        with open(a.dump, "w", encoding="utf-8") as f:
            json.dump(DUMP, f)
        print("wrote", a.dump, flush=True)
        return
    for protocol, res in saved.items():
        np.savez_compressed(os.path.join(HERE, f"llm_{name}_{protocol}.npz"), **res)
    with open(os.path.join(HERE, f"llm_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=float)
    print("wrote", os.path.join(HERE, f"llm_{name}.json"), flush=True)

if __name__ == "__main__":
    main()
