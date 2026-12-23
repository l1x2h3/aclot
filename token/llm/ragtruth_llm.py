#!/usr/bin/env python3
"""The LLM baseline on RAGTruth: the per-token yes/no question of the paper (zero-shot or with the four exemplars)
on a fixed subsample of the RAGTruth test responses (nothing trained or tuned on RAGTruth).

  --dump N   sample N test responses and write their prompts to build/ragtruth_llm_prompts.json (transformers env)
  --run      run the dumped prompts with vLLM (vLLM env), exact probabilities of yes/no via allowed_token_ids
  --agg      fold the scores into build/ragtruth.json (any environment with sklearn)

The four exemplars are the training subclaims of the paper's few-shot prompts (llm_baseline.exemplars, a fixed
rule); the RAGTruth response takes the place of the claim.
Output: build/ragtruth_llm_prompts.json, llm/ragtruth_Qwen3-8B_fewshot.npz (+ build/ragtruth.json updated)
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOK = os.path.dirname(HERE)
sys.path.insert(0, TOK)
sys.path.insert(0, os.path.join(os.path.dirname(TOK), "pivot"))
# is_content (token/evaluate.py) is imported lazily: the vLLM environment has no scikit-learn, so the module-level
# import of evaluate would break --run
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))
DATA = ACLOT + "/data/ragtruth"
BUILD = os.path.join(TOK, "build")
TOKEN = re.compile(r"\w+|[^\w\s]")


def source_evidence(si, task):
    """the evidence text of one RAGTruth source (as in token/ragtruth_eval.py)"""
    if task == "Summary":
        return si if isinstance(si, str) else json.dumps(si)
    if task == "QA":
        return si["passages"]
    if task == "Data2txt":
        rows = []
        for k in ("name", "address", "city", "state", "categories"):
            if si.get(k):
                rows.append("%s: %s" % (k, si[k]))
        if si.get("business_stars") is not None:
            rows.append("stars: %s" % si["business_stars"])
        for k, v in (si.get("hours") or {}).items():
            if v:
                rows.append("%s hours: %s" % (k, v))
        for k, v in (si.get("attributes") or {}).items():
            if v is not None and v != "" and v != []:
                rows.append("%s: %s" % (k, v))
        for r in (si.get("review_info") or [])[:6]:
            rows.append("review (%s stars): %s" % (r.get("review_stars"), r.get("review_text", "")[:600]))
        return "\n".join(rows)[:9000]
    raise ValueError(task)


def ragtruth_examples():
    responses = [json.loads(l) for l in open(os.path.join(DATA, "response.jsonl"), encoding="utf-8")]
    sources = {}
    for l in open(os.path.join(DATA, "source_info.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        sources[d["source_id"]] = d
    out = []
    for r in responses:
        if r["split"] != "test":
            continue
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(r["response"])]
        spans = [(x["start"], x["end"]) for x in r["labels"]]
        lab = [float(any(s_ < e and s < e_ for s_, e_ in spans)) for _, s, e in toks]
        src = sources[r["source_id"]]
        out.append({"id": r["id"], "task": src["task_type"], "tokens": [t for t, _, _ in toks],
                    "lab": lab, "evidence": source_evidence(src["source_info"], src["task_type"]),
                    "response": r["response"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=int, default=0, help="sample N test responses and write their prompts")
    ap.add_argument("--model", default=ACLOT + "/models/Qwen3-8B")
    ap.add_argument("--run", action="store_true", help="run the dumped prompts with vLLM")
    ap.add_argument("--agg", action="store_true", help="fold the scores into build/ragtruth.json")
    a = ap.parse_args()

    if a.dump:
        import llm_baseline as lb
        from data import build_examples
        from evaluate import is_content
        from transformers import AutoTokenizer

        examples = ragtruth_examples()
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(examples), a.dump, replace=False))
        items, _ = build_examples()
        shots = lb.exemplars(items, 4)                                   # the exemplars of the paper's few-shot prompts
        tok = AutoTokenizer.from_pretrained(a.model)
        ex_ctx = [lb.CONTEXT.format(evidence=lb.premise_eval(ex, "O"), claim=ex["claim"]) for ex in shots]
        ex_tok = [lb.exemplar_tokens(ex) for ex in shots]                # [(word, yes|no), ...] per exemplar

        def with_shots(context, question):
            """the paper's few-shot per-token prompt: every exemplar is asked about one or two of its content tokens"""
            turns = []
            for ctx, pairs in zip(ex_ctx, ex_tok):
                for w_, ans in pairs:
                    turns += [{"role": "user", "content": ctx + "\n\n" + lb.TOKEN_Q.format(w=w_)},
                              {"role": "assistant", "content": ans}]
            turns.append({"role": "user", "content": context + "\n\n" + question})
            return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, enable_thinking=False)

        prompts = []
        for i in idx:
            x = examples[int(i)]
            ctx = lb.CONTEXT.format(evidence=x["evidence"], claim=x["response"])
            for k, w in enumerate(x["tokens"]):
                if is_content(w):
                    prompts.append({"response": int(i), "word": k, "prompt": with_shots(ctx, lb.TOKEN_Q.format(w=w))})
        with open(os.path.join(BUILD, "ragtruth_llm_prompts.json"), "w", encoding="utf-8") as f:
            json.dump({"responses": [int(i) for i in idx], "prompts": prompts}, f)
        print("wrote %s: %d responses, %d prompts" % (os.path.join(BUILD, "ragtruth_llm_prompts.json"),
                                                      len(idx), len(prompts)))

    if a.run:
        from vllm import LLM
        from vllm.sampling_params import SamplingParams

        d = json.load(open(os.path.join(BUILD, "ragtruth_llm_prompts.json"), encoding="utf-8"))
        llm = LLM(model=a.model, max_model_len=4096, gpu_memory_utilization=0.9)
        tokz = llm.get_tokenizer()
        cols = []
        for c in ("yes", "no", "Yes", "No"):
            ids = tokz(c, add_special_tokens=False)["input_ids"]
            assert len(ids) == 1, (c, ids)
            cols.append(ids[0])
        outs = llm.generate([p["prompt"] for p in d["prompts"]],
                            SamplingParams(max_tokens=1, temperature=0, logprobs=len(cols), allowed_token_ids=cols))
        p_yes = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            row = np.array([lp[t].logprob if t in lp else -np.inf for t in cols])
            q = np.exp(row - row[np.isfinite(row)].max())
            p_yes.append((q / q.sum())[0] + (q / q.sum())[2])            # yes + Yes, as in llm_baseline.py
        np.savez_compressed(os.path.join(HERE, "ragtruth_Qwen3-8B_fewshot.npz"),
                            responses=np.array([p["response"] for p in d["prompts"]]),
                            words=np.array([p["word"] for p in d["prompts"]]),
                            p_yes=np.array(p_yes))
        print("wrote", os.path.join(HERE, "ragtruth_Qwen3-8B_fewshot.npz"), len(p_yes), "tokens")

    if a.agg:
        from evaluate import is_content
        import sklearn.metrics as sm

        ex = ragtruth_examples()
        z = np.load(os.path.join(HERE, "ragtruth_Qwen3-8B_fewshot.npz"))
        lab, sc = [], []
        for r, w, p in zip(z["responses"], z["words"], z["p_yes"]):
            x = ex[int(r)]
            assert is_content(x["tokens"][int(w)])
            lab.append(bool(x["lab"][int(w)]))
            sc.append(1 - float(p))
        ap = sm.average_precision_score(lab, sc)
        print("Qwen3-8B, 4-shot (subsample of %d responses): content AP %.3f over %d tokens" % (
            len(set(int(r) for r in z["responses"])), ap, len(lab)))
        path = os.path.join(BUILD, "ragtruth.json")
        d = json.load(open(path, encoding="utf-8"))
        d["results"]["Qwen3-8B, 4-shot (subsample)"] = {"content AP": float(ap), "n_tokens": len(lab),
                                                        "n_responses": int(len(set(int(r) for r in z["responses"])))}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1)
        print("updated", path)


if __name__ == "__main__":
    main()
