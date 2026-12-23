#!/usr/bin/env python3
"""Token attribution by deletion -- the training-free competitor of the token-level head.

A claim-level scorer s(claim) is applied to the claim and to the claim with one token removed:
    non-support(t) = s(claim \\ {t}) - s(claim).
Tokens whose removal raises the support the most are the least supported.  Two variants:
    single : one pass, every token on its own
    greedy : repeatedly delete the token that raises support most, re-scoring after each deletion, and
             stop when no deletion raises it any further; the deletion order ranks the tokens
Scorers: the zero-shot NLI model (entailment logit) or a checkpoint saved by train.py --save.
Evaluation on the annotated partially supported subclaims of dev + test (token AP / AUROC / F1 with the
threshold chosen on dev), on all tokens and on content tokens only.
Output: build/attribution_<scorer>.json           (zeroshot, or the name of the checkpoint directory)
        build/attribution_scores_<scorer>_<R|O>.npz  per-token scores and labels, for the diagnostics of
                                                    diagnostics.py ("_ep" of a checkpoint name is written "-ep", so
                                                    that evaluate.py does not mistake the file for a training cache)
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pivot"))
from common import rp  # noqa: E402
from data import build_examples, premise_eval  # noqa: E402
from evaluate import is_content  # noqa: E402
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT

BUILD = os.path.join(HERE, "build")
BASE = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"


def metrics(true, score, dev_mask):
    t = dev_mask
    thr = np.unique(np.quantile(score[t], np.linspace(0, 1, 201)))
    f = [rp.f1(true[t] > 0.5, score[t] >= x) for x in thr]
    th = thr[int(np.argmax(f))]
    return {"AP": float(average_precision_score(true, score)), "AUROC": float(roc_auc_score(true, score)),
            "test AP": float(average_precision_score(true[~t], score[~t])),          # test subclaims only
            "F1": rp.f1(true[~t] > 0.5, score[~t] >= th), "threshold": float(th), "n_tokens": int(len(true)),
            "non_supported": int(true.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="checkpoint saved by train.py --save (default: zero-shot NLI model)")
    ap.add_argument("--kind", default="nli", choices=["nli", "fresh", "3way"])
    ap.add_argument("--variants", default="single,greedy")
    a = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(8)
    tok = AutoTokenizer.from_pretrained(BASE)
    src = a.ckpt or BASE
    if a.kind == "nli":
        net = AutoModelForSequenceClassification.from_pretrained(src).cuda().eval()
    else:
        enc = AutoModel.from_pretrained(src).cuda().eval()
        head = torch.nn.Linear(enc.config.hidden_size, 3 if a.kind == "3way" else 1).cuda()
        sd = torch.load(os.path.join(src, "head.pt"), weights_only=True)
        if a.kind == "3way" and "1.weight" in sd:                   # claim-3way: the head is a Sequential (Dropout, Linear)
            sd = {k[2:]: v for k, v in sd.items()}
        head.load_state_dict(sd)
        head.eval()
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)

    @torch.no_grad()
    def score(premises, claims):
        enc_ = tok(premises, claims, truncation="only_first", max_length=384, return_length=True)
        lengths = np.array(enc_["length"])
        order = np.argsort(lengths, kind="stable")
        out = np.zeros(len(claims))
        done = 0
        while done < len(order):
            idx = order[done:done + 64]
            b = tok([premises[i] for i in idx], [claims[i] for i in idx], return_tensors="pt", padding=True,
                    truncation="only_first", max_length=384).to("cuda")
            with autocast:
                if a.kind == "nli":
                    lg = net(**b).logits.float()[:, 0]
                else:
                    h = enc(**b).last_hidden_state[:, 0]
                    lg = head(h).float()[:, 0]
                    if a.kind == "3way":                     # log P(SUPPORTED)
                        all3 = head(h).float()
                        lg = all3[:, 0] - torch.logsumexp(all3, dim=1)
            out[idx] = lg.cpu().numpy()
            done += len(idx)
        return out

    items, _ = build_examples()
    ann = [it for it in items if it["split"] != "train" and it["label"] == 1 and it["toklab"] is not None]
    dev_mask = np.array([it["split"] == "dev" for it in ann])
    res = {"scorer": a.ckpt or "zero-shot NLI (entailment logit)", "n_claims": len(ann)}
    tag = "zeroshot" if not a.ckpt else os.path.basename(a.ckpt.rstrip("/"))
    variants = a.variants.split(",")
    for protocol in ("R", "O"):
        prem = [premise_eval(it, protocol) for it in ann]
        texts = [it["tokens"] for it in ann]
        base = score(prem, [" ".join(t) for t in texts])
        true = np.concatenate([np.array(it["toklab"]) for it in ann]) > 0.5
        content = np.concatenate([[is_content(x) for x in it["tokens"]] for it in ann])
        flat_dev = np.concatenate([[d] * len(it["tokens"]) for d, it in zip(dev_mask, ann)])
        res[protocol], store, pairs = {}, {}, []          # store: per-token scores (single deletion, greedy order)
        if "single" in variants:
            sc = []
            for r, toks in enumerate(texts):
                for k in range(len(toks)):
                    sc.append(score([prem[r]], [" ".join(toks[:k] + toks[k + 1:])])[0] - base[r])
                    pairs.append(r)
            sc = np.array(sc)
            store["single"] = sc                                     # per-token score, for the diagnostics of dynamics.py
            res[protocol]["single deletion"] = {"all tokens": metrics(true, sc, flat_dev),
                                                "content tokens": metrics(true[content], sc[content], flat_dev[content])}
        if "greedy" in variants:
            rank = np.full(len(true), np.inf)
            pos, n_deleted = 0, []
            for r, toks in enumerate(texts):
                remaining = list(range(len(toks)))
                cur, order = base[r], []
                while remaining:
                    cand_text = [" ".join(toks[i] for i in remaining if i != k) for k in remaining]
                    s = score([prem[r]] * len(remaining), cand_text)
                    j = int(np.argmax(s))
                    if s[j] <= cur + 1e-6:
                        break
                    cur = s[j]
                    order.append(remaining[j])
                    remaining.pop(j)
                for step, k in enumerate(order):
                    rank[pos + k] = step
                rank[pos + np.array(remaining, dtype=int)] = len(order) + 0.5
                n_deleted.append(len(order))
                pos += len(toks)
            sc = -rank                                   # deleted earlier = more non-supported
            store.update(greedy=sc, deleted=np.array(n_deleted))
            res[protocol]["greedy deletion"] = {"all tokens": metrics(true, sc, flat_dev),
                                                "content tokens": metrics(true[content], sc[content], flat_dev[content]),
                                                "mean deleted tokens per claim": float(np.mean(n_deleted))}
        np.savez_compressed(os.path.join(BUILD, "attribution_scores_%s_%s.npz" % (tag.replace("_ep", "-ep"), protocol)),
                            true=true, content=content, dev=flat_dev, claim=np.array(pairs) if pairs else np.zeros(0), **store)
    out_path = os.path.join(BUILD, "attribution_%s.json" % tag)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    for protocol in ("R", "O"):
        for v, d in res[protocol].items():
            print(f"{protocol} {v:16s} all tokens: AP {d['all tokens']['AP']:.3f} (test {d['all tokens']['test AP']:.3f}) AUROC {d['all tokens']['AUROC']:.3f} F1 {d['all tokens']['F1']:.3f}"
                  f" | content tokens: AP {d['content tokens']['AP']:.3f} (test {d['content tokens']['test AP']:.3f}) AUROC {d['content tokens']['AUROC']:.3f} F1 {d['content tokens']['F1']:.3f}"
                  + (f" | deleted/claim {d.get('mean deleted tokens per claim', float('nan')):.2f}" if "mean" in d else ""))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
