#!/usr/bin/env python3
"""Controlled context experiment on WiCE (review 1 of paper 2): does adding sentences to a FIXED evidence set raise the
frozen NLI model's entailment probability, and does it depend on which sentences are added?

The pilot compared the annotated minimal evidence set with the best subset of up to four sentences of a pool, a maximum
over 163 subsets; that comparison mixes context with selection.  Here every subclaim has one base set and the context is
added to it, with no selection by the model:
  base      supported subclaims: their smallest annotated evidence set;  not supported: the top BM25 sentence
  +bm25     the next sentences of the same article in BM25 order for the subclaim (k = 1, 2, 3)
  +same     k random other sentences of the same article (five draws)
  +other    k random sentences from the evidence lists of other test subclaims' parents (five draws)
The base sentences come first, the context after them, as in the pilot's pool.  NLI model, precision (fp16) and maximum
length (320 tokens, the premise cut at its end) are those of the pilot cache.

  --score       NLI probabilities of every (subclaim, condition, draw)  -> build/context_scores.npz, .json   (GPU)
  --summarise   by label: mean P_ent, share at or above 0.5, paired change against the base with a cluster bootstrap
                over parent claims; and, from the pilot cache, the greedy nested sequence best single sentence, best pair
                containing it, ...                                                -> build/context_control.json
Usage: CUDA_VISIBLE_DEVICES=0 python context_control.py --score;  CUDA_VISIBLE_DEVICES="" python context_control.py --summarise
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BUILD = os.path.join(HERE, "build")
DATA = ACLOT + "/data/wice/data/entailment_retrieval/subclaim"
MODEL = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"
SUFFIX = ""            # "_large": the second verifier of paper 2 (12-12); names its cache, its scores and its summary
MAX_LEN, TOKEN_BUDGET = 320, 12288
KS, DRAWS, N_BOOT, SEED, CUT = (1, 2, 3), 5, 2000, 0, 0.5
BASE_OF = {"supported": "gold", "not_supported": "bm25"}


def load_test():
    with open(os.path.join(DATA, "test.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def design(exs):
    """[(example, condition, draw, premise)] and the per-example base; conditions: base, bm25k, samek/d, otherk/d"""
    from nli_scores import bm25_rank
    parents = collections.OrderedDict()
    for e in exs:
        parents.setdefault(e["meta"]["id"].rsplit("-", 1)[0], e)
    other_sents = list({s for p in parents.values() for s in p["evidence"]})
    jobs, base_of = [], []
    for ei, ex in enumerate(exs):
        if ex["label"] not in BASE_OF:
            base_of.append(None)
            continue
        ev = ex["evidence"]
        ranked = bm25_rank(ex["claim"], ev)
        if ex["label"] == "supported":
            base = list(min(ex["supporting_sentences"], key=lambda s: (len(s), s)))
        else:
            base = ranked[:1]
        base_of.append(base)
        rng = np.random.default_rng(SEED * 100000 + ei)
        mine = set(ex["evidence"])
        rest = [i for i in ranked if i not in base]
        base_txt = [ev[i] for i in base]
        jobs.append((ei, "base", 0, base_txt))
        for k in KS:
            jobs.append((ei, "bm25%d" % k, 0, base_txt + [ev[i] for i in rest[:k]]))
            same = [ev[i] for i in range(len(ev)) if i not in base]
            pool = [t for t in other_sents if t not in mine]
            for d_ in range(DRAWS):
                pick = rng.choice(len(same), size=min(k, len(same)), replace=False) if same else []
                jobs.append((ei, "same%d" % k, d_, base_txt + [same[i] for i in pick]))
                pick = rng.choice(len(pool), size=k, replace=False)
                jobs.append((ei, "other%d" % k, d_, base_txt + [pool[i] for i in pick]))
    prem = [(ei, c, d_, " ".join(txt)) for ei, c, d_, txt in jobs]
    return prem, base_of, len(other_sents)


def stage_score(a):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    exs = load_test()
    jobs, base_of, n_other = design(exs)
    hyp = [exs[ei]["claim"] for ei, _, _, _ in jobs]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    enc = tok([j[3] for j in jobs], hyp, truncation="only_first", max_length=MAX_LEN, return_attention_mask=False,
              return_length=True)
    lengths = np.array(enc["length"], dtype=np.int64)
    order = np.argsort(lengths, kind="stable")
    probs = np.zeros((len(jobs), 3), dtype=np.float32)
    t0, done = time.time(), 0
    with torch.no_grad():
        while done < len(order):
            bs = int(min(len(order) - done, 128, max(1, TOKEN_BUDGET // max(1, int(lengths[order[done]])))))
            idx = order[done:done + bs]
            batch = tok([jobs[i][3] for i in idx], [hyp[i] for i in idx], return_tensors="pt", padding=True,
                        truncation="only_first", max_length=MAX_LEN).to("cuda")
            probs[idx] = model(**batch).logits.float().softmax(-1).cpu().numpy()      # 0 entail, 1 neutral, 2 contradiction
            done += bs
    np.savez_compressed(os.path.join(BUILD, f"context_scores{SUFFIX}.npz"), probs=probs, lengths=lengths)
    json.dump({"jobs": [[ei, c, d_] for ei, c, d_, _ in jobs], "n_other_sentences": n_other, "max_length": MAX_LEN,
               "precision": "fp16", "n_inputs": len(jobs), "truncated_inputs": int((lengths >= MAX_LEN).sum()),
               "seconds": round(time.time() - t0, 1),
               "labels": [e["label"] for e in exs], "parents": [e["meta"]["id"].rsplit("-", 1)[0] for e in exs],
               "base_size": [len(b) if b is not None else None for b in base_of]},
              open(os.path.join(BUILD, f"context_scores{SUFFIX}.json"), "w", encoding="utf-8"))
    print("scored %d inputs in %.0f s, %d truncated" % (len(jobs), time.time() - t0, int((lengths >= MAX_LEN).sum())))


def cluster_boot(vals, grp, n_grp):
    """95% cluster-bootstrap interval of the mean of `vals`; `grp` numbers the clusters"""
    rng = np.random.RandomState(SEED)
    tot, cnt = np.bincount(grp, weights=vals, minlength=n_grp), np.bincount(grp, minlength=n_grp)
    m = []
    for _ in range(N_BOOT):
        idx = rng.randint(n_grp, size=n_grp)
        if cnt[idx].sum():
            m.append(tot[idx].sum() / cnt[idx].sum())
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def stage_summarise(a):
    z = np.load(os.path.join(BUILD, f"context_scores{SUFFIX}.npz"))
    meta = json.load(open(os.path.join(BUILD, f"context_scores{SUFFIX}.json"), encoding="utf-8"))
    probs, lengths = z["probs"].astype(np.float64), z["lengths"]
    labels, parents = meta["labels"], meta["parents"]
    puniq = {p: i for i, p in enumerate(sorted(set(parents)))}
    grp = np.array([puniq[p] for p in parents])
    pe = probs[:, 0]
    table = collections.defaultdict(lambda: collections.defaultdict(list))      # label -> condition -> [(example, draw, P)]
    toks = collections.defaultdict(list)
    for (ei, c, d_), p, L in zip(meta["jobs"], pe, lengths):
        table[labels[ei]][c].append((ei, d_, p))
        toks[c].append(int(L))
    out = {"cut": CUT, "draws": DRAWS, "n_boot": N_BOOT, "seed": SEED, "bootstrap": "clusters = parent claims",
           "n_inputs": meta["n_inputs"], "truncated_inputs": meta["truncated_inputs"],
           "mean_tokens": {c: float(np.mean(v)) for c, v in sorted(toks.items())}}
    for lab in ("supported", "not_supported"):
        rows = {}
        for c, items in sorted(table[lab].items()):
            per = collections.defaultdict(list)
            for ei, d_, p in items:
                per[ei].append(p)
            ids = np.array(sorted(per))
            mean = np.array([np.mean(per[i]) for i in ids])                      # over the draws of a subclaim
            share = np.array([np.mean(np.array(per[i]) >= CUT) for i in ids])
            rows[c] = {"n": int(len(ids)), "mean_p_ent": float(mean.mean()), "share_ge_cut": float(share.mean())}
            if c != "base":
                bitems = table[lab]["base"]
                bmap = {ei: p for ei, d_, p in bitems}
                dv = np.array([np.mean(per[i]) - bmap[i] for i in ids])
                up = np.array([np.mean(np.array(per[i]) >= CUT) for i in ids])
                bu = np.array([bmap[i] >= CUT for i in ids], dtype=float)
                rows[c].update({"change_mean": float(dv.mean()), "change_ci95": cluster_boot(dv, grp[ids], len(puniq)),
                                "share_changed_up": float(np.mean(up - bu > 0)), "share_changed_down": float(np.mean(bu - up > 0))})
        out[lab] = rows
    # the greedy nested sequence from the pilot cache: the best single sentence of the pool, the best pair containing
    # it, the best triple containing that pair, the best subset of four containing that triple
    import run_pilot as rp
    exs, _ = rp.load_examples("nli_scores" + SUFFIX)            # the same verifier's pilot cache
    test = [ex for ex in exs if ex["split"] == "test" and rp.NAMES[ex["label"]] in BASE_OF]
    seq, pars = {lab: [] for lab in BASE_OF}, {lab: [] for lab in BASE_OF}
    for ex in test:
        tag = "O" if "O" in ex["pools"] else "R"
        subs = rp.subsets_of_pool(ex["pools"][tag])
        P = {s: float(pr) for s, pr in zip(subs, ex["probs"][tag][:len(subs), 0])}      # column 0 = entailment
        cur, row = (), []
        for size in (1, 2, 3, 4):
            cand = [(P[s], s) for s in subs if len(s) == size and set(cur) <= set(s)]
            p, cur = max(cand)
            row.append(p)
        lab = rp.NAMES[ex["label"]]
        seq[lab].append(row)
        pars[lab].append(ex["parent"])
    for lab, r in seq.items():
        A = np.array(r)
        grp = np.array([puniq[q] for q in pars[lab]])                  # the same parent clusters as the conditions
        out["greedy_" + lab] = {"n": int(len(A)), "mean_p_ent": [float(x) for x in A.mean(0)],
                                "share_ge_cut": [float(x) for x in (A >= CUT).mean(0)],
                                "ci95": [cluster_boot(A[:, k], grp, len(puniq)) for k in range(4)],
                                "ci95_share": [cluster_boot((A[:, k] >= CUT).astype(float), grp, len(puniq)) for k in range(4)],
                                "quantiles": [[float(x) for x in np.percentile(A[:, k], (10, 25, 50, 75, 90))] for k in range(4)]}
    json.dump(out, open(os.path.join(BUILD, f"context_control{SUFFIX}.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))
    print("wrote", os.path.join(BUILD, f"context_control{SUFFIX}.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--model", default=MODEL, help="another frozen NLI checkpoint (with --suffix)")
    ap.add_argument("--suffix", default=SUFFIX, help='e.g. _large: build/context_scores_large.* and context_control_large.json')
    a = ap.parse_args()
    globals()["MODEL"], globals()["SUFFIX"] = a.model, a.suffix
    os.makedirs(BUILD, exist_ok=True)
    if a.score:
        stage_score(a)
    if a.summarise:
        stage_summarise(a)
