#!/usr/bin/env python3
"""Day 1 (part B): why does the NLI model give the gold evidence a low score (target.md lines 952-1001)?

Diagnostic on the WiCE *training* split only, so the test set stays untouched by any design decision.
For every supported subclaim whose smallest gold set has <= 3 sentences, one sentence is added to the
gold evidence and the entailment score is measured again:

  rand_doc      random non-gold sentence of the same evidence document (BM25 rank >= 20), 2 draws
  rand_other    random sentence from another example's document, 2 draws
  top_nongold   the non-gold sentence BM25 ranks highest (lexically closest distractor)
  neighbour     the sentence right before / after the gold evidence in the document
  filler        a fixed irrelevant sentence ("The weather was mild and pleasant that day.")
  repeat        the first gold sentence repeated
  best_pool     the one sentence of the BM25 top-8 pool that helps most (oracle addition)

The same additions are made to the evidence of not_supported subclaims (base = top-1 / top-2 BM25
sentences) to see whether irrelevant text inflates entailment for unsupported claims.

If only helpful context raises the score, context recovery is the research topic; if any text does,
the problem is a length / word-bag bias of the scorer.
Output: build/day1_context.json
"""
import collections
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import evidence_texts, logit_ent, nli, save_json  # noqa: E402
from nli_scores import DATA, bm25_rank  # noqa: E402

FILLER = "The weather was mild and pleasant that day."
rng = np.random.default_rng(20261130)


def load_train():
    rows = []
    with open(os.path.join(DATA, "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            rows.append(x)
    return rows


def main():
    rows = load_train()
    claims = {r["meta"]["id"]: r["claim"] for r in rows}
    other_sents = [s for r in rows for s in r["evidence"] if len(s.split()) >= 6]

    jobs = []      # (premise, hypothesis, group, example index, condition)
    groups = {}    # group -> list of example dicts
    for name, picker in (("supported", lambda r: r["label"] == "supported"), ("not_supported", lambda r: r["label"] == "not_supported")):
        items = []
        for r in rows:
            if not picker(r):
                continue
            claim, ev = r["claim"], r["evidence"]
            gold_sets = [list(s) for s in r["supporting_sentences"] if s]
            ranked = bm25_rank(claim, ev)
            if not ranked:
                continue
            if name == "supported":
                g = min(gold_sets, key=lambda s: (len(s), s))
                if len(g) > 3:
                    continue
                base = list(g)
            else:
                g = None
                base = ranked[:1]
            gold_all = {i for s in gold_sets for i in s}
            non_gold = [i for i in ranked if i not in gold_all]
            cond = collections.OrderedDict()
            cond["base"] = [" ".join(ev[i] for i in base)]
            low = [i for i in non_gold if ranked.index(i) >= 20]
            cond["rand_doc"] = [" ".join(ev[i] for i in base + [int(rng.choice(low))]) for _ in range(2)] if low else []
            cond["rand_other"] = [" ".join(ev[i] for i in base) + " " + other_sents[int(rng.integers(len(other_sents)))] for _ in range(2)]
            cond["top_nongold"] = [" ".join(ev[i] for i in base + [non_gold[0]])] if non_gold else []
            nb = [j for j in (min(base) - 1, max(base) + 1) if 0 <= j < len(ev) and j not in gold_all and j not in base]
            cond["neighbour"] = [" ".join(ev[i] for i in sorted(base + [j])) for j in nb]
            cond["filler"] = [" ".join(ev[i] for i in base) + " " + FILLER]
            cond["repeat"] = [" ".join(ev[i] for i in base) + " " + ev[base[0]]]
            if name == "supported":
                pool = [i for i in ranked[:8] if i not in gold_all]
                cond["best_pool"] = [" ".join(ev[i] for i in sorted(base + [i])) for i in pool]
            else:
                cond["top2"] = [" ".join(ev[i] for i in base + [non_gold[0]])] if non_gold else []
                cond["top2+rand_other"] = [" ".join(ev[i] for i in base + [non_gold[0]]) + " " + other_sents[int(rng.integers(len(other_sents)))] for _ in range(2)] if non_gold else []
                cond["top2+filler"] = [" ".join(ev[i] for i in base + [non_gold[0]]) + " " + FILLER] if non_gold else []
            it = {"id": r["meta"]["id"], "cond": {k: list(range(len(jobs), len(jobs) + len(v))) for k, v in cond.items()}}
            for k, v in cond.items():
                for prem in v:
                    jobs.append((prem, claim, name, len(items), k))
            items.append(it)
        groups[name] = items
    print(f"NLI inputs: {len(jobs)}; supported examples {len(groups['supported'])}, not_supported examples {len(groups['not_supported'])}", flush=True)

    probs = nli([j[0] for j in jobs], [j[1] for j in jobs])[:, 0]
    z = logit_ent(probs)
    out = {}
    for name, items in groups.items():
        conds = sorted({k for it in items for k in it["cond"]})
        res = {}
        for k in conds:
            rows_k = [(np.array(z[it["cond"]["base"]]), np.array([z[i] for i in it["cond"][k]])) for it in items if it["cond"].get(k)]
            base = np.array([b.mean() for b, _ in rows_k])
            new = np.array([n.max() if k == "best_pool" else n.mean() for _, n in rows_k])
            pb, pn = 1 / (1 + np.exp(-base)), 1 / (1 + np.exp(-new))
            d = new - base
            res[k] = {"n": len(rows_k), "mean_P_ent": float(pn.mean()), "mean_dlogit": float(d.mean()),
                      "median_dlogit": float(np.median(d)), "share_P>=0.5": float((pn >= 0.5).mean()),
                      "share_cross_up_to_0.5": float(((pb < 0.5) & (pn >= 0.5)).mean()),
                      "share_cross_down_from_0.5": float(((pb >= 0.5) & (pn < 0.5)).mean()),
                      "share_dlogit>+2": float((d > 2).mean()), "share_dlogit<-2": float((d < -2).mean())}
        out[name] = res
        print(f"=== {name} subclaims (train), base = gold evidence" if name == "supported" else f"=== {name} subclaims (train), base = top BM25 sentence(s)")
        print("  %-14s %5s  %-11s %-11s  %-10s %-11s %-10s" % ("addition", "n", "mean P_ent", "mean dlogit", "P>=0.5", "up-cross", "down-cross"))
        for k in conds:
            r = res[k]
            print("  %-14s %5d  %-11.3f %+11.2f  %-10.3f %-11.3f %-10.3f" % (k, r["n"], r["mean_P_ent"], r["mean_dlogit"], r["share_P>=0.5"], r["share_cross_up_to_0.5"], r["share_cross_down_from_0.5"]))
    save_json("day1_context.json", out)


if __name__ == "__main__":
    main()
