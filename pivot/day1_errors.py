#!/usr/bin/env python3
"""Day 1 (part A), cache only: what are the errors of "max over evidence sets" at its operating point?

target.md (lines 1003-1029) reads the rise 4.2% -> 14.7% of high-scoring not_supported claims as a
selection effect of searching many candidates.  That figure is at a fixed P >= 0.5.  Here the same
scorer is looked at where it actually operates: thresholds are tuned on dev (pilot's fixed grid), and
  * every false positive / false negative on test is attributed to a mechanism,
  * the number of candidates above threshold is related to the size of the smallest triggering set,
  * ROC points of r = 1..4 at their own operating thresholds show whether larger sets cost precision.
Protocol:  R = BM25 top-8 candidates,  O = oracle candidates (gold evidence inside the pool).
Output: build/day1_errors.json
"""
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import rp, save_json  # noqa: E402

R = 4


def main():
    exs, _ = rp.load_examples()
    y = np.array([ex["label"] for ex in exs])
    dev = np.array([ex["i"] for ex in exs if ex["split"] == "dev"])
    test = np.array([ex["i"] for ex in exs if ex["split"] == "test"])
    min_gold = np.array([min((len(s) for s in ex["gold"] if s), default=0) for ex in exs])
    texts = {}
    from nli_scores import DATA

    for split in ("dev", "test"):
        with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                texts[x["meta"]["id"]] = (x["claim"], x["evidence"])

    out = {}
    for tag in ("R", "O"):
        cands = rp.make_cands(exs, tag, R)
        res = {"roc_points": [], "errors_r4": {}, "fp_examples": []}
        # ---- ROC point of every max order at its own dev-tuned threshold
        scores = {}
        for r in range(1, R + 1):
            s = rp.best_set_scores(cands) if r == R else rp.best_set_scores(rp.make_cands(exs, tag, r))
            scores[r] = s
            ev = rp.binary_eval(y, s, dev, test)
            yt, st = y[test] == 2, s[test] >= ev["thr"]
            neg = ~yt
            fp_rate = float((st & neg).sum() / neg.sum())
            res["roc_points"].append({"r": r, "thr": ev["thr"], "TPR": float((st & yt).sum() / yt.sum()),
                                      "FPR": fp_rate, "test_f1": ev["test_f1"], "test_acc": ev["test_acc"],
                                      "AUROC": ev["test_auroc"],
                                      "FPR_not_supported": float((st & (y[test] == 0)).sum() / (y[test] == 0).sum()),
                                      "FPR_partially": float((st & (y[test] == 1)).sum() / (y[test] == 1).sum())})
            # fixed-threshold view (the 4.2% -> 14.7% of target.md) for reference
            res["roc_points"][-1]["share>=0.5_not_supported"] = float((s[test][y[test] == 0] >= 0.5).mean())
            res["roc_points"][-1]["share>=0.5_supported"] = float((s[test][y[test] == 2] >= 0.5).mean())
        thr = res["roc_points"][-1]["thr"]
        # ---- error mechanisms of the r=4 scorer at its operating point
        cnt = collections.Counter()
        for i in test:
            pool = exs[i]["pools"][tag if tag in exs[i]["pools"] else "R"]
            pred, lab = scores[R][i] >= thr, y[i]
            if pred and lab == 2:
                cnt["TP"] += 1
            elif pred:
                kind = "FP_not_supported" if lab == 0 else "FP_partially_supported"
                cnt[kind] += 1
                gids, subs, costs = cands[i]
                p = np.exp(-costs)
                sizes = np.array([len(x) for x in subs])
                above = p >= thr
                cnt[kind + "|candidates_above_thr:" + ("1" if above.sum() == 1 else "2-3" if above.sum() <= 3 else ">=4")] += 1
                if lab == 0:
                    # smallest set size at which some candidate crosses the threshold
                    k_star = next(k for k in range(1, R + 1) if (p[sizes == k] >= thr).any())
                    cnt["FP_not_supported|smallest_triggering_set_size:%d" % k_star] += 1
                    if len(res["fp_examples"]) < 14 and k_star >= 2:
                        best = int(np.argmax(p))
                        claim, ev = texts[exs[i]["id"]]
                        res["fp_examples"].append({
                            "id": exs[i]["id"], "claim": claim, "P_ent": round(float(p[best]), 3), "set_size": int(sizes[best]),
                            "best_single_in_set": round(float(max([p[k] for k in range(len(subs)) if len(subs[k]) == 1 and subs[k][0] in subs[best]],
                                                                  default=0.0)), 3),
                            "premise": " | ".join(ev[pool[q]] for q in subs[best])})
            elif lab == 2:
                k = "FN_supported|gold_size_%s" % ("1" if min_gold[i] == 1 else "2" if min_gold[i] == 2 else ">=3")
                cnt[k] += 1
                gold_in_pool = set(exs[i]["gold"][0]) <= set(pool)
                cnt[k + "|gold_set_inside_pool" if gold_in_pool else k + "|gold_set_outside_pool"] += 1
            else:
                cnt["TN_%s" % ("not_supported" if lab == 0 else "partially_supported")] += 1
        res["errors_r4"] = {"thr": thr, **{k: int(v) for k, v in sorted(cnt.items())}}
        out[tag] = res
        print(f"=== protocol {tag}")
        for row in res["roc_points"]:
            print("  r=%d  thr=%.3f  TPR %.3f  FPR %.3f (not_supported %.3f, partially %.3f)  F1 %.4f  AUROC %.3f  "
                  "| at fixed 0.5: not_supported >=0.5 %.3f, supported >=0.5 %.3f" % (
                      row["r"], row["thr"], row["TPR"], row["FPR"], row["FPR_not_supported"], row["FPR_partially"],
                      row["test_f1"], row["AUROC"], row["share>=0.5_not_supported"], row["share>=0.5_supported"]))
        print("  confusion / mechanisms at r=4:", json.dumps(res["errors_r4"], indent=1))
    save_json("day1_errors.json", out)
    print("\nExamples of false positives on not_supported claims that need >= 2 sentences (protocol R):")
    for e in out["R"]["fp_examples"]:
        print(f"  [{e['id']}] claim: {e['claim'][:150]}\n      P_ent={e['P_ent']} (best single inside the set {e['best_single_in_set']}), "
              f"set size {e['set_size']}\n      premise: {e['premise'][:330]}")


if __name__ == "__main__":
    main()
