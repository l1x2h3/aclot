#!/usr/bin/env python3
"""Evidence granularity: max over the <= 3-sentence subsets of the candidate pool vs. the concatenated pool.

Both arms come from day2_finetune.py --with-partial: same encoder, same training subclaims (partially supported
ones included as negatives), same number of updates.  Epoch is chosen on dev; thresholds on the fixed grid used
throughout ../token (rp.binary_eval).  Writes build/withP_summary.json for paper/scripts/make_tables.py.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import load_all, rp  # noqa: E402
from day2_finetune_eval import claim_scores  # noqa: E402

BUILD = os.path.join(HERE, "build")
ARMS = {"concat": "ft_concat", "subsets": "ft_pool-max"}
SEEDS = (0, 1, 2)


def main():
    exs = load_all()
    y = np.array([ex["label"] for ex in exs])
    dev = np.array([ex["i"] for ex in exs if ex["split"] == "dev"])
    test = np.array([ex["i"] for ex in exs if ex["split"] == "test"])
    out = {}
    for arm, prefix in ARMS.items():
        out[arm] = {}
        for protocol in ("R", "O"):
            runs = []
            for seed in SEEDS:
                name = prefix + ("" if seed == 0 else "_s%d" % seed) + "_withP"   # naming rule of day2_finetune.py
                best = None
                for ep in (1, 2, 3):
                    path = os.path.join(BUILD, "%s_ep%d.npz" % (name, ep))
                    if not os.path.exists(path):
                        continue
                    s = claim_scores(np.load(path), exs, protocol)
                    ev = rp.binary_eval(y, s, dev, test)
                    key = (round(ev["dev_f1"], 6), float(rp.roc_auc_score(y[dev] == 2, s[dev])))
                    if best is None or key > best[0]:
                        best = (key, ep, ev)
                if best is None:
                    continue
                runs.append({"seed": seed, "epoch": best[1], "F1": best[2]["test_f1"], "Acc": best[2]["test_acc"],
                             "AUROC": best[2]["test_auroc"]})
            out[arm][protocol] = {"runs": runs, "n_seeds": len(runs),
                                 **{k: float(np.mean([r[k] for r in runs])) for k in ("F1", "Acc", "AUROC")},
                                 **{k + "_min": float(min(r[k] for r in runs)) for k in ("F1", "Acc")},
                                 **{k + "_max": float(max(r[k] for r in runs)) for k in ("F1", "Acc")}}
            print("%-8s %s: n=%d  F1 %.4f [%.4f, %.4f]  Acc %.4f [%.4f, %.4f]  AUROC %.4f  epochs %s" % (
                arm, protocol, len(runs), out[arm][protocol]["F1"], out[arm][protocol]["F1_min"], out[arm][protocol]["F1_max"],
                out[arm][protocol]["Acc"], out[arm][protocol]["Acc_min"], out[arm][protocol]["Acc_max"],
                out[arm][protocol]["AUROC"], [r["epoch"] for r in runs]))
    with open(os.path.join(BUILD, "withP_summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote build/withP_summary.json")


if __name__ == "__main__":
    main()
