#!/usr/bin/env python3
"""Evaluate the fine-tuned scorers of day2_finetune.py (read the cached dev/test scores, select on dev).

For every arm and epoch: claim score = max over the <= 3-sentence candidate sets of the pool of
P_entail.  The epoch is chosen by dev F1 (ties: dev AUROC); test numbers are reported for both epochs
for transparency, but the dev-selected one is the result.  Reference points: the same architecture
without fine-tuning (zero-shot max of the pilot) and, for context, the WiCE paper's fine-tuned T5-3B.
Output: build/day2_finetune_eval.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BUILD, load_all, rp, save_json  # noqa: E402
from nli_scores import subsets_of_pool  # noqa: E402

ARMS = ["cand-CE", "CE-verified", "pool-max", "pool+CE", "concat"]
SEEDS = [0, 1]


def claim_scores(z, exs, protocol):
    """max P_entail over each example's candidates of one protocol (examples without an oracle pool use the BM25 pool)."""
    probs, ex_idx, tag, k = z["probs"][:, 0].astype(np.float64), z["ex_idx"], z["tag"], z["k"]
    want = np.array([1 if (protocol == "O" and "O" in ex["pools"]) else 0 for ex in exs])
    s = np.full(len(exs), -np.inf)              # np.maximum propagates NaN, so start from -inf
    ok = tag == want[ex_idx]
    np.maximum.at(s, ex_idx[ok], probs[ok])
    return s


def evaluate(y, s, dev, test):
    """F1 / accuracy with thresholds tuned on dev over a fine grid of dev-score quantiles.

    Fine-tuned scorers saturate at different levels (pool-level losses push probabilities to 0.9999+),
    so the pilot's fixed grid [0.005, 0.995] would pin some arms at its top.  AUROC is threshold-free.
    """
    from sklearn.metrics import roc_auc_score
    pos_d, yt = y[dev] == 2, y[test] == 2
    thr = np.unique(np.quantile(s[dev], np.linspace(0, 1, 1001)))
    f1s = np.array([rp.f1(pos_d, s[dev] >= t) for t in thr])
    k = int(np.argmax(f1s))
    accs = np.array([float(((s[dev] >= x) == pos_d).mean()) for x in thr])
    thr_acc = float(thr[int(np.argmax(accs))])
    t = float(thr[k])
    return {"dev_f1": float(f1s[k]), "thr": t, "test_f1": rp.f1(yt, s[test] >= t),
            "test_acc": float(((s[test] >= thr_acc) == yt).mean()), "thr_acc": thr_acc,
            "test_auroc": float(roc_auc_score(yt, s[test])), "dev_auroc": float(roc_auc_score(pos_d, s[dev]))}


def main():
    exs = load_all()
    y = np.array([ex["label"] for ex in exs])
    dev = np.array([ex["i"] for ex in exs if ex["split"] == "dev"])
    test = np.array([ex["i"] for ex in exs if ex["split"] == "test"])
    res = {"zero-shot (no fine-tuning)": {}}
    for protocol in ("R", "O"):
        s = rp.best_set_scores(rp.make_cands(exs, protocol, 3))
        res["zero-shot (no fine-tuning)"][protocol] = evaluate(y, s, dev, test)
    print("reference  zero-shot DeBERTa-v3-base, max over <=3-sentence sets:  R  F1 %.4f Acc %.4f AUROC %.4f | O  F1 %.4f Acc %.4f AUROC %.4f" % tuple(
        res["zero-shot (no fine-tuning)"][p][k] for p in ("R", "O") for k in ("test_f1", "test_acc", "test_auroc")))

    runs = [(arm + ("" if seed == 0 else f" seed{seed}"), f"ft_{arm.replace('+', 'plus')}" + ("" if seed == 0 else f"_s{seed}"))
            for arm in ARMS for seed in SEEDS]
    runs += [("cand-CE lr3e-6", "ft_cand-CE_lr3"), ("cand-CE lr1.2e-5", "ft_cand-CE_lr12"), ("pool-max lr1.2e-5", "ft_pool-max_lr12")]
    scores, chosen = {}, {}
    for label, name in runs:
        res[label] = {}
        for protocol in ("R", "O"):
            per_epoch = {}
            for ep in (1, 2, 3):
                path = os.path.join(BUILD, f"{name}_ep{ep}.npz")
                if not os.path.exists(path):
                    continue
                s = claim_scores(np.load(path), exs, protocol)
                per_epoch[ep] = dict(evaluate(y, s, dev, test), **_errors(y, s, dev, test, exs, protocol))
                scores[(label, protocol, ep)] = s
            if not per_epoch:
                continue
            best = max(per_epoch, key=lambda e: (round(per_epoch[e]["dev_f1"], 6), per_epoch[e]["dev_auroc"]))
            chosen[(label, protocol)] = best
            res[label][protocol] = {"selected_epoch": best, "per_epoch": {str(e): v for e, v in per_epoch.items()}}
            print(f"{label:18s} {protocol}:  " + "  |  ".join(
                f"ep{e}: dev F1 {v['dev_f1']:.4f} (AUROC {v['dev_auroc']:.4f}, thr {v['thr']:.4g}) -> test F1 {v['test_f1']:.4f} "
                f"Acc {v['test_acc']:.4f} AUROC {v['test_auroc']:.4f}; errors {v['errors_total']} = FN outside pool {v['FN_supported_gold_outside_pool']} "
                f"+ FN inside {v['FN_supported_gold_inside_pool']} + FP not_sup {v['FP_not_supported']} + FP partial {v['FP_partially_supported']}"
                for e, v in sorted(per_epoch.items())) + f"   [dev-selected: ep{best}]")
    # paired bootstrap on test F1 between dev-selected versions
    print("\npaired bootstrap on test F1 (dev-selected epochs):")
    boot = {}
    sel = {k: res[k[0]][k[1]]["per_epoch"][str(chosen[k])] for k in chosen}
    for protocol in ("R", "O"):
        z = res["zero-shot (no fine-tuning)"][protocol]
        sz = rp.best_set_scores(rp.make_cands(exs, protocol, 3))
        pairs = [(k[0], "zero-shot", scores[(k[0], protocol, chosen[k])], sz, sel[k]["thr"], z["thr"]) for k in chosen if k[1] == protocol]
        pairs += [(a, b, scores[(a, protocol, chosen[(a, protocol)])], scores[(b, protocol, chosen[(b, protocol)])],
                   sel[(a, protocol)]["thr"], sel[(b, protocol)]["thr"])
                  for a, b in (("pool-max", "cand-CE"), ("pool-max seed1", "cand-CE seed1"), ("pool-max lr1.2e-5", "cand-CE lr1.2e-5"),
                               ("CE-verified", "cand-CE"), ("pool+CE", "pool-max"), ("concat", "pool-max"))
                  if (a, protocol) in chosen and (b, protocol) in chosen]
        for a, b, sa, sb, ta, tb in pairs:
            d = rp.boot_f1_diff(y, sa, sb, test, ta, tb)
            boot[f"{protocol}: {a} - {b}"] = d
            print(f"  {protocol}  {a:18s} - {b:19s}  dF1 {d['diff']:+.4f}  95% CI [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    res["bootstrap"] = boot
    save_json("day2_finetune_eval.json", res)


def _errors(y, s, dev, test, exs, protocol):
    """Where the remaining test errors sit, at the F1-optimal dev threshold."""
    thr = rp.tune_f1(y[dev] == 2, s[dev])[1]
    yt, st = y[test], s[test] >= thr
    min_gold = {ex["i"]: min((len(g) for g in ex["gold"] if g), default=0) for ex in exs}
    fn = test[(yt == 2) & ~st]
    return {"FN_supported_gold_outside_pool": int(sum(not set(exs[i]["gold"][0]) <= set(
        exs[i]["pools"][protocol if protocol in exs[i]["pools"] else "R"]) for i in fn)),
        "FN_supported_gold_inside_pool": int(sum(set(exs[i]["gold"][0]) <= set(
            exs[i]["pools"][protocol if protocol in exs[i]["pools"] else "R"]) for i in fn)),
        "FP_not_supported": int(((yt == 0) & st).sum()), "FP_partially_supported": int(((yt == 1) & st).sum()),
        "errors_total": int(((yt == 2) != st).sum())}


if __name__ == "__main__":
    main()
