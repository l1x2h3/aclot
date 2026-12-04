#!/usr/bin/env python3
"""Exhaustive comparison of capped vs uncapped CAHOT over the whole saved grid (build/pilot_grid.npz).

run_pilot.py reports each budget at its dev-selected (tau, eps) and at one matched pair.  Here every
(tau, eps) of the grid is examined, so that "budgets never help" cannot be an artefact of the selection:
  * matched:      capped and indep share (tau, eps); verdict changes are counted at indep's threshold
  * re-tuned:     each scorer gets its own dev-tuned threshold, test F1 compared
Output: build/grid_sweep.json and a console table.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_pilot import BUDGETS, BUILD, EPSS, TAUS, binary_eval, f1, indep_scores, load_examples, make_cands  # noqa: E402


def main():
    z = np.load(os.path.join(BUILD, "pilot_grid.npz"))
    y, dev, test = z["y"], z["dev"], z["test"]
    keys = [(tuple(k[0]), k[1], k[2], k[3]) for k in (json.loads(x) for x in z["keys"])]  # (cell, tau, eps, budget)
    scores = z["scores"].astype(np.float64)
    where = {k: n for n, k in enumerate(keys)}
    exs, _ = load_examples()
    pos = y[test] == 2
    out = {}
    for cell in sorted({k[0] for k in keys}):
        cands = make_cands(exs, cell[0], cell[1])
        indep = {(tau, eps): indep_scores(cands, tau, eps) for tau in TAUS for eps in EPSS}
        base = {te: binary_eval(y, indep[te], dev, test) for te in indep}
        out[str(cell)] = {}
        print(f"=== cell {cell}: {len(TAUS)*len(EPSS)} (tau, eps) pairs, indep dev-best F1 "
              f"{max(b['dev_f1'] for b in base.values()):.4f}")
        for b in BUDGETS:
            rows = []
            for tau in TAUS:
                for eps in EPSS:
                    s = scores[where[(cell, tau, eps, b)]]
                    ev = binary_eval(y, s, dev, test)
                    thr = base[(tau, eps)]["thr"]
                    po, pn = indep[(tau, eps)][test] >= thr, s[test] >= thr
                    rows.append({
                        "tau": tau, "eps": eps, "dev_f1": ev["dev_f1"], "test_f1": ev["test_f1"],
                        "d_dev_matched_hp": ev["dev_f1"] - base[(tau, eps)]["dev_f1"],
                        "d_test_retuned": ev["test_f1"] - base[(tau, eps)]["test_f1"],
                        "d_test_same_thr": f1(pos, pn) - f1(pos, po),
                        "flips": int((po != pn).sum()),
                        "wrong_to_right": int(((po != pos) & (pn == pos)).sum()),
                        "right_to_wrong": int(((po == pos) & (pn != pos)).sum()),
                        "mean_abs_ds": float(np.abs(s[test] - indep[(tau, eps)][test]).mean()),
                    })
            dd = np.array([r["d_dev_matched_hp"] for r in rows])
            dt = np.array([r["d_test_retuned"] for r in rows])
            dts = np.array([r["d_test_same_thr"] for r in rows])
            best_dev = int(np.argmax(dd))
            summ = {
                "n_configs": len(rows),
                "dev": {"max_gain": float(dd.max()), "mean_change": float(dd.mean()),
                        "configs_gain_ge_0.003": int((dd >= 0.003).sum()), "configs_lose_ge_0.003": int((dd <= -0.003).sum())},
                "test_retuned": {"max_gain": float(dt.max()), "mean_change": float(dt.mean()),
                                 "configs_gain_ge_0.003": int((dt >= 0.003).sum()), "configs_lose_ge_0.003": int((dt <= -0.003).sum())},
                "test_same_threshold": {"max_gain": float(dts.max()), "mean_change": float(dts.mean()),
                                        "configs_gain_ge_0.003": int((dts >= 0.003).sum()),
                                        "configs_lose_ge_0.003": int((dts <= -0.003).sum()),
                                        "total_flips": int(sum(r["flips"] for r in rows)),
                                        "total_wrong_to_right": int(sum(r["wrong_to_right"] for r in rows)),
                                        "total_right_to_wrong": int(sum(r["right_to_wrong"] for r in rows))},
                "best_dev_config": rows[best_dev],
            }
            # eps profile at the tau that is best on dev for the uncapped model
            prof = []
            for eps in EPSS:
                tau0 = max(TAUS, key=lambda t: base[(t, eps)]["dev_f1"])
                r = next(x for x in rows if x["tau"] == tau0 and x["eps"] == eps)
                prof.append({k: r[k] for k in ("tau", "eps", "flips", "wrong_to_right", "right_to_wrong",
                                               "d_test_same_thr", "d_test_retuned", "mean_abs_ds")})
            summ["eps_profile_at_indep_best_tau"] = prof
            out[str(cell)][str(b)] = summ
            print(f"  budget {b:>6}: dev  max gain {dd.max():+.4f} mean {dd.mean():+.4f} | >=+0.003: {summ['dev']['configs_gain_ge_0.003']}/{len(rows)}"
                  f"  <=-0.003: {summ['dev']['configs_lose_ge_0.003']}/{len(rows)}")
            print(f"                test retuned  max gain {dt.max():+.4f} mean {dt.mean():+.4f} | >=+0.003: {summ['test_retuned']['configs_gain_ge_0.003']}"
                  f"  <=-0.003: {summ['test_retuned']['configs_lose_ge_0.003']}")
            print(f"                test same thr max gain {dts.max():+.4f} mean {dts.mean():+.4f} | flips over all configs "
                  f"{summ['test_same_threshold']['total_flips']} (wrong->right {summ['test_same_threshold']['total_wrong_to_right']}, "
                  f"right->wrong {summ['test_same_threshold']['total_right_to_wrong']})")
            print("                eps profile (tau best for indep): " + " | ".join(
                f"eps {p['eps']}: flips {p['flips']} ({p['wrong_to_right']}/{p['right_to_wrong']}) dF1 {p['d_test_same_thr']:+.3f}"
                for p in prof))
    with open(os.path.join(BUILD, "grid_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=float)
    print("wrote build/grid_sweep.json")


if __name__ == "__main__":
    main()
