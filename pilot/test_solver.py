#!/usr/bin/env python3
"""Checklist item 1 of target.md ("数学求解正确"): cross-validate the proposed CAHOT solver.

1. Random instances (capped / uncapped, different eps and tau): compare G, u and the objective with
   an independent conic solve (cvxpy + Clarabel), for the plain sweeps and for the sweeps with the second-order
   step (solver.newton_step).  Reports the worst absolute error, the worst certificate P(plan) - D, the feasibility
   of the returned plan, and the iteration counts of the two schemes.
2. The degenerate form of section 6: uncapped s_j == min{1, exp(tau/eps) * Z_j}.
3. The bound of Theorem 2 (wrong-support mass <= exp(-Delta/eps)) on random instances.
4. The worked example of section 2.1 (Alice / Lyon / Bob) with hand-set costs.

Output: build/test_solver.json and a short printed summary.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver import build_incidence, closed_form_uncapacitated, primal_objective, solve_cahot, solve_cvxpy  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build")


def random_instance(rng, m, n, max_order, K_per_claim):
    claim, sets, costs = [], [], []
    for j in range(m):
        for _ in range(K_per_claim):
            order = rng.integers(1, max_order + 1)
            order = min(order, n)
            sets.append(tuple(sorted(rng.choice(n, size=order, replace=False).tolist())))
            claim.append(j)
            costs.append(rng.uniform(0.0, 8.0))
    claim = np.array(claim)
    costs = np.array(costs)
    q = np.ones(len(costs))
    for j in range(m):
        q[claim == j] /= (claim == j).sum()
    b = np.ones(m)
    a = rng.uniform(0.3, 3.0, size=n)
    return costs, claim, sets, q, b, a


def compare(tag, costs, claim, sets, q, b, tau, eps, a, newton):
    """one instance: the proposed solver (plain sweeps, or with the second-order step) against Clarabel"""
    t0 = time.time()
    G, u, s, info = solve_cahot(costs, claim, sets, q, b, tau, eps, a, newton=newton)
    dt = time.time() - t0
    G_ref, u_ref, val_ref = solve_cvxpy(costs, claim, sets, q, b, tau, eps, a)
    # the reference point may contain tiny negatives from the interior-point solve; clean before evaluating
    G_ref = np.clip(G_ref, 0.0, None)
    u_ref = np.clip(u_ref, 0.0, None)
    val_ref = primal_objective(G_ref, u_ref, costs, claim, q, b, tau, eps)
    # what the solver claims: a primal-feasible plan, a dual-feasible point, and P(plan) - D as a bound on P* - D
    feas = 0.0
    if a is not None:
        feas = float(max(0.0, np.max(np.asarray(build_incidence(sets, len(a)).T @ G).ravel() - a)))
    cover = float(np.abs(np.bincount(claim, weights=G, minlength=len(b)) + u - b).max())
    return {"tag": tag, "newton": newton, "eps": eps, "K": len(costs), "max|dG|": float(np.abs(G - G_ref).max()),
            "max|du|": float(np.abs(u - u_ref).max()), "|obj diff|": abs(info["cert"] + info["dual"] - val_ref),
            "certificate": info["cert"],                        # P(returned plan) - D, a true bound on P* - D
            "dual below optimum": val_ref - info["dual"],       # must be >= 0 up to the reference's tolerance
            "budget violation of the returned plan": feas, "cover residual": cover,
            "iterate viol": info["viol"], "iters": info["iters"], "newton steps": info["newton_steps"],
            "converged": info["converged"], "time_ms": dt * 1e3}


def main():
    rng = np.random.default_rng(20261130)
    rows = []
    # 1. random instances
    n_inst = 240
    for idx in range(n_inst):
        m = int(rng.integers(1, 7))
        n = int(rng.integers(1, 15))
        max_order = int(rng.integers(1, 4))
        K_pc = int(rng.integers(1, 9))
        costs, claim, sets, q, b, a = random_instance(rng, m, n, max_order, K_pc)
        eps = float(rng.choice([0.02, 0.05, 0.1, 0.3, 1.0]))
        tau = float(rng.choice([0.5, 2.0, 3.0, 5.0]))
        b = rng.uniform(0.5, 2.0, size=m)
        capped = idx % 2 == 0
        for newton in (False, True):
            if newton and not capped:
                continue                                # the step needs prices; uncapped is one v-step
            rows.append(compare("capped" if capped else "uncapped", costs, claim, sets, q, b, tau, eps,
                                a if capped else None, newton))
    print(f"random instances: {len(rows)}")

    def worst(key, subset):
        sub = [r for r in rows if (r["tag"], r["newton"]) == subset]
        return max(r[key] for r in sub)

    summary = {"n_random_instances": len(rows)}
    for tag in ("capped", "uncapped"):
        for newton in ((False, True) if tag == "capped" else (False,)):
            sub = [r for r in rows if r["tag"] == tag and r["newton"] == newton]
            name = tag + ("+step" if newton else "")
            summary[name] = {
                "n": len(sub),
                "all_converged": all(r["converged"] for r in sub),
                "worst_max_abs_dG": worst("max|dG|", (tag, newton)),
                "worst_max_abs_du": worst("max|du|", (tag, newton)),
                "worst_abs_objective_diff": worst("|obj diff|", (tag, newton)),
                "worst_certificate": worst("certificate", (tag, newton)),
                "worst_budget_violation_of_returned_plan": worst("budget violation of the returned plan", (tag, newton)),
                "worst_cover_residual": worst("cover residual", (tag, newton)),
                "worst_iterate_violation": worst("iterate viol", (tag, newton)),
                "dual_above_reference_optimum": max(0.0, -min(r["dual below optimum"] for r in sub)),
                "iters_median": float(np.median([r["iters"] for r in sub])),
                "iters_max": max(r["iters"] for r in sub),
                "time_median_ms": float(np.median([r["time_ms"] for r in sub])),
                "time_max_ms": max(r["time_ms"] for r in sub),
            }
    per_eps = {}
    for e in sorted({r["eps"] for r in rows if r["tag"] == "capped"}):
        it = [r["iters"] for r in rows if r["tag"] == "capped" and not r["newton"] and r["eps"] == e]
        it_n = [r["iters"] for r in rows if r["tag"] == "capped" and r["newton"] and r["eps"] == e]
        per_eps[str(e)] = {"n": len(it), "iters_median": float(np.median(it)), "iters_max": int(max(it)),
                           "with_step_iters_median": float(np.median(it_n)), "with_step_iters_max": int(max(it_n))}
    summary["capped_iters_by_eps"] = per_eps
    # 2. degenerate closed form (section 6)
    err_cf = 0.0
    for idx in range(120):
        m = int(rng.integers(1, 7))
        n = int(rng.integers(1, 15))
        costs, claim, sets, q, b, a = random_instance(rng, m, n, int(rng.integers(1, 4)), int(rng.integers(1, 9)))
        eps = float(rng.choice([0.05, 0.1, 0.3, 1.0]))
        tau = float(rng.choice([0.5, 2.0, 3.0, 5.0]))
        _, _, s, _ = solve_cahot(costs, claim, sets, q, b, tau, eps, None)
        err_cf = max(err_cf, float(np.abs(s - closed_form_uncapacitated(costs, claim, q, b, tau, eps)).max()))
    summary["closed_form_section6_max_abs_diff"] = err_cf
    print("closed form (section 6) max |s_solver - s_closed_form| =", err_cf)

    # 3. theorem 2: all candidates of claim 0 cost >= tau + Delta  =>  s_0 <= exp(-Delta/eps)
    worst_ratio = 0.0
    for idx in range(120):
        m = int(rng.integers(1, 6))
        n = int(rng.integers(1, 12))
        costs, claim, sets, q, b, a = random_instance(rng, m, n, int(rng.integers(1, 4)), int(rng.integers(2, 10)))
        eps = float(rng.choice([0.05, 0.1, 0.3, 1.0]))
        tau = 1.0
        delta = float(rng.uniform(0.5, 3.0))
        costs[claim == 0] = tau + delta + rng.uniform(0.0, 2.0, size=(claim == 0).sum())
        capped = idx % 2 == 0
        _, _, s, _ = solve_cahot(costs, claim, sets, q, b, tau, eps, a if capped else None)
        worst_ratio = max(worst_ratio, s[0] / np.exp(-delta / eps))
        if capped:
            _, _, s, _ = solve_cahot(costs, claim, sets, q, b, tau, eps, a, newton=True)
            worst_ratio = max(worst_ratio, s[0] / np.exp(-delta / eps))
    summary["theorem2_worst_s_over_bound"] = worst_ratio
    print("theorem 2: worst s_j / exp(-Delta/eps) over 120 instances (must be <= 1) =", worst_ratio)

    # 4. worked example of section 2.1
    #    evidence e0..e3 and claims c0..c2 (0-based); P_ent[claim][frozenset] are hand-set NLI probabilities
    p_ent = {
        0: {(0,): 0.15, (1,): 0.05, (2,): 0.02, (3,): 0.04, (0, 1): 0.92, (0, 2): 0.15, (0, 3): 0.05,
            (1, 2): 0.05, (1, 3): 0.04, (2, 3): 0.03},
        1: {(2,): 0.95, (0,): 0.03, (1,): 0.02, (3,): 0.03, (0, 2): 0.95, (1, 2): 0.95, (2, 3): 0.95,
            (0, 1): 0.05, (0, 3): 0.04, (1, 3): 0.03},
        2: {(3,): 0.10, (0,): 0.03, (1,): 0.04, (2,): 0.03, (0, 3): 0.10, (2, 3): 0.10, (1, 3): 0.08,
            (0, 1): 0.06, (0, 2): 0.03, (1, 2): 0.03},
    }
    claim, sets, costs = [], [], []
    for j, table in p_ent.items():
        for s_, pe in table.items():
            claim.append(j)
            sets.append(tuple(s_))
            costs.append(-np.log(pe))
    claim = np.array(claim)
    costs = np.array(costs)
    q = np.ones(len(costs))
    for j in range(3):
        q[claim == j] /= (claim == j).sum()
    example = {}
    for label, a in (("no budget", None), ("budget a=1", np.ones(4)), ("budget a=2", 2 * np.ones(4))):
        G, u, s, info = solve_cahot(costs, claim, sets, q, np.ones(3), 3.0, 0.1, a, newton=a is not None)
        top = {}
        for j in range(3):
            idx = np.flatnonzero(claim == j)
            k = idx[np.argmax(G[idx])]
            top[f"c{j+1}"] = {"support": round(float(s[j]), 4), "largest_arc": [f"e{i+1}" for i in sets[k]],
                              "mass": round(float(G[k]), 4)}
        example[label] = top
    summary["worked_example_tau3_eps0.1"] = example
    print("worked example (tau=3, eps=0.1):")
    for label, top in example.items():
        print(f"  {label:12s}", {k: (v["support"], "+".join(v["largest_arc"])) for k, v in top.items()})

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "test_solver.json"), "w") as f:
        json.dump({"summary": summary, "instances": rows}, f, indent=2)
    print("wrote build/test_solver.json")


if __name__ == "__main__":
    main()
