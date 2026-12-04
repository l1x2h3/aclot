"""CAHOT primal problem and the proposed dual coordinate-ascent solver (Algorithm 1 of target.md).

Problem (target.md, section 3.6), in "arc" form.  An arc k is a candidate pair
(evidence set S_k, claim j_k); K arcs in total, n evidence units, m claims.

    min_{G >= 0, u >= 0}   sum_k c_k G_k + tau * sum_j u_j
                         + eps * sum_k G_k * (log(G_k / (b_{j_k} q_k)) - 1)
    s.t.                  sum_{k: j_k = j} G_k + u_j = b_j          for all claims j
                          sum_k B[i, S_k] * G_k        <= a_i        for all evidence i   (optional)

Dual (section 4.2), with G_k(v, p) = b_{j_k} q_k exp((v_{j_k} - c_k - sum_{i in S_k} p_i) / eps):

    max_{v <= tau, p >= 0}  sum_j b_j v_j - sum_i a_i p_i - eps * sum_k G_k(v, p)

`solve_cahot` is the solver from the proposal: exact v-block update, then one Gauss-Seidel sweep of
exact projected coordinate updates p_i <- max{0, p_i + eps*log(M_i/a_i)}.  Every returned G is
primal feasible, so (primal - dual) is a true duality-gap certificate.
`solve_cvxpy` is an independent reference solve with a generic conic solver, used by test_solver.py.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def build_incidence(sets, n):
    """Sparse K x n 0/1 matrix B with B[k, i] = 1 iff evidence i is a member of set S_k."""
    rows, cols = [], []
    for k, s in enumerate(sets):
        for i in s:
            rows.append(k)
            cols.append(i)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), n))


def primal_objective(G, u, costs, claim, q, b, tau, eps):
    from scipy.special import xlogy  # xlogy(0, 0) = 0, unlike 0 * log(0)
    ref = b[claim] * q
    return float(costs @ G + tau * u.sum() + eps * np.sum(xlogy(G, G / ref) - G))


def _logsumexp_per_claim(t, claim, m):
    out = np.full(m, -np.inf)
    for j in range(m):
        tj = t[claim == j]
        if tj.size:
            out[j] = tj.max() + np.log(np.exp(tj - tj.max()).sum())
    return out


def support_scores(G, u, claim, b):
    """s_j = 1 - u_j / b_j  (target.md section 3.3)."""
    mass = np.bincount(claim, weights=G, minlength=len(b))
    return 1.0 - (b - mass) / b


def solve_cahot(costs, claim, sets, q, b, tau, eps, a=None, max_iter=100000, tol=1e-10):
    """Dual coordinate ascent for CAHOT.

    costs : (K,) transport costs c_k
    claim : (K,) claim index of each arc
    sets  : list of K tuples of evidence indices (the hyperedges S_k); [] = no evidence needed
    q     : (K,) reference weights, q[k] > 0, normalised to 1 within each claim
    b     : (m,) claim masses
    tau   : rejection cost;  eps : entropic strength
    a     : (n,) evidence budgets, or None for the uncapacitated problem
    Returns (G, u, s, info); info holds the duality gap, constraint violation and iteration count.
    """
    costs = np.asarray(costs, dtype=np.float64)
    claim = np.asarray(claim, dtype=np.int64)
    q = np.asarray(q, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    m = len(b)
    K = len(costs)
    capped = a is not None
    if K == 0:
        u = b.copy()
        return np.zeros(0), u, np.zeros(m), {"iters": 0, "gap": 0.0, "viol": 0.0, "dual": 0.0, "converged": True}
    n = len(a) if capped else max(max(s) for s in sets if len(s)) + 1
    B = build_incidence(sets, n).tocsr()
    Bc = B.tocsc()
    arcs_of = [Bc.getcol(i).indices for i in range(n)]
    a = np.full(n, np.inf) if not capped else np.asarray(a, dtype=np.float64)
    logq = np.log(q)
    p = np.zeros(n)
    gap, viol, dual = np.inf, np.inf, 0.0
    iters = 0
    G_dummy = np.zeros(0)

    def v_block():
        """Exact update of all v_j and of G for the current p (section 4.2, v_j <- min{-eps log Z_j, tau})."""
        w = costs + B @ p
        lse = _logsumexp_per_claim(logq - w / eps, claim, m)
        v = np.minimum(-eps * lse, tau)
        G = b[claim] * q * np.exp((v[claim] - w) / eps)
        return v, G, float(b @ v - eps * G.sum() - (a @ p if capped else 0.0))

    for iters in range(1, max_iter + 1):
        v, G_dummy, _ = v_block()                              # claim-feasible G for the current p
        if capped:
            for i in range(n):                                   # Gauss-Seidel sweep, exact coordinate ascent
                arcs = arcs_of[i]
                if arcs.size == 0:
                    continue
                M = G_dummy[arcs].sum()
                p_new = max(0.0, p[i] + eps * np.log(M / a[i]))
                if p_new != p[i]:
                    G_dummy[arcs] *= np.exp(-(p_new - p[i]) / eps)
                    p[i] = p_new
        # A price decrease can lift a claim's mass above b_j while v is stale, so v is re-optimised
        # before any feasibility / gap check: now G is claim-feasible, and the gap below is a valid
        # certificate as soon as no budget is violated.
        v, G, dual = v_block()
        viol = 0.0
        if capped:
            M_all = np.asarray(B.T @ G).ravel()
            viol = float(np.max(M_all / a - 1.0)) if n else 0.0
        u = b - np.bincount(claim, weights=G, minlength=m)
        gap = primal_objective(G, u, costs, claim, q, b, tau, eps) - dual
        if viol <= tol and gap <= tol * max(1.0, abs(dual)):
            break
    converged = bool(viol <= tol and gap <= tol * max(1.0, abs(dual)))
    v, G, dual = v_block()  # recompute G and u from one consistent (v, p) pair
    u = b - np.bincount(claim, weights=G, minlength=m)
    gap = primal_objective(G, u, costs, claim, q, b, tau, eps) - dual
    info = {"iters": iters, "gap": float(gap), "viol": float(max(viol, 0.0)), "dual": dual,
            "converged": converged, "p": p.copy(), "v": v.copy()}
    return G, u, support_scores(G, u, claim, b), info


def closed_form_uncapacitated(costs, claim, q, b, tau, eps):
    """Section 6 of target.md: without budgets p = 0 and s_j = min{1, exp(tau/eps) * Z_j}."""
    costs = np.asarray(costs, dtype=np.float64)
    claim = np.asarray(claim, dtype=np.int64)
    q = np.asarray(q, dtype=np.float64)
    lse = _logsumexp_per_claim(np.log(q) - costs / eps, claim, len(b))
    s = np.full(len(b), 0.0)
    ok = np.isfinite(lse)
    s[ok] = np.exp(np.clip(tau / eps + lse[ok], -745, 709))
    return np.minimum(s, 1.0)


def solve_cvxpy(costs, claim, sets, q, b, tau, eps, a=None):
    """Independent reference solve of the primal problem with a generic conic solver."""
    import cvxpy as cp

    costs = np.asarray(costs, dtype=np.float64)
    claim = np.asarray(claim, dtype=np.int64)
    q = np.asarray(q, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    K = len(costs)
    m = len(b)
    G = cp.Variable(K)
    u = cp.Variable(m)
    ref = b[claim] * q
    # sum G*log(G/ref) - G  ==  sum G*(log(G/ref) - 1);  eps*sum(ref) is added back below
    objective = costs @ G + tau * cp.sum(u) + eps * (cp.sum(cp.rel_entr(G, ref)) - cp.sum(G))
    cons = [G >= 0, u >= 0]
    for j in range(m):
        cons.append(cp.sum(G[claim == j]) + u[j] == b[j])
    if a is not None:
        a = np.asarray(a, dtype=np.float64)
        B = build_incidence(sets, len(a))
        cons.append(B.T @ G <= a)
    prob = cp.Problem(cp.Minimize(objective), cons)
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, max_iter=200)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f"cvxpy status {prob.status}")
    value = float(prob.value) + eps * float(np.sum(ref))
    return np.asarray(G.value).ravel(), np.asarray(u.value).ravel(), value
