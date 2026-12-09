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
exact projected coordinate updates p_i <- max{0, p_i + eps*log(M_i/a_i)}.

With `newton=True` every round ends with a safeguarded Newton step on the prices (`newton_step`): a regularized
Newton direction of the reduced dual, accepted only if it raises the dual value.  Such a step cannot spoil
convergence (any extra step that never lowers the dual value is allowed) and it removes the slow tail that the plain
sweeps have where the prices are weakly identified.

What is returned.  The cover constraints hold exactly at every iteration.  The returned plan is the last iterate cut
to the budgets (each arc through an overloaded unit is scaled down by the tightest budget / load ratio), so it is
primal feasible; info["viol"] is the relative budget violation of the iterate before that cut.  The algorithm
stops when the objective of this feasible plan is within tol * max(1, |D|) of the dual value, and
info["gap"] = info["cert"] = P(returned plan) - D is then a true bound on how far the dual value is from the
optimum (info["converged"] is True).  A run that stops at max_iter earlier returns a feasible plan whose
certificate is merely looser.  The multipliers are always dual feasible.
`solve_cvxpy` is an independent reference solve with a generic conic solver, used by test_solver.py.
"""
from __future__ import annotations

import math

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


def _lse_blocks(t, starts):
    """log sum exp over each block [starts[i], starts[i+1]) of t; the blocks are non-empty"""
    if len(t) == 0:
        return np.zeros(0)
    mx = np.maximum.reduceat(t, starts[:-1])
    return mx + np.log(np.add.reduceat(np.exp(t - np.repeat(mx, np.diff(starts))), starts[:-1]))


def _claim_blocks(claim):
    """(order, uniq, starts): `order` sorts the arcs by claim; the sorted claims occupy the contiguous blocks
    [starts[i], starts[i+1]), and uniq[i] is the claim of block i"""
    order = np.argsort(claim, kind="stable")
    uniq, starts = np.unique(claim[order], return_index=True)
    return order, uniq, np.append(starts, len(claim))


def _logsumexp_per_claim(t, claim, m):
    """log sum_{k: j_k = j} exp(t_k) for every claim j (-inf for a claim without arcs)"""
    order, uniq, starts = _claim_blocks(claim)
    out = np.full(m, -np.inf)
    out[uniq] = _lse_blocks(t[order], starts)
    return out


def support_scores(G, u, claim, b):
    """s_j = 1 - u_j / b_j  (target.md section 3.3)."""
    mass = np.bincount(claim, weights=G, minlength=len(b))
    return 1.0 - (b - mass) / b


def _load_matrix(G, B, starts):
    """L[j, i]: the mass claim j sends through unit i (claims in the order of the contiguous blocks `starts`)"""
    GB = (B.multiply(G[:, None])).tocsr()
    if B.shape[0] * B.shape[1] <= 4_000_000:
        return GB, np.add.reduceat(GB.toarray(), starts[:-1], axis=0)
    return GB, np.vstack([np.asarray(GB[starts[j]:starts[j + 1]].sum(axis=0)).ravel() for j in range(len(starts) - 1)])


def newton_step(p, v, G, dual, cert, slack, B, starts, evaluate, a, b_has, tau, eps, p_max, eta=1e-6):
    """A second-order step on the prices that never lowers the dual value by more than a rounding level.

    The reduced dual D~(p) = D(v*(p), p), with v*(p) the exact v-block update, is concave and C^1 with gradient
    M(p) - a and Hessian -A0,
        A0 = (1 / eps) [ B' diag(G) B - L' diag(w) L ],
    where L[j, i] is the mass claim j sends through unit i, s_j = sum_i L[j, i] and w_j = 1[s_j = b_j] / s_j (a fully
    supported claim, including one exactly at the rejection threshold, renormalises its arcs when prices move, a
    rejected claim does not).  A0 is positive semidefinite.  Only the free units move: those off their lower bound,
    or pushed upwards by the gradient.  With the eigenpairs (lambda_k, e_k) of A0 restricted to them, two directions
    are tried in turn:
      * the Newton step d = sum_k (g'e_k / lambda_k) e_k over the curvature directions, lambda_k >= eta * lambda_max,
        with g = M - a;
      * the gradient's projection u = sum_k (g'e_k) e_k onto the flat directions, lambda_k < eta * lambda_max.  Along
        them D~ is flat to machine precision while a budget violation is removed: the load of a unit is a staircase
        (fully supported claims keep their mass) that ends with an exponential decay.
    Along either direction the maximiser of D~ on the arc p + delta (.) is located through the directional derivative
    g(p_delta)'(p_delta - p), whose sign changes there once (concavity): the trial step is kept as it is when the
    derivative has shrunk to a twentieth of its value at the start (the model held); otherwise the step is doubled or
    halved until the sign changes and the zero is bisected.  D~ itself is too flat to locate that point.  The best
    point of the arc replaces the current one if its D is not lower by more than `slack`, the rounding level of D.
    Candidates are projected on 0 <= p <= p_max (see `price_bound`).  `evaluate(p)` returns (v, G, D, certificate) at
    candidate prices.  Returns (moved, p, v, G, dual, cert).
    """
    GB, L = _load_matrix(G, B, starts)
    g = np.asarray(B.T @ G).ravel() - a
    free = np.flatnonzero((p > 0.0) | (g > 0.0))
    if free.size == 0 or not np.any(g[free]):
        return False, p, v, G, dual, cert

    def try_p(p_free):
        """candidate prices with the free block set to p_free: (prices, v, G, D, certificate)"""
        p_t = p.copy()
        p_t[free] = np.clip(p_free, 0.0, p_max)
        v_t, G_t, dual_t, cert_t = evaluate(p_t)
        return p_t, v_t, G_t, dual_t, cert_t

    def best_on_arc(p_free, direction, delta0, ref):
        """the best point of the arc p_free + delta * direction, delta >= delta0 / 2 ... (the start has delta 0)"""
        start = (0.0, dual, cert, p, v, G)
        best = start

        def at(delta):
            p_t, v_t, G_t, dual_t, cert_t = try_p(p_free + delta * direction)
            slope = float((np.asarray(B.T @ G_t).ravel()[free] - a[free]) @ (p_t[free] - p[free]))
            return slope, (delta, dual_t, cert_t, p_t, v_t, G_t)

        def take(pt):
            nonlocal best
            if pt[1] >= dual - slack and (pt[1] > best[1] or (pt[1] >= best[1] - slack and pt[2] < best[2])):
                best = pt

        ph, pt = at(delta0)
        take(pt)
        if abs(ph) > 0.05 * ref:                            # the model did not hold: locate the zero of the slope
            if ph > 0.0:
                lo, hi = pt, None
                for _ in range(40):                         # double the step until the slope turns negative
                    ph, pt = at(2.0 * pt[0])
                    take(pt)
                    if ph <= 0.0:
                        hi = pt
                        break
                    lo = pt
            else:
                lo, hi = start, pt
            if hi is not None:
                for _ in range(60):                         # bisect on the sign of the slope
                    if hi[0] - lo[0] <= 1e-9 * hi[0]:
                        break
                    ph, pt = at(0.5 * (lo[0] + hi[0]))
                    take(pt)
                    lo, hi = (pt, hi) if ph > 0.0 else (lo, pt)
        return best

    s = np.add.reduceat(G, starts[:-1])
    full = (v < tau) | (s >= b_has - 1e-9 * np.maximum(b_has, 1e-300))        # fully supported: renormalises
    A0 = ((B.T @ GB).toarray() - L.T @ ((full.astype(np.float64) / s)[:, None] * L)) / eps
    AFF = A0[np.ix_(free, free)]
    lam, E = np.linalg.eigh(0.5 * (AFF + AFF.T))
    lam_max = max(float(lam[-1]), float(G.sum()) / (eps * max(free.size, 1)))   # scale of a genuinely curved direction
    curv = lam >= eta * lam_max                                   # directions worth a Newton step
    moved = False
    if curv.any():                                          # (a) the Newton step in the curvature directions
        co = E[:, curv].T @ g[free]
        if np.all(lam[curv] > 0.0):
            d = E[:, curv] @ (co / lam[curv])
            best = best_on_arc(p[free], d, 1.0, float(np.sum(co * co / lam[curv])))     # ref = g'd at the start
            if best[0] > 0.0:
                p, v, G, dual, cert, moved = best[3], best[4], best[5], best[1], best[2], True
    if not curv.all():                                      # (b) along the flat directions
        g_free = np.asarray(B.T @ G).ravel()[free] - a[free]
        u = E[:, ~curv] @ (E[:, ~curv].T @ g_free)
        up = float(np.max(np.abs(u)))
        if up > 0.0:
            delta0 = eps / up                               # the first trial moves the largest price by eps
            best = best_on_arc(p[free], u, delta0, float(u @ g_free) * delta0)
            if best[0] > 0.0:
                p, v, G, dual, cert, moved = best[3], best[4], best[5], best[1], best[2], True
    return moved, p, v, G, dual, cert


def price_bound(costs, b, a, tau, eps):
    """a number no optimal price can exceed.  The exact maximiser of the dual in one price is
    p_i = eps log(eps V_i / a_i) with V_i = sum of b_j q_k exp((v_j - c_k - other prices) / eps) over the arcs through
    i, and v_j <= tau, so p_i <= tau - min_k c_k + eps log(eps sum_j b_j / min_i a_i); a margin is added."""
    c_min = float(np.min(costs)) if len(costs) else 0.0
    level = tau - c_min + eps * (math.log(eps * float(np.sum(b)) / float(np.min(a))) + 10.0)
    return max(1.0, level)


def solve_cahot(costs, claim, sets, q, b, tau, eps, a=None, max_iter=100000, tol=1e-10, newton=False):
    """Dual coordinate ascent for CAHOT.

    costs : (K,) transport costs c_k
    claim : (K,) claim index of each arc
    sets  : list of K tuples of evidence indices (the hyperedges S_k); [] = no evidence needed
    q     : (K,) reference weights, q[k] > 0, normalised to 1 within each claim
    b     : (m,) claim masses
    tau   : rejection cost;  eps : entropic strength
    a     : (n,) evidence budgets (all > 0), or None for the uncapacitated problem; a unit with zero capacity
            excludes its arcs, so remove them from `sets` instead of passing a zero
    max_iter : maximum number of rounds;  tol : the run stops once P(plan cut to the budgets) - D <= tol max(1, |D|)
    newton : end every round by the safeguarded second-order step of `newton_step` (with capacities only)
    Returns (G, u, s, info) in the order of the arcs.  G and u are primal feasible; info holds the certificate
    info["gap"] = info["cert"], the relative budget violation of the last iterate before the cut, the iteration
    count, the number of accepted second-order steps and the multipliers (see the module docstring).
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
        return np.zeros(0), u, np.zeros(m), {"iters": 0, "gap": 0.0, "viol": 0.0, "dual": 0.0, "cert": 0.0,
                                             "converged": True, "p": np.zeros(0), "v": np.full(m, tau), "newton_steps": 0}
    claim_in = claim
    order, uniq, starts = _claim_blocks(claim)
    if not np.array_equal(order, np.arange(K)):            # group the arcs of a claim into contiguous blocks
        costs, q, claim = costs[order], q[order], claim[order]
        sets = [sets[i] for i in order]
    n = len(a) if capped else max(max(s) for s in sets if len(s)) + 1
    B = build_incidence(sets, n).tocsr()
    Bc = B.tocsc()
    arcs_of = [Bc.getcol(i).indices for i in range(n)]
    a = np.full(n, np.inf) if not capped else np.asarray(a, dtype=np.float64)
    if capped and np.any(a <= 0.0):
        raise ValueError("every evidence budget must be > 0 (a zero capacity should be modelled by removing the arcs)")
    ref = b[claim] * q                                     # reference mass b_{j_k} q_k of every arc
    logq = np.log(q)
    within = np.repeat(np.arange(len(uniq)), np.diff(starts))   # block (claim) of every sorted arc
    b_has = b[uniq]
    p = np.zeros(n)
    iters, n_newton = 0, 0

    def v_block(p_eval=None):
        """Exact update of all v_j and of G for the prices p_eval (section 4.2, v_j <- min{-eps log Z_j, tau})."""
        w = costs + B @ (p if p_eval is None else p_eval)
        v = np.minimum(-eps * _lse_blocks(logq - w / eps, starts), tau)
        G = ref * np.exp((v[within] - w) / eps)
        return v, G, float(b_has @ v - eps * G.sum() - (a @ (p if p_eval is None else p_eval) if capped else 0.0))

    def certify(v, G, dual):
        """(relative violation of G, rejected masses, certificate, plan cut to the budgets).

        The certificate is the objective of the plan projected on the budgets, G_k <- G_k min(1, a_i / M_i) over the
        units of S_k, minus the dual value: the projected plan is primal feasible, so P* - D is at most that, whatever
        the violation of G itself.  The gap P(G) - D is the same quantity for G and is a bound only if G is feasible."""
        viol, G_proj = 0.0, G
        if capped:
            M_all = np.asarray(B.T @ G).ravel()
            viol = float(np.max(M_all / a - 1.0)) if n else 0.0
            over = np.flatnonzero(M_all > a)
            if over.size:                                  # cut the arcs through an overloaded unit, by the tightest
                fac = np.ones(K)                           # factor among its overloaded units
                for i in over:
                    arcs = arcs_of[i]
                    fac[arcs] = np.minimum(fac[arcs], a[i] / M_all[i])
                G_proj = G * fac                           # M'_i <= sum_k G_k a_i / M_i = a_i for every such unit
        u = b - np.bincount(claim, weights=G_proj, minlength=m)
        return viol, u, primal_objective(G_proj, u, costs, claim, q, b, tau, eps) - dual, G_proj

    def evaluate(p_eval):
        """(v, G, D, certificate) at the prices p_eval, for the second-order step"""
        v_t, G_t, dual_t = v_block(p_eval)
        return v_t, G_t, dual_t, certify(v_t, G_t, dual_t)[2]

    def rounding_level(v, G, p):
        """the rounding level of D = sum_j b_j v_j - sum_i a_i p_i - eps sum_k G_k: a multiple of eps times the size
        of its terms (D is a sum of K such terms, and each G_k has a relative error of a few eps)"""
        return 256.0 * np.finfo(np.float64).eps * max(1.0, float(b_has @ np.abs(v) + (a @ p if capped else 0.0) + eps * G.sum()))

    def done(cert, dual):
        return cert <= tol * max(1.0, abs(dual))

    v, G, dual = v_block()                                  # claim-feasible G for p = 0
    viol, u, cert, G_feas = certify(v, G, dual)
    for iters in range(1, max_iter + 1):
        if done(cert, dual):
            break
        if capped:
            for i in range(n):                              # Gauss-Seidel sweep, exact coordinate ascent
                arcs = arcs_of[i]
                if arcs.size == 0:
                    continue
                M = G[arcs].sum()
                # the maximiser of -a_i p_i - eps * exp(-p_i/eps) * (const): the budget is met exactly, if it can
                p_new = p[i] + eps * math.log(M / a[i]) if M > 0.0 else 0.0
                p_new = max(0.0, p_new)
                if p_new != p[i]:
                    G[arcs] *= math.exp(min((p[i] - p_new) / eps, 700.0))   # M = 0: the arcs are 0 anyway
                    p[i] = p_new
        # A price decrease can lift a claim's mass above b_j while v is stale, so v is re-optimised before any
        # feasibility / gap check: now G is claim-feasible again.
        v, G, dual = v_block()
        viol, u, cert, G_feas = certify(v, G, dual)
        if newton and capped and not done(cert, dual):
            p_bound = price_bound(costs, b, a, tau, eps)
            for _ in range(12):          # the step is repeated while it gains real dual value or lowers the certificate:
                cert_before, dual_before, level = cert, dual, rounding_level(v, G, p)
                moved, p, v, G, dual, cert = newton_step(p, v, G, dual, cert, level, B, starts, evaluate, a, b_has,
                                                         tau, eps, p_bound)
                if not moved:
                    break
                n_newton += 1
                # after one step the overload often has merely moved to other units, so the certificate is still
                # the same although the dual value rose; stopping there would let the next sweep undo the step
                if done(cert, dual) or (dual - dual_before < 8.0 * level and cert > 0.95 * cert_before):
                    break
            viol, u, _, G_feas = certify(v, G, dual)
    converged = bool(done(cert, dual))
    G_out = np.empty(K)                                   # the plan cut to the budgets: primal feasible
    G_out[order] = G_feas
    v_out = np.full(m, tau)                                 # a claim without arcs is rejected: v_j = tau
    v_out[uniq] = v
    info = {"iters": iters, "gap": float(cert), "viol": float(max(viol, 0.0)), "dual": dual, "cert": float(cert),
            "converged": converged, "p": p.copy(), "v": v_out, "newton_steps": n_newton}
    return G_out, u, support_scores(G_out, u, claim_in, b), info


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
