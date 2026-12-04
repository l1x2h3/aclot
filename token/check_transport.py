#!/usr/bin/env python3
"""Checks of the transport token loss that train.py ships (its two definitions are extracted from the file).

Usage: CUDA_VISIBLE_DEVICES="" python check_transport.py          (CPU is enough, about two minutes)
1. the 0/1 cost: value and derivative against the closed form tau * ||q - h||_1 per token
2. values against independent formulations: partial transport with rejection slacks (one LP with n^2 + 2n
   variables), and plain optimal transport of the normalised measures for the balanced form
3. the derivative (dual potentials) against central finite differences at points that are not on a kink
4. subclaims without highlights: the loss is tau * sum(q) per token and grows with the predicted mass
5. the geometry: predicted mass next to a highlight costs less than the same mass far from every highlight
6. time per batch of eight subclaims
7. tiny, zero and unit masses, as they occur late in training
"""
import ast
import os
import sys
import time
import numpy as np
import torch
from scipy.optimize import linprog

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")
TAU = 0.5
OPTS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9, "presolve": False}


def load():
    tree = ast.parse(open(SOURCE, encoding="utf-8").read())
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("transport_losses", "token_costs")]
    assert [n.name for n in keep] == ["transport_losses", "token_costs"], [n.name for n in keep]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), SOURCE, "exec"), ns)
    return ns["transport_losses"], ns["token_costs"]


transport_losses, token_costs = load()


def partial_transport(q, h, C, tau):
    """min <pi, C> + tau (sum r + sum s) over pi >= 0, r >= 0, s >= 0 with pi 1 + r = q and pi^T 1 + s = h"""
    n = q.shape[0]
    c = np.concatenate([C.ravel(), tau * np.ones(2 * n)])
    A, b_eq = np.zeros((2 * n, n * n + 2 * n)), np.concatenate([q, h])
    for i in range(n):
        A[i, i * n:(i + 1) * n], A[i, n * n + i] = 1, 1
        A[n + i, i:n * n:n], A[n + i, n * n + n + i] = 1, 1
    res = linprog(c, A_eq=A, b_eq=b_eq, bounds=(0, None), method="highs", options=OPTS)
    assert res.status == 0, res.message
    return res.fun


def plain_ot(a, b, C):
    n = len(a)
    A = np.zeros((2 * n, n * n))
    for i in range(n):
        A[i, i * n:(i + 1) * n], A[n + i, i::n] = 1, 1
    res = linprog(C.ravel(), A_eq=A, b_eq=np.concatenate([a, b]), bounds=(0, None), method="highs", options=OPTS)
    assert res.status == 0, res.message
    return res.fun


def example(n, rng, n_hl=None):
    q = torch.tensor(rng.uniform(0.001, 0.999, size=n))
    h = torch.zeros(n)
    h[rng.choice(n, n_hl if n_hl is not None else max(1, int(rng.integers(1, n // 2 + 1))), replace=False)] = 1
    return q, h


def costs(kind, n, rng):
    return token_costs(kind, torch.tensor(rng.normal(size=(n, 8)))).double()


def main():
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(0)
    ok = True

    print("1. 0/1 cost: value and derivative against the closed form")
    worst_v, worst_g = 0.0, 0.0
    for _ in range(60):
        ex = []
        for r in range(8):
            n = int(rng.integers(2, 40))
            z = torch.tensor(rng.normal(size=n) * 3)
            q, h = example(n, rng)
            if r % 3 == 0:
                h = torch.zeros(n)
            ex.append((z, h, costs("01", n, rng)))
        zs = [z.clone().requires_grad_(True) for z, _, _ in ex]
        L = transport_losses([torch.sigmoid(z) for z in zs], [h for _, h, _ in ex], [C for _, _, C in ex], TAU, False, "01")
        L.sum().backward()
        for r, (z, h, _) in enumerate(ex):
            q = torch.sigmoid(z)
            n = q.shape[0]
            worst_v = max(worst_v, abs(L[r].item() - TAU * (q - h).abs().sum().item() / n))
            worst_g = max(worst_g, ((zs[r].grad - TAU * torch.sign(q - h) * q * (1 - q) / n).abs().max() / (TAU / n * 0.25)).item())
    good = worst_v < 1e-14 and worst_g < 1e-12
    ok &= good
    print("   max |loss - tau||q-h||_1/n| %.1e, max relative derivative error %.1e  %s" % (worst_v, worst_g, "ok" if good else "FAIL"))

    print("2. values against the independent formulations (40 batches of 8; costs 01, pos, emb; tau 0.5 and 0.3)")
    for tau in (0.5, 0.3):
        for kind in ("01", "pos", "emb"):
            worst_u, worst_b = 0.0, 0.0
            for _ in range(40):
                ex = []
                for r in range(8):
                    n = int(rng.integers(2, 30))
                    q, h = example(n, rng)
                    if r % 4 == 0:
                        h = torch.zeros(n)                     # supported subclaim: no highlights
                    ex.append((q, h, costs(kind, n, rng)))
                got = transport_losses([q for q, _, _ in ex], [h for _, h, _ in ex], [C for _, _, C in ex], tau, False, kind)
                for r, (q, h, C) in enumerate(ex):
                    worst_u = max(worst_u, abs(got[r].item() - partial_transport(q.numpy(), h.numpy(), C.numpy(), tau) / q.shape[0]))
                exb = [e for e in ex if e[1].sum() > 0]
                gotb = transport_losses([q for q, _, _ in exb], [h for _, h, _ in exb], [C for _, _, C in exb], tau, True, kind)
                for r, (q, h, C) in enumerate(exb):
                    worst_b = max(worst_b, abs(gotb[r].item() - plain_ot((q / q.sum()).numpy(), (h / h.sum()).numpy(), C.numpy()) / q.shape[0]))
            good = worst_u < 1e-7 and worst_b < 1e-7          # the tolerance of the LP solver
            ok &= good
            print("   tau %.1f cost %-4s max |loss - partial transport| %.1e, max |balanced loss - OT| %.1e  %s" % (
                tau, kind, worst_u, worst_b, "ok" if good else "FAIL"))

    print("3. derivative against central finite differences (h = 1e-7) at points that are not on a kink")
    for kind in ("01", "pos", "emb"):
        worst, nkinks = 0.0, 0
        for _ in range(25):
            n = int(rng.integers(3, 20))
            z = torch.tensor(rng.normal(size=n) * 2 - 1)
            h = torch.zeros(n)
            h[rng.choice(n, max(1, n // 3), replace=False)] = 1
            C = costs(kind, n, rng)
            for balanced in (False, True):
                zz = z.clone().requires_grad_(True)
                L = transport_losses([torch.sigmoid(zz)], [h], [C], TAU, balanced, kind)
                L.sum().backward()
                g_auto = zz.grad.numpy()
                g_num = np.zeros(n)
                for i in range(n):
                    zp, zm = z.clone(), z.clone()
                    zp[i] += 1e-7
                    zm[i] -= 1e-7
                    g_num[i] = (transport_losses([torch.sigmoid(zp)], [h], [C], TAU, balanced, kind).item()
                                - transport_losses([torch.sigmoid(zm)], [h], [C], TAU, balanced, kind).item()) / 2e-7
                rel = np.abs(g_auto - g_num) / max(np.abs(g_num).max(), 1e-15)
                if rel.max() > 1e-5:
                    nkinks += 1                         # a kink between z - h and z + h: the one-sided slopes differ
                worst = max(worst, np.sort(rel)[max(0, n - 3)].max())   # tolerate two tokens on a kink
        good = worst < 1e-5
        ok &= good
        print("   cost %-4s max relative error (all but two tokens) %.1e; instances with a kink: %d  %s" % (kind, worst, nkinks, "ok" if good else "FAIL"))

    print("4. subclaim without highlights: loss at Q = .05 .2 .5 1 2 4 and the derivative on a logit")
    n = 15
    for kind in ("01", "pos", "emb"):
        C = costs(kind, n, rng)
        zs = [torch.zeros(n, requires_grad=True) for _ in range(6)]
        L = transport_losses([Q / n * 2 * torch.sigmoid(z) for Q, z in zip((0.05, 0.2, 0.5, 1.0, 2.0, 4.0), zs)],
                             [torch.zeros(n) for _ in zs], [C] * 6, TAU, False, kind)
        L.sum().backward()
        grads = [z.grad[0].item() for z in zs]
        want = [Q * TAU / n for Q in (0.05, 0.2, 0.5, 1.0, 2.0, 4.0)]
        good = np.abs(L.detach().numpy() - np.array(want)).max() < 1e-12 and min(grads) > 0
        ok &= good
        print("   cost %-4s loss %s (tau*Q/n: %s) | derivative on a logit %s  %s" % (
            kind, " ".join("%.4f" % v for v in L.detach().numpy()), " ".join("%.4f" % v for v in want),
            " ".join("%+.4f" % g for g in grads), "ok" if good else "FAIL"))

    print("5. geometry: 0.9 of predicted non-support on one token, one highlighted token in the middle of five")
    h = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
    for kind in ("01", "pos", "emb"):
        row = []
        for i in range(5):
            q = torch.zeros(5)
            q[i] = 0.9
            row.append("token %d: %.4f" % (i + 1, transport_losses([q], [h], [costs(kind, 5, rng)], TAU, False, kind)[0].item()))
        print("   cost %-4s | %s" % (kind, " | ".join(row)))
    print("   (position cost: mass on the highlighted token itself, next to it, and two tokens away)")

    print("6. time per batch of eight subclaims (CPU)")
    for kind in ("01", "pos", "emb"):
        ts = []
        for rep in range(30):
            ex = []
            for r in range(8):
                n = int(rng.integers(5, 30))
                q = torch.tensor(rng.uniform(0.0, 0.15, size=n))
                h = torch.zeros(n)
                if r % 3:
                    hl = rng.choice(n, min(n, int(rng.integers(2, 7))), replace=False)
                    h[hl] = 1
                    q[hl] = torch.tensor(rng.uniform(0.2, 1.0, size=len(hl)))
                ex.append((q.clone().requires_grad_(True), h, costs(kind, n, rng)))
            t0 = time.time()
            L = transport_losses([torch.sigmoid(z) for z, _, _ in ex], [h for _, h, _ in ex], [C for _, _, C in ex], TAU, False, kind)
            L.sum().backward()
            ts.append(time.time() - t0)
        print("   cost %-4s median %.1f ms, max %.1f ms" % (kind, 1000 * float(np.median(ts)), 1000 * max(ts)))

    print("7. tiny masses")
    ok &= tiny_masses()
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1




def tiny_masses():
    """subclaims whose predicted masses are of the order 1e-8 or exactly 0 or 1, as they occur late in training"""
    rng = np.random.default_rng(7)
    worst, solved = 0.0, 0
    for kind in ("pos", "emb"):
        ex = []
        for r in range(200):
            n = int(rng.integers(3, 40))
            q = 10.0 ** rng.uniform(-12, -6, size=n)
            h = torch.zeros(n)
            h[rng.choice(n, max(1, n // 4), replace=False)] = 1
            q[h.numpy() > 0] = rng.choice([1e-9, 0.3, 1.0 - 1e-9, 1.0], size=int(h.sum()))
            q[rng.choice(n, 2, replace=False)] = 0.0
            ex.append((torch.tensor(q), h, costs(kind, n, rng)))
        got = transport_losses([q for q, _, _ in ex], [h for _, h, _ in ex], [C for _, _, C in ex], TAU, False, kind)
        for (q, h, C), v in zip(ex, got):
            worst = max(worst, abs(v.item() - partial_transport(q.numpy(), h.numpy(), C.numpy(), TAU) / q.shape[0]))
            solved += bool(np.isfinite(v.item()))
        gotb = transport_losses([q for q, _, _ in ex], [h for _, h, _ in ex], [C for _, _, C in ex], TAU, True, kind)
        for (q, h, C), v in zip(ex, gotb):
            worst = max(worst, abs(v.item() - plain_ot((q / q.sum()).numpy(), (h / h.sum()).numpy(), C.numpy()) / q.shape[0]))
            solved += bool(np.isfinite(v.item()))
    print("   tiny masses: %d of 800 problems solved, max |loss - independent formulation| %.1e  %s" % (
        solved, worst, "ok" if solved == 800 and worst < 1e-6 else "FAIL"))
    return solved == 800 and worst < 1e-6


if __name__ == "__main__":
    sys.exit(main())
