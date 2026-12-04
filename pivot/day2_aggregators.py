#!/usr/bin/env python3
"""Day 2: how much can candidate-pool re-scoring of frozen NLI logits buy over the plain max?

target.md (lines 1031-1085, 1183-1191) proposes to learn z(c,S) = f(l_NLI(c,S), phi(c,S)) and score a
claim by T = max_S z(c,S), trained with a claim-level loss on the whole candidate pool, and asks to
first try small aggregators.  That is what this script does, with a strict protocol:

  fit on WiCE train (3,470 subclaims)  ->  select on dev (949)  ->  evaluate once on test (958).

Aggregators (all read the same frozen NLI cache; nothing about the NLI model changes):
  max                  max_S l_ent                                   (= pilot's best-set r=4, the baseline)
  instance-LR          per-candidate logistic regression supervised by "S contains a gold evidence
                       set", claim score = max_S w.x                 (multiple-instance style)
  pool-linear          the proposal itself: linear w, T = max_S w.x, logistic loss on the claim label
  pool-softmin         same but T = log-sum-exp pooling with a learned temperature (CAHOT's aggregator)
  summary-LR / GBM     claim-level logistic regression / gradient boosting on pool summary features
Feature groups: nli logits | + set size | + retrieval (BM25) | + surface (length, overlap, fragments)
                + singles (score of the member sentences alone: the "composition gain" signature) | all.

A strictly monotone re-scoring of the max cannot change ranking, so any gain must come from phi.
Output: build/day2_aggregators.json
"""
import collections
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import evidence_texts, load_all, rp, save_json  # noqa: E402
from nli_scores import toks  # noqa: E402

FEATS = ["l_ent", "l_neu", "l_con", "size", "prem_len", "overlap", "bm25_rel_max", "bm25_rel_mean", "has_top1",
         "contiguous", "single_best", "single_min", "single_mean", "n_unrelated", "min_sent_len"]
NLI = ["l_ent", "l_neu", "l_con"]
FSETS = collections.OrderedDict([
    ("nli", NLI),
    ("nli+size", NLI + ["size"]),
    ("nli+retrieval", NLI + ["bm25_rel_max", "bm25_rel_mean", "has_top1"]),
    ("nli+surface", NLI + ["prem_len", "overlap", "contiguous", "n_unrelated", "min_sent_len"]),
    ("nli+singles", NLI + ["single_best", "single_min", "single_mean"]),
    ("all", FEATS),
])
SUMMARY = ["top1", "top2", "top3", "gap12", "gap13", "size@top1", "l_neu@top1", "l_con@top1", "prem_len@top1",
           "overlap@top1", "bm25_rel_max@top1", "single_best@top1", "n_unrelated@top1", "min_sent_len@top1",
           "max_size1", "max_size2", "max_size3", "max_size4", "n_above_0.5", "n_above_0.1", "mean_single",
           "max_l_neu", "log_n_evidence"]


def build(exs, cands, texts, protocol):
    """Flat candidate table of one protocol: features X, example index, instance (evidence) label."""
    X, ex_idx, inst = [], [], []
    for ex in exs:
        claim, ev = texts[ex["id"]]
        tag = protocol if protocol in ex["pools"] else "R"
        pool = ex["pools"][tag]
        gids, subs, costs = cands[ex["i"]]
        L = np.log(np.maximum(ex["probs"][tag][:len(subs)], 1e-7))
        pos = {p: k for k, p in enumerate(pool)}
        try:
            from rank_bm25 import BM25Okapi
            bm = BM25Okapi([toks(s) for s in ev])
            sc = np.asarray(bm.get_scores(toks(claim)), dtype=np.float64)
            if not np.isfinite(sc).all():
                raise ValueError
        except Exception:  # noqa: BLE001 - degenerate documents
            sc = np.zeros(len(ev))
        top = float(sc.max()) if len(sc) and sc.max() > 0 else 1.0
        rel = np.array([sc[p] / top for p in pool])
        top1_pos = int(np.argmax(rel))
        ctoks = set(toks(claim))
        stoks = [set(toks(ev[p])) for p in pool]
        slen = np.array([max(1, len(ev[p].split())) for p in pool])
        single = np.array([L[k, 0] for k, s in enumerate(subs) if len(s) == 1])      # singles come first
        gold = [{g for g in gs} for gs in ex["gold_gids"]] if ex["label"] in (1, 2) and ex["gold"] and ex["gold"][0] else []
        for k, s in enumerate(subs):
            idx = list(s)
            size = len(idx)
            union = set().union(*[stoks[i] for i in idx])
            X.append([
                L[k, 0], L[k, 1], L[k, 2], size, float(slen[idx].sum()), len(ctoks & union) / max(1, len(ctoks)),
                float(rel[idx].max()), float(rel[idx].mean()), float(top1_pos in idx),
                float(max(idx) - min(idx) == size - 1), float(single[idx].max()), float(single[idx].min()),
                float(single[idx].mean()), float(sum(1 for i in idx if not (stoks[i] & ctoks))), float(slen[idx].min()),
            ])
            ex_idx.append(ex["i"])
            inst.append(float(any(g <= {gids[p] for p in s} for g in gold)))
    return np.array(X, dtype=np.float64), np.array(ex_idx), np.array(inst)


def summarize(X, ex_idx, n, n_ev):
    S = np.zeros((n, len(SUMMARY)))
    for i in range(n):
        Xi = X[ex_idx == i]
        order = np.argsort(-Xi[:, 0], kind="stable")
        top = Xi[order[:3], 0]
        t1 = Xi[order[0]]
        row = [top[0], top[1] if len(top) > 1 else -16, top[2] if len(top) > 2 else -16,
               top[0] - (top[1] if len(top) > 1 else -16), top[0] - (top[2] if len(top) > 2 else -16),
               t1[3], t1[1], t1[2], t1[4], t1[5], t1[6], t1[10], t1[13], t1[14]]
        row += [Xi[Xi[:, 3] == k, 0].max() if (Xi[:, 3] == k).any() else -16 for k in (1, 2, 3, 4)]
        row += [(Xi[:, 0] > np.log(0.5)).sum(), (Xi[:, 0] > np.log(0.1)).sum(), Xi[Xi[:, 3] == 1, 0].mean(), Xi[:, 1].max(),
                float(np.log(n_ev[i]))]
        S[i] = row
    return S


def fit_torch(X, ex_idx, n, y, train, cols, mode, l2, epochs=400, lr=0.05, beta0=10.0):
    """Linear re-scoring z = w.x (+ b) with max or soft-min pooling and a logistic loss on claim labels."""
    import torch

    torch.manual_seed(0)
    Xt, idx = torch.tensor(X[:, cols], dtype=torch.float64), torch.tensor(ex_idx)
    yt, tr = torch.tensor(y, dtype=torch.float64), torch.tensor(train)
    cand_tr = tr[idx]                                        # candidates belonging to training examples
    mu = Xt[cand_tr].mean(0)
    sd = Xt[cand_tr].std(0) + 1e-6
    mu[0], sd[0] = 0.0, 1.0                                   # keep l_ent on its natural scale (baseline init)
    Xt = (Xt - mu) / sd
    w = torch.zeros(len(cols), dtype=torch.float64)
    w[0] = 1.0
    b = torch.zeros(1, dtype=torch.float64)
    theta = torch.tensor(np.log(beta0), dtype=torch.float64, requires_grad=True)
    w.requires_grad_(True)
    b.requires_grad_(True)
    params = [w, b] + ([theta] if mode == "softmin" else [])
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        z = Xt @ w + b
        if mode == "max":
            T = torch.full((n,), -1e9, dtype=torch.float64).scatter_reduce(0, idx, z, reduce="amax")
        else:
            beta = torch.exp(theta)
            m = torch.full((n,), -1e9, dtype=torch.float64).scatter_reduce(0, idx, beta * z, reduce="amax")
            s = torch.zeros(n, dtype=torch.float64).scatter_add(0, idx, torch.exp(beta * z - m[idx]))
            T = (m + torch.log(s)) / beta
        loss = torch.nn.functional.binary_cross_entropy_with_logits(T[tr], yt[tr]) + l2 * (w[1:] ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return T.numpy(), float(torch.exp(theta)) if mode == "softmin" else None, w.numpy()


def to_prob(s, kind):
    """Strictly monotone map onto (0, 1); the pilot's fixed threshold grid lives on that scale."""
    if kind == "log":
        return np.exp(s)
    if kind == "logit":
        return 1.0 / (1.0 + np.exp(-s))
    return s


def evaluate(y, s, dev, test):
    ev = rp.binary_eval(y, s, dev, test)
    return {"dev_f1": ev["dev_f1"], "dev_auroc": float(rp.roc_auc_score(y[dev] == 2, s[dev])),
            "test_f1": ev["test_f1"], "test_acc": ev["test_acc_opt"], "test_auroc": ev["test_auroc"]}


def main():
    t0 = time.time()
    exs = load_all()
    texts = evidence_texts()
    y = np.array([ex["label"] for ex in exs])            # 0 not_supported, 1 partially, 2 supported (pilot convention)
    ybin = (y == 2).astype(float)                        # training targets of the aggregators
    dev = np.array([ex["i"] for ex in exs if ex["split"] == "dev"])
    test = np.array([ex["i"] for ex in exs if ex["split"] == "test"])
    train = np.array([ex["i"] for ex in exs if ex["split"] == "train"])
    n = len(exs)
    n_ev = np.array([len(texts[ex['id']][1]) for ex in exs])
    out = {}
    for protocol in ("R", "O"):
        cands = rp.make_cands(exs, protocol, 4)
        X, ex_idx, inst = build(exs, cands, texts, protocol)
        S = summarize(X, ex_idx, n, n_ev)
        tr_mask = np.zeros(n, bool)
        tr_mask[train] = True
        col = {f: k for k, f in enumerate(FEATS)}
        res = collections.OrderedDict()

        def put(name, s, kind, info=None):
            res[name] = dict(evaluate(y, to_prob(s, kind), dev, test), **(info or {}))

        # baseline
        base = np.full(n, -np.inf)
        np.maximum.at(base, ex_idx, X[:, 0])
        put("max (baseline)", base, "log")
        base_p = to_prob(base, "log")
        base_thr = rp.tune_f1(y[dev] == 2, base_p[dev])[1]

        def finish(name, s, kind, info):
            s = to_prob(s, kind)
            d = dict(evaluate(y, s, dev, test), **info)
            d["dF1_vs_max_ci95"] = rp.boot_f1_diff(y, s, base_p, test, rp.tune_f1(y[dev] == 2, s[dev])[1], base_thr)["ci95"]
            res[name] = d

        # per-candidate (instance) supervised logistic regression, then max
        from sklearn.linear_model import LogisticRegression
        tr_c = tr_mask[ex_idx]
        for fs, feats in FSETS.items():
            cols = [col[f] for f in feats]
            clf = LogisticRegression(C=1.0, max_iter=2000)
            A, mu, sd = X[:, cols], X[tr_c][:, cols].mean(0), X[tr_c][:, cols].std(0) + 1e-6
            clf.fit((A[tr_c] - mu) / sd, inst[tr_c])
            z = ((A - mu) / sd) @ clf.coef_[0]
            s = np.full(n, -np.inf)
            np.maximum.at(s, ex_idx, z)
            put(f"instance-LR [{fs}]", s, "logit")
        # claim-level loss through the pool (the proposal), max and soft-min pooling
        for mode in ("max", "softmin"):
            for fs, feats in FSETS.items():
                if mode == "softmin" and fs not in ("nli", "all"):
                    continue
                cols = [col[f] for f in feats]
                best = None
                for l2 in (1e-4, 1e-3, 1e-2):
                    s, beta, w = fit_torch(X, ex_idx, n, ybin, tr_mask, cols, mode, l2)
                    ev = evaluate(y, to_prob(s, "logit"), dev, test)
                    key = (round(ev["dev_f1"], 6), ev["dev_auroc"])
                    if best is None or key > best[0]:
                        best = (key, s, {"l2": l2, "beta": beta, "w_l_ent": float(w[0])})
                finish(f"pool-{mode} [{fs}]", best[1], "logit", best[2])
        # claim-level models on pool summary features
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(S[train], ybin[train])
        finish("summary-LR", lr.decision_function(S), "logit", {})
        gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
                                             min_samples_leaf=20, random_state=0).fit(S[train], ybin[train])
        finish("summary-GBM", gbm.predict_proba(S)[:, 1], "prob", {})
        out[protocol] = res
        print(f"\n=== protocol {protocol}: {len(X):,} candidates x {len(FEATS)} features; train {len(train)} / dev {len(dev)} / test {len(test)}  ({time.time()-t0:.0f}s)")
        print("  %-34s %-9s %-8s | %-8s %-8s %-8s | %s" % ("aggregator", "dev F1", "dev AUC", "test F1", "test Acc", "test AUC", "dF1 vs max [95% CI]"))
        for name, d in res.items():
            ci = d.get("dF1_vs_max_ci95")
            print("  %-34s %-9.4f %-8.4f | %-8.4f %-8.4f %-8.4f | %s" % (
                name, d["dev_f1"], d["dev_auroc"], d["test_f1"], d["test_acc"], d["test_auroc"],
                f"{d['test_f1'] - res['max (baseline)']['test_f1']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""))
        best_dev = max((k for k in res if k != "max (baseline)"), key=lambda k: (res[k]["dev_f1"], res[k]["dev_auroc"]))
        print(f"  dev-selected best: {best_dev}  (dev F1 {res[best_dev]['dev_f1']:.4f}) -> test F1 {res[best_dev]['test_f1']:.4f} "
              f"vs max {res['max (baseline)']['test_f1']:.4f};  oracle best test F1 over all aggregators: "
              f"{max(d['test_f1'] for k, d in res.items() if k != 'max (baseline)'):.4f}")
        out[protocol]["_dev_selected"] = best_dev
    save_json("day2_aggregators.json", out)


if __name__ == "__main__":
    main()
