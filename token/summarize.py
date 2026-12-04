#!/usr/bin/env python3
"""Mean over seeds and paired bootstrap tests for the models of train.py.

One fixed claim score per model, epoch chosen on dev (as everywhere else).  Reported on the subclaim
level (binary and three-way), the original-claim level (min over a claim's subclaims) and the token
level (annotated partially supported subclaims).  Paired bootstrap: 2,000 resamples of the test
subclaims, per matched seed, with each model's own dev-tuned thresholds.
Output: build/summary.json  (paired bootstraps of subclaim F1 and of token AP for the main comparisons)
"""
import collections
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pivot"))
from common import rp  # noqa: E402
from data import NSD, build_examples  # noqa: E402
from evaluate import is_content, three_way  # noqa: E402

BUILD = os.path.join(HERE, "build")
LABELS = {"not_supported": 0, "partially_supported": 1, "supported": 2}
# label -> (file prefix format, seeds, score kind); kinds: claim = claim logit, 3way = log P(SUPPORTED),
# tok-low3 = mean support of the three least supported tokens.  Suffixes: _nomin = no subclaim-level loss,
# _hard / _prod / _tau01 = subclaim-level loss with the hard minimum, the product, or the soft-minimum at tau = 0.01;
# _ot01 / _otpos / _otemb = token-level transport loss instead of the BCE (0/1, position or encoder-state cost),
# _ot01b = the normalised formulation (0/1 cost), _otXXx = transport loss added to the BCE
# (no suffix in a joint run: soft-minimum at tau = 0.1), _cl = original-claim loss, _lam3 = token-loss weight 3,
# _large = DeBERTa-v3-large.
MODELS = collections.OrderedDict([
    ("claim-level, no partially supported in training", ("claim-nli_ntall_s{}", [0], "claim")),
    ("claim-level binary, + partially supported", ("claim-nli+P_ntall_s{}", [0, 1], "claim")),
    ("claim-level 3-way head", ("claim-3way_ntall_s{}", [0, 1, 2], "3way")),
    ("LARGE claim-level 3-way head", ("claim-3way_ntall_s{}_large", [0, 1, 2], "3way")),
    ("token head, NOT tokens all flagged", ("token_ntall_s{}", [0, 1, 2], "tok-low3")),
    ("token head, NOT tokens unflagged", ("token_ntnone_s{}", [0, 1, 2], "tok-low3")),
    ("LARGE token head, NOT tokens unflagged", ("token_ntnone_s{}_large", [0, 1, 2], "tok-low3")),
    ("joint, 3-way head", ("joint_ntall_s{}_nomin", [0, 1, 2], "3way")),
    ("joint, token head", ("joint_ntall_s{}_nomin", [0, 1, 2], "tok-low3")),
    ("LARGE joint, 3-way head", ("joint_ntall_s{}_nomin_large", [0, 1, 2], "3way")),
    ("LARGE joint, token head", ("joint_ntall_s{}_nomin_large", [0, 1, 2], "tok-low3")),
    # the joint model with a subclaim-level loss added, for each way of aggregating the token supports (3 seeds each)
    ("joint + subclaim loss (soft-minimum, tau = 0.1), 3-way head", ("joint_ntall_s{}", [0, 1, 2], "3way")),
    ("joint + subclaim loss (soft-minimum, tau = 0.1), token head", ("joint_ntall_s{}", [0, 1, 2], "tok-low3")),
    ("joint + subclaim loss (soft-minimum, tau = 0.01), 3-way head", ("joint_ntall_s{}_tau01", [0, 1, 2], "3way")),
    ("joint + subclaim loss (soft-minimum, tau = 0.01), token head", ("joint_ntall_s{}_tau01", [0, 1, 2], "tok-low3")),
    ("joint + subclaim loss (hard minimum), 3-way head", ("joint_ntall_s{}_hard", [0, 1, 2], "3way")),
    ("joint + subclaim loss (hard minimum), token head", ("joint_ntall_s{}_hard", [0, 1, 2], "tok-low3")),
    ("joint + subclaim loss (product), 3-way head", ("joint_ntall_s{}_prod", [0, 1, 2], "3way")),
    ("joint + subclaim loss (product), token head", ("joint_ntall_s{}_prod", [0, 1, 2], "tok-low3")),
    ("LARGE joint + subclaim loss (soft-minimum, tau = 0.1), 3-way head", ("joint_ntall_s{}_large", [0, 1, 2], "3way")),
    ("LARGE joint + subclaim loss (soft-minimum, tau = 0.1), token head", ("joint_ntall_s{}_large", [0, 1, 2], "tok-low3")),
    # the joint model trained with a transport loss between the predicted non-support masses and the highlights
    # (token/run_transport_v2.sh), instead of the per-token BCE or in addition to it
    ("joint, transport loss 0/1, token head", ("joint_ntall_s{}_nomin_ot01", [0, 1, 2], "tok-low3")),
    ("joint, transport loss position, token head", ("joint_ntall_s{}_nomin_otpos", [0, 1, 2], "tok-low3")),
    ("joint, transport loss encoder-state, token head", ("joint_ntall_s{}_nomin_otemb", [0, 1, 2], "tok-low3")),
    ("joint, normalised transport loss 0/1, token head", ("joint_ntall_s{}_nomin_ot01b", [0, 1, 2], "tok-low3")),
    ("joint, BCE + transport loss position, token head", ("joint_ntall_s{}_nomin_otposx", [0, 1, 2], "tok-low3")),
    ("joint, BCE + transport loss 0/1, token head", ("joint_ntall_s{}_nomin_ot01x", [0, 1, 2], "tok-low3")),
    ("joint, BCE + transport loss encoder-state, token head", ("joint_ntall_s{}_nomin_otembx", [0, 1, 2], "tok-low3")),
    ("LARGE joint, BCE + transport loss position, token head", ("joint_ntall_s{}_nomin_otposx_large", [0, 1, 2], "tok-low3")),
    ("LARGE joint, BCE + transport loss 0/1, token head", ("joint_ntall_s{}_nomin_ot01x_large", [0, 1, 2], "tok-low3")),
    ("joint, BCE + transport loss position, 3-way head", ("joint_ntall_s{}_nomin_otposx", [0, 1, 2], "3way")),
    ("LARGE joint, BCE + transport loss position, 3-way head", ("joint_ntall_s{}_nomin_otposx_large", [0, 1, 2], "3way")),
    ("LARGE joint, BCE + transport loss 0/1, 3-way head", ("joint_ntall_s{}_nomin_ot01x_large", [0, 1, 2], "3way")),
    # a loss on the score of the whole original claim, on top of the soft-minimum subclaim-level loss (2 seeds);
    # weight of the token loss tried at 3 (one seed); the seed-0 rows of the default are the reference
    ("joint + subclaim loss + original-claim loss, token head", ("joint_ntall_s{}_cl", [0, 1], "tok-low3")),
    ("token head + original-claim loss", ("token_ntall_s{}_cl", [0, 1], "tok-low3")),
    ("token head, NOT tokens all flagged, seed 0", ("token_ntall_s{}", [0], "tok-low3")),
    ("token head, NOT tokens all flagged, token-loss weight 3", ("token_ntall_s{}_lam3", [0], "tok-low3")),
    ("token head, NOT tokens unflagged, seed 0", ("token_ntnone_s{}", [0], "tok-low3")),
    ("token head, NOT tokens unflagged, token-loss weight 3", ("token_ntnone_s{}_lam3", [0], "tok-low3")),
])
TESTS = collections.OrderedDict([
    ("3-way head  -  claim-level without partially supported", ("claim-level 3-way head", "claim-level, no partially supported in training")),
    ("3-way head  -  binary + partially", ("claim-level 3-way head", "claim-level binary, + partially supported")),
    ("token head  -  3-way head", ("token head, NOT tokens all flagged", "claim-level 3-way head")),
    ("token head, NOT tokens unflagged  -  3-way head", ("token head, NOT tokens unflagged", "claim-level 3-way head")),
    ("joint token head  -  joint 3-way head", ("joint, token head", "joint, 3-way head")),
    ("joint token head  -  joint token head + subclaim loss", ("joint, token head", "joint + subclaim loss (soft-minimum, tau = 0.1), token head")),
    ("LARGE joint token head  -  LARGE 3-way head", ("LARGE joint, token head", "LARGE claim-level 3-way head")),
    ("LARGE joint 3-way head  -  LARGE claim-level 3-way head", ("LARGE joint, 3-way head", "LARGE claim-level 3-way head")),
    ("LARGE joint token head  -  base joint token head", ("LARGE joint, token head", "joint, token head")),
    ("LARGE joint token head  -  LARGE joint token head + subclaim loss", ("LARGE joint, token head",
                                                                     "LARGE joint + subclaim loss (soft-minimum, tau = 0.1), token head")),
    ("joint + transport  -  joint", ("joint, BCE + transport loss position, token head", "joint, token head")),
    ("LARGE joint + transport  -  LARGE joint", ("LARGE joint, BCE + transport loss position, token head", "LARGE joint, token head")),
    ("LARGE joint + transport (0/1)  -  LARGE joint", ("LARGE joint, BCE + transport loss 0/1, token head", "LARGE joint, token head")),
    ("joint + transport (0/1)  -  joint", ("joint, BCE + transport loss 0/1, token head", "joint, token head")),
])
# paired bootstrap of token AP: the same models at the epoch chosen on dev AP, over the annotated test subclaims
TOK_TESTS = collections.OrderedDict([
    ("BCE + transport (position)  -  BCE", ("joint, BCE + transport loss position, token head", "joint, token head")),
    ("transport only (0/1)  -  BCE", ("joint, transport loss 0/1, token head", "joint, token head")),
    ("transport only (position)  -  BCE", ("joint, transport loss position, token head", "joint, token head")),
    ("transport only (encoder-state)  -  BCE", ("joint, transport loss encoder-state, token head", "joint, token head")),
    ("BCE + transport (0/1)  -  BCE", ("joint, BCE + transport loss 0/1, token head", "joint, token head")),
    ("BCE + transport (encoder-state)  -  BCE", ("joint, BCE + transport loss encoder-state, token head", "joint, token head")),
    ("normalised transport (0/1)  -  BCE", ("joint, normalised transport loss 0/1, token head", "joint, token head")),
    ("LARGE: BCE + transport  -  BCE", ("LARGE joint, BCE + transport loss position, token head", "LARGE joint, token head")),
    ("LARGE: BCE + transport (0/1)  -  BCE", ("LARGE joint, BCE + transport loss 0/1, token head", "LARGE joint, token head")),
])


def boot_token_ap(pos, score_a, score_b, n=2000, seed=0):
    """paired bootstrap of token AP (content tokens) over annotated test subclaims: 2,000 resamples of the subclaims"""
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for k in range(n):
        idx = rng.integers(0, len(pos), len(pos))
        y = np.concatenate([pos[i] for i in idx])
        d[k] = average_precision_score(y, np.concatenate([score_a[i] for i in idx])) - average_precision_score(
            y, np.concatenate([score_b[i] for i in idx]))
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], float((d > 0).mean())


def tune(pos, s):
    thr = np.unique(np.quantile(s, np.linspace(0, 1, 1001)))
    f1s = np.array([rp.f1(pos, s >= t) for t in thr])
    accs = np.array([float(((s >= t) == pos).mean()) for t in thr])
    return float(f1s.max()), float(thr[int(f1s.argmax())]), float(thr[int(accs.argmax())])


def boot_ci(pos, pa, pb, n=2000, seed=0, metric="f1"):
    """paired bootstrap of F1 (or accuracy) at two sets of predictions over the same examples"""
    rng = np.random.default_rng(seed)
    d = np.empty(n)
    for k in range(n):
        idx = rng.integers(0, len(pos), len(pos))
        d[k] = (rp.f1(pos[idx], pa[idx]) - rp.f1(pos[idx], pb[idx])) if metric == "f1" else \
            float((pa[idx] == pos[idx]).mean() - (pb[idx] == pos[idx]).mean())
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main():
    items, _ = build_examples()
    evals = [it for it in items if it["split"] != "train"]
    n = len(evals)
    y = np.array([it["label"] for it in evals])
    dev = np.array([r for r, it in enumerate(evals) if it["split"] == "dev"])
    test = np.array([r for r, it in enumerate(evals) if it["split"] == "test"])
    pos_d, yt = y[dev] == 2, y[test] == 2
    claim_label = {}
    for split in ("dev", "test"):
        with open(os.path.join(os.path.dirname(NSD), "entailment_retrieval", "claim", f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                claim_label[r["meta"]["id"]] = LABELS[r["label"]]
    groups = collections.OrderedDict()
    for r, it in enumerate(evals):
        groups.setdefault(it["id"].rsplit("-", 1)[0], []).append(r)
    parents = list(groups)
    y_cl = np.array([claim_label[p] for p in parents])
    dev_cl = np.array([k for k, p in enumerate(parents) if p.startswith("dev")])
    test_cl = np.array([k for k, p in enumerate(parents) if p.startswith("test")])
    pos_cl = y_cl[dev_cl] == 2
    ann_rows = [r for r, it in enumerate(evals) if it["label"] == 1 and it["toklab"] is not None]
    content = np.concatenate([[is_content(t) for t in evals[r]["tokens"]] for r in ann_rows])
    tok_true = np.concatenate([np.array(evals[r]["toklab"]) for r in ann_rows]) > 0.5
    is_dev_all = np.concatenate([[evals[r]["split"] == "dev"] * len(evals[r]["tokens"]) for r in ann_rows])
    base = np.concatenate([[0], np.cumsum([len(evals[r]["tokens"]) for r in ann_rows[:-1]])])   # flat token offsets

    def load(name, protocol, kind):
        z = np.load(os.path.join(BUILD, f"{name}_{protocol}.npz"))
        if kind == "claim":
            return z["claim_logit"].astype(np.float64).reshape(n), None
        if kind == "3way":
            cl = z["class_logits"].astype(np.float64)
            return (cl[:, 0] - np.log(np.exp(cl - cl.max(1, keepdims=True)).sum(1)) - cl.max(1)), None
        p, off = z["tokprob"].astype(np.float64), z["tokoff"]
        s = np.array([np.sort(p[off[r]:off[r + 1]])[:3].mean() for r in range(n)])
        return s, np.concatenate([1 - p[off[r]:off[r + 1]] for r in ann_rows])

    def select(prefix, protocol, kind):
        """dev-selected epoch: (epoch, score, token scores, F1 threshold, accuracy threshold)."""
        best = None
        for fn in sorted(os.listdir(BUILD)):
            if fn.startswith(prefix + "_ep") and fn.endswith(f"_{protocol}.npz"):
                ep = int(fn.split("_ep")[1].split("_")[0])
                s, ts = load(prefix + f"_ep{ep}", protocol, kind)
                f_dev, thr, thr_acc = tune(pos_d, s[dev])
                if best is None or f_dev > best[0]:
                    best = (f_dev, ep, s, ts, thr, thr_acc)
        return best[1:]

    def metrics(s, ts, kind, thr, thr_acc):
        pred = s[test] >= thr
        v = np.array([s[rows].min() for rows in groups.values()])
        _, cthr, cthr_acc = tune(pos_cl, v[dev_cl])
        out = {"subclaim F1": rp.f1(yt, pred), "subclaim Acc": float((pred == yt).mean()),
               "subclaim Acc (acc-tuned)": float(((s[test] >= thr_acc) == yt).mean()),
               "errors": int((pred != yt).sum()), "FP partially": int((pred & (y[test] == 1)).sum()),
               "FP not_supported": int((pred & (y[test] == 0)).sum()), "FN supported": int((~pred & yt).sum()),
               "claim F1": rp.f1(y_cl[test_cl] == 2, v[test_cl] >= cthr),
               "claim Acc": float(((v[test_cl] >= cthr_acc) == (y_cl[test_cl] == 2)).mean())}
        return out

    res, kept = {}, {}
    for label, (prefix, seeds, kind) in MODELS.items():
        res[label] = {}
        for protocol in ("R", "O"):
            runs = []
            for sd in seeds:
                ep, s, ts, thr, thr_acc = select(prefix.format(sd), protocol, kind)
                m = metrics(s, ts, kind, thr, thr_acc)
                if kind == "3way":     # three-way by arg-max of the 3-way head
                    cl = np.load(os.path.join(BUILD, f"{prefix.format(sd)}_ep{ep}_{protocol}.npz"))["class_logits"].astype(np.float64)
                    pred3 = 2 - cl.argmax(1)
                    m["3-way macro-F1"] = float(np.mean([rp.f1(y[test] == c, pred3[test] == c) for c in range(3)]))
                    m["3-way Acc"] = float((pred3[test] == y[test]).mean())
                else:
                    tw = three_way(y, s, dev, test)
                    m["3-way macro-F1"], m["3-way Acc"] = tw["test_macro_f1"], tw["test_acc"]
                if ts is not None:
                    m["token AP"] = float(average_precision_score(tok_true, ts))
                    m["token AP (content)"] = float(average_precision_score(tok_true[content], ts[content]))
                runs.append(m)
                kept[(label, protocol, sd)] = (s, thr, thr_acc)
            res[label][protocol] = {"seeds": len(runs), **{k: {"mean": float(np.mean([r[k] for r in runs])),
                                                               "min": float(np.min([r[k] for r in runs])),
                                                               "max": float(np.max([r[k] for r in runs]))} for k in runs[0]}}

    for protocol in ("R", "O"):
        what = "BM25 premise (R)" if protocol == "R" else "oracle premise (O)"
        print("=" * 118)
        print(f"### {what}   test, mean over seeds [min, max]")
        print("%-44s | %-36s | %-28s | %-19s | %s" % ("model", "subclaim F1 / Acc / Acc(acc-tuned)", "original claim F1 / Acc", "3-way macro-F1 / Acc", "token AP all/content"))
        print("-" * 118)
        for label in MODELS:
            d = res[label][protocol]
            g = lambda k: d[k]["mean"]
            tok = "%.3f / %.3f" % (g("token AP"), g("token AP (content)")) if "token AP" in d else "-"
            print("%-44s | %.4f / %.4f / %.4f  [%.3f, %.3f] | %.4f / %.4f  [%.3f, %.3f] | %.4f / %.4f  | %s" % (
                label, g("subclaim F1"), g("subclaim Acc"), g("subclaim Acc (acc-tuned)"), d["subclaim F1"]["min"], d["subclaim F1"]["max"],
                g("claim F1"), g("claim Acc"), d["claim F1"]["min"], d["claim F1"]["max"], g("3-way macro-F1"), g("3-way Acc"), tok))
    print("=" * 118)
    print("paired bootstrap on test subclaims (2,000 resamples), per matched seed:   dF1 [95% CI]   dAcc")
    tests_out = {}
    for protocol in ("R", "O"):
        for name, (a, b) in TESTS.items():
            rows = []
            for i in range(min(len(MODELS[a][1]), len(MODELS[b][1]))):
                sa, ta, aa = kept[(a, protocol, MODELS[a][1][i])]
                sb, tb, ab = kept[(b, protocol, MODELS[b][1][i])]
                pa, pb = sa[test] >= ta, sb[test] >= tb
                rows.append({"seeds": [MODELS[a][1][i], MODELS[b][1][i]], "dF1": rp.f1(yt, pa) - rp.f1(yt, pb), "ci95": boot_ci(yt, pa, pb),
                             "dAcc": float(((sa[test] >= aa) == yt).mean() - ((sb[test] >= ab) == yt).mean()),
                             "dAccF": float((pa == yt).mean() - (pb == yt).mean()),           # at the F1-tuned thresholds, as in the tables
                             "ci95AccF": boot_ci(yt, pa, pb, metric="acc")})
            tests_out[f"{protocol}: {name}"] = rows
            print("  %s  %-58s " % (protocol, name) + "  |  ".join("s%d/s%d: dF1 %+.4f [%+.4f, %+.4f]  dAcc %+.4f" % (
                r["seeds"][0], r["seeds"][1], r["dF1"], r["ci95"][0], r["ci95"][1], r["dAcc"]) for r in rows))
    # ---- token-level detection with the epoch chosen on dev token AP (the task's own model selection)
    print("=" * 118)
    print("token-level detection of non-supported tokens (annotated partially supported subclaims; epoch chosen on dev AP):")
    print("%-44s | %-9s | %-26s | %-26s | %s" % ("model", "protocol", "test AP all tokens [min,max]", "test AP content tokens", "test F1 (dev threshold) all/content"))
    tok_tab, per_sub = {}, {}
    dev_rows = [r for r in ann_rows if evals[r]["split"] == "dev"]
    test_rows = [r for r in ann_rows if evals[r]["split"] == "test"]
    for label, (prefix, seeds, kind) in MODELS.items():
        if kind != "tok-low3":
            continue
        tok_tab[label] = {}
        for protocol in ("R", "O"):
            rows = []
            for sd in seeds:
                best = None
                for fn in sorted(os.listdir(BUILD)):
                    if fn.startswith(prefix.format(sd) + "_ep") and fn.endswith(f"_{protocol}.npz"):
                        ep = int(fn.split("_ep")[1].split("_")[0])
                        z = np.load(os.path.join(BUILD, fn))
                        pp, off = z["tokprob"].astype(np.float64), z["tokoff"]
                        sc = {r: 1 - pp[off[r]:off[r + 1]] for r in ann_rows}
                        ap = lambda rows_, mask=None: float(average_precision_score(
                            np.concatenate([np.array(evals[r]["toklab"])[mask[r]] if mask is not None else np.array(evals[r]["toklab"]) for r in rows_]),
                            np.concatenate([sc[r][mask[r]] if mask is not None else sc[r] for r in rows_])))
                        d_ap = ap(dev_rows)
                        if best is None or d_ap > best[0]:
                            best = (d_ap, ep, sc, ap)
                _, ep, sc, ap = best
                cm = {r: np.array([is_content(t) for t in evals[r]["tokens"]]) for r in ann_rows}
                a_all, a_ct = ap(test_rows), ap(test_rows, cm)
                t_dev = np.concatenate([np.array(evals[r]["toklab"]) for r in dev_rows]) > 0.5
                s_dev = np.concatenate([sc[r] for r in dev_rows])
                c_dev = np.concatenate([cm[r] for r in dev_rows])
                t_test = np.concatenate([np.array(evals[r]["toklab"]) for r in test_rows]) > 0.5
                s_test = np.concatenate([sc[r] for r in test_rows])
                c_test = np.concatenate([cm[r] for r in test_rows])
                thr = np.unique(np.quantile(s_dev, np.linspace(0, 1, 201)))
                f_all = rp.f1(t_test, s_test >= thr[int(np.argmax([rp.f1(t_dev, s_dev >= x) for x in thr]))])
                thr = np.unique(np.quantile(s_dev[c_dev], np.linspace(0, 1, 201)))
                f_ct = rp.f1(t_test[c_test], s_test[c_test] >= thr[int(np.argmax([rp.f1(t_dev[c_dev], s_dev[c_dev] >= x) for x in thr]))])
                rows.append({"seed": sd, "epoch": ep, "AP": a_all, "AP content": a_ct, "F1": f_all, "F1 content": f_ct})
                per_sub[(label, sd, protocol)] = [(sc[r][cm[r]], np.array(evals[r]["toklab"])[cm[r]] > 0.5) for r in test_rows]
            tok_tab[label][protocol] = rows
            g = lambda k: np.mean([r[k] for r in rows])
            print("%-44s | %-9s | %.3f [%.3f, %.3f] (ep %s)   | %.3f                      | %.3f / %.3f" % (
                label, protocol, g("AP"), min(r["AP"] for r in rows), max(r["AP"] for r in rows),
                ",".join(str(r["epoch"]) for r in rows), g("AP content"), g("F1"), g("F1 content")))
    # ---- paired bootstrap of token AP (content tokens) for the transport losses against the token loss of the paper
    tok_tests_out = {}
    for protocol in ("R", "O"):
      for name, (a, b) in TOK_TESTS.items():
        rows = []
        for i in range(min(len(MODELS[a][1]), len(MODELS[b][1]))):
            if (a, MODELS[a][1][i], protocol) not in per_sub:
                continue                                   # a model that is still being trained
            sa, sb = per_sub[(a, MODELS[a][1][i], protocol)], per_sub[(b, MODELS[b][1][i], protocol)]
            truth = np.concatenate([t for _, t in sa])
            ci, win = boot_token_ap([t for _, t in sa], [s_ for s_, _ in sa], [s_ for s_, _ in sb])
            rows.append({"seeds": [MODELS[a][1][i], MODELS[b][1][i]],
                        "dAP": float(average_precision_score(truth, np.concatenate([s_ for s_, _ in sa]))
                                     - average_precision_score(truth, np.concatenate([s_ for s_, _ in sb]))),
                        "ci95": ci, "share_positive": win})
        tok_tests_out["%s: %s" % (protocol, name)] = rows
        print("token AP (content), paired bootstrap %s: %-40s " % (protocol, name) + "  |  ".join(
            "s%d/s%d: dAP %+.3f [%+.3f, %+.3f]" % (r["seeds"][0], r["seeds"][1], r["dAP"], r["ci95"][0], r["ci95"][1]) for r in rows))
    # ---- zero-shot LLM baseline (token/llm/llm_baseline.py)
    llm_path = os.path.join(HERE, "llm", "llm_Qwen3-8B_R.npz")
    llm = {}
    if os.path.exists(llm_path):
        is_test_all = ~is_dev_all
        for protocol in ("R", "O"):
            z = np.load(os.path.join(HERE, "llm", f"llm_Qwen3-8B_{protocol}.npz"))
            out = {}
            probs = z["claim_probs"].astype(np.float64)
            s, pred = probs[:, 0], probs.argmax(1)                    # 0 = SUPPORTED, 1 = PARTIALLY, 2 = NOT
            _, thr, thr_acc = tune(pos_d, s[dev])
            yt = y[test] == 2
            out["subclaim F1"] = rp.f1(yt, s[test] >= thr)
            out["subclaim Acc"] = float(((s[test] >= thr_acc) == yt).mean())
            out["subclaim AUROC"] = float(roc_auc_score(yt, s[test]))
            out["3-way macro-F1"] = float(np.mean([rp.f1(y[test] == c, pred[test] == 2 - c) for c in range(3)]))
            out["3-way Acc"] = float((pred[test] == 2 - y[test]).mean())
            sc = np.full(len(tok_true), np.nan)
            sc[base[z["token_rows"]] + z["token_words"]] = 1 - z["token_p_yes"]
            sc = np.nan_to_num(sc, nan=0.0)                           # non-content tokens are never flagged by this prompt
            ct = is_test_all & content
            out["token AP"] = float(average_precision_score(tok_true[is_test_all], sc[is_test_all]))
            out["token AP (content)"] = float(average_precision_score(tok_true[ct], sc[ct]))
            # original claims: min over the subclaims of P(SUPPORTED)
            v = np.array([s[rows].min() for rows in groups.values()])
            _, cthr, cthr_acc = tune(pos_cl, v[dev_cl])
            out["claim F1"] = rp.f1(y_cl[test_cl] == 2, v[test_cl] >= cthr)
            out["claim Acc"] = float(((v[test_cl] >= cthr_acc) == (y_cl[test_cl] == 2)).mean())
            llm[protocol] = out
        print("=" * 118)
        print("zero-shot LLM baseline (Qwen3-8B, non-thinking, greedy):")
        for protocol in ("R", "O"):
            d = llm[protocol]
            print("  %-4s subclaim F1 %.4f / Acc %.4f / AUROC %.4f | 3-way macro-F1 %.4f / Acc %.4f | original claim F1 %.4f / Acc %.4f | token AP %.3f (content %.3f)" % (
                protocol, d["subclaim F1"], d["subclaim Acc"], d["subclaim AUROC"], d["3-way macro-F1"], d["3-way Acc"],
                d["claim F1"], d["claim Acc"], d["token AP"], d["token AP (content)"]))
    # accuracy differences with bootstrap intervals for the main comparisons (subclaim level)
    acc_tests = {}
    for protocol in ("R", "O"):
        for name, (a, b) in TESTS.items():
            rows = []
            for i in range(min(len(MODELS[a][1]), len(MODELS[b][1]))):
                sa, ta, aa = kept[(a, protocol, MODELS[a][1][i])]
                sb, tb, ab = kept[(b, protocol, MODELS[b][1][i])]
                pa, pb = (sa[test] >= aa), (sb[test] >= ab)          # accuracy-tuned thresholds
                rng = np.random.default_rng(i)
                d = np.empty(1000)
                for k in range(1000):
                    idx = rng.integers(0, len(yt), len(yt))
                    d[k] = float((pa[idx] == yt[idx]).mean() - (pb[idx] == yt[idx]).mean())
                rows.append({"seeds": [MODELS[a][1][i], MODELS[b][1][i]], "dAcc": float((pa == yt).mean() - (pb == yt).mean()),
                             "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]})
            acc_tests[f"{protocol}: {name}"] = rows
    with open(os.path.join(BUILD, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"models": res, "paired_tests": tests_out, "accuracy_tests": acc_tests, "token_level": tok_tab,
                   "token_tests": tok_tests_out, "llm_qwen3_8b_zero_shot": llm}, f, indent=1, default=float)
    print("wrote token/build/summary.json")


if __name__ == "__main__":
    main()
