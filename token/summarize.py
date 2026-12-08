#!/usr/bin/env python3
"""Mean over seeds and paired bootstrap tests for the models of train.py.

The score of a subclaim is the minimum of its token supports (--score min; --score low3 is the mean of the three
least supported tokens, the score of the first version, kept as a supplement).  One claim score per model, epoch
chosen on dev (as everywhere else).  Reported on the subclaim
level (binary and three-way), the original-claim level (min over a claim's subclaims) and the token
level (annotated partially supported subclaims).  Paired bootstrap: 2,000 resamples of the test
subclaims, per matched seed, with each model's own dev-tuned thresholds.
Intervals and further tests: 95% bootstrap intervals for every metric of the main models (INTERVAL_MODELS; 2,000
resamples of the test subclaims, of the test claims or of the annotated test subclaims; the same resamples for every
seed, so that an interval describes the test set and not the variation over seeds); paired bootstraps at the claim level (token head
against the claim-level three-way head) and of token AP against the training-free baselines (deletion attribution
with the fine-tuned binary head, the lexical baseline, the LLM).
Output: build/summary.json and build/summary_<score>.json  (paired bootstraps of subclaim F1 and of token AP for
the main comparisons)
"""
import argparse
import collections
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pivot"))
from common import rp  # noqa: E402
from data import NSD, build_examples, premise_eval  # noqa: E402
from evaluate import is_content, three_way  # noqa: E402

BUILD = os.path.join(HERE, "build")
LABELS = {"not_supported": 0, "partially_supported": 1, "supported": 2}
# label -> (file prefix format, seeds, score kind); kinds: claim = claim logit, 3way = log P(SUPPORTED),
# tok-* = a function of the token supports (see SCORES).  Suffixes: _nomin = no subclaim-level loss,
# _hard / _prod / _tau01 = subclaim-level loss with the hard minimum, the product, or the soft-minimum at tau = 0.01;
# _ot01 / _otpos / _otemb = token-level transport loss instead of the BCE (0/1, position or encoder-state cost),
# _ot01b = the normalised formulation (0/1 cost), _otXXx = transport loss added to the BCE
# (no suffix in a joint run: soft-minimum at tau = 0.1), _cl = original-claim loss, _lam3 = token-loss weight 3,
# _large = DeBERTa-v3-large, _bm25 = every subclaim trained on its BM25 pool (token/run_pools.sh).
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
    # the joint model trained on the BM25 pool of every subclaim (token/run_pools.sh) instead of the pool that
    # contains the supporting sentences for supported and partially supported subclaims
    ("joint, BM25 pools in training, 3-way head", ("joint_ntall_s{}_nomin_bm25", [0, 1, 2], "3way")),
    ("joint, BM25 pools in training, token head", ("joint_ntall_s{}_nomin_bm25", [0, 1, 2], "tok-low3")),
    ("LARGE joint, BM25 pools in training, 3-way head", ("joint_ntall_s{}_nomin_large_bm25", [0, 1, 2], "3way")),
    ("LARGE joint, BM25 pools in training, token head", ("joint_ntall_s{}_nomin_large_bm25", [0, 1, 2], "tok-low3")),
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
    ("joint, BM25-trained  -  joint", ("joint, BM25 pools in training, token head", "joint, token head")),
    ("LARGE joint, BM25-trained  -  LARGE joint", ("LARGE joint, BM25 pools in training, token head", "LARGE joint, token head")),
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


# paired bootstrap at the level of whole claims (2,000 resamples of the test claims): the token head of the joint
# model against the claim-level three-way head of the same size
CLAIM_TESTS = collections.OrderedDict([
    ("joint token head  -  3-way head", ("joint, token head", "claim-level 3-way head")),
    ("LARGE joint token head  -  LARGE 3-way head", ("LARGE joint, token head", "LARGE claim-level 3-way head")),
])
# paired bootstrap of token AP (content tokens): the token head of the joint model against a training-free baseline,
# token head per seed against the baseline (the deletion scores come from the binary head of seed 0)
TOK_BASE_TESTS = collections.OrderedDict([
    ("token head  -  deletion (binary head, greedy)", ("deletion, FT binary head, greedy",)),
    ("token head  -  deletion (binary head, single)", ("deletion, FT binary head, single",)),
    ("token head  -  lexical baseline", ("lexical",)),
    ("token head  -  Qwen3-8B, 4-shot", ("Qwen3-8B, 4-shot",)),
    ("token head  -  Qwen3-8B, 0-shot", ("Qwen3-8B, 0-shot",)),
    ("token head  -  Mixtral-8x7B, 4-shot", ("Mixtral-8x7B, 4-shot",)),
    ("token head  -  Mixtral-8x7B, 0-shot", ("Mixtral-8x7B, 0-shot",)),
    ("token head  -  QwQ-32B, 4-shot", ("QwQ-32B, 4-shot",)),
    ("token head  -  QwQ-32B, 0-shot", ("QwQ-32B, 0-shot",)),
])
# LLM baselines: tag of the files llm/llm_<tag>_<R|O>.npz -> label (a run without files is skipped with a note)
LLM_RUNS = collections.OrderedDict([
    ("Qwen3-8B", "Qwen3-8B, 0-shot"),
    ("Qwen3-8B_fewshot", "Qwen3-8B, 4-shot"),
    ("Mixtral-8x7B-Instruct-AWQ", "Mixtral-8x7B, 0-shot"),
    ("Mixtral-8x7B-Instruct-AWQ_fewshot", "Mixtral-8x7B, 4-shot"),
    ("QwQ-32B", "QwQ-32B, 0-shot"),
    ("QwQ-32B_fewshot", "QwQ-32B, 4-shot"),
])
TOK_BASE_MODEL = "joint, token head"
N_BOOT = 2000          # resamples of every interval and test below
SCORES = {"min": np.min, "low3": lambda v: np.sort(v)[:3].mean()}     # subclaim score of a token head
# the models whose 95% bootstrap intervals are computed: the main models of the paper
INTERVAL_MODELS = ("claim-level 3-way head", "LARGE claim-level 3-way head", "token head, NOT tokens all flagged",
                   "token head, NOT tokens unflagged", "joint, token head", "LARGE joint, token head",
                   "joint, BM25 pools in training, token head", "LARGE joint, BM25 pools in training, token head")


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", default="min", choices=sorted(SCORES))
    a = ap.parse_args()
    score, score_name = SCORES[a.score], a.score                 # (`a` is reused as a model label further down)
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
        s = np.array([score(p[off[r]:off[r + 1]]) for r in range(n)])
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
        return out, (v, cthr, cthr_acc)           # claim scores on all claims with the dev-tuned thresholds

    res, kept, kept_cl = {}, {}, {}
    for label, (prefix, seeds, kind) in MODELS.items():
        res[label] = {}
        for protocol in ("R", "O"):
            runs = []
            for sd in seeds:
                ep, s, ts, thr, thr_acc = select(prefix.format(sd), protocol, kind)
                m, claim_kept = metrics(s, ts, kind, thr, thr_acc)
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
                kept_cl[(label, protocol, sd)] = claim_kept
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
    # ---- LLM baselines (token/llm/llm_baseline.py, vllm_run.py): zero-shot, and with exemplars from the training split
    is_test_all = ~is_dev_all
    pos_cl_t = y_cl[test_cl] == 2
    llms, base_scores = {}, collections.OrderedDict()     # base_scores: label -> protocol -> kept scores of a baseline

    def llm_results(tag, label):
        """metrics of one LLM run; its subclaim, claim and token scores are kept for the intervals and the paired tests"""
        if not all(os.path.exists(os.path.join(HERE, "llm", f"llm_{tag}_{q}.npz")) for q in ("R", "O")):
            print("missing: llm/llm_%s_<R|O>.npz (run still pending); skipped" % tag)
            return
        res = {}
        for protocol in ("R", "O"):
            z = np.load(os.path.join(HERE, "llm", f"llm_{tag}_{protocol}.npz"))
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
            res[protocol] = out
            tk = []                                                  # per test subclaim: scores and truth of the content tokens
            for r in test_rows:                                     # (ann_rows holds the development subclaims first)
                k = ann_rows.index(r)
                for j in np.flatnonzero(z["token_rows"] == k):      # the prompt asked about content tokens of this subclaim only
                    assert is_content(evals[r]["tokens"][z["token_words"][j]]), "LLM token scores are not aligned with the examples"
                sl = slice(base[k], base[k] + len(evals[r]["tokens"]))      # base holds the first token of every subclaim
                tk.append((sc[sl][content[sl]], tok_true[sl][content[sl]]))
            base_scores.setdefault(label, {})[protocol] = {"sub": (s, thr, thr_acc), "cl": (v, cthr, cthr_acc), "tok": tk}
        llms[label] = res
        print("=" * 118)
        print("LLM baseline, %s (Qwen3-8B, non-thinking, greedy):" % label)
        for protocol in ("R", "O"):
            d = res[protocol]
            print("  %-4s subclaim F1 %.4f / Acc %.4f / AUROC %.4f | 3-way macro-F1 %.4f / Acc %.4f | original claim F1 %.4f / Acc %.4f | token AP %.3f (content %.3f)" % (
                protocol, d["subclaim F1"], d["subclaim Acc"], d["subclaim AUROC"], d["3-way macro-F1"], d["3-way Acc"],
                d["claim F1"], d["claim Acc"], d["token AP"], d["token AP (content)"]))

    for tag, label in LLM_RUNS.items():
        llm_results(tag, label)

    # ---- scores of the other training-free baselines on the annotated test subclaims (content tokens)
    alnum = re.compile(r"[^a-z0-9]")
    lexical = {}
    for protocol in ("R", "O"):
        tk = []                                                      # the lexical baseline of evaluate.py: a token that does
        for r in test_rows:                                          # not occur in the evidence is non-supported
            prem = set(alnum.sub(" ", premise_eval(evals[r], protocol).lower()).split())
            absent = np.array([alnum.sub("", t.lower()) not in prem and alnum.sub("", t.lower()) != "" for t in evals[r]["tokens"]], float)
            c = np.array([is_content(t) for t in evals[r]["tokens"]], bool)
            tk.append((absent[c], np.array(evals[r]["toklab"])[c] > 0.5))
        lexical[protocol] = tk
    base_scores["lexical"] = {p: {"tok": lexical[p]} for p in ("R", "O")}

    def deletion_scores(tag):
        """per test subclaim the scores and the truth of the content tokens under single and greedy deletion"""
        out = {}
        for protocol in ("R", "O"):
            path = os.path.join(BUILD, f"attribution_scores_{tag}_{protocol}.npz")
            if not os.path.exists(path):
                print("missing:", path)
                return None
            z = np.load(path)
            true, cont, claim = z["true"] > 0.5, z["content"], z["claim"]
            single, greedy = [], []
            for j, r in enumerate(test_rows):                        # attribution.py scores the annotated subclaims in this order
                idx = np.where(claim == ann_rows.index(r))[0]
                assert len(idx) == len(evals[r]["tokens"]) and bool((true[idx] == (np.array(evals[r]["toklab"]) > 0.5)).all()), \
                    "the deletion scores are not aligned with the annotated test subclaims"
                c = cont[idx]
                single.append((z["single"][idx][c], true[idx][c]))
                greedy.append((z["greedy"][idx][c], true[idx][c]))
            out[protocol] = {"single": single, "greedy": greedy}
        return out

    dscores = deletion_scores("claim-nli+P_ntall_s0-ep2")
    if dscores:
        for v in ("single", "greedy"):
            base_scores["deletion, FT binary head, " + v] = {p: {"tok": dscores[p][v]} for p in ("R", "O")}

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
    # ---- 95% bootstrap intervals: 2,000 resamples of the test subclaims (subclaim level), of the test claims (claim
    # level) or of the annotated test subclaims (token level), the same for every model and seed, so that an interval
    # describes the test set and not the variation over seeds; a model's value is its mean over seeds
    n_ts, n_tc, n_tk = len(test), len(test_cl), len(test_rows)
    rng = np.random.default_rng(0)
    draws = {"sub": [rng.integers(0, n_ts, n_ts) for _ in range(N_BOOT)], "cl": [rng.integers(0, n_tc, n_tc) for _ in range(N_BOOT)],
             "tok": [rng.integers(0, n_tk, n_tk) for _ in range(N_BOOT)]}

    def ap_idx(per_seed, idx):
        """token AP averaged over seeds on the subclaims idx (per seed: list of (scores, truth) per subclaim)"""
        return float(np.mean([average_precision_score(np.concatenate([L[i][1] for i in idx]), np.concatenate([L[i][0] for i in idx]))
                              for L in per_seed]))

    def ci_metric(fn, which):
        vals = np.array([fn(idx) for idx in draws[which]])
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    all_tc, all_tk = np.arange(n_tc), np.arange(n_tk)          # the test sets themselves

    def intervals_of(seeds_sub, seeds_cl, tok):
        """seeds_sub / seeds_cl: per seed (scores, F1 threshold, accuracy threshold) on subclaims / claims; tok: per
        seed the list of (scores, truth); an empty list means that the model has no such scores"""
        d = {}
        if seeds_sub:
            d["subclaim F1"] = ci_metric(lambda idx: np.mean([rp.f1(yt[idx], sc[test][idx] >= tf) for sc, tf, _ in seeds_sub]), "sub")
            d["subclaim Acc"] = ci_metric(lambda idx: np.mean([((sc[test][idx] >= ta) == yt[idx]).mean() for sc, _, ta in seeds_sub]), "sub")
        if seeds_cl:
            d["claim F1"] = ci_metric(lambda idx: np.mean([rp.f1(pos_cl_t[idx], v[test_cl][idx] >= tf) for v, tf, _ in seeds_cl]), "cl")
            d["claim Acc"] = ci_metric(lambda idx: np.mean([((v[test_cl][idx] >= ta) == pos_cl_t[idx]).mean() for v, _, ta in seeds_cl]), "cl")
        if tok:
            d["token AP (content)"] = ci_metric(lambda idx: ap_idx(tok, idx), "tok")
        return d

    intervals = {}
    for label in INTERVAL_MODELS:
        seeds = MODELS[label][1]
        intervals[label] = {p: intervals_of([kept[(label, p, sd)] for sd in seeds], [kept_cl[(label, p, sd)] for sd in seeds],
                                            [per_sub[(label, sd, p)] for sd in seeds] if (label, seeds[0], p) in per_sub else [])
                            for p in ("R", "O")}
    for label, per_p in base_scores.items():
        intervals[label] = {p: intervals_of([d["sub"]] if "sub" in d else [], [d["cl"]] if "cl" in d else [], [d["tok"]])
                            for p, d in per_p.items()}

    # ---- paired bootstrap of the claim-level verdicts (accuracy at the accuracy-tuned thresholds, F1 at the F1-tuned
    # ones), per matched pair of seeds and for the means over seeds
    claim_tests = {}
    for protocol in ("R", "O"):
        for name, (a_, b_) in CLAIM_TESTS.items():
            rows, pairs = [], []
            for i in range(min(len(MODELS[a_][1]), len(MODELS[b_][1]))):
                (va, tfa, taa), (vb, tfb, tab) = kept_cl[(a_, protocol, MODELS[a_][1][i])], kept_cl[(b_, protocol, MODELS[b_][1][i])]

                def d_acc(idx, va=va, vb=vb, taa=taa, tab=tab):
                    return ((va[test_cl][idx] >= taa) == pos_cl_t[idx]).mean() - ((vb[test_cl][idx] >= tab) == pos_cl_t[idx]).mean()

                def d_f1(idx, va=va, vb=vb, tfa=tfa, tfb=tfb):
                    return rp.f1(pos_cl_t[idx], va[test_cl][idx] >= tfa) - rp.f1(pos_cl_t[idx], vb[test_cl][idx] >= tfb)

                rows.append({"seeds": [MODELS[a_][1][i], MODELS[b_][1][i]], "dAcc": float(d_acc(all_tc)), "ci95Acc": ci_metric(d_acc, "cl"),
                             "dF1": float(d_f1(all_tc)), "ci95F1": ci_metric(d_f1, "cl")})
                pairs.append((va, vb, taa, tab, tfa, tfb))

            def m_acc(idx):
                return np.mean([((va[test_cl][idx] >= taa) == pos_cl_t[idx]).mean() - ((vb[test_cl][idx] >= tab) == pos_cl_t[idx]).mean()
                                for va, vb, taa, tab, _, _ in pairs])

            def m_f1(idx):
                return np.mean([rp.f1(pos_cl_t[idx], va[test_cl][idx] >= tfa) - rp.f1(pos_cl_t[idx], vb[test_cl][idx] >= tfb)
                                for va, vb, _, _, tfa, tfb in pairs])

            rows.append({"seeds": "mean", "dAcc": float(m_acc(all_tc)), "ci95Acc": ci_metric(m_acc, "cl"),
                         "dF1": float(m_f1(all_tc)), "ci95F1": ci_metric(m_f1, "cl")})
            claim_tests[f"{protocol}: {name}"] = rows
    print("=" * 118)
    print("paired bootstrap of the claim-level verdicts (2,000 resamples of the test claims):")
    for name, rows in claim_tests.items():
        print("  %-52s " % name + "  |  ".join("%s: dAcc %+.4f [%+.4f, %+.4f]  dF1 %+.4f [%+.4f, %+.4f]" % (
            r_["seeds"] if isinstance(r_["seeds"], str) else "s%d/s%d" % tuple(r_["seeds"]), r_["dAcc"], *r_["ci95Acc"], r_["dF1"], *r_["ci95F1"])
            for r_ in rows))

    # ---- paired bootstrap of token AP against the training-free baselines, per seed and for the mean over seeds
    tok_base_tests = {}
    for protocol in ("R", "O"):
        for name, (blabel,) in TOK_BASE_TESTS.items():
            if blabel not in base_scores:
                continue
            sb = base_scores[blabel][protocol]["tok"]
            rows, sa_all = [], []
            for sd in MODELS[TOK_BASE_MODEL][1]:
                sa = [per_sub[(TOK_BASE_MODEL, sd, protocol)]]
                sa_all.append(sa[0])
                rows.append({"seed": sd, "dAP": float(ap_idx(sa, all_tk) - ap_idx([sb], all_tk)),
                             "ci95": ci_metric(lambda idx: ap_idx(sa, idx) - ap_idx([sb], idx), "tok")})
            rows.append({"seed": "mean", "dAP": float(ap_idx(sa_all, all_tk) - ap_idx([sb], all_tk)),
                         "ci95": ci_metric(lambda idx: ap_idx(sa_all, idx) - ap_idx([sb], idx), "tok")})
            tok_base_tests[f"{protocol}: {name}"] = rows
    print("paired bootstrap of token AP (content tokens) against the training-free baselines:")
    for name, rows in tok_base_tests.items():
        print("  %-62s " % name + "  |  ".join("%s: dAP %+.3f [%+.3f, %+.3f]" % (
            r_["seed"] if isinstance(r_["seed"], str) else "s%d" % r_["seed"], r_["dAP"], *r_["ci95"]) for r_ in rows))
    print("95% bootstrap intervals of the means over seeds:")
    for label, per_p in intervals.items():
        for protocol in ("R", "O"):
            print("  %-44s %s " % (label, protocol) + "  ".join("%s [%.1f, %.1f]" % (k.split(" (")[0], 100 * v[0], 100 * v[1])
                                                               for k, v in per_p[protocol].items()))
    with open(os.path.join(BUILD, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"models": res, "paired_tests": tests_out, "accuracy_tests": acc_tests, "token_level": tok_tab,
                   "token_tests": tok_tests_out, "llm_qwen3_8b_zero_shot": llms.get("Qwen3-8B, 0-shot", {}),
                   "llm_qwen3_8b_few_shot": llms.get("Qwen3-8B, 4-shot", {}), "llm_runs": llms, "intervals": intervals,
                   "claim_tests": claim_tests, "token_baseline_tests": tok_base_tests, "score": score_name}, f, indent=1, default=float)
    with open(os.path.join(BUILD, "summary_%s.json" % score_name), "w", encoding="utf-8") as f:
        json.dump({"models": res, "paired_tests": tests_out, "accuracy_tests": acc_tests, "token_level": tok_tab,
                   "claim_tests": claim_tests, "score": score_name}, f, indent=1, default=float)
    print("wrote token/build/summary.json (subclaim score: %s) and token/build/summary_%s.json" % (score_name, score_name))


if __name__ == "__main__":
    main()
