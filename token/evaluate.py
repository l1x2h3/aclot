#!/usr/bin/env python3
"""Evaluate the models trained by train.py.  Epochs and thresholds are chosen on dev; test is only reported.

Claim-level (SUPPORTED vs everything else, WiCE's binary task), under the BM25 premise (R) and the
oracle premise (O):
  * claim models: their own claim logit
  * token model : several aggregations of the per-token support probabilities p_1..p_n
        min          all tokens must be supported
        product      probability that all tokens are supported, if they are independent
        soft-min     -tau log mean exp(-p/tau), tau = 0.1 (the aggregation used in training)
        mean         average support
        low3         mean of the three least supported tokens
        min-content  minimum over content tokens only (no punctuation / stop-words)
  plus three-way classification (SUPPORTED / PARTIALLY / NOT) and AUROC on each pair of classes.
Token-level (annotated partially supported subclaims only): non-supported token detection with AP,
AUROC and F1@0.5; the lexical baseline marks every token absent from the evidence as non-supported.
Output: build/evaluate.json
"""
import collections
import glob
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
LABELS = {"not_supported": 0, "partially_supported": 1, "supported": 2}

BUILD = os.path.join(HERE, "build")
STOP = set("""a an the of in on at to for and or but is are was were be been being by with as from that this these those it its
his her their there which who whom whose what when where he she they we you i has have had do does did not s t if then than
also into over under about after before during between among through up down out off above below again further once here all
any both each few more most other some such only own same so too very can will just should now""".split())
ALNUM = re.compile(r"[^a-z0-9]")


def is_content(tok):
    return bool(tok) and tok[0].isalnum() and tok.lower() not in STOP and len(ALNUM.sub("", tok.lower())) >= 2


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def tune(pos, s):
    thr = np.unique(np.quantile(s, np.linspace(0, 1, 1001)))
    f1s = np.array([rp.f1(pos, s >= t) for t in thr])
    k = int(np.argmax(f1s))
    accs = np.array([float(((s >= t) == pos).mean()) for t in thr])
    return float(f1s[k]), float(thr[k]), float(thr[int(np.argmax(accs))])


def binary(y, s, dev, test):
    pos_d, yt = y[dev] == 2, y[test] == 2
    f, thr, thr_acc = tune(pos_d, s[dev])
    st = s[test]
    return {"dev_f1": f, "test_f1": rp.f1(yt, st >= thr), "test_acc": float(((st >= thr_acc) == yt).mean()),
            "test_auroc": float(roc_auc_score(yt, st)), "dev_auroc": float(roc_auc_score(pos_d, s[dev]))}


def three_way(y, s, dev, test, high_first=True):
    """two dev-tuned thresholds on one score: >= t1 -> SUPPORTED, < t0 -> NOT, else PARTIALLY."""
    grid = np.unique(np.quantile(s[dev], np.linspace(0, 1, 101)))
    best = (-1, None, None)
    yd = y[dev]

    def macro(t0, t1):
        pred = np.where(s >= t1, 2, np.where(s >= t0, 1, 0)) if high_first else np.where(s >= t1, 0, np.where(s >= t0, 1, 2))
        return float(np.mean([rp.f1(yd == c, pred[dev] == c) for c in range(3)]))

    for t0 in grid:
        for t1 in grid[grid > t0]:
            m = macro(t0, t1)
            if m > best[0]:
                best = (m, t0, t1)
    t0, t1 = best[1], best[2]
    pred = np.where(s >= t1, 2, np.where(s >= t0, 1, 0)) if high_first else np.where(s >= t1, 0, np.where(s >= t0, 1, 2))
    yt = y[test]
    return {"dev_macro_f1": best[0], "test_macro_f1": float(np.mean([rp.f1(yt == c, pred[test] == c) for c in range(3)])),
            "test_acc": float((pred[test] == yt).mean())}


def main():
    items, _ = build_examples()
    # original claims: label = SUPPORTED iff all subclaims are, NOT iff all are, else PARTIALLY (paper's rule)
    claim_label = {}
    for split in ("dev", "test"):
        with open(os.path.join(os.path.dirname(NSD), "entailment_retrieval", "claim", f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                claim_label[r["meta"]["id"]] = LABELS[r["label"]]
    evals = [it for it in items if it["split"] != "train"]          # row r of the caches is evals[r]
    groups = collections.OrderedDict()
    for r, it in enumerate(evals):
        groups.setdefault(it["id"].rsplit("-", 1)[0], []).append(r)
    parents = list(groups)
    y_cl = np.array([claim_label[p] for p in parents])
    dev_cl = np.array([k for k, p in enumerate(parents) if p.startswith("dev")])
    test_cl = np.array([k for k, p in enumerate(parents) if p.startswith("test")])
    assert y_cl.min() >= 0 and len(parents) == len(claim_label), (len(parents), len(claim_label))

    def claim_level(s, how):
        """score of an original claim from its subclaims: min (all must be supported) or mean."""
        v = np.array([s[rows].min() if how == "min" else s[rows].mean() for rows in groups.values()])
        return binary(y_cl, v, dev_cl, test_cl)
    y = np.array([it["label"] for it in evals])
    dev = np.array([r for r, it in enumerate(evals) if it["split"] == "dev"])
    test = np.array([r for r, it in enumerate(evals) if it["split"] == "test"])
    toklab = [np.array(it["toklab"]) if it["toklab"] is not None else None for it in evals]
    content = [np.array([is_content(t) for t in it["tokens"]]) for it in evals]
    ann_rows = [r for r, it in enumerate(evals) if it["label"] == 1 and it["toklab"] is not None]
    ydev, ytest = y[dev], y[test]

    runs = collections.OrderedDict()
    for path in sorted(glob.glob(os.path.join(BUILD, "*_ep[0-9]_*.npz"))):
        m = re.match(r"(.+)_ep(\d)_([RO])\.npz", os.path.basename(path))
        runs.setdefault(m.group(1), {}).setdefault(int(m.group(2)), {})[m.group(3)] = path

    # ---- lexical baselines (no training)
    res = {"lexical": {}}
    for protocol in ("R", "O"):
        s_min, s_mean, tok_score, tok_true = [], [], [], []
        for r, it in enumerate(evals):
            prem = set(ALNUM.sub(" ", premise_eval(it, protocol).lower()).split())
            absent = np.array([ALNUM.sub("", t.lower()) not in prem and ALNUM.sub("", t.lower()) != "" for t in it["tokens"]], float)
            c = content[r]
            s_min.append(1 - (absent[c].max() if c.any() else 0.0))
            s_mean.append(1 - absent[c].mean() if c.any() else 1.0)
            if r in ann_rows:
                tok_score.append(absent)
                tok_true.append(toklab[r])
        res["lexical"][protocol] = {"claim score = all content tokens present in the evidence": binary(y, np.array(s_min), dev, test),
                                    "claim score = share of content tokens present": binary(y, np.array(s_mean), dev, test),
                                    "token AP": float(average_precision_score(np.concatenate(tok_true), np.concatenate(tok_score))),
                                    "token F1@0.5": rp.f1(np.concatenate(tok_true) > 0.5, np.concatenate(tok_score) >= 0.5)}

    scores = {}
    for name, per_epoch in runs.items():
        model = name.split("_nt")[0]
        res[name] = {}
        for protocol in ("R", "O"):
            per = {}
            for ep, d in sorted(per_epoch.items()):
                if protocol not in d:
                    continue
                z = np.load(d[protocol])
                assert list(z["index"]) == [it["i"] for it in evals], "cache rows must align with the evaluation examples"
                out = {}
                if model not in ("token", "joint"):
                    raw = z["claim_logit"].astype(np.float64).reshape(len(evals), -1)
                    if model == "claim-3way":
                        cl = z["class_logits"].astype(np.float64)
                        lse = np.log(np.exp(cl - cl.max(1, keepdims=True)).sum(1, keepdims=True)) + cl.max(1, keepdims=True)
                        s = cl[:, 0] - lse[:, 0]
                        raw = s[:, None]
                        out["score = log P(SUPPORTED)"] = binary(y, s, dev, test)
                        out["CLAIM-level min(SUPPORTED)"] = claim_level(s, "min")
                        out["CLAIM-level mean(SUPPORTED)"] = claim_level(s, "mean")
                        pred_tr = 2 - cl.argmax(1)                                   # class 0 = SUPPORTED -> label 2
                        out["3-way argmax"] = {"dev_macro_f1": float(np.mean([rp.f1(ydev == c, pred_tr[dev] == c) for c in range(3)])),
                                               "test_macro_f1": float(np.mean([rp.f1(ytest == c, pred_tr[test] == c) for c in range(3)])),
                                               "test_acc": float((pred_tr[test] == ytest).mean())}
                    else:
                        out["score = claim logit"] = binary(y, raw[:, 0], dev, test)
                        out["CLAIM-level min(claim logit)"] = claim_level(raw[:, 0], "min")
                        out["CLAIM-level mean(claim logit)"] = claim_level(raw[:, 0], "mean")
                    out["3-way two thresholds"] = three_way(y, raw[:, 0], dev, test)
                if model in ("token", "joint"):
                    if model == "joint":
                        cl = z["class_logits"].astype(np.float64)
                        lse = np.log(np.exp(cl - cl.max(1, keepdims=True)).sum(1, keepdims=True)) + cl.max(1, keepdims=True)
                        sj = cl[:, 0] - lse[:, 0]
                        out["score = log P(SUPPORTED)"] = binary(y, sj, dev, test)
                        pred_tr = 2 - cl.argmax(1)
                        out["3-way argmax"] = {"dev_macro_f1": float(np.mean([rp.f1(ydev == c, pred_tr[dev] == c) for c in range(3)])),
                                               "test_macro_f1": float(np.mean([rp.f1(ytest == c, pred_tr[test] == c) for c in range(3)])),
                                               "test_acc": float((pred_tr[test] == ytest).mean())}
                        out["CLAIM-level min(SUPPORTED)"] = claim_level(sj, "min")
                        out["CLAIM-level mean(SUPPORTED)"] = claim_level(sj, "mean")
                    p, off = z["tokprob"].astype(np.float64), z["tokoff"]
                    agg = {"min": [], "soft-min": [], "mean": [], "low3": [], "min-content": [], "product": []}
                    tok_score = []
                    for r, it in enumerate(evals):
                        pr = np.sort(p[off[r]:off[r + 1]])
                        c = content[r]
                        agg["min"].append(pr.min())
                        agg["product"].append(pr.prod())                      # all tokens supported, if independent
                        agg["soft-min"].append(-0.1 * np.log(np.mean(np.exp(-pr / 0.1))))
                        agg["mean"].append(pr.mean())
                        agg["low3"].append(pr[:3].mean())
                        agg["min-content"].append(p[off[r]:off[r + 1]][c].min() if c.any() else pr.min())
                        if r in ann_rows:
                            tok_score.append(1 - p[off[r]:off[r + 1]])
                    for k, v in agg.items():
                        v = np.array(v)
                        out[f"score = {k} token support"] = binary(y, v, dev, test)
                        out[f"CLAIM-level min({k})"] = claim_level(v, "min")
                        out[f"CLAIM-level mean({k})"] = claim_level(v, "mean")
                        out[f"3-way two thresholds [{k}]"] = three_way(y, v, dev, test)
                    ts, tt = np.concatenate(tok_score), np.concatenate([toklab[r] for r in ann_rows]) > 0.5
                    cc = np.concatenate([content[r] for r in ann_rows])
                    dd = np.concatenate([[evals[r]["split"] == "dev"] * int(off[r + 1] - off[r]) for r in ann_rows])
                    thr = np.unique(np.quantile(ts[dd], np.linspace(0, 1, 201)))
                    th = float(thr[int(np.argmax([rp.f1(tt[dd], ts[dd] >= x) for x in thr]))])   # threshold chosen on dev
                    out["token level"] = {"AP": float(average_precision_score(tt, ts)), "AUROC": float(roc_auc_score(tt, ts)),
                                          "F1@dev-threshold": rp.f1(tt[~dd], ts[~dd] >= th), "F1@0.5": rp.f1(tt, ts >= 0.5),
                                          "content AP": float(average_precision_score(tt[cc], ts[cc])),
                                          "content AUROC": float(roc_auc_score(tt[cc], ts[cc])),
                                          "content F1@dev-threshold": rp.f1(tt[cc & ~dd], ts[cc & ~dd] >= th),
                                          "non-supported tokens in eval": int(tt.sum()), "tokens in eval": int(len(tt))}
                # pair-wise AUROC of the main claim score (R: which classes get separated?)
                main_score = (sj if model == "joint" else raw[:, 0] if model != "token" else np.array(
                    [-0.1 * np.log(np.mean(np.exp(-np.sort(p[off[r]:off[r + 1]]) / 0.1))) for r in range(len(evals))]))
                for a_, b_, lab in ((2, 1, "supported vs partially"), (2, 0, "supported vs not_supported"), (1, 0, "partially vs not_supported")):
                    m_ = np.isin(y[dev], (a_, b_))
                    out.setdefault("AUROC dev", {})[lab] = float(roc_auc_score(y[dev][m_] == a_, main_score[dev][m_]))
                    m_ = np.isin(y[test], (a_, b_))
                    out.setdefault("AUROC test", {})[lab] = float(roc_auc_score(y[test][m_] == a_, main_score[test][m_]))
                per[ep] = out
            if per:
                res[name][protocol] = per
        scores[name] = per_epoch
    with open(os.path.join(BUILD, "evaluate.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)

    # ---- console summary: dev-selected epoch per score
    print("=" * 110)
    print("binary SUPPORTED vs rest  (test; epoch and threshold chosen on dev)")
    print("%-44s %-5s | %-24s | %-24s | %-34s" % ("model / claim score", "", "BM25 premise R: F1/Acc/AUROC", "oracle premise O: F1/Acc/AUROC", "test AUROC  sup~part / sup~not / part~not (R)"))
    for name in list(res):
        if name == "lexical":
            continue
        model = name.split("_nt")[0]
        keys = list(res[name].get("R", {}).get(next(iter(res[name]["R"])), {}).keys())
        for key in keys:
            if not key.startswith("score"):
                continue
            cells, aurocs = [], None
            for protocol in ("R", "O"):
                per = res[name].get(protocol, {})
                if not per or any(key not in v for v in per.values()):
                    cells.append("-")
                    continue
                ep = max(per, key=lambda e: (round(per[e][key]["dev_f1"], 6), per[e][key]["dev_auroc"]))
                d = per[ep][key]
                cells.append("%.4f/%.4f/%.4f ep%d" % (d["test_f1"], d["test_acc"], d["test_auroc"], ep))
                if protocol == "R":
                    aurocs = per[ep]["AUROC test"]
            print("%-26s %-34s | %-24s | %-24s | %s" % (name, key.replace("score = ", "").replace(" token support", ""), cells[0], cells[1],
                  "%.3f / %.3f / %.3f" % (aurocs["supported vs partially"], aurocs["supported vs not_supported"],
                                          aurocs["partially vs not_supported"]) if aurocs else "-"))
    print("\nORIGINAL-CLAIM level (test claims; subclaim scores aggregated, SUPPORTED vs rest):  F1 / Acc / AUROC")
    print("%-26s %-34s | %-24s | %-24s" % ("model", "aggregation", "BM25 premise R", "oracle premise O"))
    for name in list(res):
        if name == "lexical":
            continue
        model = name.split("_nt")[0]
        wanted = ["CLAIM-level min(SUPPORTED)", "CLAIM-level mean(SUPPORTED)"] if model in ("claim-3way", "joint") else \
            ["CLAIM-level min(claim logit)", "CLAIM-level mean(claim logit)"] if model != "token" else \
            ["CLAIM-level min(min)", "CLAIM-level mean(min)", "CLAIM-level min(soft-min)", "CLAIM-level mean(soft-min)"]
        for key in wanted:
            cells = []
            for protocol in ("R", "O"):
                per = {e: v for e, v in res[name].get(protocol, {}).items() if key in v}
                if not per:
                    cells.append("-")
                    continue
                ep = max(per, key=lambda e: (round(per[e][key]["dev_f1"], 6), per[e][key]["dev_auroc"]))
                d = per[ep][key]
                cells.append("%.4f/%.4f/%.4f" % (d["test_f1"], d["test_acc"], d["test_auroc"]))
            print("%-26s %-34s | %-24s | %-24s" % (name, key.replace("CLAIM-level ", ""), cells[0], cells[1]))
    print("WiCE paper, original claims (F1 / Acc): fine-tuned T5-3B chunk ANLI+WiCE 0.721 / 0.791, "
          "oracle evidence 0.780 / 0.844, human 0.833 / 0.920")
    print("\nlexical baseline (no training):")
    for protocol in ("R", "O"):
        for k, v in res["lexical"][protocol].items():
            if "claim score" in k:
                print("  %s  %-52s %.4f/%.4f/%.4f" % (protocol, k, v["test_f1"], v["test_acc"], v["test_auroc"]))
    print("\ntoken-level detection on annotated partially supported subclaims (dev+test rows; AP / AUROC / F1@0.5):")
    for protocol in ("R", "O"):
        l = res["lexical"][protocol]
        print("  %s  lexical: AP %.3f F1 %.3f" % (protocol, l["token AP"], l["token F1@0.5"]))
        for name in res:
            if name.split("_nt")[0] not in ("token", "joint") or protocol not in res[name]:
                continue
            per = res[name][protocol]
            best = max(per, key=lambda e: per[e]["token level"]["AP"])
            t = per[best]["token level"]
            print("  %s  %-22s AP %.3f AUROC %.3f F1@dev %.3f | content tokens: AP %.3f AUROC %.3f F1@dev %.3f (best epoch %d)" % (
                protocol, name, t["AP"], t["AUROC"], t["F1@dev-threshold"], t["content AP"], t["content AUROC"], t["content F1@dev-threshold"], best))
    print("\nthree-way classification (test macro-F1 / accuracy):")
    for name in res:
        if name == "lexical":
            continue
        model = name.split("_nt")[0]
        keys = ["3-way argmax", "3-way two thresholds"] if model in ("claim-3way", "joint") else ["3-way two thresholds"] if model != "token" else ["3-way two thresholds [soft-min]"]
        cells = []
        for protocol in ("R", "O"):
            per = res[name].get(protocol, {})
            per = {e: v for e, v in per.items() if keys[0] in v}
            if not per:
                cells.append("-")
                continue
            ep = max(per, key=lambda e: per[e][keys[0]]["dev_macro_f1"])
            d = per[ep][keys[0]]
            cells.append("%.4f/%.4f" % (d["test_macro_f1"], d["test_acc"]))
        print("  %-28s | R %-12s | O %s" % (name, cells[0], cells[1]))
    print("wrote token/build/evaluate.json")


if __name__ == "__main__":
    main()
