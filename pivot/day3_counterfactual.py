#!/usr/bin/env python3
"""Day 3: does contrast with counterfactual claims separate support from lexical resemblance?

target.md (lines 1087-1113) proposes  R(c,S) = l(c,S) - max_{c' in N(c)} l(c',S) :  the evidence should
entail the claim but not its counterfactuals.  Tested here with a cheap rule-based N(c):

  * the first entity mention of the claim that also occurs in the top-scoring evidence set is swapped
    for up to two other entity mentions of the same document (same number of tokens);
  * the first number of the claim that occurs in the evidence is swapped for another number of the
    document (or +1);
  * for supported claims a counterfactual is dropped when the NLI model itself finds it entailed by the
    gold evidence (the swap did not make the claim false).

S = the top-scoring evidence set (<= 3 sentences) of the zero-shot max, separately for the BM25 pool
(R) and the oracle pool (O).  Scores compared on the claim-level task (SUPPORTED vs rest); the logistic
regressions are fitted on train and every threshold is chosen on dev:
    l  (baseline = zero-shot max),   R = l - max_cf,   LR on (l, R),   LR on (l, R, max_cf).
Output: build/day3_counterfactual.json
"""
import collections
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import evidence_texts, load_all, logit_ent, nli, rp, save_json  # noqa: E402

MENTION = re.compile(r"[A-Z][A-Za-z0-9'\.\-]*(?:\s+[A-Z][A-Za-z0-9'\.\-]*)*")
NUM = re.compile(r"(?<![\w])\d[\d,]*(?:\.\d+)?(?![\w])")
STOP = set("""the a an in on at it its it's he she his her they their this that these those i we you my our but and or if
when while after before during as of for to from with by according however also although though since then there
here what which who whom whose how why where monday tuesday wednesday thursday friday saturday sunday january
february march april may june july august september october november december new old first second third last next
one two three four five six seven eight nine ten hundred thousand million week weeks year years day days season
game games team teams album albums film films song songs city state country university school county district
president ceo ceos dr mr mrs ms jr sr prof sen gov rep st mt ft no more less than over under about""".split())
rng = np.random.default_rng(20261130)


def mentions(text):
    out = []
    for m in MENTION.finditer(text):
        s = m.group(0).rstrip(".")
        if s.split()[0].lower() in STOP or len(s.split()[0]) < 3:
            continue
        out.append(s)
    return out


def counterfactuals(claim, premise, ev):
    """Up to 3 (claim', kind) pairs; empty when no swappable target is found."""
    out = []
    claim_m = [s for s in mentions(claim) if s in premise]
    doc_m = list(dict.fromkeys(s for e in ev for s in mentions(e)))
    for target in claim_m[:1]:
        cands = [s for s in doc_m if s not in claim and len(s.split()) == len(target.split())
                 and not set(s.split()) & set(target.split())]
        rng.shuffle(cands)
        out += [(claim.replace(target, rep, 1), "entity") for rep in cands[:2]]
    nums = [x for x in NUM.findall(claim) if x in premise]
    if nums:
        doc_n = [x for x in dict.fromkeys(x for e in ev for x in NUM.findall(e)) if x not in claim]
        rep = doc_n[0] if doc_n else (str(int(nums[0].replace(",", "")) + 1) if nums[0].replace(",", "").isdigit() else None)
        if rep:
            out.append((claim.replace(nums[0], rep, 1), "number"))
    return out


def main():
    exs = load_all()
    texts = evidence_texts()
    y = np.array([ex["label"] for ex in exs])
    dev = np.array([ex["i"] for ex in exs if ex["split"] == "dev"])
    test = np.array([ex["i"] for ex in exs if ex["split"] == "test"])
    train = np.array([ex["i"] for ex in exs if ex["split"] == "train"])
    n = len(exs)

    top_prem, ell = {}, {}
    for tag in ("R", "O"):
        cands = rp.make_cands(exs, tag, 3)
        top_prem[tag], ell[tag] = [], np.zeros(n)
        for ex, (gids, subs, costs) in zip(exs, cands):
            pool = ex["pools"][tag if tag in ex["pools"] else "R"]
            k = int(np.argmin(costs))
            ell[tag][ex["i"]] = -costs[k]
            top_prem[tag].append(" ".join(texts[ex["id"]][1][pool[q]] for q in subs[k]))

    # ---- counterfactual claims; flat list with the owning example
    flat, owner = [], []
    for ex in exs:
        claim, ev = texts[ex["id"]]
        for cf in counterfactuals(claim, top_prem["R"][ex["i"]] + " " + top_prem["O"][ex["i"]], ev):
            flat.append(cf)
            owner.append(ex["i"])
    owner = np.array(owner)
    n_with = len(set(owner.tolist()))
    print(f"counterfactuals: {len(flat)} for {n_with} of {n} claims {dict(collections.Counter(k for _, k in flat))}", flush=True)

    # ---- verification on gold evidence for supported claims
    ver = [j for j, i in enumerate(owner) if y[i] == 2 and exs[i]["gold"] and exs[i]["gold"][0]]
    if ver:
        def gold_prem(i):
            g = min(exs[i]["gold"], key=lambda s: (len(s), s))
            return " ".join(texts[exs[i]["id"]][1][p] for p in g)
        pv = nli([gold_prem(owner[j]) for j in ver], [flat[j][0] for j in ver], max_batch=32, token_budget=4096)[:, 0]
        bad = {ver[k] for k in range(len(ver)) if pv[k] >= 0.5}
    else:
        bad = set()
    kept = np.array([j not in bad for j in range(len(flat))])
    print(f"  checked against gold evidence: {len(ver)}; dropped because still entailed: {len(bad)}; kept {int(kept.sum())}", flush=True)

    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    res = {"n_counterfactuals": len(flat), "claims_with_counterfactual": n_with, "dropped_still_entailed": len(bad)}
    for tag in ("R", "O"):
        idx = np.flatnonzero(kept)
        p = nli([top_prem[tag][owner[j]] for j in idx], [flat[j][0] for j in idx], max_batch=32, token_budget=4096)[:, 0]
        m = np.full(n, -np.inf)                       # best counterfactual, log-odds of entailment
        np.maximum.at(m, owner[idx], logit_ent(p))
        has = np.isfinite(m)
        l = logit_ent(np.exp(ell[tag]))               # claim itself, log-odds (the cache stores log probabilities)
        P = np.exp(ell[tag])
        R = np.where(has, l - m, -20.0)
        mfill = np.where(has, m, -20.0)
        fp = has & (y == 0) & (P >= 0.5)
        print(f"=== protocol {tag}: claims with a scored counterfactual {int(has.sum())} "
              f"(supported {int((has & (y == 2)).sum())}, not_supported {int((has & (y == 0)).sum())}, partially {int((has & (y == 1)).sum())})", flush=True)
        print(f"  mean P of the best counterfactual: supported {np.mean(sig(m[has & (y == 2)])):.3f} | not_supported "
              f"{np.mean(sig(m[has & (y == 0)])):.3f} | partially {np.mean(sig(m[has & (y == 1)])):.3f}", flush=True)
        print(f"  not_supported with P>=0.5: {int(fp.sum())}; of these with a counterfactual also >= 0.5: {int((fp & (sig(m) >= 0.5)).sum())} "
              f"| with R < 2: {int((fp & (R < 2)).sum())}", flush=True)
        tp = has & (y == 2) & (P >= 0.5)
        print(f"  supported with P>=0.5: {int(tp.sum())}; of these with a counterfactual also >= 0.5: {int((tp & (sig(m) >= 0.5)).sum())} "
              f"| with R < 2: {int((tp & (R < 2)).sum())}", flush=True)
        out = {"l (zero-shot max, <=3 sentences)": rp.binary_eval(y, P, dev, test),
               "contrast R only": rp.binary_eval(y, sig(R), dev, test)}
        for name, X in (("LR(l, R)", np.stack([l, R], 1)), ("LR(l, R, m)", np.stack([l, R, mfill], 1))):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[train], (y[train] == 2).astype(int))
            out[name] = rp.binary_eval(y, sig(clf.decision_function(X)), dev, test)
        base = out["l (zero-shot max, <=3 sentences)"]
        scores = {"l (zero-shot max, <=3 sentences)": P, "contrast R only": sig(R)}
        for name, X in (("LR(l, R)", np.stack([l, R], 1)), ("LR(l, R, m)", np.stack([l, R, mfill], 1))):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[train], (y[train] == 2).astype(int))
            scores[name] = sig(clf.decision_function(X))
        for name, d in out.items():
            ci = rp.boot_f1_diff(y, scores[name], P, test, d["thr"], base["thr"])["ci95"]
            d["dF1_vs_l_ci95"] = ci
            print("  %-32s dev F1 %.4f | test F1 %.4f  Acc %.4f  AUROC %.4f   dF1 vs l %+.4f [%+.4f, %+.4f]" % (
                name, d["dev_f1"], d["test_f1"], d["test_acc"], d["test_auroc"], d["test_f1"] - base["test_f1"], ci[0], ci[1]))
        res[tag] = out
        shown = 0
        for i in test:
            js = [j for j in idx if owner[j] == i]
            if js and fp[i] and shown < 5:
                shown += 1
                j = js[0]
                print(f"    [{exs[i]['id']}] {texts[exs[i]['id']][0][:120]}\n        P(c)={P[i]:.3f}  best P(c')={sig(m[i]):.3f}  "
                      f"example c': {flat[j][0][:110]!r}")
    save_json("day3_counterfactual.json", res)


if __name__ == "__main__":
    main()
