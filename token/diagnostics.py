#!/usr/bin/env python3
"""Diagnostics behind the analysis of the subclaim-level loss (paper Section "Analysis" and its appendix).

1. Training dynamics (BM25 evidence, every epoch), computed on the development set ("dynamics_dev", the numbers of
   the paper's figures: looking at how a model trains needs no test data) and on the test set ("dynamics"):
   token detection AP on the content tokens of the annotated partially supported subclaims, and the share of
   content tokens flagged at a probability of 0.5 by label group -- not supported subclaims (every token),
   annotated partially supported subclaims (highlighted / not highlighted tokens), supported subclaims (every
   token) -- for the joint model with each subclaim-level objective, for the token head with each labelling of
   the not supported subclaims, for the large joint model with and without the subclaim-level loss, and for the
   models trained with a transport token loss.
2. Deletion attribution with the fine-tuned claim-level scorers: per annotated test subclaim, the number of tokens
   whose removal raises the support (single deletion), the number of tokens removed by greedy deletion, against the
   number of highlighted tokens; the per-subclaim average precision of single deletion and the ceiling that a
   conjunctive scorer would have.
3. Aggregators at inference (base joint model): supported test subclaims with a flagged token whose three least
   supported tokens still average to 0.5 or more.
Output: build/dynamics.json
"""
import collections
import json
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import build_examples  # noqa: E402
from evaluate import is_content  # noqa: E402
from summarize import tune  # noqa: E402

BUILD = os.path.join(HERE, "build")
SEEDS, EPOCHS = (0, 1, 2), (1, 2, 3, 4, 5)
SPLITS = ("dev", "test")
FAMILIES = collections.OrderedDict([          # label -> file prefix ({} = seed)
    ("soft-minimum, tau = 0.1", "joint_ntall_s{}"),
    ("soft-minimum, tau = 0.01", "joint_ntall_s{}_tau01"),
    ("hard minimum", "joint_ntall_s{}_hard"),
    ("product", "joint_ntall_s{}_prod"),
    ("no subclaim-level loss", "joint_ntall_s{}_nomin"),
    ("token head, NOT tokens flagged", "token_ntall_s{}"),
    ("token head, NOT tokens unflagged", "token_ntnone_s{}"),
    ("LARGE joint model", "joint_ntall_s{}_nomin_large"),
    ("LARGE joint + subclaim loss, tau = 0.1", "joint_ntall_s{}_large"),
    ("transport loss 0/1", "joint_ntall_s{}_nomin_ot01"),
    ("transport loss position", "joint_ntall_s{}_nomin_otpos"),
    ("transport loss encoder-state", "joint_ntall_s{}_nomin_otemb"),
    ("normalised transport loss 0/1", "joint_ntall_s{}_nomin_ot01b"),
    ("BCE + transport loss position", "joint_ntall_s{}_nomin_otposx"),
    ("BCE + transport loss 0/1", "joint_ntall_s{}_nomin_ot01x"),
    ("BCE + transport loss encoder-state", "joint_ntall_s{}_nomin_otembx"),
    ("LARGE joint + transport loss position", "joint_ntall_s{}_nomin_otposx_large"),
    ("LARGE joint + transport loss 0/1", "joint_ntall_s{}_nomin_ot01x_large"),
])
GROUPS = ("not supported", "partially supported: highlighted", "partially supported: not highlighted", "supported")


def main():
    items, _ = build_examples()
    ev = [it for it in items if it["split"] != "train"]      # row k of a cache is example k
    split_rows = {s: [r for r, it in enumerate(ev) if it["split"] == s] for s in SPLITS}
    test = split_rows["test"]
    content = [np.array([is_content(t) for t in it["tokens"]], bool) for it in ev]
    hl = [np.array(it["toklab"]) > 0.5 if it["toklab"] is not None else None for it in ev]
    ann = {s: [r for r in split_rows[s] if ev[r]["label"] == 1 and hl[r] is not None] for s in SPLITS}

    def mask(r, group):
        if group == "partially supported: highlighted":
            return content[r] & hl[r]
        if group == "partially supported: not highlighted":
            return content[r] & ~hl[r]
        return content[r]

    def flagged_share(q, r, group):
        m = mask(r, group)
        return float((q[m] >= 0.5).mean()) if m.any() else np.nan

    # ---------------------------------------------------------------- 1. training dynamics
    def dynamics(split):
        """every epoch of every family on one evaluation split"""
        rs, ann_s = split_rows[split], ann[split]
        rows = {"not supported": [r for r in rs if ev[r]["label"] == 0],
                "partially supported: highlighted": ann_s,
                "partially supported: not highlighted": ann_s,
                "supported": [r for r in rs if ev[r]["label"] == 2]}
        truth = np.concatenate([hl[r][content[r]] for r in ann_s])
        dyn, missing = {}, []
        for label, prefix in FAMILIES.items():
            per_seed = collections.defaultdict(dict)           # seed -> epoch -> numbers
            for sd in SEEDS:
                for ep in EPOCHS:
                    path = os.path.join(BUILD, "%s_ep%d_R.npz" % (prefix.format(sd), ep))
                    if not os.path.exists(path):
                        missing.append(os.path.basename(path))
                        continue
                    z = np.load(path)
                    assert list(z["index"]) == [it["i"] for it in ev], "cache rows must align with the evaluation examples"
                    p, off = z["tokprob"].astype(np.float64), z["tokoff"]
                    q = {r: 1 - p[off[r]:off[r + 1]] for r in rs}
                    per_seed[sd][ep] = {
                        "AP content": float(average_precision_score(truth, np.concatenate([q[r][content[r]] for r in ann_s]))),
                        "flagged share": {g: float(np.nanmean([flagged_share(q[r], r, g) for r in rows[g]])) for g in GROUPS},
                    }
            if not per_seed:
                continue
            epochs = sorted(set.intersection(*[set(v) for v in per_seed.values()]))
            out = {}
            for ep in epochs:
                v = [per_seed[sd][ep] for sd in per_seed]
                out[ep] = {"AP content": {"mean": float(np.mean([x["AP content"] for x in v])),
                                          "seeds": [x["AP content"] for x in v]},
                           "flagged share": {g: {"mean": float(np.mean([x["flagged share"][g] for x in v])),
                                                 "seeds": [x["flagged share"][g] for x in v]} for g in GROUPS}}
            dyn[label] = {"seeds": len(per_seed), "epochs": out}
            print("%-5s %-36s seeds %d epochs %s" % (split, label, len(per_seed), epochs))
        for name in missing:
            print("%-5s missing (family skipped or incomplete): %s" % (split, name))
        sizes = {g: {"subclaims": len(rows[g]), "tokens": int(sum(mask(r, g).sum() for r in rows[g]))} for g in GROUPS}
        return dyn, sizes

    dyn = {s: dynamics(s) for s in SPLITS}

    # ---------------------------------------------------------------- 2. deletion attribution
    delet = {}
    for tag, scorer in (("claim-nli+P_ntall_s0_ep2", "FT binary head"), ("claim-3way_ntall_s0_ep4", "FT 3-way head"),
                        ("zeroshot", "zero-shot NLI")):
        path = os.path.join(BUILD, "attribution_scores_%s_R.npz" % tag.replace("_ep", "-ep"))
        if not os.path.exists(path):
            print("missing:", os.path.basename(path))
            continue
        z = np.load(path)
        true = z["true"] > 0.5
        keep = ~z["dev"]                                   # test subclaims
        assert len(z["claim"]) == len(true), "per-token scores without the subclaim index of every token"
        claim = z["claim"]
        single = z["single"]
        stats = collections.defaultdict(list)
        aps, ceilings = [], []
        for r in np.unique(claim):
            idx = np.where(claim == r)[0]
            if not keep[idx[0]]:
                continue
            n, h = len(idx), int(true[idx].sum())
            s = single[idx]
            pos = int((s > 0).sum())
            top = idx[int(np.argmax(s))]
            stats["tokens"].append(n)
            stats["highlighted"].append(h)
            stats["tokens with positive gain"].append(pos)
            stats["top-1 token highlighted"].append(float(true[top]))
            stats["top-1 share of the positive gain"].append(float(s.max() / s[s > 0].sum()) if pos else np.nan)
            stats["greedy deletions"].append(int(z["deleted"][r]))
            aps.append(float(average_precision_score(true[idx], s)))
            # ceiling of a scorer f = g(min p): at most one token has a non-zero gain; if it is a highlighted one,
            # the other h - 1 highlighted tokens tie with the remaining tokens at zero
            best = np.zeros(n)
            best[int(np.where(true[idx])[0][0])] = 1.0
            ceilings.append(float(average_precision_score(true[idx], best)))
        delet[scorer] = {"subclaims": len(aps), **{"mean " + k: float(np.mean(v)) for k, v in stats.items()},
                         "share with at most one positive gain": float(np.mean(np.array(stats["tokens with positive gain"]) <= 1)),
                         "per-subclaim AP of single deletion": float(np.mean(aps)), "ceiling of a conjunctive scorer": float(np.mean(ceilings))}
        print("deletion, %s: %s" % (scorer, json.dumps(delet[scorer])))

    # ---------------------------------------------------------------- 3. aggregators at inference
    y = np.array([it["label"] for it in ev])
    dev = [r for r, it in enumerate(ev) if it["split"] == "dev"]
    pos_d = y[dev] == 2
    agg = []
    for sd in SEEDS:
        best = None
        for ep in EPOCHS:                                   # epoch chosen on dev F1 of the score used in the paper
            z = np.load(os.path.join(BUILD, "joint_ntall_s%d_ep%d_R.npz" % (sd, ep)))
            p, off = z["tokprob"].astype(np.float64), z["tokoff"]
            low3 = np.array([np.sort(p[off[r]:off[r + 1]])[:3].mean() for r in range(len(ev))])
            f, _, _ = tune(pos_d, low3[dev])
            if best is None or f > best[0]:
                best = (f, ep, p, off, low3)
        _, ep, p, off, low3 = best
        mn = np.array([p[off[r]:off[r + 1]].min() for r in range(len(ev))])
        sup = [r for r in test if y[r] == 2]
        one = np.array([mn[r] < 0.5 for r in sup])
        agg.append({"epoch": ep, "supported subclaims": len(sup), "min < 0.5": float(one.mean()),
                    "min < 0.5 and mean of 3 least >= 0.5": float((one & (low3[sup] >= 0.5)).mean()),
                    "mean of 3 least < 0.5": float((low3[sup] < 0.5).mean())})
    aggregators = {k: {"mean": float(np.mean([a[k] for a in agg])), "seeds": [a[k] for a in agg]} for k in agg[0]}
    print("aggregators at inference (supported test subclaims):", json.dumps(aggregators))

    with open(os.path.join(BUILD, "dynamics.json"), "w", encoding="utf-8") as f:
        json.dump({"dynamics": dyn["test"][0], "dynamics_dev": dyn["dev"][0],
                   "deletion": delet, "aggregators": aggregators,
                   "groups": dyn["test"][1], "groups_dev": dyn["dev"][1]},
                  f, indent=1, default=float)
    print("wrote build/dynamics.json")


if __name__ == "__main__":
    main()
