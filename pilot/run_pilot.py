#!/usr/bin/env python3
"""Feasibility pilot for target.md section 12 on WiCE (subclaim level, dev 949 / test 958).

All methods read the same frozen NLI cache (build/nli_scores.npz, produced by nli_scores.py):
  best-set(r)   max entailment over all candidate evidence sets of size <= r      (no transport at all)
  indep(r)      CAHOT without budgets = soft-min aggregator + rejection (closed form, section 6)
  capped(r,a)   full CAHOT: the subclaims of one parent claim share the evidence, budget a per sentence
Candidate protocols:  O = oracle candidates (gold evidence inside the BM25 pool),  R = BM25 top-8.
Task (as in the WiCE paper): binary SUPPORTED vs everything else, F1 / accuracy / AUROC.
(tau, eps[, a]) and the decision threshold are chosen on dev by F1 and applied unchanged to test.

Output: build/pilot_results.json, build/pilot_grid.npz (float64 score vector of every grid configuration).
"""
import collections
import hashlib
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nli_scores import DATA, SPLITS, subsets_of_pool  # noqa: E402
from solver import closed_form_uncapacitated, solve_cahot  # noqa: E402

BUILD = os.path.join(HERE, "build")
LABELS = {"not_supported": 0, "partially_supported": 1, "supported": 2}
NAMES = {v: k for k, v in LABELS.items()}
MIN_P = 1e-7
TAUS = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
EPSS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5]
BUDGETS = [1.0, 1.25, 1.5, 2.0, 3.0, "oracle"]
CAPPED_CELLS = [("O", 2), ("O", 4), ("R", 4)]
GRID_MAX_ITER = 1000
REUSE_GRID = False
LAMS = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5]
N_WORKERS = 40
CACHE = "nli_scores"   # the frozen NLI cache read (nli_scores.py --model/--suffix writes others)
OUT = ""                  # suffix of the three output files, so that a second verifier does not overwrite the first


# ----------------------------------------------------------------------------- data
def load_examples(cache="nli_scores", splits=SPLITS):
    """Examples with their cached NLI scores.  `cache` names a file pair in build/ produced by nli_scores.py."""
    z = np.load(os.path.join(BUILD, f"{cache}.npz"))
    probs, offsets = z["probs"].astype(np.float64), z["offsets"]
    info = json.load(open(os.path.join(BUILD, f"{cache}.json"), encoding="utf-8"))
    evidence = {}
    for split in splits:
        with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                evidence[x["meta"]["id"]] = x["evidence"]
    gid, exs = {}, []
    for i, rec in enumerate(info["examples"]):
        block = probs[offsets[i]:offsets[i + 1]]
        ev = evidence[rec["id"]]

        def g(p):  # identity of an evidence unit = its text (siblings share the same sentences)
            return gid.setdefault(hashlib.md5(ev[p].encode("utf-8")).hexdigest(), len(gid))

        pool_gids, pr, start = {}, {}, 0
        for tag, pool in rec["pools"].items():
            n = rec["n_sub"][tag]
            pr[tag] = block[start:start + n]
            start += n
            pool_gids[tag] = [g(p) for p in pool]
        assert start == len(block), (rec["id"], start, len(block))
        exs.append({"i": i, "id": rec["id"], "parent": rec["parent"], "split": rec["split"],
                    "label": LABELS[rec["label"]], "gold": rec["gold_sets"], "pools": rec["pools"],
                    "probs": pr, "gids": pool_gids, "gold_gids": [[g(p) for p in s] for s in rec["gold_sets"]]})
    return exs, info


def make_cands(exs, tag, r):
    """Per example: (evidence gids of the pool, candidate subsets, costs = -log P_entail)."""
    out = []
    for ex in exs:
        t = tag if tag in ex["pools"] else "R"
        subs = [s for s in subsets_of_pool(ex["pools"][t]) if len(s) <= r]
        out.append((tuple(ex["gids"][t]), subs, -np.log(np.maximum(ex["probs"][t][:len(subs), 0], MIN_P))))
    return out


def build_groups(exs, cands):
    """One CAHOT problem per parent claim; its subclaims are the claims that share the evidence."""
    by_parent = collections.OrderedDict()
    for ex in exs:
        by_parent.setdefault(ex["parent"], []).append(ex["i"])
    problems = []
    for members in by_parent.values():
        local, gid_list, claim, sets, costs = {}, [], [], [], []
        for j, i in enumerate(members):
            gids, subs, c = cands[i]
            for sub, cost in zip(subs, c):
                s_ = []
                for pos in sub:
                    if gids[pos] not in local:
                        local[gids[pos]] = len(gid_list)
                        gid_list.append(gids[pos])
                    s_.append(local[gids[pos]])
                sets.append(tuple(s_))
                claim.append(j)
                costs.append(cost)
        claim = np.array(claim)
        costs = np.array(costs)
        q = np.ones(len(costs))
        for j in range(len(members)):
            q[claim == j] /= (claim == j).sum()
        problems.append((tuple(members), claim, sets, costs, q, gid_list))
    return problems


# ----------------------------------------------------------------------------- scorers
def best_set_scores(cands, lam=0.0):
    """max over candidate sets of P_entail * exp(-lam * (|S| - 1));  lam = 0 is the plain max."""
    if lam == 0.0:
        return np.array([np.exp(-c.min()) for _, _, c in cands])
    return np.array([np.exp(np.max(-c - lam * (np.array([len(x) for x in subs]) - 1.0)))
                     for _, subs, c in cands])


def gold_set_scores(exs, cands, r=4):
    """Entailment of the exact smallest gold set when it has <= r sentences and lies inside the pool."""
    out = np.full(len(exs), np.nan)
    for k, ex in enumerate(exs):
        if not ex["gold"] or not ex["gold"][0]:
            continue
        smallest = min(ex["gold"], key=lambda s: (len(s), s))
        if len(smallest) > r:
            continue
        gids, subs, costs = cands[k]
        want = frozenset(ex["gold_gids"][ex["gold"].index(smallest)])
        for sub, cost in zip(subs, costs):
            if frozenset(gids[pos] for pos in sub) == want:
                out[k] = np.exp(-cost)
                break
    return out


def indep_scores(cands, tau, eps, plain=False):
    out = np.zeros(len(cands))
    for k, (_, _, costs) in enumerate(cands):
        q = np.ones(len(costs)) if plain else np.full(len(costs), 1.0 / len(costs))
        out[k] = closed_form_uncapacitated(costs, np.zeros(len(costs), dtype=int), q, np.ones(1), tau, eps)[0]
    return out


def unpack_budget(bkey):
    if bkey == "oracle":
        return "oracle", True
    return float(bkey), False


def capped_scores(exs, problems, tau, eps, budget, oracle_budget=False, max_iter=2000):
    """Full CAHOT.  budget=None -> uncapacitated (coincides with indep_scores)."""
    out = np.zeros(len(exs))
    st = {"groups": len(problems), "binding_groups": 0, "max_iters_hit": 0, "iters": 0}
    for members, claim, sets, costs, q, gid_list in problems:
        n_ev = len(gid_list)
        a = None
        if budget is not None:
            if oracle_budget:
                # diagnostic upper bound: a sentence may serve as many subclaims as it is gold evidence for
                count = collections.Counter()
                for i in members:
                    if exs[i]["label"] in (1, 2):
                        for g in {x for s in exs[i]["gold_gids"] for x in s}:
                            count[g] += 1
                a = np.array([max(1.0, count.get(g, 0.0)) for g in gid_list])  # keyed by global sentence id
            else:
                a = np.full(n_ev, float(budget))
        _, _, s, info = solve_cahot(costs, claim, sets, q, np.ones(len(members)), tau, eps, a,
                                    max_iter=max_iter, tol=1e-5)
        out[list(members)] = s
        st["iters"] += info["iters"]
        st["max_iters_hit"] += int(not info["converged"])
        if a is not None and info["p"].max() > 1e-6:
            st["binding_groups"] += 1
    return out, st


# ----------------------------------------------------------------------------- metrics
def f1(pos, pred):
    tp = float((pos & pred).sum())
    return 2 * tp / (pos.sum() + pred.sum()) if pos.sum() + pred.sum() else 0.0


THR_GRID = np.round(np.linspace(0.005, 0.995, 199), 3)  # one fixed threshold grid for every scorer


def tune_f1(pos, s):
    """Best F1 over THR_GRID.  A quantile grid is not used on purpose: saturated soft-min scores make
    's >= 1.0' the dev-optimal rule, and verdicts then hinge on 1e-15 rounding differences."""
    vals = [f1(pos, s >= t) for t in THR_GRID]
    k = int(np.argmax(vals))
    return float(vals[k]), float(THR_GRID[k])


def binary_eval(y, s, dev, test):
    """SUPPORTED (label 2) vs everything else; the threshold is tuned on dev for F1."""
    pos_d, f_dev, thr = y[dev] == 2, *tune_f1(y[dev] == 2, s[dev])
    yt, st = y[test] == 2, s[test] >= thr
    acc_d = [float(((s[dev] >= t) == pos_d).mean()) for t in THR_GRID]
    thr_acc = float(THR_GRID[int(np.argmax(acc_d))])
    return {"dev_f1": f_dev, "thr": thr, "test_f1": f1(yt, st), "test_acc": float((st == yt).mean()),
            "test_auroc": float(roc_auc_score(yt, s[test])),
            "test_acc_opt": float(((s[test] >= thr_acc) == yt).mean())}


def macro_f1_3way(y, s, dev, test):
    thr = np.unique(np.quantile(s[dev], np.linspace(0, 1, 41)))
    best = (-1.0, 0.5, 0.9)
    for t1 in thr:
        for t2 in thr[thr > t1]:
            pred = np.where(s[dev] < t1, 0, np.where(s[dev] < t2, 1, 2))
            f = np.mean([2 * ((pred == c) & (y[dev] == c)).sum() / max(1, (pred == c).sum() + (y[dev] == c).sum())
                         for c in range(3)])
            if f > best[0]:
                best = (f, float(t1), float(t2))
    pred = np.where(s[test] < best[1], 0, np.where(s[test] < best[2], 1, 2))
    yt = y[test]
    return {"dev_macro_f1": best[0], "test_macro_f1": float(np.mean(
        [2 * ((pred == c) & (yt == c)).sum() / max(1, (pred == c).sum() + (yt == c).sum()) for c in range(3)])),
        "test_acc": float((pred == yt).mean())}


def boot_f1_diff(y, s_a, s_b, test, thr_a, thr_b, n=2000, seed=0):
    """Paired bootstrap of the F1 difference (a - b) over the test examples."""
    rng = np.random.default_rng(seed)
    pos = y[test] == 2
    pa, pb = s_a[test] >= thr_a, s_b[test] >= thr_b
    d = np.empty(n)
    for k in range(n):
        idx = rng.integers(0, len(test), len(test))
        d[k] = f1(pos[idx], pa[idx]) - f1(pos[idx], pb[idx])
    return {"diff": f1(pos, pa) - f1(pos, pb), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def flips(y, s_new, s_old, test, thr_old):
    """Verdict changes caused by swapping the scorer, at the old scorer's threshold."""
    pos = y[test] == 2
    po, pn = s_old[test] >= thr_old, s_new[test] >= thr_old
    return {"flipped": int((po != pn).sum()), "wrong_to_right": int(((po != pos) & (pn == pos)).sum()),
            "right_to_wrong": int(((po == pos) & (pn != pos)).sum()),
            "test_f1_new_at_old_thr": f1(pos, pn), "test_f1_old": f1(pos, po),
            "mean_abs_score_change": float(np.abs(s_new[test] - s_old[test]).mean())}


# ----------------------------------------------------------------------------- parallel grid
G = {}


def capped_worker(args):
    cell, tau, eps, bkey = args
    budget, oracle = unpack_budget(bkey)
    s, st = capped_scores(G["exs"], G["problems"][cell], tau, eps, budget, oracle_budget=oracle,
                          max_iter=GRID_MAX_ITER)
    return args, s, st  # float64: at small eps the scores are ~1e-40 and float32 would underflow


def fmt(m):
    return (f"F1 {m['test_f1']:.4f}  acc@F1thr {m['test_acc']:.4f}  acc@accThr {m['test_acc_opt']:.4f}  "
            f"AUROC {m['test_auroc']:.4f}  (dev F1 {m['dev_f1']:.4f})")


def main():
    t_start = time.time()
    exs, info = load_examples(CACHE)
    y = np.array([ex["label"] for ex in exs])
    dev = np.array([ex["i"] for ex in exs if ex["split"] == "dev"])
    test = np.array([ex["i"] for ex in exs if ex["split"] == "test"])
    res = {"nli_scoring": info["scoring"], "n": {"dev": len(dev), "test": len(test)},
           "label_counts": {s: dict(collections.Counter(NAMES[e["label"]] for e in exs if e["split"] == s))
                            for s in SPLITS}}
    print("label counts:", res["label_counts"], flush=True)

    # ---- do sibling subclaims share evidence?  (the premise of any cross-claim coupling)
    by_parent = collections.OrderedDict()
    for ex in exs:
        by_parent.setdefault(ex["parent"], []).append(ex)
    share = collections.Counter()
    for members in by_parent.values():
        share["parents"] += 1
        share["subclaims_per_parent_total"] += len(members)
        sup = [m for m in members if m["label"] in (1, 2) and m["gold"] and m["gold"][0]]
        share["parents_with_2plus_labeled_subclaims"] += len(sup) >= 2
        if len(sup) >= 2:
            gs = [{x for s in m["gold_gids"] for x in s} for m in sup]
            share["labeled_pairs"] += len(sup) * (len(sup) - 1) // 2
            share["labeled_pairs_sharing_a_gold_sentence"] += sum(bool(gs[i] & gs[j])
                                                                 for i in range(len(sup)) for j in range(i + 1, len(sup)))
    res["sibling_gold_overlap"] = {k: int(v) for k, v in share.items()}
    print("sibling subclaims of one parent claim (dev+test):", dict(share), flush=True)

    min_gold = np.array([min((len(s) for s in ex["gold"] if s), default=0) for ex in exs])
    res["test_min_gold_size_supported"] = {str(k): int(v) for k, v in sorted(collections.Counter(
        min_gold[i] for i in test if y[i] == 2).items())}

    cands = {(tag, r): make_cands(exs, tag, r) for tag in ("O", "R") for r in (1, 2, 3, 4)}
    for tag in ("O", "R"):
        res[tag] = {}
        for r in (1, 2, 3, 4):
            cell = {}
            s = best_set_scores(cands[(tag, r)])
            cell["best-set"] = dict(binary_eval(y, s, dev, test), **macro_f1_3way(y, s, dev, test))
            for name, plain in (("indep", False), ("indep_plain_entropy", True)):
                grid = [dict(binary_eval(y, indep_scores(cands[(tag, r)], tau, eps, plain), dev, test), tau=tau, eps=eps)
                        for eps in EPSS for tau in TAUS]
                grid.sort(key=lambda d: -d["dev_f1"])
                cell[name] = dict(grid[0], **macro_f1_3way(y, indep_scores(cands[(tag, r)], grid[0]["tau"], grid[0]["eps"], plain), dev, test),
                                  n_tied_best=int(sum(d["dev_f1"] == grid[0]["dev_f1"] for d in grid)))
            if r >= 2:
                grid_l = [dict(binary_eval(y, best_set_scores(cands[(tag, r)], lam), dev, test), lam=lam) for lam in LAMS]
                grid_l.sort(key=lambda d: -d["dev_f1"])
                cell["best-set+lambda_size"] = grid_l[0]
            res[tag][r] = cell
            print(f"[{tag} r={r}] best-set {fmt(cell['best-set'])} | indep(tau={cell['indep']['tau']}, eps={cell['indep']['eps']}) "
                  f"{fmt(cell['indep'])} | plain(tau={cell['indep_plain_entropy']['tau']}, eps={cell['indep_plain_entropy']['eps']}) "
                  f"{fmt(cell['indep_plain_entropy'])}", flush=True)
            if r >= 2:
                d = cell["best-set+lambda_size"]
                print(f"[{tag} r={r}] best-set + lambda_size={d['lam']}: {fmt(d)}", flush=True)
    print(f"[{time.time()-t_start:.0f}s] uncapped part done", flush=True)

    # ---- Q1: does evidence composition help, and can the scorer do composition at all?
    q1 = {"strata_supported": [], "not_supported": [], "candidate_recall": {}}
    gold = gold_set_scores(exs, cands[("O", 4)])
    sup_test = [i for i in test if y[i] == 2]
    q1["candidate_recall"]["bm25_top8_contains_smallest_gold"] = float(np.mean(
        [set(exs[i]["pools"]["R"]) >= set(min(exs[i]["gold"], key=lambda s: (len(s), s))) for i in sup_test]))
    for name, lo, hi in (("1", 1, 1), ("2", 2, 2), (">=3", 3, 99)):
        idx = np.array([i for i in sup_test if lo <= min_gold[i] <= hi])
        row = {"min_gold_size": name, "n": int(len(idx))}
        for r in (1, 2, 3, 4):
            sc = best_set_scores(cands[("O", r)])[idx]
            row[f"best-set(r={r}) mean"] = round(float(sc.mean()), 4)
            row[f"best-set(r={r}) >=0.5"] = round(float((sc >= 0.5).mean()), 4)
        row["exact gold set mean"] = round(float(np.nanmean(gold[idx])), 4)
        row["exact gold set >=0.5"] = round(float(np.nanmean(gold[idx] >= 0.5)), 4)
        row["n_with_exact_gold_scored"] = int(np.isfinite(gold[idx]).sum())
        q1["strata_supported"].append(row)
    neg = np.array([i for i in test if y[i] == 0])
    for r in (1, 2, 3, 4):
        sc = best_set_scores(cands[("O", r)])[neg]
        q1["not_supported"].append({"scorer": f"best-set(r={r})", "n": int(len(neg)), "mean": round(float(sc.mean()), 4),
                                    ">=0.5": round(float((sc >= 0.5).mean()), 4)})
    res["Q1_composition"] = q1
    for row in q1["strata_supported"] + q1["not_supported"]:
        print("  Q1", row, flush=True)

    # ---- capped CAHOT: grid over (tau, eps, budget) for every cell, all solved in parallel
    G.update(exs=exs, problems={cell: build_groups(exs, cands[cell]) for cell in CAPPED_CELLS})
    # sanity: the uncapacitated solve is the closed form of indep
    s_none, _ = capped_scores(exs, G["problems"][("O", 4)], 2.0, 0.2, None)
    assert np.abs(s_none - indep_scores(cands[("O", 4)], 2.0, 0.2)).max() < 1e-8
    jobs = [(cell, tau, eps, b) for cell in CAPPED_CELLS for eps in EPSS for tau in TAUS for b in BUDGETS]
    t0 = time.time()
    grid_scores, grid_stats = {}, {}
    cached = os.path.join(BUILD, f"pilot_grid{OUT}.npz")
    if REUSE_GRID and os.path.exists(cached):
        z = np.load(cached)
        for n, k in enumerate(z["keys"]):
            cell, tau, eps, b = json.loads(str(k))
            grid_scores[(tuple(cell), tau, eps, b)] = z["scores"][n].astype(np.float64)
        assert set(grid_scores) == set(jobs), "saved grid does not match the current grid definition"
        stats_path = os.path.join(BUILD, f"pilot_grid_stats{OUT}.json")
        if os.path.exists(stats_path):  # solver statistics of the fresh run that produced the grid
            grid_stats = {tuple(json.loads(k)): v for k, v in json.load(open(stats_path)).items()}
        else:
            grid_stats = collections.defaultdict(dict)
        print(f"reusing {len(jobs)} cached configurations from build/pilot_grid.npz", flush=True)
    else:
        with get_context("fork").Pool(N_WORKERS) as pool:
            out = pool.map(capped_worker, jobs, chunksize=1)
        for args, s, st in out:
            grid_scores[args] = s
            grid_stats[args] = st
        keys = sorted(grid_scores, key=lambda k: json.dumps(k))
        np.savez_compressed(cached, y=y, dev=dev, test=test, keys=np.array([json.dumps(k) for k in keys]),
                            scores=np.stack([grid_scores[k] for k in keys]))
    print(f"[{time.time()-t_start:.0f}s] capped grid: {len(jobs)} configs x {len(G['problems'][CAPPED_CELLS[0]])} problems "
          f"in {time.time()-t0:.0f}s on {N_WORKERS} workers", flush=True)

    for cell in CAPPED_CELLS:
        tag, r = cell
        res[tag][r]["capped"] = {"by_budget": {}, "matched_hp": {}}
        indep_best = res[tag][r]["indep"]
        # (a) each budget with its own dev-selected (tau, eps)
        rows = {}
        for b in BUDGETS:
            cand = [(grid_scores[(cell, tau, eps, b)].astype(np.float64), tau, eps) for eps in EPSS for tau in TAUS]
            ev = [binary_eval(y, s, dev, test) for s, _, _ in cand]
            k = int(np.argmax([e["dev_f1"] for e in ev]))
            s, tau, eps = cand[k]
            rows[str(b)] = dict(ev[k], tau=tau, eps=eps, budget=b, **grid_stats[(cell, tau, eps, b)],
                                n_tied_best=int(sum(e["dev_f1"] == ev[k]["dev_f1"] for e in ev)))
        best_b = max(rows, key=lambda b: rows[b]["dev_f1"])
        res[tag][r]["capped"]["by_budget"] = rows
        res[tag][r]["capped"]["best_budget"] = best_b
        # (b) same (tau, eps) as the dev-best indep model: the pure effect of adding budgets
        tau0, eps0, thr0 = indep_best["tau"], indep_best["eps"], indep_best["thr"]
        s_ref = indep_scores(cands[cell], tau0, eps0)
        for b in BUDGETS:
            s = grid_scores[(cell, tau0, eps0, b)].astype(np.float64)
            res[tag][r]["capped"]["matched_hp"][str(b)] = dict(
                **flips(y, s, s_ref, test, thr0), **binary_eval(y, s, dev, test), budget=b,
                **grid_stats[(cell, tau0, eps0, b)])
        # (c) paired bootstrap on test
        bkey = rows[best_b]["budget"]
        sb = grid_scores[(cell, rows[best_b]["tau"], rows[best_b]["eps"], bkey)].astype(np.float64)
        s_best = best_set_scores(cands[cell])
        res[tag][r]["capped"]["bootstrap"] = {
            "indep_minus_bestset": boot_f1_diff(y, s_ref, s_best, test, indep_best["thr"], res[tag][r]["best-set"]["thr"]),
            "capped_best_minus_indep": boot_f1_diff(y, sb, s_ref, test, rows[best_b]["thr"], indep_best["thr"]),
        }
        print(f"[{tag} r={r}] capped, dev-selected per budget (indep: {fmt(indep_best)}):", flush=True)
        for b, d in rows.items():
            st = grid_stats.get((cell, d["tau"], d["eps"], d["budget"]), {})
            print(f"      budget {b:>6}: {fmt(d)}  tau={d['tau']} eps={d['eps']} | "
                  + (f"binding {st['binding_groups']}/{st['groups']}, mean iters {st['iters']/st['groups']:.1f}, "
                     f"max-iter hits {st['max_iters_hit']}" if st else "solver stats n/a (reused grid)"), flush=True)
        print(f"      same (tau, eps) as indep = ({tau0}, {eps0}), indep test F1 {indep_best['test_f1']:.4f}:", flush=True)
        for b, d in res[tag][r]["capped"]["matched_hp"].items():
            print(f"        budget {b:>6}: flips {d['flipped']} (wrong->right {d['wrong_to_right']}, right->wrong {d['right_to_wrong']}), "
                  f"F1 at indep thr {d['test_f1_new_at_old_thr']:.4f} -> re-tuned {d['test_f1']:.4f}, "
                  f"mean|ds| {d['mean_abs_score_change']:.4f}, "
                  + (f"binding {d['binding_groups']}/{d['groups']}" if d.get("groups") else "binding n/a"), flush=True)
        print("      bootstrap:", json.dumps(res[tag][r]["capped"]["bootstrap"]), flush=True)

    with open(os.path.join(BUILD, f"pilot_results{OUT}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    # solver statistics are only available from a fresh solve; keep them from the previous fresh run if reused
    if not REUSE_GRID:
        with open(os.path.join(BUILD, f"pilot_grid_stats{OUT}.json"), "w") as f:
            json.dump({json.dumps(k): v for k, v in grid_stats.items()}, f)
    print(f"[{time.time()-t_start:.0f}s] wrote build/pilot_results.json (grid in build/pilot_grid.npz)", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-grid", action="store_true")
    ap.add_argument("--cache", default=CACHE, help="NLI cache of build/, e.g. nli_scores_large (paper 2, 12-12: a second verifier)")
    ap.add_argument("--out", default=OUT, help="suffix of the output files, e.g. _large")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    a = ap.parse_args()
    REUSE_GRID = a.reuse_grid
    CACHE, OUT, N_WORKERS = a.cache, a.out, a.workers
    main()
