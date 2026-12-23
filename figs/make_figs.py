#!/usr/bin/env python3
"""Draft figures in the style of an optimal-transport figure (points in one coordinate system, a plan shown by
colours or by arrows).  Nothing here is part of the paper build; make_figs.py writes PDF and PNG files next to itself.

  fig_synthetic.py  synthetic data: two clusters, colours mixed by an entropic transport plan, point-to-point arrows
  fig_cahot.py      the transport plan of the first proposal (target.md): evidence sets -> subclaims, rejected mass
  fig_token.py      the token model of the paper: evidence words and claim tokens as vectors, cross-attention as arrows

Usage: python make_figs.py synthetic | cahot | token | all        (token needs a GPU once: CUDA_VISIBLE_DEVICES=<gpu>)
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                        # code/ACL OT
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT
BUILD = os.path.join(HERE, "build")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # categorical slots 1-3 of the validated palette
INK, INK2, GRID, AXIS, RULE = "#191919", "#666666", "#e6e6e6", "#9c9c9c", "#bdbdbd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK})
os.makedirs(BUILD, exist_ok=True)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, "%s.%s" % (name, ext)), dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote figs/%s.pdf / .png" % name)


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)


def hex_rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255.0


def sinkhorn(a, b, C, eps, iters=4000, tol=1e-10):
    """entropic optimal transport plan in the log domain: T = diag(exp(f/eps)) exp(-C/eps) diag(exp(g/eps))"""
    la, lb = np.log(a)[None, :], np.log(b)[None, :]

    def lse(M, axis):
        m = M.max(axis=axis, keepdims=True)
        return m + np.log(np.exp(M - m).sum(axis=axis, keepdims=True))

    f, g = np.zeros((1, len(a))), np.zeros((1, len(b)))
    for _ in range(iters):
        f_new = eps * (la - lse((g - C) / eps, axis=1))
        g = eps * (lb - lse((f_new - C) / eps, axis=0))
        if np.abs(f_new - f).max() < tol:
            f = f_new
            break
        f = f_new
    logT = (f + g - C) / eps
    T = np.exp(logT - logT.max())
    return T / T.sum()


# ---------------------------------------------------------------------------------------------- synthetic data
def fig_synthetic(seed=1):
    """X and Y are samples of the same two rings, with the cluster sizes 1:1 in X and 1:3 in Y. T is the entropic OT
    plan between them (uniform weights, squared Euclidean cost). A third of the mass of the inner ring has to move to
    the outer one; the plan does so along the shortest paths."""
    rng = np.random.default_rng(seed)
    n_ix, n_ox, n_iy, n_oy = 110, 110, 55, 165

    def ring(n, r, noise=0.14):
        t = rng.uniform(0, 2 * np.pi, n)
        rr = r + noise * rng.normal(size=n)
        return np.c_[rr * np.cos(t), rr * np.sin(t)]

    X = np.r_[ring(n_ix, 1.45), ring(n_ox, 3.0)]                 # inner ring first, outer ring second
    Y = np.r_[ring(n_iy, 1.45), ring(n_oy, 3.0)]
    eps = 0.04
    T = sinkhorn(np.full(len(X), 1 / len(X)), np.full(len(Y), 1 / len(Y)), ((X[:, None] - Y[None]) ** 2).sum(-1), eps)
    assert abs(T.sum(0) - 1 / len(Y)).max() < 1e-6 and abs(T.sum(1) - 1 / len(X)).max() < 1e-6
    row = T / T.sum(1, keepdims=True)                           # where the mass of each X point goes
    t_out = row[:, n_iy:].sum(1)                                # share of it that goes to the outer ring
    bary = row @ Y                                              # barycentre of the plan of each X point
    blue, orange, grey = hex_rgb(BLUE), hex_rgb(ORANGE), np.full(3, 0.70)
    is_inner = np.arange(len(X)) < n_ix
    # diverging scale blue - neutral - orange: how much of a point's mass ends on the outer ring
    col = np.where(t_out[:, None] < 0.5, blue + (grey - blue) * (2 * t_out)[:, None], grey + (orange - grey) * (2 * t_out - 1)[:, None])
    move = np.linalg.norm(bary - X, axis=1) > 0.45               # points whose mass visibly moves

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9))
    for ax, title in zip(axes, ("(a) Points $X$", "(b) Colours after transport $T$", "(c) Where each point's mass goes")):
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-4.0, 4.0)
        ax.set_aspect("equal")
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([-4, -2, 0, 2, 4])
        clean_axes(ax)
        ax.set_title(title, fontsize=8.5, pad=6)
    axes[0].scatter(X[is_inner, 0], X[is_inner, 1], s=11, c=BLUE, edgecolors="white", linewidths=0.5, label="inner ring")
    axes[0].scatter(X[~is_inner, 0], X[~is_inner, 1], s=11, c=ORANGE, edgecolors="white", linewidths=0.5, label="outer ring")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.4)
    axes[1].scatter(X[:, 0], X[:, 1], s=11, c=col, edgecolors="white", linewidths=0.5)
    axes[1].legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, markersize=3.5, label="mass stays on the inner ring"),
                            Line2D([], [], marker="o", ls="", color=grey, markersize=3.5, label="mass split"),
                            Line2D([], [], marker="o", ls="", color=ORANGE, markersize=3.5, label="mass moved to the outer ring")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=6.6, handletextpad=0.15, columnspacing=0.9)
    for i in np.flatnonzero(move):
        axes[2].annotate("", bary[i], X[i], arrowprops=dict(arrowstyle="-|>", color="#3d3d3d", lw=0.55, shrinkA=0, shrinkB=0, mutation_scale=4.5))
    axes[2].scatter(X[:, 0], X[:, 1], s=11, facecolors="none", edgecolors=AXIS, linewidths=0.7, zorder=3)
    axes[2].scatter(bary[:, 0], bary[:, 1], s=3, c=INK2, linewidths=0, zorder=4)
    axes[2].legend(handles=[Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=AXIS, markersize=3.5, label="$x_i$"),
                            Line2D([], [], marker="o", ls="", color=INK2, markersize=2.2, label="$\\sum_j T_{ij}\\,y_j$")],
                   loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout(pad=0.5)
    save(fig, "fig_synthetic")
    return {"eps": eps, "inner points that send most of their mass outward": int((t_out[is_inner] > 0.5).sum()),
            "share of the inner ring's mass moved to the outer ring": float(T[:n_ix, n_iy:].sum()), "points with a visible arrow": int(move.sum())}


# ---------------------------------------------------------------------------------------------- CAHOT (first proposal)
def fig_cahot():
    """Left: the worked example of target.md section 2.1 (hand-set entailment probabilities). Right: a WiCE claim with
    three subclaims, scored by the zero-shot NLI model and solved with the parameters that the pilot selected on dev."""
    sys.path.insert(0, os.path.join(ROOT, "pilot"))
    from solver import solve_cahot
    from run_pilot import load_examples, make_cands, build_groups, NAMES

    # ---- worked example: costs = -log P_ent + lambda_size (|S| - 1)
    p_ent = {0: {(0,): 0.15, (1,): 0.05, (2,): 0.02, (3,): 0.04, (0, 1): 0.92, (0, 2): 0.15, (0, 3): 0.05, (1, 2): 0.05, (1, 3): 0.04, (2, 3): 0.03},
             1: {(2,): 0.95, (0,): 0.03, (1,): 0.02, (3,): 0.03, (0, 2): 0.95, (1, 2): 0.95, (2, 3): 0.95, (0, 1): 0.05, (0, 3): 0.04, (1, 3): 0.03},
             2: {(3,): 0.10, (0,): 0.03, (1,): 0.04, (2,): 0.03, (0, 3): 0.10, (2, 3): 0.10, (1, 3): 0.08, (0, 1): 0.06, (0, 2): 0.03, (1, 2): 0.03}}
    lam = 0.5
    claim, sets, costs = [], [], []
    for j, table in p_ent.items():
        for s_, pe in table.items():
            claim.append(j)
            sets.append(tuple(s_))
            costs.append(-np.log(pe) + lam * (len(s_) - 1))
    claim = np.array(claim)
    q = np.ones(len(costs))
    for j in range(3):
        q[claim == j] /= (claim == j).sum()
    G1, u1, s1, _ = solve_cahot(np.array(costs), claim, sets, q, np.ones(3), 2.0, 0.1, None)       # tau below -log 0.10: c3 is rejected
    worked = dict(evidence=["Alice was born in Lyon", "Lyon is located in France", "Alice works at a university",
                            "Bob was born in Berlin"],
                  sets=[tuple(s_) for s_ in sets], claim=claim, G=G1, u=u1, s=s1,
                  claims=["Alice was born in France", "Alice works at a university", "Alice was born in Berlin"],
                  labels=["needs $e_1+e_2$", "$e_3$ alone", "no supporting evidence"])

    # ---- a WiCE claim (three subclaims of one parent claim; pools = BM25 top-8 of each subclaim)
    from nli_scores import DATA
    exs, _ = load_examples("nli_scores")
    rec = {}
    for split in ("dev", "test"):
        with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                rec[x["meta"]["id"]] = x
    gid_text = {}
    for e in exs:
        tag = "O" if "O" in e["pools"] else "R"
        for pos, g in zip(e["pools"][tag], e["gids"][tag]):
            gid_text[g] = rec[e["id"]]["evidence"][pos]
    cands = make_cands(exs, "O", 2)
    groups = [g for g in build_groups(exs, cands) if exs[g[0][0]]["parent"] == "test03613"]
    assert len(groups) == 1, len(groups)
    members, claim, sets, costs, q, gid_list = groups[0]
    G2, u2, s2, _ = solve_cahot(costs, claim, sets, q, np.ones(len(members)), 3.0, 0.3, None)     # tau, eps selected on dev (r = 2)
    wice = dict(evidence=[gid_text[g] for g in gid_list], sets=list(sets), claim=claim, G=G2, u=u2, s=s2,
                claims=[rec[exs[i]["id"]]["claim"] for i in members], labels=[NAMES[exs[i]["label"]].replace("_", " ") for i in members])

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0), gridspec_kw=dict(width_ratios=[1, 1.25]))
    draw_plan(axes[0], worked, "(a) Worked example of the first proposal (target.md, section 2.1)",
              r"cost $=-\log P_{\mathrm{ent}}+0.5\,(|S|-1)$,  $\tau=2$,  $\varepsilon=0.1$", min_mass=0.03)
    draw_plan(axes[1], wice, "(b) A WiCE claim: BM25 evidence, evidence sets of at most two sentences, a zero-shot NLI scorer",
              r"$\tau=3$,  $\varepsilon=0.3$ (selected on dev)", min_mass=0.03)
    fig.tight_layout(pad=0.8)
    save(fig, "fig_cahot")
    return {"worked": [(round(float(x), 3)) for x in np.r_[s1, u1]], "wice": [(round(float(x), 3)) for x in np.r_[s2, u2]]}


def draw_plan(ax, d, title, params, min_mass):
    """Node-link picture of one CAHOT problem: evidence sentences, evidence sets, subclaims, and the rejected mass."""
    claim, sets, G, u = d["claim"], d["sets"], d["G"], np.clip(d["u"], 0, None)
    n_ev, m = len(d["evidence"]), len(u)
    keep = [k for k in range(len(sets)) if G[k] >= min_mass]        # sets that carry mass
    shown = sorted({i for k in keep for i in sets[k]})              # evidence sentences that appear in them
    owner = {}
    for k in sorted(keep, key=lambda k: G[k]):                      # the claim that a set mainly serves
        owner[sets[k]] = claim[k]
    top = n_ev - 1
    ev_y = {i: top - i for i in range(n_ev)}                        # evidence top to bottom
    cl_y = {j: top * (1 - (j + 0.5) / m) for j in range(m)}          # claims top to bottom, c_1 first
    order = sorted({sets[k] for k in keep}, key=lambda s_: (owner[s_], sum(s_) / len(s_), len(s_), s_))
    slots = {j: [] for j in range(m)}
    for s_ in order:
        slots[owner[s_]].append(s_)
    set_y = {}
    for j in range(m):
        for r, s_ in enumerate(slots[j]):
            set_y[s_] = cl_y[j] + ((len(slots[j]) - 1) / 2 - r) * 0.5
    xe, xs, xc = 0.0, 0.5, 1.0
    box = dict(boxstyle="round,pad=0.08", fc="white", ec="none")

    def arrow(p0, p1, mass, style):
        lw = 0.5 + 6.0 * mass
        common = dict(arrowstyle="-|>", mutation_scale=6.5 + 5 * mass, shrinkA=3.5, shrinkB=5, zorder=2)
        if style == "transport":
            ax.add_patch(FancyArrowPatch(p0, p1, color=INK2, lw=lw, **common))
        else:
            ax.add_patch(FancyArrowPatch(p0, p1, color=AXIS, lw=lw, linestyle=(0, (2.5, 1.8)), **common))

    biggest = {j: max((G[k] for k in range(len(sets)) if claim[k] == j), default=0.0) for j in range(m)}
    for k in keep:                                                  # evidence -> set (membership) and set -> claim (mass)
        s_ = sets[k]
        for i in s_:
            ax.plot([xe, xs], [ev_y[i], set_y[s_]], color=RULE, lw=0.55, zorder=1)
        arrow((xs, set_y[s_]), (xc, cl_y[claim[k]]), G[k], "transport")
        if abs(G[k] - biggest[claim[k]]) < 1e-9 or G[k] >= 0.25:
            ax.annotate("%.2f" % G[k], (0.62 * xs + 0.38 * xc, 0.62 * set_y[s_] + 0.38 * cl_y[claim[k]] + 0.13), fontsize=6.3, color=INK,
                        ha="center", va="center", bbox=box, zorder=4)
    small = [[G[k] for k in range(len(sets)) if claim[k] == j and 0 < G[k] < min_mass] for j in range(m)]
    for j in range(m):                                              # rejection source above the claim (unsupported mass)
        y = cl_y[j]
        ax.scatter([xc], [y + 0.8], s=130, c="#f2f2f2", edgecolors=AXIS, linewidths=0.8, zorder=3)
        ax.annotate(r"$\varnothing$", (xc, y + 0.8), fontsize=8, color=INK2, ha="center", va="center", zorder=4)
        if u[j] >= 0.01:
            arrow((xc, y + 0.65), (xc, y + 0.17), u[j], "reject")
    for i in range(n_ev):
        y = ev_y[i]
        used = i in shown
        ax.scatter([xe], [y], s=44, c=BLUE if used else "white", edgecolors=BLUE if used else AXIS, linewidths=1.0, zorder=3)
        txt = d["evidence"][i]
        txt = txt if len(txt) <= 44 else txt[:43].rstrip() + "…"
        ax.annotate("$e_%d$  %s" % (i + 1, txt), (xe - 0.07, y), fontsize=6.5, color=INK if used else INK2, ha="right", va="center", zorder=3)
    for s_ in set_y:
        ax.scatter([xs], [set_y[s_]], s=24, marker="s", c=INK, zorder=5)
        ax.annotate("$\\{%s\\}$" % ",\\,".join("e_%d" % (i + 1) for i in s_), (xs + 0.03, set_y[s_]), fontsize=6.1, color=INK, ha="left",
                    va="center", zorder=5, bbox=box)
    for j in range(m):
        y = cl_y[j]
        ax.scatter([xc], [y], s=78, c=ORANGE, edgecolors="white", linewidths=1.0, zorder=3)
        ax.annotate("$c_%d$  %s" % (j + 1, d["claims"][j]), (xc + 0.15, y + 0.06), fontsize=7.3, color=INK, ha="left", va="bottom", zorder=3)
        ax.annotate("%s: $s_{%d}=%.2f$,  rejected mass $u_{%d}=%.2f$" % (d["labels"][j], j + 1, d["s"][j], j + 1, u[j]), (xc + 0.15, y - 0.22),
                    fontsize=6.4, color=INK2, ha="left", va="top", zorder=3)
        others = sorted((G[k] for k in keep if claim[k] == j and abs(G[k] - biggest[j]) > 1e-9), reverse=True)
        if others or sum(small[j]) > 0.005:
            txt = []
            if others:
                txt.append("%d further arrow%s of %.2f%s each" % (len(others), "" if len(others) == 1 else "s", min(others),
                                                             "–%.2f" % max(others) if max(others) - min(others) > 0.005 else ""))
            if sum(small[j]) > 0.005:
                txt.append("%d arcs below %.2f: %.2f in total" % (len(small[j]), min_mass, sum(small[j])))
            ax.annotate("; ".join(txt), (xc + 0.15, y - 0.55), fontsize=6.0, color=INK2, ha="left", va="top")
    ax.annotate(title, (0.0, 1.055), xycoords="axes fraction", fontsize=8.6, fontweight="bold", ha="left")
    ax.annotate(params + "      arrow width $\\propto$ mass;  thin grey lines: sentences of a set;  "
                 "dotted arrow from $\\varnothing$: mass that no evidence covers", (0.0, 1.012), xycoords="axes fraction", fontsize=6.6,
                color=INK2, ha="left", va="bottom")
    ax.set_xlim(-0.78, 1.72)
    ax.set_ylim(-0.7, top + 0.45)
    ax.axis("off")


# ---------------------------------------------------------------------------------------------- token model of the paper
CKPT = ACLOT + "/models/tok/joint_ntall_s0_nomin_save_ep5"          # base joint model, seed 0, epoch chosen on dev AP
TOKENS = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"
EXAMPLE = "test01741-0"                                                         # the running example of the paper


def token_data():
    """Last-layer vectors of the premise words and of the claim tokens, the cross-attention from claim tokens to premise
    words (mean over heads, all layers) and the token head's non-support probability, for one WiCE subclaim with its
    BM25 evidence. Cached, since it needs the GPU."""
    cache = os.path.join(BUILD, "token_cache.npz")
    if os.path.exists(cache):
        return dict(np.load(cache, allow_pickle=True))
    import torch
    from transformers import AutoModel, AutoTokenizer
    sys.path.insert(0, os.path.join(ROOT, "token"))
    from data import build_examples, premise_eval
    items, _ = build_examples()
    ev = [it for it in items if it["split"] != "train"]
    it = next(x for x in ev if x["id"] == EXAMPLE)
    tok = AutoTokenizer.from_pretrained(TOKENS)
    net = AutoModel.from_pretrained(CKPT, output_attentions=True).cuda().eval()
    head = torch.nn.Linear(net.config.hidden_size, 1).cuda().eval()
    head.load_state_dict({k[2:]: v for k, v in torch.load(os.path.join(CKPT, "head.pt"), weights_only=True)["headtok"].items()})
    text = premise_eval(it, "R")
    pool = sorted(it["pools"]["R"])
    c = tok(it["claim"], add_special_tokens=False, return_offsets_mapping=True)
    pe = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    p = pe["input_ids"][: max(0, 384 - 3 - len(c["input_ids"]))]
    offs = pe["offset_mapping"][: len(p)]
    ids = [tok.cls_token_id] + p + [tok.sep_token_id] + c["input_ids"] + [tok.sep_token_id]
    start = len(p) + 2
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(input_ids=torch.tensor([ids]).cuda(), attention_mask=torch.ones(1, len(ids), dtype=torch.long).cuda())
    h = out.last_hidden_state[0].float()
    z = head(h)[start:start + len(c["input_ids"]), 0].detach().float().cpu().numpy()
    A = torch.stack(out.attentions).float()[:, 0].mean(1).cpu().numpy()          # layers x L x L, heads averaged
    owners = []
    for s_, e_ in c["offset_mapping"]:
        best, ov = -1, 0
        for k, (ts, te) in enumerate(zip(it["tok_start"], it["tok_end"])):
            o = min(e_, te) - max(s_, ts)
            if o > ov:
                best, ov = k, o
        owners.append(best)
    n = len(it["tokens"])
    q = np.array([1 / (1 + np.exp(-z[[k for k in range(len(owners)) if owners[k] == o]].mean())) for o in range(n)])   # non-support
    E = np.stack([h[start + np.flatnonzero(np.array(owners) == o)].mean(0).cpu().numpy() for o in range(n)])
    pm = tok.convert_ids_to_tokens(p)
    words, wid = [], []
    for k, t_ in enumerate(pm):                                                   # subwords -> words
        if t_.startswith("▁") or k == 0:
            words.append(t_.replace("▁", ""))
        else:
            words[-1] += t_
        wid.append(len(words) - 1)
    wid = np.array(wid)
    Hw = np.stack([h[1 + np.flatnonzero(wid == w)].mean(0).cpu().numpy() for w in range(len(words))])
    cw = np.zeros((n, len(words)))                                                # claim token x premise word
    n_own = np.bincount(np.array(owners), minlength=n).clip(min=1)              # subwords of each claim token
    for k in range(len(owners)):
        if owners[k] >= 0:
            cw[owners[k]] += np.bincount(wid, weights=A[:, start + k, 1:1 + len(p)].mean(0), minlength=len(words)) / n_own[owners[k]]   # mean over layers
    # the sentence of each premise word
    spans, pos = [], 0
    for pidx in pool:
        spans.append((pos, pos + len(it["ev"][pidx])))
        pos += len(it["ev"][pidx]) + 1
    def sentence_of(char):                                                     # a word that starts on the space belongs to the next sentence
        inside = [si for si, (a_, b_) in enumerate(spans) if a_ <= char + 1]
        return inside[-1] if inside else 0

    wsent = np.array([sentence_of(offs[np.flatnonzero(wid == w)[0]][0]) for w in range(len(words))])
    gold = min(it["gold"], key=len)
    gsent = [pool.index(g) for g in gold]
    d = dict(q=q, E=E, Hw=Hw, cw=cw, words=np.array(words), wsent=wsent, gold=np.array(gsent), tokens=np.array(it["tokens"]),
             highlight=np.array(it["toklab"]))
    np.savez(cache, **d)
    return d


def place_labels(ax, xy, texts, fs, pad=1.25, iters=600):
    """move labels away from each other (boxes in axes-fraction space) while keeping them near their points"""
    w_ax, h_ax = ax.get_position().width * ax.figure.get_figwidth() * 72, ax.get_position().height * ax.figure.get_figheight() * 72
    x0, x1, y0, y1 = ax.get_xlim(), None, ax.get_ylim(), None
    x1, y1 = x0[1], y0[1]
    anc = np.c_[(xy[:, 0] - x0[0]) / (x1 - x0[0]), (xy[:, 1] - y0[0]) / (y1 - y0[0])]
    half = np.c_[np.array([len(t) for t in texts]) * fs * 0.27 / w_ax, np.full(len(texts), fs * 0.62 / h_ax)] * pad
    pos = anc + np.c_[np.full(len(anc), 0.012), np.full(len(anc), 0.018)]
    rng = np.random.default_rng(0)
    pos = pos + rng.normal(0, 0.003, pos.shape)
    for _ in range(iters):
        force = (anc - pos) * 0.06                                            # spring to the point
        for i in range(len(pos)):
            d = pos[i] - pos
            need = half[i] + half + 0.004
            over = need - np.abs(d)
            hit = (over > 0).all(1)
            hit[i] = False
            push = np.sign(d[hit]) * over[hit] ** 1.0
            if len(push):
                force[i] += 0.12 * push.sum(0) * np.r_[1.0, h_ax / w_ax] ** 0
        pos = np.clip(pos + force, 0.01, 0.99)
    pos = np.clip(pos + (anc - pos) * 0.0, 0.01, 0.99)
    out = np.c_[x0[0] + pos[:, 0] * (x1 - x0[0]), y0[0] + pos[:, 1] * (y1 - y0[0])]
    return out


def fig_token():
    d = token_data()
    q, E, Hw, cw, words, wsent, tokens = d["q"], d["E"], d["Hw"], d["cw"], d["words"], d["wsent"], d["tokens"]
    sel = np.flatnonzero(np.isin(wsent, d["gold"]))                              # words of the supporting sentence
    X = np.concatenate([Hw, E])
    mu = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    Zw, Zc = (Hw[sel] - mu) @ Vt[:2].T, (E - mu) @ Vt[:2].T
    am = cw[:, sel]                                                              # claim token x word of the sentence
    flag = q >= 0.5
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9))
    xlo, xhi = min(Zw[:, 0].min(), Zc[:, 0].min()) - 6, max(Zw[:, 0].max(), Zc[:, 0].max()) + 11
    ylo, yhi = min(Zw[:, 1].min(), Zc[:, 1].min()) - 5, max(Zw[:, 1].max(), Zc[:, 1].max()) + 6
    for k, ax in enumerate(axes):
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        clean_axes(ax)
        ax.set_xlabel("principal direction 1 (%.0f%% of the variance)" % (100 * var[0]))
        ax.set_ylabel("principal direction 2 (%.0f%%)" % (100 * var[1]) if k == 0 else "")
        ax.set_title(("(a) Tokens as vectors (last encoder layer, PCA)", "(b) Attention arrows and non-support probability")[k], fontsize=8.5, pad=6)
        ax.scatter(Zw[:, 0], Zw[:, 1], s=34, c=BLUE, edgecolors="white", linewidths=0.8, zorder=3)
        if k == 1:
            for j in range(len(tokens)):
                for i in np.argsort(-am[j])[:3]:
                    if am[j, i] >= 0.012:
                        ax.annotate("", Zc[j], Zw[i], arrowprops=dict(arrowstyle="-|>", color="#4a4a4a", alpha=0.9, lw=0.4 + 110 * am[j, i],
                                                                        shrinkA=2, shrinkB=7, mutation_scale=5 + 50 * am[j, i], zorder=2))
        ax.scatter(Zc[~flag, 0], Zc[~flag, 1], s=64, c=ORANGE, edgecolors="white", linewidths=0.9, marker="s", zorder=4)
        ax.scatter(Zc[flag, 0], Zc[flag, 1], s=78, c=ORANGE, edgecolors=INK, linewidths=1.5, marker="s", zorder=5)
        texts, xy = [], []
        for i, w in enumerate(sel):
            texts.append(str(words[w]))
            xy.append(Zw[i])
        for j, t in enumerate(tokens):
            texts.append(("%s  %.2f" % (t, q[j])) if k == 1 else str(t))
            xy.append(Zc[j])
        pos = place_labels(ax, np.array(xy), texts, 6.3)
        for (x0_, y0_), (x1_, y1_), t_, i in zip(xy, pos, texts, range(len(texts))):
            ev_word = i < len(sel)
            far = np.hypot((x1_ - x0_) / (xhi - xlo), (y1_ - y0_) / (yhi - ylo)) > 0.035
            ax.annotate(t_, (x0_, y0_), xytext=(x1_, y1_), fontsize=6.2 if ev_word else (7.6 if k == 0 else 7.0), color=INK2 if ev_word else INK,
                        fontweight="normal" if ev_word else "bold", ha="center", va="center", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=RULE, lw=0.45, shrinkA=0, shrinkB=2) if far else None)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=BLUE, markeredgecolor="white", markersize=5, label="word of the evidence sentence"),
               Line2D([], [], marker="s", ls="", markerfacecolor=ORANGE, markeredgecolor="white", markersize=6, label="token of the subclaim"),
               Line2D([], [], marker="s", ls="", markerfacecolor=ORANGE, markeredgecolor=INK, markeredgewidth=1.5, markersize=6.5,
                      label="token that lacks support (non-support $\\geq$ 0.5)"),
               Line2D([], [], color="#4a4a4a", lw=1.4, label="attention of the token for that word (width $\\propto$ share)"),
               Line2D([], [], ls="", label="number next to a token: its non-support probability")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, handlelength=1.6, columnspacing=2.0, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(pad=0.6, rect=(0, 0.1, 1, 1))
    save(fig, "fig_token")
    return {"flagged": [str(t) for t in tokens[flag]], "non-support": dict((str(t), round(float(v), 3)) for t, v in zip(tokens, q)),
            "attention to the supporting sentence (share of each token's attention)": dict((str(t), round(float(v), 3)) for t, v in zip(tokens, am.sum(1)))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all", choices=["synthetic", "cahot", "token", "all"])
    a = ap.parse_args()
    if a.what in ("synthetic", "all"):
        print("synthetic:", json.dumps(fig_synthetic()))
    if a.what in ("cahot", "all"):
        print("cahot:", json.dumps(fig_cahot()))
    if a.what in ("token", "all"):
        print("token:", json.dumps(fig_token()))
