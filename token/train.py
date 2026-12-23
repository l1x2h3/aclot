#!/usr/bin/env python3
"""Train claim-level and token-level support models on WiCE (same encoder, evidence, steps and seed).

Every model reads  [CLS] evidence [SEP] claim [SEP]  with the evidence concatenated as one premise
("retrieve top-k, concatenate, classify").  ../pivot compares this with max-pooling over evidence
subsets: no significant difference without partially supported subclaims in training, a small and
inconsistent gain for max-pooling with them (../pivot/build/withP_summary.json).

  claim-nli      pre-trained 3-way NLI head, BCE on the entailment logit (SUPPORTED vs rest);
                 partially supported subclaims are left out            (= ../pivot's "concat" arm)
  claim-nli+P    same, partially supported subclaims added as negatives
  claim-fresh    new scalar head, BCE, partially supported as negatives
  claim-3way     new 3-way head (SUPPORTED / PARTIALLY / NOT), cross-entropy
  token          token-level support head: BCE per claim token on the labels described in data.py, plus
                 a claim-level BCE on the soft-minimum of the token support probabilities
                 (--sub-agg hard | product: minimum, or product of the supports, instead)
  --train-pools bm25: every subclaim is trained on its BM25 pool (default "mixed": the gold-containing pool for
                 supported and partially supported subclaims); the run name gets the suffix _bm25
  --token-loss ot | bce+ot: the per-token BCE is replaced by, or combined with, the cost of transporting the
                 predicted non-support masses onto the highlights (see transport_losses, a linear programme per
                 subclaim; the cost is per token, like the BCE; without highlights the balanced form falls back to
                 the BCE); --ot-cost, --ot-balanced, --ot-tau
                 --n-tokens all : not_supported subclaims supervise every token as non-supported
                 --n-tokens none: they only enter through the claim-level loss
  joint          both heads on one encoder: the 3-way claim head (SUPPORTED / PARTIALLY / NOT) and the
                 token head with --n-tokens none labels (supported and annotated partially supported only)
                 plus the claim-level BCE on the soft-minimum for every subclaim

After every epoch, dev and test subclaims are scored under the BM25 premise (R) and the oracle premise
(O); outputs are cached in build/<name>_ep<e>.npz and epochs are selected on dev by evaluate.py.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python train.py --model token [--n-tokens all] [--seed 0] [--lr 8e-6]
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import build_examples, premise_eval, premise_train  # noqa: E402

BUILD = os.path.join(HERE, "build")
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT
BASE = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"
MAX_LEN = 384
KIND = {"claim-nli": "claim", "claim-nli+P": "claim", "claim-fresh": "claim", "claim-3way": "claim", "token": "token",
        "joint": "joint"}


def transport_losses(qs, hs, Cs, tau, balanced, kind):
    """Exact cost of moving the predicted non-support masses onto the highlights, per subclaim and per token.
    qs[r] and hs[r] are the masses and the highlights of subclaim r (length T_r), Cs[r] its T_r x T_r cost c(i, j) of
    moving mass from token i to token j (kind: 01, pos or emb).

    Unbalanced (default): predicted mass is either moved onto a highlight at the cost c(i, j) or discarded at the
    price tau, and a highlight that receives no mass is served at the price tau: the transport problem between the
    measures a = [q, sum(h)] and b = [h, sum(q)] with the costs C_ij = c(i, j), C_i,n+1 = C_n+1,j = tau and
    C_n+1,n+1 = 0 (the two rejection bins exchange their rest for free).  Defined for every subclaim, also without
    highlights, and piecewise linear in q.
    Balanced: the measures are normalised to sum to one and there are no bins, as in the formulation of the figure
    (needs highlights).
    The cost is divided by the number of tokens, like the BCE, and returned with its first derivative: the dual
    potentials of the programme (scipy/HiGHS), or the closed form for the 0/1 cost, which for tau <= 1/2 is
    tau * ||q - h||_1 (discarding mass and serving a highlight through the bins costs 2 tau = 1, never less than
    moving it to another token)."""
    import numpy as np
    import torch
    from scipy.optimize import linprog
    if not hasattr(transport_losses, "fn"):           # the autograd wrapper is created once
        class TransportValues(torch.autograd.Function):
            """the values of the transport problems, with their derivatives with respect to the masses (the
            programmes are solved outside of the autograd graph)"""

            @staticmethod
            def forward(ctx, masses, values, derivs):
                ctx.save_for_backward(derivs)
                return values

            @staticmethod
            def backward(ctx, grad_out):
                (derivs,) = ctx.saved_tensors
                return derivs * grad_out[:, None], None, None
        transport_losses.fn = TransportValues
    B, L = len(qs), max(q.shape[0] for q in qs)
    masses = qs[0].new_zeros(B, L, dtype=torch.float64)
    for r, q in enumerate(qs):
        masses[r, :q.shape[0]] = q.double()
    Qc = masses.detach().cpu().numpy()
    values, derivs = np.zeros(B), np.zeros((B, L))
    for r, (h, C) in enumerate(zip(hs, Cs)):
        n = qs[r].shape[0]
        q, h, C = Qc[r, :n], h.detach().double().cpu().numpy(), C.detach().double().cpu().numpy()
        if balanced:
            Q = max(q.sum(), 1e-30)
            a, b, M = q / Q, h / h.sum(), C
        elif h.sum() == 0:                             # no highlight: every mass is discarded, no programme needed
            values[r] = tau * q.sum() / n
            derivs[r, :n] = tau / n
            continue
        elif kind == "01" and tau <= 0.5:
            values[r] = tau * np.abs(q - h).sum() / n
            derivs[r, :n] = tau * np.sign(q - h) / n
            continue
        else:
            a, b = np.concatenate([q, [h.sum()]]), np.concatenate([h, [q.sum()]])
            M = np.full((n + 1, n + 1), tau)
            M[:n, :n], M[n, n] = C, 0.0
        N = len(a)
        cell = np.arange(N * N)
        A_eq = np.zeros((2 * N, N * N))
        A_eq[cell // N, cell], A_eq[N + cell % N, cell] = 1, 1           # row sums, then column sums
        # the default feasibility tolerance (1e-7) makes HiGHS call problems with masses of 1e-8 infeasible
        opts = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
        b_eq = np.concatenate([a, b])
        res = linprog(M.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs", options=opts)
        if res.status != 0:
            if not (np.all(np.isfinite(b_eq)) and np.all(np.isfinite(M))):
                values[r] = np.nan                      # a non-finite loss: the training loop skips the step
                continue
            res = linprog(M.ravel(), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs", options=dict(opts, presolve=False))
        if res.status != 0:
            raise RuntimeError("transport problem not solved: " + res.message)
        fa, fb = res.eqlin.marginals[:N], res.eqlin.marginals[N:]         # d cost / d a_i, d cost / d b_j
        derivs[r, :n] = ((fa[:n] - (fa[:n] * a[:n]).sum()) / Q if balanced else fa[:n] + fb[n]) / n
        values[r] = res.fun / n
    dev = qs[0].device
    out = transport_losses.fn.apply(masses, torch.tensor(values, dtype=torch.float64, device=dev),
                              torch.tensor(derivs, dtype=torch.float64, device=dev))
    return out.to(qs[0].dtype)


def token_costs(kind, e):
    """cost of moving non-support mass between n tokens (kind: 01, pos or emb); e: (n, d) their summed encoder states"""
    import torch
    n = e.shape[0]
    if kind == "01":
        return 1.0 - torch.eye(n, device=e.device)
    if kind == "pos":
        idx = torch.arange(n, device=e.device, dtype=torch.float32)
        return (idx[:, None] - idx[None, :]).abs() / n
    u = e.detach()
    u = u / u.norm(dim=1, keepdim=True).clamp(min=1e-6)
    return (1.0 - u @ u.T).clamp(min=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(KIND))
    ap.add_argument("--n-tokens", default="all", choices=["all", "none"])
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.1, help="temperature of the soft-minimum claim score")
    ap.add_argument("--sub-agg", default="softmin", choices=["softmin", "hard", "product"],
                    help="how the subclaim-level losses aggregate the token supports: soft-minimum (temperature tau), "
                         "hard minimum, or product (the probability that every token is supported under independence)")
    ap.add_argument("--lambda-token", type=float, default=1.0)
    ap.add_argument("--lambda-min", type=float, default=1.0,
                    help="weight of the subclaim-level BCE on the soft-minimum of the token supports (0 = token head trained by token labels only)")
    ap.add_argument("--lambda-claim", type=float, default=0.0,
                    help=">0: one original claim per batch and a BCE on the soft-minimum over the tokens of all its subclaims")
    ap.add_argument("--train-pools", default="mixed", choices=["mixed", "bm25"],
                    help="evidence used in training: mixed = the gold-containing pool for supported and partially supported "
                         "subclaims and the BM25 pool otherwise (default); bm25 = the BM25 pool for every subclaim")
    ap.add_argument("--token-loss", default="bce", choices=["bce", "ot", "bce+ot"],
                    help="token-level loss on annotated subclaims: the per-token BCE (the likelihood of the highlights), the "
                         "cost of transporting the predicted non-support masses onto the highlights, or both")
    ap.add_argument("--ot-cost", default="pos", choices=["01", "pos", "emb"],
                    help="cost of moving non-support mass from token i to token j: 1 (0 on the diagonal), |i-j|/T, or "
                         "1 - cosine of the tokens' encoder states")
    ap.add_argument("--ot-balanced", action="store_true",
                    help="normalise both measures to probability distributions, as in the transport formulation without "
                         "rejection (only subclaims with highlights); default: unnormalised masses and a rejection bin")
    ap.add_argument("--ot-tau", type=float, default=0.5, help="price of predicted mass without a highlight, and of a highlight without mass")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (needed for the large encoder)")
    ap.add_argument("--save", action="store_true", help="save the weights of every epoch under $ACLOT_ROOT/models/tok")
    ap.add_argument("--tag", default="", help="extra tag for the output name (e.g. lr sweep)")
    ap.add_argument("--base", default=BASE, help="encoder checkpoint (NLI-tuned DeBERTa-v3 base or large)")
    a = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.set_num_threads(8)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    items, stats = build_examples()
    print("token annotations:", stats, flush=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    cls_id, sep_id = tok.cls_token_id, tok.sep_token_id

    # ---- tokenise and align once: claim sub-words -> claim tokens; premise ids for every use
    for it in items:
        enc = tok(it["claim"], add_special_tokens=False, return_offsets_mapping=True)
        it["claim_ids"] = enc["input_ids"]
        owners = []
        for s, e in enc["offset_mapping"]:
            best, ov = -1, 0
            for k, (ts, te) in enumerate(zip(it["tok_start"], it["tok_end"])):
                o = min(e, te) - max(s, ts)
                if o > ov:
                    best, ov = k, o
            owners.append(best)
        it["owners"] = owners                                   # -1 where a sub-word overlaps no claim token
        it["ntok"] = len(it["tokens"])
    prem = {}
    for it in items:
        if it["split"] == "train":
            prem[(it["id"], "train")] = tok(premise_train(it) if a.train_pools == "mixed" else premise_eval(it, "R"),
                                             add_special_tokens=False)["input_ids"]
        else:
            for protocol in ("R", "O"):
                prem[(it["id"], protocol)] = tok(premise_eval(it, protocol), add_special_tokens=False)["input_ids"]

    def sequence(it, key):
        c = it["claim_ids"]
        p = prem[(it["id"], key)][: max(0, MAX_LEN - 3 - len(c))]     # the claim is never truncated
        return [cls_id] + p + [sep_id] + c + [sep_id], len(p) + 2

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if a.model.startswith("claim-nli"):
                self.enc = AutoModelForSequenceClassification.from_pretrained(a.base)
            else:
                self.enc = AutoModel.from_pretrained(a.base)
                d = self.enc.config.hidden_size
                if kind == "joint":
                    self.head3 = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(d, 3))
                    self.headtok = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(d, 1))
                else:
                    self.head = torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(d, 3 if a.model == "claim-3way" else 1))

        def forward(self, ids, att):
            """NLI models: class logits.  Others: the [CLS] state through the head (joint: the 3-way logits)."""
            out = self.enc(input_ids=ids, attention_mask=att)
            if a.model.startswith("claim-nli"):
                return out.logits.float()
            h = out.last_hidden_state
            self.hidden = h                                       # kept for the transport cost between tokens
            if kind == "token":                                   # one logit per position
                return self.head(h).float()
            return (self.head3 if kind == "joint" else self.head)(h[:, 0]).float()

        def token_logits(self, ids, att, rows, cols):
            h = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
            self.hidden = h
            head = self.headtok if kind == "joint" else self.head
            return head(h)[rows, cols, 0].float()

    kind = KIND[a.model]
    net = Net().cuda()
    net.train()
    if a.grad_ckpt:
        net.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    use_n_tokens = a.n_tokens == "all"
    if kind == "joint":
        use_n_tokens = False                                             # the token head of the joint model never sees all-ones labels
    train = [it for it in items if it["split"] == "train" and (it["label"] != 1 or a.model != "claim-nli")]
    evals = [it for it in items if it["split"] != "train"]
    ot_tag = "" if a.token_loss == "bce" else "_ot" + a.ot_cost + ("b" if a.ot_balanced else "") + ("x" if a.token_loss == "bce+ot" else "")
    pool_tag = "" if a.train_pools == "mixed" else "_bm25"
    name = f"{a.model}_nt{a.n_tokens}_s{a.seed}{a.tag}{ot_tag}" + ("" if a.base == BASE else "_large") + pool_tag
    assert a.token_loss == "bce" or kind in ("token", "joint")
    print(f"[{name}] training subclaims {len(train)} (supported {sum(it['label'] == 2 for it in train)}, partially "
          f"{sum(it['label'] == 1 for it in train)}, not_supported {sum(it['label'] == 0 for it in train)}); with token "
          f"labels {sum(it['toklab'] is not None and (it['label'] != 0 or use_n_tokens) for it in train)}; eval {len(evals)}", flush=True)

    def collate(batch, key):
        seqs = [sequence(it, key)[0] for it in batch]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(len(seqs), L, dtype=torch.long)
        att = torch.zeros(len(seqs), L, dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s)
            att[r, : len(s)] = 1
        # index of the first claim sub-word in each row: [CLS] premise [SEP] claim
        return ids.cuda(), att.cuda(), [len(s) - len(it["claim_ids"]) - 1 for s, it in zip(seqs, batch)]

    def token_tensors(out, batch, starts, ids=None, att=None):
        """Mean sub-word logit of every claim token, for the whole batch (flat over examples).
        `out` is either the token head's output (token model) or a tuple (ids, attention) for a second pass (joint)."""
        rows, cols, owner, ntok = [], [], [], []
        for r, it in enumerate(batch):
            keep = [k for k, o in enumerate(it["owners"]) if o >= 0]
            rows += [r] * len(keep)
            cols += [starts[r] + k for k in keep]
            owner += [it["owners"][k] for k in keep]
            ntok.append(it["ntok"])
        base = np.cumsum([0] + ntok[:-1])
        own = torch.tensor([base[r] + o for r, o in zip(rows, owner)], device="cuda")
        if kind == "joint":
            with autocast:
                sub = net.token_logits(ids, att, torch.tensor(rows, device="cuda"), torch.tensor(cols, device="cuda"))
        else:
            sub = out[torch.tensor(rows, device="cuda"), torch.tensor(cols, device="cuda"), 0]
        z = torch.zeros(sum(ntok), device="cuda").index_add(0, own, sub)
        cnt = torch.zeros(sum(ntok), device="cuda").index_add(0, own, torch.ones_like(sub))
        sub_h = net.hidden[torch.tensor(rows, device="cuda"), torch.tensor(cols, device="cuda")]   # states of the same pass
        emb = torch.zeros(sum(ntok), sub_h.shape[1], device="cuda").index_add(0, own, sub_h.float())
        return z, cnt.clamp(min=1.0), base, ntok, emb

    def sub_support(pr):
        """support of a subclaim as a function of the supports of its tokens (used by the subclaim-level losses).
        softmin: -tau log mean exp(-p/tau), written with the minimum factored out so that it is stable for small tau."""
        if a.sub_agg == "hard":
            return pr.min()
        if a.sub_agg == "product":
            return pr.log().sum().exp()
        m = pr.min()
        return m - a.tau * torch.log(torch.mean(torch.exp(-(pr - m) / a.tau)))

    def loss_fn(batch):
        ids, att, starts = collate(batch, "train")
        y = torch.tensor([float(it["label"] == 2) for it in batch], device="cuda")
        with autocast:
            out = net(ids, att)
        if kind == "claim":
            if a.model == "claim-3way":
                target = torch.tensor([2 - it["label"] for it in batch], device="cuda")      # class 0 = SUPPORTED
                return torch.nn.functional.cross_entropy(out, target)
            logit = out[:, 0] if a.model.startswith("claim-nli") else out[:, 0, 0]
            return torch.nn.functional.binary_cross_entropy_with_logits(logit, y)
        if kind == "joint":
            target = torch.tensor([2 - it["label"] for it in batch], device="cuda")      # class 0 = SUPPORTED
            loss_claim = torch.nn.functional.cross_entropy(out, target)
        z, cnt, base, ntok, emb = token_tensors(None if kind == "joint" else out, batch, starts, ids, att)
        p = torch.sigmoid(-z / cnt)                                   # support probability = 1 - P(non-supported)
        scores = []
        for r in range(len(batch)):
            pr = p[base[r]: base[r] + ntok[r]]
            scores.append(sub_support(pr))
        s = torch.stack(scores).clamp(1e-6, 1 - 1e-6)
        loss = a.lambda_min * torch.nn.functional.binary_cross_entropy_with_logits(torch.log(s) - torch.log1p(-s), y)
        tl, ot_rows = [], []
        for r, it in enumerate(batch):
            lab = it["toklab"]
            if lab is not None and (it["label"] != 0 or use_n_tokens):
                m = cnt[base[r]: base[r] + ntok[r]] > 0
                zz = z[base[r]: base[r] + ntok[r]][m]
                tgt = torch.tensor(lab, device="cuda")[m]
                tl.append(torch.nn.functional.binary_cross_entropy_with_logits(zz, tgt))
                if a.token_loss != "bce" and (not a.ot_balanced or tgt.sum() > 0):   # the balanced form needs highlights
                    ot_rows.append((len(tl) - 1, zz, tgt, emb[base[r]: base[r] + ntok[r]][m]))
        if ot_rows:
            ots = transport_losses([torch.sigmoid(zz) for _, zz, _, _ in ot_rows], [tgt for _, _, tgt, _ in ot_rows],
                                   [token_costs(a.ot_cost, e) for _, _, _, e in ot_rows], a.ot_tau, a.ot_balanced, a.ot_cost)
            for (i, *_), ot in zip(ot_rows, ots):      # the transport loss replaces the BCE, or is added to it
                tl[i] = ot if a.token_loss == "ot" else tl[i] + ot
        if tl:
            loss = loss + a.lambda_token * torch.stack(tl).mean()
        if a.lambda_claim > 0:                                 # the whole batch is one original claim here
            sp = sub_support(p).clamp(1e-6, 1 - 1e-6)
            y_par = torch.tensor([float(all(it["label"] == 2 for it in batch))], device="cuda")
            loss = loss + a.lambda_claim * torch.nn.functional.binary_cross_entropy_with_logits(
                (torch.log(sp) - torch.log1p(-sp)).unsqueeze(0), y_par)
        return loss + loss_claim if kind == "joint" else loss

    @torch.no_grad()
    def evaluate(epoch):
        net.eval()
        for protocol in ("R", "O"):
            claim, cls3, tokp, offs = [], [], [], [0]
            for b0 in range(0, len(evals), 64):
                batch = evals[b0:b0 + 64]
                ids, att, starts = collate(batch, protocol)
                with autocast:
                    out = net(ids, att)                              # claim logits (joint: 3-way logits)
                    if kind != "claim":
                        rows, cols = [], []
                        for r, it in enumerate(batch):
                            keep = [k for k, o in enumerate(it["owners"]) if o >= 0]
                            rows += [r] * len(keep)
                            cols += [starts[r] + k for k in keep]
                        rt, ct = torch.tensor(rows, device="cuda"), torch.tensor(cols, device="cuda")
                        sub = net.token_logits(ids, att, rt, ct) if kind == "joint" else out[rt, ct, 0]
                out = out.float().cpu()
                if kind == "claim":
                    claim.append(out[:, 0].numpy())
                    if a.model == "claim-3way":
                        cls3.append(out.numpy())
                else:
                    if kind == "joint":
                        cls3.append(out.numpy())
                    sub = sub.float().cpu().numpy()
                    j = 0
                    for r, it in enumerate(batch):
                        acc, cnt_ = np.zeros(it["ntok"]), np.zeros(it["ntok"])
                        for o in it["owners"]:
                            if o >= 0:
                                acc[o] += float(sub[j])
                                cnt_[o] += 1
                                j += 1
                        tokp.append(1 / (1 + np.exp(acc / np.maximum(cnt_, 1))))   # support probability per claim token
                        offs.append(offs[-1] + it["ntok"])
            np.savez_compressed(os.path.join(BUILD, f"{name}_ep{epoch}_{protocol}.npz"),
                                index=np.array([it["i"] for it in evals]),
                                claim_logit=np.concatenate(claim) if claim else np.zeros(len(evals)),
                                class_logits=np.concatenate(cls3) if cls3 else np.zeros((0, 3)),
                                tokprob=np.concatenate(tokp) if tokp else np.zeros(0),
                                tokoff=np.array(offs), label=np.array([it["label"] for it in evals]))
        net.train()
        if a.save:
            out_dir = os.path.join(ACLOT + "/models/tok", f"{name}_ep{epoch}")
            net.enc.save_pretrained(out_dir)                         # encoder (+ pre-trained NLI head if any)
            if hasattr(net, "head"):
                torch.save(net.head.state_dict(), os.path.join(out_dir, "head.pt"))
            if hasattr(net, "head3"):
                torch.save({"head3": net.head3.state_dict(), "headtok": net.headtok.state_dict()}, os.path.join(out_dir, "head.pt"))

    if a.lambda_claim > 0 and kind != "claim":                 # batches = all subclaims of one original claim
        by_parent = {}
        for it in train:
            by_parent.setdefault(it["id"].rsplit("-", 1)[0], []).append(it)
        n_batches = len(by_parent)
    else:
        n_batches = math.ceil(len(train) / a.batch)
    total_steps = a.epochs * n_batches
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    step, skipped, ema, t0 = 0, 0, None, time.time()
    order = list(range(len(train)))
    for epoch in range(1, a.epochs + 1):
        random.Random(a.seed * 100 + epoch).shuffle(order)
        if a.lambda_claim > 0 and kind != "claim":
            shuffled = [train[j] for j in order]
            epoch_batches, seen = [], set()
            for it in shuffled:                                 # keep each original claim's subclaims together
                key = it["id"].rsplit("-", 1)[0]
                if key not in seen:
                    seen.add(key)
                    epoch_batches.append([x for x in shuffled if x["id"].rsplit("-", 1)[0] == key])
        else:
            epoch_batches = [[train[j] for j in order[b0:b0 + a.batch]] for b0 in range(0, len(order), a.batch)]
        for batch in epoch_batches:
            loss = loss_fn(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if bool(torch.isfinite(loss)) and bool(torch.isfinite(g)):      # bf16 blow-ups: drop the step
                opt.step()
                ema = float(loss) if ema is None else 0.98 * ema + 0.02 * float(loss)
            else:
                skipped += 1
                if skipped <= 3:
                    print(f"[{name}] WARNING non-finite loss/grad at step {step + 1}, update skipped", flush=True)
            sch.step()
            step += 1
            if step % 100 == 0:
                print(f"[{name}] step {step}/{total_steps} epoch {epoch} loss(ema) {ema:.4f} {(time.time()-t0)/step:.3f}s/step "
                      f"mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        evaluate(epoch)
        print(f"[{name}] epoch {epoch} evaluated ({(time.time()-t0)/60:.1f} min)", flush=True)
        if a.max_steps:
            break
    print(f"[{name}] DONE in {(time.time()-t0)/60:.1f} min; skipped non-finite steps {skipped}", flush=True)


if __name__ == "__main__":
    main()
