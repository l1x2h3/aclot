#!/usr/bin/env python3
"""End-to-end test of the pivot's central method claim (target.md lines 1043-1085).

Does training the NLI scorer *through the candidate pool* (claim-level loss on max_S z(c,S)) beat
ordinary per-candidate fine-tuning?  Same base model as the whole pilot, same training claims, same
candidate batches in the same order, same seed and number of steps -- only the loss differs:

  cand-CE    per-candidate cross-entropy.  A candidate containing a gold evidence set is ENTAIL,
             every other candidate is NEUTRAL (the usual weak supervision from evidence annotations).
  pool-max   claim-level binary cross-entropy on max_S logit_entail(c, S)  (the proposal's L_neg+L_pos).
  pool+CE    pool-max + cross-entropy restricted to verified candidates (gold-containing candidates
             of supported claims; all candidates of not_supported claims).
  CE-verified  cross-entropy on those verified candidates only (a clean-label per-candidate baseline).

--concat turns the pool into one candidate (all sentences concatenated) and uses the pool-max loss on it:
the usual "retrieve top-k, concatenate, classify the claim" baseline with the same model and budget.

Training claims: WiCE train subclaims labelled supported (oracle candidate pool, so that verified
positives exist) or not_supported (BM25 pool); partially_supported claims are left out.
Candidates: every subset of <= 3 sentences of the pool (98 per pool of 8).
After each epoch, dev and test candidates are scored and cached; the epoch is chosen on dev only by
day2_finetune_eval.py.  Nothing here reads test labels.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python day2_finetune.py --arm pool-max [--epochs 2] [--lr 6e-6] [--max-steps N]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODEL, BUILD, evidence_texts, load_all  # noqa: E402
from nli_scores import subsets_of_pool  # noqa: E402
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT

R = 3
MAX_LEN = 320


CONCAT = False   # True: one candidate per claim = the whole pool concatenated (retrieve-then-predict baseline)
WITH_PARTIAL = False   # True: partially supported subclaims are training negatives (as in ../token); the default
                       # (off) is the setting of the second-round experiments, which left them out


def cand_subsets(pool):
    return [tuple(range(len(pool)))] if CONCAT else [s for s in subsets_of_pool(pool) if len(s) <= R]


def training_items(exs, texts):
    items = []
    for ex in exs:
        if ex["split"] != "train" or ex["label"] not in ((0, 1, 2) if WITH_PARTIAL else (0, 2)):
            continue
        claim, ev = texts[ex["id"]]
        tag = "O" if (ex["label"] in (1, 2) and "O" in ex["pools"]) else "R"
        pool = sorted(ex["pools"][tag]) if CONCAT else ex["pools"][tag]
        subs = cand_subsets(pool)
        gids, gold = ex["gids"][tag], [set(g) for g in ex["gold_gids"]]
        verified = [ex["label"] == 2 and any(g <= {gids[i] for i in s} for g in gold) for s in subs]
        items.append({"premises": [" ".join(ev[pool[i]] for i in s) for s in subs], "claim": claim,
                      "y": float(ex["label"] == 2), "verified": verified})
    return items


def eval_items(exs, texts):
    """(example index, tag, subset position) for every dev/test candidate, with its texts."""
    rows, prem, hyp = [], [], []
    for ex in exs:
        if ex["split"] == "train":
            continue
        claim, ev = texts[ex["id"]]
        for tag, pool_ in ex["pools"].items():
            pool = sorted(pool_) if CONCAT else pool_
            subs = cand_subsets(pool)
            for k, s in enumerate(subs):
                rows.append((ex["i"], 0 if tag == "R" else 1, k))
                prem.append(" ".join(ev[pool[i]] for i in s))
                hyp.append(claim)
    return rows, prem, hyp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["cand-CE", "pool-max", "pool+CE", "CE-verified"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after N optimisation steps")
    ap.add_argument("--limit-eval", type=int, default=0, help="smoke test: score only the first N eval candidates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concat", action="store_true",
                    help="retrieve-then-predict baseline: the whole candidate pool concatenated is the single candidate")
    ap.add_argument("--with-partial", action="store_true",
                    help="train with partially supported subclaims as negatives (label: not supported)")
    a = ap.parse_args()
    globals()["CONCAT"] = a.concat
    globals()["WITH_PARTIAL"] = a.with_partial

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.set_num_threads(8)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    exs = load_all()
    texts = evidence_texts()
    items = training_items(exs, texts)
    rows, prem, hyp = eval_items(exs, texts)
    n_seq = sum(len(it["premises"]) for it in items)
    print(f"[{a.arm}] training claims {len(items)} ({int(sum(it['y'] for it in items))} supported), "
          f"{n_seq:,} candidate sequences per epoch; eval candidates {len(rows):,}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).cuda()
    # one claim = one batch of ~98 sequences: store only layer-boundary activations and recompute the rest
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    steps_per_epoch = len(items)
    total_steps = a.epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    order = list(range(len(items)))
    name = (f"ft_{a.arm.replace('+', 'plus') if not a.concat else 'concat'}" + ("" if a.seed == 0 else f"_s{a.seed}")
            + ("" if a.lr == 6e-6 else f"_lr{a.lr * 1e6:g}") + ("_withP" if a.with_partial else ""))

    def score(premises, hypotheses):
        model.eval()
        enc = tok(premises, hypotheses, truncation="only_first", max_length=MAX_LEN, return_attention_mask=False,
                  return_length=True)
        lengths = np.array(enc["length"])
        order_ = np.argsort(lengths, kind="stable")
        probs = np.zeros((len(premises), 3), dtype=np.float32)
        done = 0
        with torch.no_grad(), autocast:
            while done < len(order_):
                idx = order_[done:done + 64]
                b = tok([premises[i] for i in idx], [hypotheses[i] for i in idx], return_tensors="pt", padding=True,
                        truncation="only_first", max_length=MAX_LEN).to("cuda")
                probs[idx] = model(**b).logits.float().softmax(-1).cpu().numpy()
                done += len(idx)
        model.train()
        return probs

    def evaluate(tag):
        t0 = time.time()
        n = len(rows) if not a.limit_eval else a.limit_eval
        p = score(prem[:n], hyp[:n])
        np.savez_compressed(os.path.join(BUILD, f"{name}_{tag}.npz"), probs=p, ex_idx=np.array([r[0] for r in rows[:n]]),
                            tag=np.array([r[1] for r in rows[:n]]), k=np.array([r[2] for r in rows[:n]]))
        print(f"[{a.arm}] {tag}: scored {n:,} eval candidates in {time.time()-t0:.0f}s", flush=True)

    step, t0, ema, skipped = 0, time.time(), None, 0
    model.train()
    for epoch in range(1, a.epochs + 1):
        random.Random(a.seed * 100 + epoch).shuffle(order)
        for oi in order:
            it = items[oi]
            n = len(it["premises"])
            b = tok(it["premises"], [it["claim"]] * n, return_tensors="pt", padding=True, truncation="only_first",
                    max_length=MAX_LEN).to("cuda")
            verified = torch.tensor(it["verified"], device="cuda")
            y = torch.tensor([it["y"]], device="cuda")
            with autocast:
                logits = model(**b).logits.float()
            if a.arm == "cand-CE":
                labels = torch.where(verified, 0, 1)                  # 0 entail, 1 neutral
                loss = torch.nn.functional.cross_entropy(logits, labels)
            elif a.arm == "CE-verified":
                # clean-label baseline: cross-entropy only where the evidence annotation fixes the label
                sup = verified | (y == 0)
                labels = torch.where(verified, 0, 1)
                loss = torch.nn.functional.cross_entropy(logits[sup], labels[sup])
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[:, 0].max().unsqueeze(0), y)
                if a.arm == "pool+CE":
                    # verified supervision: gold-containing candidates of supported claims, and every
                    # candidate of not_supported claims (a boolean mask that is never empty)
                    sup = verified | (y == 0)
                    labels = torch.where(verified, 0, 1)
                    loss = loss + torch.nn.functional.cross_entropy(logits[sup], labels[sup])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            finite = bool(torch.isfinite(loss) and torch.isfinite(gnorm))
            if not finite:
                # rare numerical blow-ups of DeBERTa-v3 under bf16: drop the step, keep schedules aligned
                skipped += 1
                if skipped <= 5:
                    print(f"[{a.arm}] WARNING step {step + 1}: non-finite loss/grad (loss {float(loss):.3g}, "
                          f"grad-norm {float(gnorm):.3g}, claim y={it['y']}, {n} candidates) -> update skipped", flush=True)
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
                ema = float(loss) if ema is None else 0.98 * ema + 0.02 * float(loss)
            sch.step()
            step += 1
            if step % 100 == 0:
                print(f"[{a.arm}] step {step}/{total_steps}  epoch {epoch}  loss(ema) {ema:.4f}  "
                      f"{(time.time()-t0)/step:.3f}s/step  mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            if a.max_steps and step >= a.max_steps * epoch:
                break
        evaluate(f"ep{epoch}")
        model.save_pretrained(os.path.join(ACLOT + "/models", f"{name}_ep{epoch}"))   # weights stay on the data volume
        if a.max_steps:
            break
    print(f"[{a.arm}] DONE in {(time.time()-t0)/60:.1f} min; skipped non-finite steps: {skipped}", flush=True)


if __name__ == "__main__":
    main()
