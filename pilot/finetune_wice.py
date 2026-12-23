#!/usr/bin/env python3
"""Fine-tune the frozen NLI checkpoint on the WiCE subclaim training split: a verifier trained in domain (paper 2,
2026-12-13), to ask whether the findings hold for a verifier that is not zero-shot.

Two premises per training subclaim, in the form the pipeline uses at test time (one to four sentences of the
article, in article order), from the top sentences of the article by BM25, k drawn from 1 to 4 for each copy:
  supported -> entailment, partially supported -> neutral, not supported -> contradiction.
The recipe `retrieval` (the one of the paper) uses the subclaim labels and the article only, no evidence annotation.
The recipe `annotated` gives the supported subclaims their smallest annotated evidence set (and a second copy with
one random other sentence inserted): a verifier trained on the evidence annotations themselves.
The classes keep the checkpoint's label order, so that column 0 stays the entailment probability.  Dev is not used for
early stopping (the pipeline tunes tau, eps and the threshold on it); seed 0, learning rate 1e-5, 3 epochs.

Usage: CUDA_VISIBLE_DEVICES=0 python finetune_wice.py   ->  $ACLOT_ROOT/models/ft_wice_subclaim  (and build/finetune_wice.json)
"""
import collections
import json
import os
import sys
import time

import numpy as np

ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nli_scores import DATA, MODEL, bm25_rank  # noqa: E402

OUT = ACLOT + "/models/ft_wice_subclaim"
LABEL = {"supported": 0, "partially_supported": 1, "not_supported": 2}     # entailment, neutral, contradiction
SEED, EPOCHS, LR, BS, MAX_LEN = 0, 3, 1e-5, 16, 320


def examples(seed, recipe):
    import random
    rng = random.Random(seed)
    rows = [json.loads(l) for l in open(os.path.join(DATA, "train.jsonl"), encoding="utf-8")]
    out = []
    for r in rows:
        ranked = bm25_rank(r["claim"], r["evidence"])
        if recipe == "retrieval":
            for _ in range(2):
                k = rng.randint(1, 4)
                out.append(([r["evidence"][i] for i in sorted(ranked[:k])], r["claim"], LABEL[r["label"]]))
            continue
        if r["label"] == "supported":
            gold = min((s for s in r["supporting_sentences"] if s), key=lambda s: (len(s), s))
            others = [i for i in ranked if i not in gold]
            out.append(([r["evidence"][i] for i in sorted(gold)], r["claim"], 0))
            if others:
                k = rng.choice(others[:8])
                pos = rng.randint(0, len(gold))
                idx = sorted(gold + [k])
                idx.remove(k)
                idx.insert(pos, k)
                out.append(([r["evidence"][i] for i in idx], r["claim"], 0))
        else:
            k = rng.randint(2, 4) if r["label"] == "partially_supported" else rng.randint(1, 4)
            out.append(([r["evidence"][i] for i in ranked[:k]], r["claim"], LABEL[r["label"]]))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", default="retrieval", choices=("retrieval", "annotated"))
    a = ap.parse_args()
    out_dir = OUT if a.recipe == "retrieval" else OUT + "_annotated"
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    ex = examples(SEED, a.recipe)
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).cuda()
    assert model.config.id2label == {0: "entailment", 1: "neutral", 2: "contradiction"}, model.config.id2label
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(ex) + BS - 1) // BS)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    rng = np.random.default_rng(SEED)
    counts = collections.Counter(l for _, _, l in ex)
    loss_hist, t0 = [], time.time()
    for ep in range(EPOCHS):
        order = rng.permutation(len(ex))
        for b0 in range(0, len(order), BS):
            idx = order[b0:b0 + BS]
            batch = tok([" ".join(ex[i][0]) for i in idx], [ex[i][1] for i in idx], return_tensors="pt", padding=True,
                        truncation="only_first", max_length=MAX_LEN).to("cuda")
            batch["labels"] = torch.tensor([ex[i][2] for i in idx], device="cuda")
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            loss_hist.append(float(loss))
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(OUT)
    info = {"base": MODEL, "recipe": a.recipe, "out": out_dir, "n_examples": len(ex), "class_counts": {str(k): v for k, v in counts.items()}, "epochs": EPOCHS,
            "lr": LR, "batch": BS, "seed": SEED, "seconds": round(time.time() - t0, 1),
            "train_loss_first10": round(float(np.mean(loss_hist[:10])), 4), "train_loss_last10": round(float(np.mean(loss_hist[-10:])), 4)}
    json.dump(info, open(os.path.join(HERE, "build", "finetune_wice%s.json" % ("" if a.recipe == "retrieval" else "_annotated")), "w", encoding="utf-8"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
