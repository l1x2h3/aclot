#!/usr/bin/env python3
"""Precompute frozen-NLI probabilities for every candidate evidence set (<= r sentences) of each WiCE subclaim.

Two candidate pools per example (k = 8 sentences):
  R  retrieval : BM25 top-8 of the example's own evidence list
  O  oracle    : smallest gold evidence set, filled up to 8 with the best BM25 non-gold sentences
                 (for not_supported examples, and whenever the sets coincide, O == R and is scored once)
For each pool every subset of size 1..r is scored with MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli
(frozen, fp16).  Nothing is trained here; the cache only depends on data + retriever + NLI model.

Usage:
  nli_scores.py --shard i --nshards N     score examples i, i+N, ...  -> build/nli_scores.shard{i}Of{N}.npz
  nli_scores.py --merge                   concatenate shards         -> build/nli_scores.npz + .json
  nli_scores.py --splits train --shard i --nshards N   same for other splits -> build/nli_scores.train.npz + .json
"""
import argparse
import itertools
import json
import os
import re
import time

import numpy as np
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
SUFFIX = ""  # "" for the default dev,test cache; ".train" etc. otherwise
DATA = ACLOT + "/data/wice/data/entailment_retrieval/subclaim"
MODEL = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"
SPLITS = ("dev", "test")
K = 8            # pool size (top-k of target.md's first-stage retrieval)
R = 4            # largest evidence-set size scored
MAX_LEN = 320    # premise is truncated on the right, the hypothesis (claim) never is
TOKEN_BUDGET = 12288  # tokens per batch, keeps the fp16 model below ~13 GB
STOP = set("""a an the of in on at to for for and or but is are was were be been being by with as from that this
these those it its his her their there which who whom whose what when where he she they we you i has have had
do does did not s t""".split())


def toks(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def bm25_rank(query, sents):
    """Indices of `sents` best-first for `query` (BM25; natural order if BM25 is undefined)."""
    if not sents:
        return []
    try:
        from rank_bm25 import BM25Okapi
        engine = BM25Okapi([toks(s) for s in sents])
        if not np.isfinite(engine.avgdl) or engine.avgdl <= 0:
            raise ZeroDivisionError
        scores = np.asarray(engine.get_scores(toks(query)), dtype=np.float64)
    except ZeroDivisionError:
        scores = np.zeros(len(sents))
    return [int(i) for i in np.argsort(-scores, kind="stable")]


def build_pools(ex):
    gold_sets = [list(s) for s in ex["supporting_sentences"]]
    ranked = bm25_rank(ex["claim"], ex["evidence"])
    pool_r = ranked[:K]
    if gold_sets and gold_sets[0]:
        smallest = min(gold_sets, key=lambda s: (len(s), s))
        n = max(K, len(smallest))
        pool_o = list(smallest)
        for i in ranked:
            if len(pool_o) >= n:
                break
            if i not in pool_o:
                pool_o.append(i)
    else:
        pool_o = list(pool_r)
    same = set(pool_o) == set(pool_r)
    return pool_r, (None if same else pool_o), ranked[:12]


def subsets_of_pool(pool):
    return [tuple(c) for size in range(1, R + 1) for c in itertools.combinations(range(len(pool)), size)]


def score(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    examples = []
    for split in SPLITS:
        with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)
                ex["split"] = split
                examples.append(ex)
    mine = examples[args.shard::args.nshards]

    jobs, meta = [], []  # a job = (example position, pool position, subset)
    for pos, ex in enumerate(mine):
        pool_r, pool_o, top12 = build_pools(ex)
        pools = [("R", pool_r)] + ([("O", pool_o)] if pool_o is not None else [])
        rec = {"id": ex["meta"]["id"], "parent": ex["meta"]["id"].rsplit("-", 1)[0], "split": ex["split"],
               "label": ex["label"], "n_evidence": len(ex["evidence"]),
               "gold_sets": [list(s) for s in ex["supporting_sentences"]],
               "pools": {tag: pool for tag, pool in pools}, "bm25_top12": top12, "title": ex["meta"]["claim_title"]}
        rec["n_sub"] = {tag: len(subsets_of_pool(pool)) for tag, pool in pools}
        meta.append(rec)
        for tag, pool in pools:
            for sub in subsets_of_pool(pool):
                premise = " ".join(ex["evidence"][pool[i]] for i in sub)
                jobs.append((premise, ex["claim"]))
    print(f"shard {args.shard}/{args.nshards}: {len(mine)} examples, {len(jobs)} NLI inputs", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    # length pass only (length-bucketed batching keeps the quadratic attention cost down)
    enc = tok([j[0] for j in jobs], [j[1] for j in jobs], truncation="only_first", max_length=MAX_LEN,
              return_attention_mask=False, return_length=True)
    lengths = np.array(enc["length"], dtype=np.int64)
    order = np.argsort(lengths, kind="stable")
    truncated = int((lengths >= MAX_LEN).sum())
    print(f"  premise+claim length: median {np.median(lengths):.0f}, p95 {np.percentile(lengths, 95):.0f}, "
          f"max {lengths.max()} tokens", flush=True)
    probs = np.zeros((len(jobs), 3), dtype=np.float32)
    t0 = time.time()
    done = 0
    with torch.no_grad():
        while done < len(order):
            max_len = int(lengths[order[done]])
            bs = int(min(len(order) - done, 128, max(1, TOKEN_BUDGET // max_len)))
            idx = order[done:done + bs]
            max_len = int(lengths[idx].max())
            batch = tok([jobs[i][0] for i in idx], [jobs[i][1] for i in idx], return_tensors="pt", padding=True,
                        truncation="only_first", max_length=MAX_LEN).to("cuda")
            out = model(**batch).logits.float().softmax(-1).cpu().numpy()  # 0 entail, 1 neutral, 2 contradiction
            probs[idx] = out
            done += bs
            if done % 50000 < bs:
                print(f"  {done}/{len(order)}  {done/(time.time()-t0):.0f} inputs/s", flush=True)
    rate = len(jobs) / (time.time() - t0)
    print(f"scored in {time.time()-t0:.0f}s ({rate:.0f} inputs/s), {truncated} inputs hit max_length={MAX_LEN}", flush=True)

    np.savez_compressed(os.path.join(BUILD, f"nli_scores{SUFFIX}.shard{args.shard}Of{args.nshards}.npz"),
                        probs=probs, meta=json.dumps(meta, ensure_ascii=False), rate=rate, truncated=truncated)
    print("SHARD DONE", flush=True)


def merge(args):
    metas, blocks, rates, truncated = [], [], [], 0
    for i in range(args.nshards):
        path = os.path.join(BUILD, f"nli_scores{SUFFIX}.shard{i}Of{args.nshards}.npz")
        z = np.load(path, allow_pickle=False)
        metas += json.loads(str(z["meta"]))
        blocks.append(z["probs"])
        rates.append(float(z["rate"]))
        truncated += int(z["truncated"])
    probs = np.concatenate(blocks)
    # restore dataset order (shards interleave the examples)
    key_order = []
    for split in SPLITS:
        with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            key_order += [json.loads(line)["meta"]["id"] for line in f]
    pos = {m["id"]: i for i, m in enumerate(metas)}
    assert len(pos) == len(metas) == len(key_order), (len(pos), len(metas), len(key_order))
    perm = np.array([pos[k] for k in key_order])
    offs, n_jobs = [], 0
    for m in metas:
        offs.append(n_jobs)
        n_jobs += sum(m["n_sub"].values())
    offsets = np.array(offs + [n_jobs])
    index = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in perm])
    merged_meta = [metas[i] for i in perm]
    new_offsets = np.concatenate([[0], np.cumsum(np.diff(offsets)[perm])])  # cumulative block lengths, new order
    np.savez_compressed(os.path.join(BUILD, f"nli_scores{SUFFIX}.npz"), probs=probs[index], offsets=new_offsets)
    assert new_offsets[-1] == len(index) == len(probs) and len(new_offsets) == len(merged_meta) + 1
    with open(os.path.join(BUILD, f"nli_scores{SUFFIX}.json"), "w", encoding="utf-8") as f:
        json.dump({"K": K, "R": R, "model": MODEL, "examples": merged_meta,
                   "scoring": {"inputs": int(n_jobs), "inputs_per_s": float(np.mean(rates)),
                               "truncated_inputs": truncated, "max_length": MAX_LEN}}, f)
    print(f"merged {len(merged_meta)} examples, {n_jobs} scored evidence sets -> build/nli_scores{SUFFIX}.npz/.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--splits", default="dev,test", help="comma-separated WiCE splits, e.g. train")
    ap.add_argument("--model", default=MODEL, help="another frozen NLI checkpoint, e.g. the large DeBERTa (paper 2, 12-12)")
    ap.add_argument("--suffix", default=None, help="name of the cache, e.g. _large (default: none, or .<splits> for other splits)")
    a = ap.parse_args()
    globals()["SPLITS"] = tuple(a.splits.split(","))
    globals()["SUFFIX"] = a.suffix if a.suffix is not None else ("" if a.splits == "dev,test" else "." + a.splits.replace(",", "-"))
    globals()["MODEL"] = a.model
    os.makedirs(BUILD, exist_ok=True)
    merge(a) if a.merge else score(a)
