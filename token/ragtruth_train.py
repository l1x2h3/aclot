#!/usr/bin/env python3
"""Train the paper's architecture on RAGTruth's training split (in-domain transfer, appendix "Transfer to RAGTruth").

Two models, exactly the architecture of the paper:
  joint : a token head trained on the hallucination spans with the token loss of the paper (BCE per token), plus a
          response-level head on "the response contains a hallucination"; both heads on one encoder.
  claim : the response-level head alone (the claim-level control).
Nothing else changes: DeBERTa-v3-base NLI encoder, AdamW, 10% warm-up, bf16.  Three epochs: the 13.6k training
responses are 3.9 times the WiCE training subclaims.  The epoch is chosen on dev token AP (the last 10% of the train
sources; the responses of one source never straddle the split).  The test split is never touched here.

Usage: CUDA_VISIBLE_DEVICES=<gpu> python ragtruth_train.py --model joint --seed 0
Output: models/ragtruth/<name>_ep<k>/ (encoder + head.pt) and build/ragtruth_epochs.json
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "pivot"))

ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))
DATA = ACLOT + "/data/ragtruth"
OUT = ACLOT + "/models/ragtruth"
BUILD = os.path.join(HERE, "build")
BASE = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"
TOKEN = re.compile(r"\w+|[^\w\s]")
MAXLEN = 384
EPOCHS_JSON = os.path.join(BUILD, "ragtruth_epochs.json")


def source_evidence(si, task):
    """the evidence text of one RAGTruth source (as in ragtruth_eval.py)"""
    if task == "Summary":
        return si if isinstance(si, str) else json.dumps(si)
    if task == "QA":
        return si["passages"]
    if task == "Data2txt":
        rows = []
        for k in ("name", "address", "city", "state", "categories"):
            if si.get(k):
                rows.append("%s: %s" % (k, si[k]))
        if si.get("business_stars") is not None:
            rows.append("stars: %s" % si["business_stars"])
        for k, v in (si.get("hours") or {}).items():
            if v:
                rows.append("%s hours: %s" % (k, v))
        for k, v in (si.get("attributes") or {}).items():
            if v is not None and v != "" and v != []:
                rows.append("%s: %s" % (k, v))
        for r in (si.get("review_info") or [])[:6]:
            rows.append("review (%s stars): %s" % (r.get("review_stars"), r.get("review_text", "")[:600]))
        return "\n".join(rows)[:9000]
    raise ValueError(task)


def load_split(tokz):
    """the train responses with token span labels; the last 10% of the sources become the dev set; responses whose
    tokens alone exceed the model input are dropped (a handful; the evaluation truncates their tail instead)"""
    responses = [json.loads(l) for l in open(os.path.join(DATA, "response.jsonl"), encoding="utf-8")]
    sources = {}
    for l in open(os.path.join(DATA, "source_info.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        sources[d["source_id"]] = d
    train = []
    for r in responses:
        if r["split"] != "train":
            continue
        toks = [(m.group(0), m.start(), m.end()) for m in TOKEN.finditer(r["response"])]
        spans = [(x["start"], x["end"]) for x in r["labels"]]
        lab = [float(any(s_ < e and s < e_ for s_, e_ in spans)) for _, s, e in toks]
        src = sources[r["source_id"]]
        train.append({"id": r["id"], "source_id": r["source_id"], "tokens": [t for t, _, _ in toks],
                      "lab": lab, "claim": float(len(spans) > 0),
                      "evidence": source_evidence(src["source_info"], src["task_type"]),
                      "response": r["response"]})
    fit, dev = [], []
    src_ids = sorted({x["source_id"] for x in train})
    dev_sources = set(src_ids[int(0.9 * len(src_ids)):])
    for x in train:
        (dev if x["source_id"] in dev_sources else fit).append(x)
    budget = 370                                                        # subwords of the space-joined tokens
    lens = [len(ids) for ids in tokz([" ".join(x["tokens"]) for x in train], add_special_tokens=False)["input_ids"]]
    long_fit = sum(1 for x, L in zip(train, lens) if L > budget and x not in dev)
    long_dev = sum(1 for x, L in zip(train, lens) if L > budget and x in dev)
    fit = [x for x, L in zip(train, lens) if L <= budget and x not in dev]
    dev = [x for x, L in zip(train, lens) if L <= budget and x in dev]
    print("train: %d fit (%d with a span), %d dev (%d with a span); dropped %d over-long (%d fit, %d dev)" % (
        len(fit), sum(1 for x in fit if x["claim"]), len(dev), sum(1 for x in dev if x["claim"]),
        long_fit + long_dev, long_fit, long_dev))
    return fit, dev


def word_ranges(chunk):
    """char range of every word in the space-joined claim"""
    out = []
    for x in chunk:
        pos, spans = 0, []
        for t in x["tokens"]:
            spans.append((pos, pos + len(t)))
            pos += len(t) + 1
        out.append(spans)
    return out


def owners_of(chunk, enc, offsets):
    """for every example, the word index of every model row (-1 = none), from the subword offsets: a subword carries
    its leading space, so its middle can sit exactly on the word's first character (hence <=, as in ragtruth_eval)"""
    all_owners = []
    for i, spans in enumerate(word_ranges(chunk)):
        ends = [e for _, e in spans]
        own = [-1] * len(seq_ids_of(enc, i))
        for j, sid in enumerate(seq_ids_of(enc, i)):
            if not sid:
                continue
            s_, e_ = offsets[i][j].tolist()
            mid = (s_ + e_) / 2
            k = int(np.searchsorted(ends, mid - 1e-9))
            if 0 <= k < len(spans) and spans[k][0] <= mid:
                own[j] = k
        all_owners.append(own)
    return all_owners


def seq_ids_of(enc, i):
    return [1 if enc.sequence_ids(i)[j] == 1 else 0 for j in range(len(enc.sequence_ids(i)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="joint", choices=["joint", "claim"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N fit examples")
    a = ap.parse_args()

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(8)
    tokz = AutoTokenizer.from_pretrained(BASE)
    fit, dev = load_split(tokz)
    if a.limit:
        fit = fit[:a.limit]
        dev = dev[:max(4, a.limit // 2)]
    enc = AutoModel.from_pretrained(BASE).cuda()
    head_cls = torch.nn.Linear(enc.config.hidden_size, 1).cuda()
    head_tok = (torch.nn.Sequential(torch.nn.Dropout(0.1), torch.nn.Linear(enc.config.hidden_size, 1)).cuda()
                if a.model == "joint" else None)
    params = list(enc.parameters()) + list(head_cls.parameters()) + (list(head_tok.parameters()) if head_tok else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total = (len(fit) // a.batch + 1) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / (0.1 * total)))
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    name = "ragtruth_%s_s%d" % (a.model, a.seed)
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    order = np.random.RandomState(a.seed)
    print("[%s s%d] train %d (%d with a span), dev %d (%d with a span)" % (
        a.model, a.seed, len(fit), sum(1 for x in fit if x["claim"]), len(dev), sum(1 for x in dev if x["claim"])),
        flush=True)

    def batch_encode(chunk):
        encodings = tokz([x["evidence"] for x in chunk], [" ".join(x["tokens"]) for x in chunk],
                         truncation="only_first", max_length=MAXLEN, padding=True, return_offsets_mapping=True,
                         return_tensors="pt")
        offsets = encodings.pop("offset_mapping")
        owners = owners_of(chunk, encodings, offsets)
        return {k: v.cuda() for k, v in encodings.items()}, owners

    def dev_scores():
        """token non-support scores on the dev responses (epoch selection), claim logits as well"""
        enc.eval()
        scores, offs, claim = [], [0], []
        for b0 in range(0, len(dev), 16):
            chunk = dev[b0:b0 + 16]
            ids, owners = batch_encode(chunk)
            with torch.no_grad(), autocast:
                states = enc(**ids).last_hidden_state
                cls = head_cls(states[:, 0])[:, 0]
                z = head_tok(states)[:, :, 0] if head_tok is not None else None
            for i, x in enumerate(chunk):
                own = np.array(owners[i])
                if z is None:
                    scores.append(np.zeros(int((own >= 0).sum())))       # the claim model has no token scores
                else:
                    acc = np.zeros(len(x["tokens"]))
                    cnt = np.zeros(len(x["tokens"]))
                    for j, k in enumerate(own):
                        if k >= 0:
                            acc[k] += float(z[i, j])
                            cnt[k] += 1
                    assert (cnt > 0).all(), ("a word got no subwords", x["id"])
                    p = 1 / (1 + np.exp(acc / cnt))                     # support probability per word token
                    scores.append(1 - p)                                # non-support
                offs.append(offs[-1] + len(x["tokens"]))
                claim.append(float(cls[i].cpu()))
        lab = np.concatenate([np.array(x["lab"]) > 0.5 for x in dev])
        got = np.concatenate(scores)
        assert len(got) == len(lab), (len(got), len(lab))
        from sklearn.metrics import average_precision_score
        return average_precision_score(lab, got), claim

    for epoch in range(1, a.epochs + 1):
        order.shuffle(fit)
        enc.train()
        run, nsteps = 0.0, 0
        for b0 in range(0, len(fit), a.batch):
            chunk = fit[b0:b0 + a.batch]
            ids, owners = batch_encode(chunk)
            opt.zero_grad()
            with autocast:
                states = enc(**ids).last_hidden_state
                cls = head_cls(states[:, 0])[:, 0]
                y = torch.tensor([x["claim"] for x in chunk], device="cuda")
                loss = bce(cls, y)
                if head_tok is not None:
                    z = head_tok(states)[:, :, 0]
                    tl = []
                    for i, x in enumerate(chunk):
                        own = np.array(owners[i])
                        keep = own >= 0
                        if not keep.any():
                            continue
                        zz = z[i, keep]
                        tgt = torch.tensor([x["lab"][k] for k in own[keep]], device="cuda", dtype=torch.float32)
                        tl.append(bce(zz, tgt))
                    if tl:
                        loss = loss + torch.stack(tl).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            run += float(loss)
            nsteps += 1
        print("[%s s%d] epoch %d/%d done (loss %.4f)" % (a.model, a.seed, epoch, a.epochs, run / max(1, nsteps)),
              flush=True)
        ap = dev_scores()[0] if head_tok is not None else float("nan")
        print("[%s s%d] dev token AP after epoch %d: %.3f" % (a.model, a.seed, epoch, ap), flush=True)
        out = os.path.join(OUT, "%s_ep%d" % (name, epoch))
        os.makedirs(out, exist_ok=True)
        enc.save_pretrained(out)
        saved = {"headcls": head_cls.state_dict()}
        if head_tok is not None:
            saved["headtok"] = head_tok.state_dict()
        torch.save(saved, os.path.join(out, "head.pt"))
        rec = json.load(open(EPOCHS_JSON, encoding="utf-8")) if os.path.exists(EPOCHS_JSON) else {}
        rec["%s_ep%d" % (name, epoch)] = {"dev token AP": float(ap), "epoch": epoch, "model": a.model, "seed": a.seed}
        with open(EPOCHS_JSON, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
    print("[%s s%d] DONE" % (a.model, a.seed), flush=True)


if __name__ == "__main__":
    main()
