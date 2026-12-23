"""Shared pieces for the follow-up experiments (the "three days" of target.md lines 925+).

Everything reuses the pilot's frozen NLI cache (pilot/build/nli_scores*.npz) and the pilot's metric
helpers, so numbers are comparable with pilot/README.md.  No NLI model is ever trained here.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(os.path.dirname(HERE), "pilot")
sys.path.insert(0, PILOT)
import run_pilot as rp  # noqa: E402
ACLOT = os.environ.get("ACLOT_ROOT", os.path.expanduser("~/aclot-data"))   # data and model root: override with the environment variable ACLOT_ROOT

BUILD = os.path.join(HERE, "build")
MODEL = ACLOT + "/models/DeBERTa-v3-base-mnli-fever-anli"
MAX_LEN = 320
TOKEN_BUDGET = 12288


def load_all():
    """train + dev + test examples with cached NLI scores, as one list with fresh indices."""
    exs = rp.load_examples("nli_scores.train", ("train",))[0] + rp.load_examples()[0]
    for i, ex in enumerate(exs):
        ex["i"] = i
    return exs


def evidence_texts(splits=("train", "dev", "test")):
    """id -> (claim, evidence sentences) from the raw WiCE files."""
    from nli_scores import DATA

    out = {}
    for split in splits:
        with open(os.path.join(DATA, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                out[x["meta"]["id"]] = (x["claim"], x["evidence"])
    return out


def nli(premises, hypotheses, max_batch=128, token_budget=TOKEN_BUDGET):
    """Frozen NLI probabilities [entail, neutral, contradiction] for (premise, hypothesis) pairs."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    enc = tok(premises, hypotheses, truncation="only_first", max_length=MAX_LEN,
              return_attention_mask=False, return_length=True)
    lengths = np.array(enc["length"], dtype=np.int64)
    order = np.argsort(lengths, kind="stable")
    probs = np.zeros((len(premises), 3), dtype=np.float64)
    done, t0 = 0, time.time()
    with torch.no_grad():
        while done < len(order):
            idx = order[done:done + max_batch]
            bs = int(min(len(idx), max(1, token_budget // max(1, int(lengths[idx].max())))))
            idx = idx[:bs]
            batch = tok([premises[i] for i in idx], [hypotheses[i] for i in idx], return_tensors="pt", padding=True,
                        truncation="only_first", max_length=MAX_LEN).to("cuda")
            probs[idx] = model(**batch).logits.float().softmax(-1).cpu().numpy()
            done += len(idx)
    print(f"  NLI: {len(premises)} pairs in {time.time()-t0:.0f}s", flush=True)
    return probs


def logit_ent(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def save_json(name, obj):
    os.makedirs(BUILD, exist_ok=True)
    with open(os.path.join(BUILD, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
    print(f"wrote pivot/build/{name}", flush=True)
