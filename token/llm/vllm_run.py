#!/usr/bin/env python3
"""Run the prompts that llm_baseline.py --dump wrote, with vLLM: for models that need more than one GPU or come as
AWQ weights, which the transformers path of llm_baseline.py cannot run.  Only vLLM and numpy are needed here (the
vLLM environment has no scikit-learn); the scores are written in the format of llm_baseline.py and evaluated by
token/summarize.py, exactly like the others.

  claim   : probabilities of A / B / C on the first generated token (softmax over the three, as llm_baseline.py)
  highlight: the JSON list of unsupported parts, decoded under a grammar that only admits a JSON array of strings
             (the format the prompt asks for), so that no model spends its answer on reasoning
  token   : probabilities of yes / no on the first generated token, one prompt per content token (same)

Usage: CUDA_VISIBLE_DEVICES=0,1 python vllm_run.py --prompts FILE.json --model DIR --out PREFIX [--tp 2] [--limit N]
Output: PREFIX_R.npz and PREFIX_O.npz (next to the other LLM outputs when PREFIX is token/llm/llm_<name><tag>).
"""
import argparse
import json
import os

import numpy as np

CANDIDATES = {"claim": ["A", "B", "C"], "token": ["yes", "no", "Yes", "No"]}


def candidate_ids(tokz, candidates):
    """the id of every candidate answer (one token each, as llm_baseline.py asserts for the transformers path)"""
    ids = []
    for c in candidates:
        x = tokz(c, add_special_tokens=False)["input_ids"]
        assert len(x) == 1, (c, x)
        ids.append(x[0])
    return ids


def first_token_probs(outputs, ids):
    """probabilities of the candidate tokens on the first generated token: a softmax over the candidates only, as in
    llm_baseline.py (the candidates are the only tokens the sampler may pick, so the logged logprobs are theirs)"""
    out = np.zeros((len(outputs), len(ids)))
    for i, o in enumerate(outputs):
        lp = o.outputs[0].logprobs[0]
        row = np.array([lp[t].logprob if t in lp else -np.inf for t in ids])
        p = np.exp(row - row[np.isfinite(row)].max())
        out[i] = p / p.sum()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="path prefix of the two output files")
    ap.add_argument("--tp", type=int, default=1, help="number of GPUs (tensor parallelism)")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--eager", action="store_true", help="no CUDA graphs: less memory, slower decoding")
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0, help="weights kept in host memory, per GPU")
    ap.add_argument("--quant", default=None, help="e.g. fp8: weights and activations quantised on loading")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only the first N prompts of each list")
    ap.add_argument("--parts", default="claim,highlight,token", help="subset of the questions to run; existing files are updated")
    a = ap.parse_args()

    from vllm import LLM
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    with open(a.prompts, encoding="utf-8") as f:
        d = json.load(f)
    kw = dict(tensor_parallel_size=a.tp, gpu_memory_utilization=a.gpu_mem, max_model_len=a.max_model_len,
              max_num_batched_tokens=a.max_batched_tokens, max_num_seqs=a.max_num_seqs)
    if a.dtype:
        kw["dtype"] = a.dtype
    if a.eager:
        kw["enforce_eager"] = True
    if a.cpu_offload_gb:
        kw["cpu_offload_gb"] = a.cpu_offload_gb
    if a.quant:
        kw["quantization"] = a.quant
    llm = LLM(model=a.model, **kw)
    tokz = llm.get_tokenizer()
    want = a.parts.split(",")
    schema = {"type": "array", "items": {"type": "string"}}                      # the answer format of the highlight question
    for protocol, parts in d["protocols"].items():
        take = lambda x: (x[:a.limit] if a.limit else x)
        path = f"{a.out}_{protocol}.npz"
        if os.path.exists(path) and not a.limit:                                  # a subset of the questions: keep the others
            with np.load(path) as old:
                res = {k: old[k] for k in old.files}
        else:
            res = {}
        if parts["claim"] and "claim" in want:
            n_tok = max(len(x) for x in tokz(take(parts["claim"]))["input_ids"])
            assert n_tok < a.max_model_len, ("a prompt is longer than the model context", n_tok)
            cols = candidate_ids(tokz, CANDIDATES["claim"])
            outs = llm.generate(take(parts["claim"]), SamplingParams(max_tokens=1, temperature=0, logprobs=len(cols),
                                                                     allowed_token_ids=cols))
            res["claim_probs"] = first_token_probs(outs, cols)
            print(f"[{protocol}] claim: {len(outs)} prompts, longest {n_tok} tokens; answer tokens {cols}; "
                  f"mean probabilities {res['claim_probs'].mean(0).round(3).tolist()}", flush=True)
        if parts["highlight"] and "highlight" in want:
            outs = llm.generate(take(parts["highlight"]), SamplingParams(max_tokens=120, temperature=0,
                                                                         structured_outputs=StructuredOutputsParams(json=schema)))
            lists = []
            for o in outs:
                try:
                    lst = json.loads(o.outputs[0].text)
                except json.JSONDecodeError:
                    lst = []
                lists.append(json.dumps([x for x in lst if isinstance(x, str)] if isinstance(lst, list) else []))
            res["highlight_json"] = np.array(lists)
            print(f"[{protocol}] highlight: {len(outs)} prompts; a non-empty list for "
                  f"{sum(1 for x in lists if x != '[]')}; first answers: {lists[:3]}", flush=True)
        if parts["token"] and "token" in want:
            cols = candidate_ids(tokz, CANDIDATES["token"])
            outs = llm.generate(take(parts["token"]), SamplingParams(max_tokens=1, temperature=0, logprobs=len(cols),
                                                                     allowed_token_ids=cols))
            py = first_token_probs(outs, cols)
            res["token_rows"], res["token_words"] = np.array(d["token_rows"]), np.array(d["token_words"])
            res["token_p_yes"] = py[:, 0] + py[:, 2]                    # as in llm_baseline.py
            print(f"[{protocol}] token: {len(outs)} prompts; answer tokens {cols}; mean probabilities "
                  f"{py.mean(0).round(3).tolist()}", flush=True)
        if a.limit:                                                     # smoke test: look at the first answers
            for o in outs[:5]:
                print("   ", repr(o.prompt[-80:]), "->", repr(o.outputs[0].text[:40]))
        np.savez_compressed(path, **res)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
