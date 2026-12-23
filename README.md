# Which tokens of a claim lack support?

Code for a study on token-level verification of real-world claims with [WiCE](https://github.com/ryokamoi/wice)
(Kamoi et al., 2023). A subclaim of a claim such as *In 1993, Missoni started her own label* is often only
partially supported by its evidence; the model here scores every token of the subclaim with the probability that
it is supported, and derives the verdicts for the subclaim and for the whole claim from these scores.

The manuscript is under review and is not part of this repository; the reference will be added once it can be named.

## What is in the repository

The project went through three stages; all of them are kept.

| Directory | Content |
| --- | --- |
| `token/` | **The final models.** A token head and a three-way classification head on one NLI-tuned DeBERTa-v3 encoder, trained on WiCE's token highlights and three-way labels; training, evaluation, deletion-based attribution baselines, a zero-shot LLM baseline, bootstrap tests, and the scripts that produce every number of the paper. |
| `pivot/` | Experiments on candidate evidence pools, aggregation and counterfactual subclaims (no token head). |
| `pilot/` | The feasibility pilot without training: a solver for an optimal-transport formulation, its tests, and the grid analysis. |
| `figs/` | Scripts for illustrative figures. |

`token/README.md` holds all numbers, the reproduction commands and a file table; `pilot/README.md` and
`pivot/README.md` document the two earlier stages. These three files are working notes written in Chinese.

## Requirements

* Python 3.10 with `torch` 2.6, `transformers` 4.49, `scikit-learn` 1.6, `numpy` 1.23, `scipy` 1.15 (its HiGHS
  solver is used for linear programmes) and `matplotlib`.
* One 24 GB GPU per training run: four to seven minutes per run for the base models, eight to 25 minutes for the large ones.

## Setup

Data, models and outputs are kept outside the code directory, under one root:

```bash
export ACLOT_ROOT=/path/to/aclot            # data and model root (~/aclot-data when the variable is not set)
mkdir -p "$ACLOT_ROOT" && python pilot/download_assets.py all      # WiCE data and DeBERTa-v3-base-mnli-fever-anli
python pilot/download_assets.py model --model=MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli   # for the large models
```

The download script verifies every file by hash and uses mirrors (`hf-mirror.com`, `raw.githubusercontent.com`);
change `MIRROR` at the top of the file if others are faster for you. The LLM baseline needs
[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B); pass its directory with `--model`.

## Quick start

```bash
cd token
PY=python                                   # the interpreter with the packages above
export ACLOT_ROOT=/path/to/aclot

# the main model of the paper (base encoder, seed 0): about 5 minutes on one GPU
CUDA_VISIBLE_DEVICES=0 $PY train.py --model joint --seed 0 --tag _nomin --lambda-min 0

# evaluation: all metrics of every epoch, seed means with paired bootstrap tests, training dynamics
CUDA_VISIBLE_DEVICES="" $PY evaluate.py
CUDA_VISIBLE_DEVICES="" $PY summarize.py
CUDA_VISIBLE_DEVICES="" $PY diagnostics.py
```

Every run writes the scores of every epoch to `token/build/<name>_ep<k>_<R|O>.npz` (`R`: BM25 evidence,
`O`: oracle evidence). `token/README.md` lists the commands for all models of the paper, including the
large encoder, the ablations and the baselines.

Two settings were added in revision: the joint model trained on the BM25 pool of every subclaim (`bash token/run_pools.sh`),
and the LLM with four exemplars from the training split:

```bash
CUDA_VISIBLE_DEVICES=0 $LLM_PY token/llm/llm_baseline.py --shots 4 --batch 8 --tag _fewshot     # about 40 minutes
```

where `$LLM_PY` is a Python with `transformers` 4.57 or later (Qwen3 is not in 4.49).

## Main results

WiCE test set, means over three seeds, BM25 evidence.

| Model | Subclaim F1 | Subclaim accuracy | Token AP (content tokens) |
| --- | --- | --- | --- |
| Joint model, base encoder | 86.0 | 84.2 | 84.5 |
| Joint model, large encoder | 87.0 | 85.8 | 86.5 |
| Claim-level three-way head, base encoder | 85.7 | 83.4 | — |
| Deletion attribution with a fine-tuned binary head (greedy) | — | — | 70.3 |
| Qwen3-8B, four examples from the training split | 82.3 | 80.6 | 74.2 |
| Qwen3-8B, zero shot | 79.6 | 75.9 | 50.3 |

The subclaim score is the mean support of the three least supported tokens; a claim is scored by the minimum
over its subclaims. `token/README.md` has the complete tables, including a transport-based token loss that was
evaluated as an alternative and did not improve token detection (`token/check_transport.py` verifies its
implementation).

## Checking the transport loss

```bash
CUDA_VISIBLE_DEVICES="" $PY token/check_transport.py   # about two minutes on the CPU
```

## License

MIT, see `LICENSE`. The scripts download data and models that keep their own licenses (WiCE, DeBERTa, Qwen3-8B).
