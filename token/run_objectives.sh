#!/bin/bash
# Subclaim-level loss of the joint model with other aggregators (three seeds each: hard minimum, product of the
# supports, soft-minimum with tau = 0.01) and the large joint model trained without that loss (one seed per GPU).
# One GPU per line; GPU 3 is not used.  Every run writes its scores to build/<name>_ep<k>_<R|O>.npz.
# Usage: setsid nohup bash run_objectives.sh > build/queue_agg.log 2>&1 &
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-/mnt/sda/lixh/venvs/acl_ot/bin/python}          # Python with torch, transformers, sklearn
ACLOT_ROOT=${ACLOT_ROOT:-/mnt/sda/lixh/ACL_OT}          # data and model root
LARGE=$ACLOT_ROOT/models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
cd "$D" || exit 1
(
  for s in 0 1 2; do CUDA_VISIBLE_DEVICES=0 $PY train.py --model joint --seed $s --sub-agg hard --tag _hard; done
  CUDA_VISIBLE_DEVICES=0 $PY train.py --model joint --seed 0 --grad-ckpt --lambda-min 0 --tag _nomin --base $LARGE
) > "$D/build/queue_agg_gpu0.log" 2>&1 &
(
  for s in 0 1 2; do CUDA_VISIBLE_DEVICES=1 $PY train.py --model joint --seed $s --sub-agg product --tag _prod; done
  CUDA_VISIBLE_DEVICES=1 $PY train.py --model joint --seed 1 --grad-ckpt --lambda-min 0 --tag _nomin --base $LARGE
) > "$D/build/queue_agg_gpu1.log" 2>&1 &
(
  for s in 0 1 2; do CUDA_VISIBLE_DEVICES=2 $PY train.py --model joint --seed $s --tau 0.01 --tag _tau01; done
  CUDA_VISIBLE_DEVICES=2 $PY train.py --model joint --seed 2 --grad-ckpt --lambda-min 0 --tag _nomin --base $LARGE
) > "$D/build/queue_agg_gpu2.log" 2>&1 &
wait
echo "all runs finished $(date)" >> "$D/build/queue_agg.log"
