#!/bin/bash
# Retrain the joint models of the paper with --save, so that their weights exist for the zero-shot transfer to
# RAGTruth (token/run_pools.sh showed the training is deterministic in outcome within seed noise).  One seed per GPU:
# base (~6 min) then large (~20 min).
T="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-/mnt/sda/lixh/venvs/acl_ot/bin/python}
LARGE=${ACLOT_ROOT:-/mnt/sda/lixh/ACL_OT}/models/DeBERTa-v3-large-mnli-fever-anli-ling-wanli
for g in 0 1 2; do
  ( CUDA_VISIBLE_DEVICES=$g $PY "$T/train.py" --model joint --seed $g --tag _nomin --lambda-min 0 --save
    CUDA_VISIBLE_DEVICES=$g $PY "$T/train.py" --model joint --seed $g --tag _nomin --lambda-min 0 --base "$LARGE" --grad-ckpt --save
  ) > "$T/build/save_joint_gpu$g.log" 2>&1 &
done
wait
echo "save-joint finished $(date)" >> "$T/build/save_joint.log"
