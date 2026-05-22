#!/usr/bin/env bash
# Serially run offline eval on base + 5 LoRA checkpoints from the
# 3ktraj_1ep_flash run (Part A, 3k trajectories, 1 epoch).
#
# Checkpoints requested: 2000 / 4000 / 6000 / 8000 / 8500.
# step-008500 is replaced with step-008309 (this run's actual last save).
#
# Each run takes ~3h on RTX 5070 Ti int8; total ~18h for 6 runs.
#
# Outputs:
#   train/eval_offline_out/{base,3k1ep_step-...}/metrics.json
#   logs/eval_offline_{base,3k1ep_step-...}.log
#
# Run from project root:
#   bash scripts/run_offline_eval_all.sh
# Or in background:
#   nohup bash scripts/run_offline_eval_all.sh > logs/run_offline_eval_all.log 2>&1 &

set -e
mkdir -p logs

EVAL_DIR=train/eval_offline
RUN=train/runs/return_lora_part_a_3ktraj_1ep_flash/return_lora_part_a_3ktraj_1ep_flash
TAG=3k1ep

echo "[$(date)] === START: base ==="
conda run -n openfly python scripts/eval_offline_lora.py \
    --eval_dir "$EVAL_DIR" --no_lora \
    --out_dir train/eval_offline_out/base \
    > logs/eval_offline_base.log 2>&1
echo "[$(date)] DONE base"

for STEP in 002000 004000 006000 008000 008309; do
    OUT="train/eval_offline_out/${TAG}_step-${STEP}"
    LOG="logs/eval_offline_${TAG}_step-${STEP}.log"
    echo "[$(date)] === START: ${TAG} step-${STEP} ==="
    conda run -n openfly python scripts/eval_offline_lora.py \
        --eval_dir "$EVAL_DIR" \
        --checkpoint_dir "$RUN/step-${STEP}" \
        --out_dir "$OUT" \
        > "$LOG" 2>&1
    echo "[$(date)] DONE ${TAG} step-${STEP}"
done

echo "[$(date)] === ALL DONE ==="
