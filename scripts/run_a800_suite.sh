#!/usr/bin/env bash
set -euo pipefail

# One-click A800 (80GB) experiment launcher for ICML & Huawei Challenge 4 verification.
# Set HF_ENDPOINT=https://hf-mirror.com if running on a mainland China cluster without direct HF access.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON="${PYTHON:-python}"

echo "================================================================"
echo "[1/3] Running OpenOneRec-1.7B on Amazon Reviews 2023 (8K tokens)"
echo "================================================================"
$PYTHON scripts/run_openonerec_a800.py \
  --model OpenOneRec/OneRec-1.7B \
  --categories raw_review_Books raw_review_Electronics raw_review_Home_and_Kitchen \
  --target_prompt_tokens 8192 \
  --num_eval_users 50 \
  --num_calib_users 4 \
  --num_neg_candidates 199 \
  --out_json results/openonerec_1.7b_amz23_8k.json

echo "================================================================"
echo "[2/3] Running OpenOneRec-8B on Amazon Reviews 2023 (8K tokens)"
echo "================================================================"
$PYTHON scripts/run_openonerec_a800.py \
  --model OpenOneRec/OneRec-8B \
  --categories raw_review_Books raw_review_Electronics raw_review_Home_and_Kitchen \
  --target_prompt_tokens 8192 \
  --num_eval_users 50 \
  --num_calib_users 4 \
  --num_neg_candidates 199 \
  --out_json results/openonerec_8b_amz23_8k.json

echo "================================================================"
echo "[3/3] Training & Benchmarking HSTU on Amazon Reviews 2023 (4K seq)"
echo "================================================================"
$PYTHON scripts/train_backbone.py \
  --backbone hstu --dataset amazon2023 \
  --categories raw_review_Books raw_review_Electronics raw_review_Clothing_Shoes_and_Jewelry \
  --seq_len 4096 --d_model 512 --num_layers 12 --num_heads 16 --num_kv_heads 4 --head_dim 32 \
  --batch_size 4 --epochs 6 --lr 8e-4 \
  --save_path checkpoints/hstu_amz23_4k.pt

$PYTHON scripts/run_benchmark.py \
  --ckpt checkpoints/hstu_amz23_4k.pt \
  --batch_size 8 --calib_batches 4 --max_eval_batches 20 \
  --out_json results/hstu_amz23_4k_bench.json

echo "ALL A800 BENCHMARKS COMPLETE! Inspect results/ directory."
