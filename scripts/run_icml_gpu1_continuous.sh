#!/usr/bin/env bash
# Continuous Single-Card A800 (GPU 1) ICML Training + Evaluation Pipeline
# Run detached via nohup so it runs nonstop regardless of SSH disconnect!
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-./.hf_cache}"

PY="${PYTHON_BIN:-python3}"
ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints}"
OUT_DIR="${OUT_DIR:-$ROOT/results/icml}"
mkdir -p "$CKPT_DIR" "$OUT_DIR" "$ROOT/results"
cd "$ROOT"

echo "================================================================="
echo " [GPU-1 CONTINUOUS PIPELINE] Started at $(date)"
echo "================================================================="

echo "=== [Train 1/4] Converged HSTU (6L, d=256, CosineHead) on MovieLens-20M (seq=512) ==="
$PY -u scripts/train_backbone.py \
  --backbone hstu --dataset movielens20m --data_path "$ROOT/data/ml-20m" \
  --seq_len 512 --min_user_len 160 --min_item_freq 10 --max_users 16000 --eval_future_steps 4 \
  --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 4 --head_dim 32 --dropout 0.10 \
  --cosine_head --logit_scale 20.0 --fast_rab \
  --epochs 35 --eval_every 5 --batch_size 64 --lr 2e-3 --weight_decay 1e-2 \
  --save_path "$CKPT_DIR/hstu_ml20m_512.pt"

echo "=== [Train 2/4] Converged Softmax-GR (6L, d=256, GQA, CosineHead) on MovieLens-20M (seq=512) ==="
$PY -u scripts/train_backbone.py \
  --backbone softmax_gr --dataset movielens20m --data_path "$ROOT/data/ml-20m" \
  --seq_len 512 --min_user_len 160 --min_item_freq 10 --max_users 16000 --eval_future_steps 4 \
  --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 4 --head_dim 32 --dropout 0.10 \
  --cosine_head --logit_scale 20.0 --fast_rab \
  --epochs 35 --eval_every 5 --batch_size 64 --lr 2e-3 --weight_decay 1e-2 \
  --save_path "$CKPT_DIR/softmax_gr_ml20m_512.pt"

echo "=== [Train 3/4] Ultra-Long Converged HSTU (seq=1024) on MovieLens-20M ==="
$PY -u scripts/train_backbone.py \
  --backbone hstu --dataset movielens20m --data_path "$ROOT/data/ml-20m" \
  --seq_len 1024 --min_user_len 300 --min_item_freq 10 --max_users 8000 --eval_future_steps 4 \
  --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 4 --head_dim 32 --dropout 0.10 \
  --cosine_head --logit_scale 20.0 --fast_rab \
  --epochs 40 --eval_every 8 --batch_size 32 --lr 2e-3 --weight_decay 1e-2 \
  --save_path "$CKPT_DIR/hstu_ml20m_1024.pt"

echo "=== [Train 4/4] Converged Cosine-Head HSTU on Real Amazon Reviews 2023 ==="
$PY -u scripts/train_backbone.py \
  --backbone hstu --dataset amazon2023 --data_path "$ROOT/data/amazon2023" \
  --seq_len 128 --min_user_len 15 --min_item_freq 15 --eval_future_steps 2 \
  --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 4 --head_dim 32 --dropout 0.20 \
  --cosine_head --logit_scale 20.0 --fast_rab \
  --epochs 45 --eval_every 9 --batch_size 64 --lr 2e-3 --weight_decay 2e-2 \
  --save_path "$CKPT_DIR/hstu_amz23_cosine.pt"

echo "=== [All 4 Converged Trainings Done at $(date)] Starting ICML Benchmark Suite! ==="
bash "$ROOT/scripts/run_icml_gpu1_benchmarks.sh"

echo "================================================================="
echo " [GPU-1 CONTINUOUS PIPELINE] COMPLETED SUCCESSFULLY at $(date)"
echo "================================================================="
