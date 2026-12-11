#!/usr/bin/env bash
# Dedicated Single-Card A800 (GPU 1) ICML Full Evaluation Pipeline
# Saves all outputs persistently to /workspace/kvinfra_results/ AND /dev/shm/kvinfra/results/
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-./.hf_cache}"

PY="${PYTHON_BIN:-python3}"
ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints}"
OUT_DIR="${OUT_DIR:-$ROOT/results/icml}"
mkdir -p "$OUT_DIR" "$ROOT/results"
cd "$ROOT"

echo "=== [Stage 1/5] Real A800 Packed uint8 Bit-Plane GPU VRAM & Latency Benchmark ==="
$PY scripts/bench_packed_bitplane.py --num_layers 28 --num_kv_heads 8 --num_q_heads 16 --head_dim 128 --seq_len 10000 --out_json "$OUT_DIR/packed_bitplane_1.7b_10k.json"
$PY scripts/bench_packed_bitplane.py --num_layers 36 --num_kv_heads 8 --num_q_heads 32 --head_dim 128 --seq_len 10000 --out_json "$OUT_DIR/packed_bitplane_8b_10k.json"

echo "=== [Stage 2/5] Benchmarking Converged HSTU & Softmax-GR on MovieLens-20M (512 & 1024) + Amazon 2023 ==="
if [ -f "$CKPT_DIR/hstu_ml20m_512.pt" ]; then
  $PY -u scripts/run_benchmark.py --ckpt "$CKPT_DIR/hstu_ml20m_512.pt" --batch_size 32 --max_eval_batches 32 --out_json "$OUT_DIR/hstu_ml20m_512_bench.json"
fi
if [ -f "$CKPT_DIR/softmax_gr_ml20m_512.pt" ]; then
  $PY -u scripts/run_benchmark.py --ckpt "$CKPT_DIR/softmax_gr_ml20m_512.pt" --batch_size 32 --max_eval_batches 32 --out_json "$OUT_DIR/softmax_gr_ml20m_512_bench.json"
fi
if [ -f "$CKPT_DIR/hstu_ml20m_1024.pt" ]; then
  $PY -u scripts/run_benchmark.py --ckpt "$CKPT_DIR/hstu_ml20m_1024.pt" --batch_size 16 --max_eval_batches 32 --out_json "$OUT_DIR/hstu_ml20m_1024_bench.json"
fi
if [ -f "$CKPT_DIR/hstu_amz23_cosine.pt" ]; then
  $PY -u scripts/run_benchmark.py --ckpt "$CKPT_DIR/hstu_amz23_cosine.pt" --batch_size 32 --max_eval_batches 32 --out_json "$OUT_DIR/hstu_amz23_cosine_bench.json"
fi

echo "=== [Stage 3/5] OpenOneRec-8B (8K): RecBitFold v2.5 Per-KV-Head + PyramidKV + CaM Head-to-Head ==="
$PY -u scripts/run_openonerec_a800.py \
  --model OpenOneRec/OneRec-8B \
  --data_path "$ROOT/data/amazon2023" \
  --max_stream_records 1500000 \
  --target_prompt_tokens 8192 \
  --num_eval_users 20 \
  --num_calib_users 4 \
  --num_neg_candidates 99 \
  --cand_chunk_size 8 \
  --methods FP16_Full T2A_PyramidKV_50pct T2A_CaM_Merge_50pct RecBitFoldV25_PH_50p_3b RecBitFoldV25_PH_40p_2b RecBitFoldV25_PH_30p_2b \
  --out_json "$OUT_DIR/openonerec_8b_v25_ph.json"

echo "=== [Stage 4/5] Large-N Statistical Rigor: OpenOneRec-1.7B (N=100 real Amazon users!) ==="
$PY -u scripts/run_openonerec_a800.py \
  --model OpenOneRec/OneRec-1.7B \
  --data_path "$ROOT/data/amazon2023" \
  --max_stream_records 3850000 \
  --target_prompt_tokens 8192 \
  --num_eval_users 100 \
  --num_calib_users 4 \
  --num_neg_candidates 99 \
  --cand_chunk_size 16 \
  --methods FP16_Full T1_KIVI_3bit T1_KIVI_2bit T2A_PyramidKV_50pct T2A_CaM_Merge_50pct T2A_DynamicKV_50pct Stack_DynKV40+KIVI2b RecBitFoldV2_Quant_3b RecBitFoldV2_Quant_2.3b RecBitFoldV25_PH_50p_3b RecBitFoldV25_PH_40p_2b RecBitFoldV25_PH_30p_2b \
  --out_json "$OUT_DIR/openonerec_1.7b_largeN100.json"

echo "=== [Stage 5/5] Large-N Statistical Rigor: OpenOneRec-8B (N=80 real Amazon users!) ==="
$PY -u scripts/run_openonerec_a800.py \
  --model OpenOneRec/OneRec-8B \
  --data_path "$ROOT/data/amazon2023" \
  --max_stream_records 3850000 \
  --target_prompt_tokens 8192 \
  --num_eval_users 80 \
  --num_calib_users 4 \
  --num_neg_candidates 99 \
  --cand_chunk_size 8 \
  --methods FP16_Full T1_KIVI_3bit T1_KIVI_2bit T2A_PyramidKV_50pct T2A_CaM_Merge_50pct T2A_DynamicKV_50pct Stack_DynKV40+KIVI2b RecBitFoldV2_Quant_3b RecBitFoldV2_Quant_2.3b RecBitFoldV25_PH_50p_3b RecBitFoldV25_PH_40p_2b RecBitFoldV25_PH_30p_2b \
  --out_json "$OUT_DIR/openonerec_8b_largeN80.json"

cp -f "$OUT_DIR"/*.json "$ROOT/results/" 2>/dev/null || true
echo "=== ALL ICML GPU-1 BENCHMARK STAGES COMPLETED! ==="
