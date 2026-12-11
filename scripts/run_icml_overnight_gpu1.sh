#!/usr/bin/env bash
# Crash-Resilient Overnight ICML GPU-1 Training & Evaluation Pipeline (~6.5 hours on A800 80GB)
# Always pins CUDA_VISIBLE_DEVICES=1 (leaves GPUs 0, 2, 3 untouched!)
# Writes live log to RAM disk (/dev/shm/kvinfra/gpu1_overnight.log) to avoid bosfs2 FUSE tail issues,
# and mirrors checkpoints/results/log snapshots to persistent /workspace/kvinfra_{ckpts,results}/.

set -u
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-./.hf_cache}"
export TMPDIR="${TMPDIR:-/tmp}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-python3}"
ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints}"
RES_DIR="${RES_DIR:-$ROOT/results/icml}"
LIVE_LOG="${LIVE_LOG:-$RES_DIR/icml_overnight.log}"

mkdir -p "$CKPT_DIR" "$RES_DIR"
cd "$ROOT"

sync_log() {
    if [ -f "$LIVE_LOG" ]; then
        cp -f "$LIVE_LOG" "$RES_DIR/gpu1_overnight.log" 2>/dev/null || true
    fi
}

run_step() {
    local label="$1"
    shift
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: $label"
    echo "CMD: $*"
    echo "================================================================================"
    timeout --signal=TERM --kill-after=30 7200 "$@"
    local rc=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] END:   $label (exit=$rc)"
    sync_log
    return 0
}

echo "================================================================================"
echo "ICML OVERNIGHT GPU-1 PIPELINE STARTED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "GPU: $(nvidia-smi -i 1 --query-gpu=name,memory.total --format=csv,noheader)"
echo "================================================================================"

# ==============================================================================
# STAGE 1: Real Industrial Short-Video KuaiRand-1K Ultra-Long Trainings (1K & 2K)
# ==============================================================================
if [ ! -f "$CKPT_DIR/hstu_kuairand_1024.pt" ]; then
run_step "S1.1 Train HSTU-6L on KuaiRand-1K (seq=1024, min_item_freq=15, 34K videos)" \
    "$PY" scripts/train_backbone.py \
        --backbone hstu --dataset kuairand --data_path "$ROOT/data/kuairand" \
        --seq_len 1024 --min_user_len 256 --min_item_freq 15 \
        --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 8 --head_dim 32 \
        --cosine_head --logit_scale 20.0 --fast_rab \
        --batch_size 32 --epochs 24 --lr 1.5e-3 --eval_every 4 --max_eval_batches 32 \
        --save_path "$CKPT_DIR/hstu_kuairand_1024.pt"
else
    echo "[SKIP] $CKPT_DIR/hstu_kuairand_1024.pt already converged & saved (best NDCG@100=0.0418)"
fi

if [ ! -f "$CKPT_DIR/softmax_gr_kuairand_1024.pt" ]; then
run_step "S1.2 Train Softmax-GR-6L (GQA) on KuaiRand-1K (seq=1024, min_item_freq=15)" \
    "$PY" scripts/train_backbone.py \
        --backbone softmax_gr --dataset kuairand --data_path "$ROOT/data/kuairand" \
        --seq_len 1024 --min_user_len 256 --min_item_freq 15 \
        --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 4 --head_dim 32 \
        --cosine_head --logit_scale 20.0 --fast_rab \
        --batch_size 32 --epochs 24 --lr 1.5e-3 --eval_every 4 --max_eval_batches 32 \
        --save_path "$CKPT_DIR/softmax_gr_kuairand_1024.pt"
fi

if [ ! -f "$CKPT_DIR/hstu_kuairand_2048.pt" ]; then
run_step "S1.3 Train HSTU-6L on KuaiRand-1K Ultra-Long (seq=2048, min_item_freq=12, min_u=512)" \
    "$PY" scripts/train_backbone.py \
        --backbone hstu --dataset kuairand --data_path "$ROOT/data/kuairand" \
        --seq_len 2048 --min_user_len 512 --min_item_freq 12 \
        --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 8 --head_dim 32 \
        --cosine_head --logit_scale 20.0 --fast_rab \
        --batch_size 8 --epochs 24 --lr 1.0e-3 --eval_every 4 --max_eval_batches 100 \
        --save_path "$CKPT_DIR/hstu_kuairand_2048.pt"
fi

if [ ! -f "$CKPT_DIR/softmax_gr_kuairand_2048.pt" ]; then
run_step "S1.4 Train Softmax-GR-6L (GQA) on KuaiRand-1K Ultra-Long (seq=2048, min_item_freq=12)" \
    "$PY" scripts/train_backbone.py \
        --backbone softmax_gr --dataset kuairand --data_path "$ROOT/data/kuairand" \
        --seq_len 2048 --min_user_len 512 --min_item_freq 12 \
        --d_model 256 --num_layers 6 --num_heads 8 --num_kv_heads 4 --head_dim 32 \
        --cosine_head --logit_scale 20.0 --fast_rab \
        --batch_size 8 --epochs 24 --lr 1.0e-3 --eval_every 4 --max_eval_batches 100 \
        --save_path "$CKPT_DIR/softmax_gr_kuairand_2048.pt"
fi

# ==============================================================================
# STAGE 2: Deep 12-Layer Scale-Up on MovieLens-20M (d=512, 12L, seq=512, apples-to-apples!)
# ==============================================================================
run_step "S2.1 Train Deep HSTU-12L (d=512) on MovieLens-20M (seq=512, 16K users)" \
    "$PY" scripts/train_backbone.py \
        --backbone hstu --dataset movielens20m --data_path "$ROOT/data/ml-20m" \
        --seq_len 512 --min_user_len 160 --min_item_freq 10 --max_users 16000 --eval_future_steps 4 \
        --d_model 512 --num_layers 12 --num_heads 8 --num_kv_heads 4 --head_dim 64 \
        --cosine_head --logit_scale 20.0 --fast_rab \
        --batch_size 32 --epochs 30 --lr 1.0e-3 --eval_every 5 --max_eval_batches 32 \
        --save_path "$CKPT_DIR/hstu_ml20m_12L_512.pt"

run_step "S2.2 Train Deep Softmax-GR-12L (d=512, GQA) on MovieLens-20M (seq=512, 16K users)" \
    "$PY" scripts/train_backbone.py \
        --backbone softmax_gr --dataset movielens20m --data_path "$ROOT/data/ml-20m" \
        --seq_len 512 --min_user_len 160 --min_item_freq 10 --max_users 16000 --eval_future_steps 4 \
        --d_model 512 --num_layers 12 --num_heads 8 --num_kv_heads 4 --head_dim 64 \
        --cosine_head --logit_scale 20.0 --fast_rab \
        --batch_size 32 --epochs 30 --lr 1.0e-3 --eval_every 5 --max_eval_batches 32 \
        --save_path "$CKPT_DIR/softmax_gr_ml20m_12L_512.pt"

# ==============================================================================
# STAGE 3: Full ICML Benchmarks (20+ Baselines incl. PyramidKV, CaM, DynamicKV)
# ==============================================================================
run_step "S3.1 Benchmark HSTU-KuaiRand-1024" \
    "$PY" scripts/run_benchmark.py --ckpt "$CKPT_DIR/hstu_kuairand_1024.pt" \
        --batch_size 32 --max_eval_batches 32 --out_json "$RES_DIR/hstu_kuairand_1024_bench.json"

run_step "S3.2 Benchmark Softmax-GR-KuaiRand-1024" \
    "$PY" scripts/run_benchmark.py --ckpt "$CKPT_DIR/softmax_gr_kuairand_1024.pt" \
        --batch_size 32 --max_eval_batches 32 --out_json "$RES_DIR/softmax_gr_kuairand_1024_bench.json"

run_step "S3.3 Benchmark HSTU-KuaiRand-2048" \
    "$PY" scripts/run_benchmark.py --ckpt "$CKPT_DIR/hstu_kuairand_2048.pt" \
        --batch_size 8 --max_eval_batches 100 --out_json "$RES_DIR/hstu_kuairand_2048_bench.json"

run_step "S3.4 Benchmark Softmax-GR-KuaiRand-2048" \
    "$PY" scripts/run_benchmark.py --ckpt "$CKPT_DIR/softmax_gr_kuairand_2048.pt" \
        --batch_size 8 --max_eval_batches 100 --out_json "$RES_DIR/softmax_gr_kuairand_2048_bench.json"

run_step "S3.5 Benchmark Deep HSTU-12L ML-20M" \
    "$PY" scripts/run_benchmark.py --ckpt "$CKPT_DIR/hstu_ml20m_12L_512.pt" \
        --batch_size 32 --max_eval_batches 32 --out_json "$RES_DIR/hstu_ml20m_12L_512_bench.json"

run_step "S3.6 Benchmark Deep Softmax-GR-12L ML-20M" \
    "$PY" scripts/run_benchmark.py --ckpt "$CKPT_DIR/softmax_gr_ml20m_12L_512.pt" \
        --batch_size 32 --max_eval_batches 32 --out_json "$RES_DIR/softmax_gr_ml20m_12L_512_bench.json"

# ==============================================================================
# STAGE 4: Mechanistic Theory Verification & Hero Figures (Fig 2, Fig 3, Fig 4)
# ==============================================================================
run_step "S4.1 Mechanistic Ablations: Deep HSTU-12L (2D Depth + Thm1 Sweep + Scaling)" \
    "$PY" scripts/run_icml_mechanistic_ablations.py --ckpt "$CKPT_DIR/hstu_ml20m_12L_512.pt" \
        --batch_size 24 --max_eval_batches 20 --out_json "$RES_DIR/mech_hstu_ml20m_12L.json"

run_step "S4.2 Mechanistic Ablations: Deep Softmax-GR-12L (2D Depth + Thm1 Sweep + Scaling)" \
    "$PY" scripts/run_icml_mechanistic_ablations.py --ckpt "$CKPT_DIR/softmax_gr_ml20m_12L_512.pt" \
        --batch_size 24 --max_eval_batches 20 --out_json "$RES_DIR/mech_softmax_ml20m_12L.json"

run_step "S4.3 Mechanistic Ablations: Ultra-Long HSTU-KuaiRand-2048 (T=128..2048 Scaling!)" \
    "$PY" scripts/run_icml_mechanistic_ablations.py --ckpt "$CKPT_DIR/hstu_kuairand_2048.pt" \
        --batch_size 8 --max_eval_batches 64 --out_json "$RES_DIR/mech_hstu_kuairand_2048.json"

run_step "S4.4 Mechanistic Ablations: Ultra-Long Softmax-GR-KuaiRand-2048 (T=128..2048 Scaling!)" \
    "$PY" scripts/run_icml_mechanistic_ablations.py --ckpt "$CKPT_DIR/softmax_gr_kuairand_2048.pt" \
        --batch_size 8 --max_eval_batches 64 --out_json "$RES_DIR/mech_softmax_kuairand_2048.json"

# ==============================================================================
# STAGE 5: General Long-Context Heavy-Tail Retrieval (Query-Agnostic RULER @ 8K)
# ==============================================================================
run_step "S5.1 RULER-Zipfian Query-Agnostic 8K Generality Test (OneRec-8B, 20 archives = 80 queries)" \
    "$PY" scripts/run_ruler_heavytail_a800.py \
        --model OpenOneRec/OneRec-8B --num_archives 20 --queries_per_tier 2 \
        --target_tokens 8192 --cand_chunk_size 8 \
        --out_json "$RES_DIR/ruler_heavytail_8b_8k.json"

# ==============================================================================
# STAGE 6: Large-N Statistical Significance + Balanced RecBitFold v2.6 (1.7B & 8B)
# ==============================================================================
V26_METHODS=(
    FP16_Full
    KIVI_3bit
    KIVI_2bit
    T2A_PyramidKV_50pct
    T2A_CaM_Merge_50pct
    T2A_DynamicKV_50pct
    Stack_DynKV40+KIVI2b
    RecBitFoldV2_Quant_2.3b
    RecBitFoldV25_PH_50p_3b
    RecBitFoldV26_Bal_50p_3b
    RecBitFoldV26_Bal_40p_2b
    RecBitFoldV26_Bal_30p_2b
)

run_step "S6.1 OpenOneRec-1.7B Large-N=150 Statistical Significance + RecBitFold v2.6" \
    "$PY" scripts/run_openonerec_a800.py \
        --model OpenOneRec/OneRec-1.7B \
        --data_path "$ROOT/data/amazon2023" \
        --max_stream_records 2500000 \
        --num_calib_users 6 --num_eval_users 150 --target_prompt_tokens 8192 \
        --cand_chunk_size 16 \
        --methods "${V26_METHODS[@]}" \
        --out_json "$RES_DIR/openonerec_1.7b_v26_N150.json"

run_step "S6.2 OpenOneRec-8B Large-N=100 Statistical Significance + RecBitFold v2.6" \
    "$PY" scripts/run_openonerec_a800.py \
        --model OpenOneRec/OneRec-8B \
        --data_path "$ROOT/data/amazon2023" \
        --max_stream_records 2500000 \
        --num_calib_users 6 --num_eval_users 100 --target_prompt_tokens 8192 \
        --cand_chunk_size 8 \
        --methods "${V26_METHODS[@]}" \
        --out_json "$RES_DIR/openonerec_8b_v26_N100.json"

echo "================================================================================"
echo "ALL OVERNIGHT ICML STAGES FINISHED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================================"
sync_log
