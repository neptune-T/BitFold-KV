#!/usr/bin/env bash
# Queued 2025-2026 Top-Venue SOTA Head-to-Head Suite on A800 GPU 1
# Waits cleanly for any active WAIT_PID (e.g., Stage 6) before starting!
set -u
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-./.hf_cache}"
export TMPDIR="${TMPDIR:-/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-python3}"
ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CKPT_DIR="${CKPT_DIR:-$ROOT/checkpoints}"
RES_DIR="${RES_DIR:-$ROOT/results/icml}"
LIVE_LOG="${LIVE_LOG:-$RES_DIR/sota2026.log}"
WAIT_PID="${WAIT_PID:-}"

mkdir -p "$RES_DIR" "$TMPDIR"
cd "$ROOT"

if [ -n "$WAIT_PID" ]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for active pipeline PID $WAIT_PID to finish..."
    while kill -0 "$WAIT_PID" 2>/dev/null; do
        sleep 30
    done
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] PID $WAIT_PID finished! Starting 2025-2026 SOTA Suite..."
    sleep 5
fi

sync_log() {
    [ -f "$LIVE_LOG" ] && cp -f "$LIVE_LOG" "$RES_DIR/gpu1_sota2026.log" 2>/dev/null || true
}

run_step() {
    local label="$1"; shift
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: $label"
    echo "================================================================================"
    timeout --signal=TERM --kill-after=30 7200 "$@"
    local rc=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] END:   $label (exit=$rc)"
    sync_log
    return 0
}

# 1. Industrial Ultra-Long KuaiRand-2048 (HSTU & Softmax-GR) vs 2025-2026 SOTAs
run_step "SOTA26.1 HSTU-KuaiRand-2048 vs 2025-2026 SOTAs" \
    "$PY" scripts/run_sota_2026_benchmark.py --mode ckpt \
        --ckpt "$CKPT_DIR/hstu_kuairand_2048.pt" --batch_size 8 --max_eval_batches 100 \
        --out_json "$RES_DIR/sota2026_hstu_kuairand_2048.json"

run_step "SOTA26.2 Softmax-GR-KuaiRand-2048 vs 2025-2026 SOTAs" \
    "$PY" scripts/run_sota_2026_benchmark.py --mode ckpt \
        --ckpt "$CKPT_DIR/softmax_gr_kuairand_2048.pt" --batch_size 8 --max_eval_batches 100 \
        --out_json "$RES_DIR/sota2026_softmax_kuairand_2048.json"

# 2. Deep 12-Layer MovieLens-20M (HSTU-12L & Softmax-GR-12L) vs 2025-2026 SOTAs
run_step "SOTA26.3 Deep HSTU-12L ML-20M vs 2025-2026 SOTAs" \
    "$PY" scripts/run_sota_2026_benchmark.py --mode ckpt \
        --ckpt "$CKPT_DIR/hstu_ml20m_12L_512.pt" --batch_size 32 --max_eval_batches 32 \
        --out_json "$RES_DIR/sota2026_hstu_ml20m_12L.json"

run_step "SOTA26.4 Deep Softmax-GR-12L ML-20M vs 2025-2026 SOTAs" \
    "$PY" scripts/run_sota_2026_benchmark.py --mode ckpt \
        --ckpt "$CKPT_DIR/softmax_gr_ml20m_12L_512.pt" --batch_size 32 --max_eval_batches 32 \
        --out_json "$RES_DIR/sota2026_softmax_ml20m_12L.json"

# 3. Query-Agnostic General LLM 8K RULER-Zipfian (OneRec-8B, 80 queries) vs 2025-2026 SOTAs
run_step "SOTA26.5 RULER-Zipfian 8K (OneRec-8B, 80 queries) vs 2025-2026 SOTAs" \
    "$PY" scripts/run_sota_2026_benchmark.py --mode hf_ruler \
        --model OpenOneRec/OneRec-8B --num_archives 20 --target_tokens 8192 --cand_chunk_size 8 \
        --out_json "$RES_DIR/sota2026_ruler_8b_8k.json"

# 4. Pretrained OpenOneRec-8B on Amazon Reviews 2023 (8K, N=60 real users) vs 2025-2026 SOTAs
run_step "SOTA26.6 OpenOneRec-8B Amazon-2023 (8K, N=60) vs 2025-2026 SOTAs" \
    "$PY" scripts/run_sota_2026_benchmark.py --mode hf_amazon \
        --model OpenOneRec/OneRec-8B --data_path "$ROOT/data/amazon2023" \
        --max_stream_records 3850000 --target_tokens 8192 --num_calib_users 4 --num_eval_users 60 --cand_chunk_size 8 \
        --out_json "$RES_DIR/sota2026_openonerec_8b_amz23.json"

echo "================================================================================"
echo "ALL 2025-2026 SOTA HEAD-TO-HEAD BENCHMARKS FINISHED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================================"
sync_log
