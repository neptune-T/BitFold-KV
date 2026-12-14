#!/usr/bin/env bash
# Overnight P1 Spotlight Clincher Pipeline — GPU 0
# Stage 1B: Cross-Architecture Real uint8 Fused Triton Fair Systems & Unified T0/T1 Pareto on Qwen3-8B (36L)
# Stage 1C: Official FULL THUDM/LongBench (8 tasks, 1,550 docs, FIXED official TREC protocol, Qwen3-8B)

set -u
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/workspace/hf_cache
export HF_HUB_OFFLINE=1
export TMPDIR=/dev/shm/tmp
export TRITON_CACHE_DIR=/dev/shm/triton_cache_gpu0
export CC=/root/yumin/envs/cc/bin/x86_64-conda-linux-gnu-gcc
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/root/yumin/envs/kimodo/bin/python
ROOT=/dev/shm/kvinfra
RES=/workspace/kvinfra_results
LIVE_LOG=/dev/shm/tmp/p1_overnight_gpu0.log

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RES"
cd "$ROOT"

run_stage() {
    local label="$1"
    local out_file="$2"
    shift 2
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU0 START: $label"
    echo "================================================================================"
    "$@"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU0 END:   $label (exit=$?)"
    cp -f "$LIVE_LOG" "$RES/p1_overnight_gpu0.log" 2>/dev/null || true
}

run_stage "P1-B Real uint8 Fused Triton Fair Systems & Unified T0/T1 Pareto (Qwen3-8B, 36L)" \
    "$RES/p1_system_fair_pareto_qwen3.json" \
    "$PY" -u scripts/run_p0_system_fair_pareto.py \
        --model Qwen/Qwen3-8B \
        --n_docs_per_task 25 \
        --out_json "$RES/p1_system_fair_pareto_qwen3.json"

run_stage "P1-C Official FULL THUDM/LongBench (8 Tasks, 1,550 Docs, FIXED Official TREC, Qwen3-8B)" \
    "$RES/p1_full_longbench_qwen3.json" \
    "$PY" -u scripts/run_p1_official_full_longbench.py \
        --model Qwen/Qwen3-8B \
        --max_per_task 200 \
        --out_json "$RES/p1_full_longbench_qwen3.json"

echo "=== GPU0 OVERNIGHT P1 ALL COMPLETE: $(date '+%Y-%m-%d %H:%M:%S') ==="
cp -f "$LIVE_LOG" "$RES/p1_overnight_gpu0.log" 2>/dev/null || true
