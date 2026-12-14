#!/usr/bin/env bash
# Overnight P1 Spotlight Clincher Pipeline — GPU 1
# Stage 1A: Tail-Rarity vs 40 Gibberish Distractors (keep=35% folding) + Pre-RoPE Positional Span (Llama-3.1-8B)
# Stage 1D: Ultra-Long 64K/128K Real Triton Scaling + Live GPU 120-Step Elastic HBM Thrashing Stress Test
# Stage 1C: Official FULL THUDM/LongBench (8 tasks, 1,550 docs, 10 Iso-Byte methods, Llama-3.1-8B)

set -u
export CUDA_VISIBLE_DEVICES=1
export HF_HOME=/workspace/hf_cache
export HF_HUB_OFFLINE=1
export TMPDIR=/dev/shm/tmp
export TRITON_CACHE_DIR=/dev/shm/triton_cache
export CC=/root/yumin/envs/cc/bin/x86_64-conda-linux-gnu-gcc
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/root/yumin/envs/kimodo/bin/python
ROOT=/dev/shm/kvinfra
RES=/workspace/kvinfra_results
LIVE_LOG=/dev/shm/tmp/p1_overnight_gpu1.log

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RES"
cd "$ROOT"

run_stage() {
    local label="$1"
    local out_file="$2"
    shift 2
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU1 START: $label"
    echo "================================================================================"
    "$@"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU1 END:   $label (exit=$?)"
    cp -f "$LIVE_LOG" "$RES/p1_overnight_gpu1.log" 2>/dev/null || true
}

run_stage "P1-A Tail-Rarity Decoupling (keep=35%) & Pre-RoPE Positional Span (Llama-3.1-8B)" \
    "$RES/p1_rarity_and_pos_span_llama31.json" \
    "$PY" -u scripts/run_p1_rarity_and_pos_span.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --n_docs 40 \
        --out_json "$RES/p1_rarity_and_pos_span_llama31.json"

run_stage "P1-D Ultra-Long 64K/128K Triton Scaling & Live Elastic HBM Stress Test" \
    "$RES/p1_ultralong_and_elastic_stress.json" \
    "$PY" -u scripts/run_p1_ultralong_and_elastic_stress.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --out_json "$RES/p1_ultralong_and_elastic_stress.json"

run_stage "P1-C Official FULL THUDM/LongBench (8 Tasks, 1,550 Docs, Llama-3.1-8B)" \
    "$RES/p1_full_longbench_llama31.json" \
    "$PY" -u scripts/run_p1_official_full_longbench.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --max_per_task 200 \
        --out_json "$RES/p1_full_longbench_llama31.json"

echo "=== GPU1 OVERNIGHT P1 ALL COMPLETE: $(date '+%Y-%m-%d %H:%M:%S') ==="
cp -f "$LIVE_LOG" "$RES/p1_overnight_gpu1.log" 2>/dev/null || true
