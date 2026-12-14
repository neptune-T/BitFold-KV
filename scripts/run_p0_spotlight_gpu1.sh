#!/usr/bin/env bash
# Crash-Resilient ICML 2027 Spotlight P0 Experiment Runner on A800 GPU 1.
# Strictly pins CUDA_VISIBLE_DEVICES=1, keeps / overlay clean (/dev/shm/tmp),
# writes live logs to /dev/shm/tmp/p0_spotlight.log, and persists every JSON to /workspace/kvinfra_results/.

set -u
export CUDA_VISIBLE_DEVICES=1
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
LIVE_LOG=/dev/shm/tmp/p0_spotlight.log

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RES"
cd "$ROOT"

sync_log() {
    cp -f "$LIVE_LOG" "$RES/p0_spotlight.log" 2>/dev/null || true
}

run_stage() {
    local label="$1"
    local out_file="$2"
    shift 2
    if [ -f "$out_file" ] && [ -s "$out_file" ]; then
        echo "[$(date '+%H:%M:%S')] SKIP (already exists): $label -> $out_file"
        return 0
    fi
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: $label"
    echo "CMD: $*"
    echo "================================================================================"
    "$@"
    local rc=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] END:   $label (exit=$rc)"
    sync_log
    return 0
}

echo "================================================================================"
echo "BITFOLD-KV ICML 2027 SPOTLIGHT P0 SUITE STARTED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "GPU 1: $(nvidia-smi -i 1 --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
echo "================================================================================"

# Stage 0: P0-1 Qwen3-8B TREC 5-Metric Root-Cause Diagnosis (chat_wrapped + official_no_chat, N=40)
HF_HOME=/workspace/hf_cache run_stage "P0-1 Qwen3-8B TREC Diagnostics (Both Protocols)" \
    "$RES/p0_qwen3_trec_diag.json" \
    "$PY" -u scripts/run_p0_qwen3_trec_diag.py \
        --model Qwen/Qwen3-8B --n_samples 40 \
        --out_json "$RES/p0_qwen3_trec_diag.json"

# Stage 1: P0-2 Causal Mechanisms (2x2 Factorial Curvature + 2-bit Whiten x Hadamard + Rarity Decoupling) on Llama-3.1-8B
HF_HOME=/workspace/hf_cache run_stage "P0-2 Causal Mechanisms (Llama-3.1-8B)" \
    "$RES/p0_causal_llama31_8b.json" \
    "$PY" -u scripts/run_p0_causal_mechanisms.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --n_decouple 24 \
        --out_json "$RES/p0_causal_llama31_8b.json"

# Stage 2: P0-2 Causal Mechanisms (2x2 Factorial + 2-bit 23.91x L0 Outlier Whiten x Hadamard) on OpenOneRec-8B
HF_HOME=/dev/shm/hf_cache run_stage "P0-2 Causal Mechanisms (OpenOneRec-8B)" \
    "$RES/p0_causal_onerec_8b.json" \
    "$PY" -u scripts/run_p0_causal_mechanisms.py \
        --model OpenOneRec/OneRec-8B \
        --skip_exp2c \
        --out_json "$RES/p0_causal_onerec_8b.json"

# Stage 3: P0-4 Fair Optimized System Baselines (Fused Triton BF16 HSTU + INT8 KV + (B,T) Break-Even + Unified T0->T1 Joint Pareto)
HF_HOME=/workspace/hf_cache run_stage "P0-4 Fair Systems & Unified T0/T1 Pareto (Llama-3.1-8B)" \
    "$RES/p0_system_fair_pareto_llama31.json" \
    "$PY" -u scripts/run_p0_system_fair_pareto.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --n_docs_per_task 25 \
        --out_json "$RES/p0_system_fair_pareto_llama31.json"

# Stage 4: P0-3 Strict Query-Agnostic Iso-Byte (4x/6x/8x/12x) + KVzip/KVQuant/KeyDiff/TurboQuant + N=100 RULER + SCBench + 16K/32K (Llama-3.1-8B)
HF_HOME=/workspace/hf_cache run_stage "P0-3 Query-Agnostic Iso-Byte + SCBench + 16K/32K (Llama-3.1-8B)" \
    "$RES/p0_query_agnostic_iso_byte_llama31.json" \
    "$PY" -u scripts/run_p0_query_agnostic_iso_byte.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --suites iso8k,scbench,long16k,long32k \
        --n_iso8k 100 --n_scbench 50 --n_long16k 60 --n_long32k 25 \
        --out_json "$RES/p0_query_agnostic_iso_byte_llama31.json"

# Stage 5: P0-3 Strict Query-Agnostic Iso-Byte + SCBench on Qwen3-8B
HF_HOME=/workspace/hf_cache run_stage "P0-3 Query-Agnostic Iso-Byte + SCBench (Qwen3-8B)" \
    "$RES/p0_query_agnostic_iso_byte_qwen3.json" \
    "$PY" -u scripts/run_p0_query_agnostic_iso_byte.py \
        --model Qwen/Qwen3-8B \
        --suites iso8k,scbench \
        --n_iso8k 50 --n_scbench 40 \
        --out_json "$RES/p0_query_agnostic_iso_byte_qwen3.json"

# Stage 6: P0-5 Large-N (N=500) OpenOneRec-8B Non-Inferiority Paired Bootstrap
HF_HOME=/dev/shm/hf_cache run_stage "P0-5 Large-N GenRec Non-Inferiority (OpenOneRec-8B, N=500)" \
    "$RES/p0_genrec_large_n_8b.json" \
    "$PY" -u scripts/run_p0_genrec_large_n_stats.py \
        --model OpenOneRec/OneRec-8B \
        --data_path /dev/shm/kvinfra/data/amazon2023 \
        --target_prompt_tokens 4096 --num_eval_users 500 --num_calib_users 8 --cand_chunk_size 16 \
        --out_json "$RES/p0_genrec_large_n_8b.json"

# Stage 7: P0-5 Large-N (N=500) OpenOneRec-1.7B Stacking Counterexample & Non-Inferiority
HF_HOME=/dev/shm/hf_cache run_stage "P0-5 Large-N GenRec Non-Inferiority (OpenOneRec-1.7B, N=500)" \
    "$RES/p0_genrec_large_n_1.7b.json" \
    "$PY" -u scripts/run_p0_genrec_large_n_stats.py \
        --model OpenOneRec/OneRec-1.7B \
        --data_path /dev/shm/kvinfra/data/amazon2023 \
        --target_prompt_tokens 4096 --num_eval_users 500 --num_calib_users 8 --cand_chunk_size 32 \
        --out_json "$RES/p0_genrec_large_n_1.7b.json"

echo "================================================================================"
echo "ALL P0 SPOTLIGHT STAGES FINISHED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================================"
sync_log
