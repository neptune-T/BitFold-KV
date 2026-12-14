#!/usr/bin/env bash
# Parallel GPU-0 Worker for BitFold-KV ICML 2027 Spotlight P0 Suite (Stages 3, 5, 6, 7).
# Claims its 4 output JSONs upfront so the concurrent GPU-1 worker (Stages 0, 1, 2, 4) skips them cleanly!
# Uses isolated TRITON_CACHE_DIR=/dev/shm/triton_cache_gpu0 to avoid any cross-GPU compile cache contention.

set -u
export CUDA_VISIBLE_DEVICES=0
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
LIVE_LOG=/dev/shm/tmp/p0_spotlight_gpu0.log

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RES"
cd "$ROOT"

# Claim all 4 GPU-0 output targets upfront so GPU-1 automatically skips them with zero overlap
for f in \
    "$RES/p0_system_fair_pareto_llama31.json" \
    "$RES/p0_query_agnostic_iso_byte_qwen3.json" \
    "$RES/p0_genrec_large_n_8b.json" \
    "$RES/p0_genrec_large_n_1.7b.json"; do
    if [ ! -f "$f" ] || [ ! -s "$f" ]; then
        echo '{"status": "claimed_by_gpu0"}' > "$f"
    fi
done

sync_log() {
    cp -f "$LIVE_LOG" "$RES/p0_spotlight_gpu0.log" 2>/dev/null || true
}

run_gpu0_stage() {
    local label="$1"
    shift
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU0 START: $label"
    echo "CMD: $*"
    echo "================================================================================"
    "$@"
    local rc=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU0 END:   $label (exit=$rc)"
    sync_log
    return 0
}

echo "================================================================================"
echo "BITFOLD-KV ICML 2027 SPOTLIGHT GPU-0 PARALLEL WORKER STARTED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "GPU 0: $(nvidia-smi -i 0 --query-gpu=name,memory.used,memory.total --format=csv,noheader)"
echo "================================================================================"

# Stage 3: P0-4 Fair Optimized System Baselines + (B,T) Break-Even + Unified T0->T1 Joint Pareto
HF_HOME=/workspace/hf_cache run_gpu0_stage "P0-4 Fair Systems & Unified T0/T1 Pareto (Llama-3.1-8B)" \
    "$PY" -u scripts/run_p0_system_fair_pareto.py \
        --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --n_docs_per_task 25 \
        --out_json "$RES/p0_system_fair_pareto_llama31.json"

# Stage 5: P0-3 Strict Query-Agnostic Iso-Byte + SCBench on Qwen3-8B
HF_HOME=/workspace/hf_cache run_gpu0_stage "P0-3 Query-Agnostic Iso-Byte + SCBench (Qwen3-8B)" \
    "$PY" -u scripts/run_p0_query_agnostic_iso_byte.py \
        --model Qwen/Qwen3-8B \
        --suites iso8k,scbench \
        --n_iso8k 50 --n_scbench 40 \
        --out_json "$RES/p0_query_agnostic_iso_byte_qwen3.json"

# Stage 6: P0-5 Large-N (N=500) OpenOneRec-8B Non-Inferiority Paired Bootstrap
HF_HOME=/dev/shm/hf_cache run_gpu0_stage "P0-5 Large-N GenRec Non-Inferiority (OpenOneRec-8B, N=500)" \
    "$PY" -u scripts/run_p0_genrec_large_n_stats.py \
        --model OpenOneRec/OneRec-8B \
        --data_path /dev/shm/kvinfra/data/amazon2023 \
        --target_prompt_tokens 4096 --num_eval_users 500 --num_calib_users 8 --cand_chunk_size 16 \
        --out_json "$RES/p0_genrec_large_n_8b.json"

# Stage 7: P0-5 Large-N (N=500) OpenOneRec-1.7B Stacking Counterexample & Non-Inferiority
HF_HOME=/dev/shm/hf_cache run_gpu0_stage "P0-5 Large-N GenRec Non-Inferiority (OpenOneRec-1.7B, N=500)" \
    "$PY" -u scripts/run_p0_genrec_large_n_stats.py \
        --model OpenOneRec/OneRec-1.7B \
        --data_path /dev/shm/kvinfra/data/amazon2023 \
        --target_prompt_tokens 4096 --num_eval_users 500 --num_calib_users 8 --cand_chunk_size 32 \
        --out_json "$RES/p0_genrec_large_n_1.7b.json"

echo "================================================================================"
echo "GPU-0 PARALLEL WORKER ALL STAGES FINISHED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================================"
sync_log
