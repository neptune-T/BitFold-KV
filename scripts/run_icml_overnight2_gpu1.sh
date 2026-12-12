#!/usr/bin/env bash
# ICML Spotlight/Oral Overnight Master Suite #2 (GPU 1):
#   1. OpenOneRec-8B (8K, N=60) 9-Row Full Component Ablation Table (paired t-tests)
#   2. Fused Triton Bit-Plane FlashDecoding Ultra-Long Roofline (T=16,384 & T=32,768)
#   3. Meta-Llama-3.1-8B-Instruct 32-Layer 2D Depth Law Profile (3rd model family!)
#   4. Ultra-Long 4K -> 16K RULER Scaling + Iso-Byte Quant_2.6b vs MiKV (Llama-3.1-8B & Qwen3-8B)
#   5. Large-N (N=40/task = 240 docs) Official THUDM/LongBench 6-Category Suite (Llama-3.1-8B & Qwen3-8B)
set -u
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TMPDIR="${TMPDIR:-/tmp}"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${PYTHON_BIN:-python3}"
ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
RES_DIR="${RES_DIR:-$ROOT/results/icml}"
HF_ONEREC="${HF_HOME_ONEREC:-${HF_HOME:-./.hf_cache}}"
HF_LLM="${HF_HOME_LLM:-${HF_HOME:-./.hf_cache}}"
LONGBENCH_DIR="${LONGBENCH_DIR:-$ROOT/data/longbench}"
AMZ_DIR="${AMZ_DIR:-$ROOT/data/amazon2023}"
mkdir -p "$RES_DIR" "$TMPDIR"
cd "$ROOT"

run_step() {
    local label="$1"; shift
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] START: $label"
    echo "================================================================================"
    timeout --signal=TERM --kill-after=30 10800 "$@"
    local rc=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] END:   $label (exit=$rc)"
    return 0
}

# 1. OpenOneRec-8B (8K, N=60) Full 9-Row Component Ablation Table
run_step "ON2.1 OpenOneRec-8B 8K Component Ablations (N=60)" \
    env HF_HOME="$HF_ONEREC" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_8b_component_ablations.py \
        --model OpenOneRec/OneRec-8B \
        --data_path "$AMZ_DIR" --max_stream_records 3850000 \
        --target_tokens 8192 --num_calib_users 4 --num_eval_users 60 --cand_chunk_size 8 \
        --out_json "$RES_DIR/ablation_8b_8k_N60.json"

# 2. Fused Triton Bit-Plane FlashDecoding Ultra-Long T=16K & T=32K Roofline
run_step "ON2.2 Triton FlashDecoding Ultra-Long T=16384 (8B 36L)" \
    "$PY" -u scripts/bench_triton_bitplane.py \
        --num_layers 36 --num_q_heads 32 --num_kv_heads 8 --head_dim 128 \
        --seq_len 16384 --hbm_budget_gb 56.0 --attn_type softmax \
        --out_json "$RES_DIR/triton_bitplane_8b_16k.json"

run_step "ON2.3 Triton FlashDecoding Ultra-Long T=32768 (8B 36L)" \
    "$PY" -u scripts/bench_triton_bitplane.py \
        --num_layers 36 --num_q_heads 32 --num_kv_heads 8 --head_dim 128 \
        --seq_len 32768 --hbm_budget_gb 56.0 --attn_type softmax \
        --out_json "$RES_DIR/triton_bitplane_8b_32k.json"

# 3. Meta-Llama-3.1-8B-Instruct 32-Layer 2D Depth Law Profile
run_step "ON2.4 Meta-Llama-3.1-8B-Instruct 32L 2D Depth Law Profile" \
    env HF_HOME="$HF_LLM" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_general_llm_benchmarks.py \
        --mode depth_profile --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --longbench_dir "$LONGBENCH_DIR" \
        --out_json "$RES_DIR/depth_profile_llama31_32L.json"

# 4. Ultra-Long 4K & 16K RULER Scaling + Iso-Byte Quant_2.6b vs MiKV
run_step "ON2.5 Meta-Llama-3.1-8B-Instruct RULER 4K EM (Iso-Byte)" \
    env HF_HOME="$HF_LLM" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_general_llm_benchmarks.py \
        --mode ruler_gen --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --target_tokens 4096 --samples_per_task 16 \
        --out_json "$RES_DIR/ruler_4k_llama31_8b.json"

run_step "ON2.6 Meta-Llama-3.1-8B-Instruct RULER 16K EM (Ultra-Long)" \
    env HF_HOME="$HF_LLM" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_general_llm_benchmarks.py \
        --mode ruler_gen --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --target_tokens 16384 --samples_per_task 12 \
        --out_json "$RES_DIR/ruler_16k_llama31_8b.json"

run_step "ON2.7 Qwen3-8B RULER 16K EM (Ultra-Long)" \
    env HF_HOME="$HF_LLM" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_general_llm_benchmarks.py \
        --mode ruler_gen --model Qwen/Qwen3-8B \
        --target_tokens 16384 --samples_per_task 12 \
        --out_json "$RES_DIR/ruler_16k_qwen3_8b.json"

# 5. Large-N (N=40/task = 240 official docs) THUDM/LongBench 6-Category Suite
run_step "ON2.8 Meta-Llama-3.1-8B-Instruct LongBench Large-N (240 docs)" \
    env HF_HOME="$HF_LLM" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_general_llm_benchmarks.py \
        --mode longbench --model NousResearch/Meta-Llama-3.1-8B-Instruct \
        --longbench_dir "$LONGBENCH_DIR" \
        --tasks qasper multifieldqa_en hotpotqa trec passage_retrieval_en lcc \
        --samples_per_task 40 --max_prompt_tokens 7500 \
        --out_json "$RES_DIR/longbench_N40_llama31_8b.json"

run_step "ON2.9 Qwen3-8B LongBench Large-N (240 docs, pin32 + Iso-MiKV)" \
    env HF_HOME="$HF_LLM" HF_HUB_OFFLINE=1 \
    "$PY" -u scripts/run_general_llm_benchmarks.py \
        --mode longbench --model Qwen/Qwen3-8B \
        --longbench_dir "$LONGBENCH_DIR" \
        --tasks qasper multifieldqa_en hotpotqa trec passage_retrieval_en lcc \
        --samples_per_task 40 --max_prompt_tokens 7500 \
        --out_json "$RES_DIR/longbench_N40_qwen3_8b.json"

echo "================================================================================"
echo "ALL 9 OVERNIGHT SUITE #2 EXPERIMENTS FINISHED: $(date '+%Y-%m-%d %H:%M:%S')"
echo "================================================================================"
