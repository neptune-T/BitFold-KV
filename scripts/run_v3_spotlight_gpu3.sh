#!/usr/bin/env bash
# ICML 2027 V3 Spotlight Scientific Closure Pipeline — STRICTLY GPU 3 ONLY!
#   Stage V3-1: 2x2 Attention Operator Disentanglement (Normalization x Activation + e_int)
#   Stage V3-2: Coupling-Aware Joint Optimization (Iso-Byte 6x..12x + E2E 8K RULER)
#   Stage V3-3: Quality-Aware Elastic T1 (Uncertainty-Triggered Selective Reload) + KVzip Amortization
#   Stage V3-4: Official Baseline Parity Audit (TurboQuant MSE/Prod + ExpAttn Real-Q) + Fixed SCBench

set -u
export CUDA_VISIBLE_DEVICES=3
export HF_HOME=/workspace/hf_cache
export HF_HUB_OFFLINE=1
export TMPDIR=/dev/shm/tmp
export TRITON_CACHE_DIR=/dev/shm/triton_cache_gpu3
export CC=/root/yumin/envs/cc/bin/x86_64-conda-linux-gnu-gcc
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY=/root/yumin/envs/kimodo/bin/python
ROOT=/dev/shm/kvinfra
OUT=/dev/shm/tmp
RES=/workspace/kvinfra_results

mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$RES"
cd "$ROOT"

run_stage() {
    local label="$1"
    local json_file="$2"
    shift 2
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU3 START: $label"
    echo "================================================================================"
    "$@"
    local ec=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] GPU3 END:   $label (exit=$ec)"
    if [ -f "$json_file" ]; then
        cp -f "$json_file" "$RES/$(basename "$json_file")" 2>/dev/null || true
    fi
}

run_stage "V3-1 2x2 Attention Operator Disentanglement (Llama-3.1-8B & OpenOneRec-8B)" \
    "$OUT/v3_operator_disentanglement.json" \
    "$PY" -u scripts/run_v3_operator_disentanglement.py \
        --models "NousResearch/Meta-Llama-3.1-8B-Instruct,OpenOneRec/OneRec-8B" \
        --n_docs 4 \
        --out_json "$OUT/v3_operator_disentanglement.json"

run_stage "V3-2 Coupling-Aware Joint Optimization (Iso-Byte 6x..12x + E2E 8K RULER)" \
    "$OUT/v3_coupling_aware_opt.json" \
    "$PY" -u scripts/run_v3_coupling_aware_opt.py \
        --model "NousResearch/Meta-Llama-3.1-8B-Instruct" \
        --out_json "$OUT/v3_coupling_aware_opt.json"

run_stage "V3-3 Quality-Aware Elastic T1 Selective Reload & KVzip Amortization" \
    "$OUT/v3_quality_elastic_and_amort.json" \
    "$PY" -u scripts/run_v3_quality_elastic_and_amortization.py \
        --n_docs_per_task 25 \
        --res_dir "$RES" \
        --out_json "$OUT/v3_quality_elastic_and_amort.json"

run_stage "V3-4 Official Baseline Parity Audit & Fixed SCBench (Llama-3.1, Qwen3, OneRec-8B/1.7B)" \
    "$OUT/v3_parity_and_scbench.json" \
    "$PY" -u scripts/run_v3_parity_audit_and_scbench_fix.py \
        --n_ruler 50 \
        --out_json "$OUT/v3_parity_and_scbench.json"

echo "=== GPU3 V3 SPOTLIGHT ALL 4 STAGES COMPLETE: $(date '+%Y-%m-%d %H:%M:%S') ==="
