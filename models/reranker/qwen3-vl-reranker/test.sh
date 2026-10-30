#!/usr/bin/env bash
# Copyright (c) 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../test_common.sh"

STEP="demo"
SKIP_DOWNLOAD="false"
MODEL_NAME="qwen3-vl-reranker"
MODEL_SIZE="2b"
NDEVICE=1

show_model_help() {
    echo "                          Supports qwen3-vl-reranker-2b, single device."
    echo "  --tool-ci               Run reranker perf instead of Python demo (dedicated tool CI only)."
}
TOOL_CI=false
MODEL_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--tool-ci" ]]; then
        TOOL_CI=true
    else
        MODEL_ARGS+=("$arg")
    fi
done
parse_args "${MODEL_ARGS[@]}"
if [[ "$MODEL_NAME" != "qwen3-vl-reranker" || "$MODEL_SIZE" != "2b" || "$NDEVICE" != "1" ]]; then
    echo "Error: This example supports qwen3-vl-reranker-2b with ndevice=1." >&2
    exit 1
fi
cd "$SCRIPT_DIR"
check_houmo_target xh2

TEST_VENV_ACTIVE=0
dir_path="qwen3_vl_reranker_venv"
cleanup() {
    if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then
        cleanup_python_venv "$dir_path"
    fi
}
trap cleanup EXIT
if [[ -f requirements.txt ]]; then
    setup_python_venv "$dir_path" "$SCRIPT_DIR/requirements.txt" "$dir_path demo"
fi
check_step_python_packages

if should_run_step quant; then
    check_gpu require
    if ! should_skip_download; then
        python3 get_model.py --type raw --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE"
    fi
    python3 ptq.py --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE" \
        --output_dir "output/${HOUMO_TARGET}/hmquant"
fi

if should_run_step build; then
    python3 build.py --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE" \
        --model_dir "output/${HOUMO_TARGET}/hmquant" \
        --output_dir "output/${HOUMO_TARGET}" --ndevice "$NDEVICE" --stage build
fi

if should_run_step demo; then
    # Download published models only when no local producer stage was selected.
    if ! should_run_step quant && ! should_run_step build && ! should_skip_download; then
        python3 get_model.py --type hmm --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE"
    fi
    if [[ "$TOOL_CI" == true ]]; then
        command -v postmo_perf >/dev/null 2>&1 || {
            echo "Error: Dedicated tool CI requires postmo_perf in PATH." >&2
            exit 1
        }
        python3 "${HOUMO_EXAMPLES_PATH}/tools/postmo_perf/convert_embed.py" \
            --path "output/${HOUMO_TARGET}/hmquant/quant_embedding.pt"
        perf_args=(
            --model_name "${MODEL_NAME}-${MODEL_SIZE}"
            --prefill "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_prefill.hmm"
            --embedding "output/${HOUMO_TARGET}/hmquant/quant_embedding.bin"
            --loop 2
        )
        # Let the tool honor HOUMO_VISIBLE_DEVICES; do not force device 0.
        postmo_perf reranker "${perf_args[@]}" --input 1,255,256,257,513 \
            --dump_file "${SCRIPT_DIR}/reranker_prefill_perf.yaml"
        postmo_perf reranker "${perf_args[@]}" --input 257 \
            --visual "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_visual_m96.hmm" \
            --dump_file "${SCRIPT_DIR}/reranker_visual_perf.yaml"
    else
    python3 demo.py --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE" \
        --output_dir "output/${HOUMO_TARGET}" \
        --embedding_path "output/${HOUMO_TARGET}/hmquant/quant_embedding.pt" \
        --tokenizer_dir "output/${HOUMO_TARGET}/hmquant/hf_config" \
        --ndevice "$NDEVICE" --test-case all
    fi
fi
