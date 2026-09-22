#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
source "${MODELS_DIR}/test_common.sh"

STEP="demo"
SKIP_DOWNLOAD="false"
MODEL_NAME="qwen3.8-pipeline"
MODEL_SIZE="27b"
NDEVICE=2

show_model_help() {
    echo "                          Name/size is fixed to qwen3.8-pipeline-27b."
    echo "                          Quant is not supported. --step all is treated as demo. Build cannot be combined with other steps."
    echo "                          MTP, LoRA, and multi-batch are rejected."
    echo "  --ndevice               Number of devices. Fixed: 2. Demo uses 2; build.py is called with --ndevice 1 --split_num 2."
    echo "  --context_length        Context length passed to build.py. Build step only."
    echo "  --prefill_length        Prefill length passed to build.py. Build step only."
    echo "  --do-argmax             Passed to demo.py. Demo step only."
}

parse_args "$@"
check_houmo_target "xh2"

if [[ "${STEP}" == "all" ]]; then
    STEP="demo"
elif [[ ",${STEP}," == *,build,* && "${STEP}" != "build" ]]; then
    echo "Error: build can only be run as a standalone step." >&2
    exit 1
fi

if [[ -n "${MODEL_NAME}" && "${MODEL_NAME}" != "qwen3.8-pipeline" ]]; then
    echo "Error: qwen_pipeline only supports model_name=qwen3.8-pipeline." >&2
    exit 1
fi
if [[ -n "${MODEL_SIZE}" && "${MODEL_SIZE}" != "27b" ]]; then
    echo "Error: qwen_pipeline only supports model_size=27b." >&2
    exit 1
fi
if [[ "${NDEVICE}" != "2" ]]; then
    echo "Error: qwen_pipeline requires exactly 2 devices." >&2
    exit 1
fi
if [[ "${MTP}" == "true" || "${LORA}" == "true" || "${MULTI_BATCH}" == "true" ]]; then
    echo "Error: qwen_pipeline does not support MTP, LoRA, or multi-batch mode." >&2
    exit 1
fi
if should_run_step "quant"; then
    echo "Error: qwen_pipeline does not provide a quantization workflow; refer to ../README.MD." >&2
    exit 1
fi

cd "${SCRIPT_DIR}"

TEST_VENV_ACTIVE=0
VENV_DIR="qwen_pipeline_venv"
trap 'cleanup_python_venv "${VENV_DIR}"' EXIT
setup_python_venv "${VENV_DIR}" "${SCRIPT_DIR}/requirements.txt" "${VENV_DIR} demo"
check_step_python_packages || exit 1

if should_run_step "build"; then
    echo "Start Qwen3.8 Pipeline split and build."
    BUILD_ARGS=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --ndevice 1
        --split_num 2
    )
    if [[ -n "${NCORE:-}" ]]; then
        BUILD_ARGS+=(--ncore "${NCORE}")
    fi
    if [[ -n "${CONTEXT_LENGTH:-}" ]]; then
        BUILD_ARGS+=(--context_length "${CONTEXT_LENGTH}")
    fi
    if [[ -n "${PREFILL_LENGTH:-}" ]]; then
        BUILD_ARGS+=(--prefill_length "${PREFILL_LENGTH}")
    fi
    python3 build.py "${BUILD_ARGS[@]}"
fi

if should_run_step "demo"; then
    if ! should_skip_download; then
        echo "Download pre-compiled Qwen3.8 Pipeline HMM model."
        python3 get_model.py \
            --type hmm \
            --download_dir . \
            --extract_dir "output/${HOUMO_TARGET}"
    fi

    echo "Execute Qwen3.8 Pipeline demo with ${NDEVICE} devices."
    python3 demo.py --ndevice "${NDEVICE}" "${DO_ARGMAX_ARGS[@]}"
fi
