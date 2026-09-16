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
MODEL_NAME="qwen3.5"
MODEL_SIZE="9b"
BATCH=4
NDEVICE=1
REQUEST_COUNT=8

show_multibatch_help() {
    cat <<'EOF'
Usage: test.sh [options]
  -s, --step              Step to run. Default: demo. Choices: demo, build, all.
  -name, --model_name     Model name. Fixed: qwen3.5.
  -size, --model_size     Model size. Fixed: 9b.
  -b, --batch             Compiled graph batch size. Fixed: 4.
  --request               Total demo request count. Default: 8.
  --ndevice               Number of devices. Fixed: 1.
  --context_length        Context length used by build.py.
  --prefill_length        Prefill length used by build.py.
  --quant_type            Quantization type used to download the HMM.
  --skip_download         Reuse locally prepared model files.
  --do-argmax             Pass --do-argmax through to demo.py. Default sampling is unchanged.
  -h, --help              Show this help message.
EOF
}

# The shared parser reserves --batch for model graph configuration. This demo
# uses --request for the total number of requests.
PARSER_ARGS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" == "-h" || "$1" == "--help" ]]; then
        show_multibatch_help
        exit 0
    elif [[ "$1" == "--request" ]]; then
        if [[ $# -lt 2 ]]; then
            echo "Error: Missing value for parameter '--request'." >&2
            exit 1
        fi
        REQUEST_COUNT="$2"
        shift 2
    else
        PARSER_ARGS+=("$1")
        shift
    fi
done

parse_args "${PARSER_ARGS[@]}"
check_houmo_target "xh2"

if [[ "${MODEL_NAME}" != "qwen3.5" || "${MODEL_SIZE}" != "9b" ]]; then
    echo "Error: qwen_multibatch only supports qwen3.5-9b." >&2
    exit 1
fi
if [[ "${BATCH}" != "4" ]]; then
    echo "Error: qwen_multibatch only supports graph batch 4." >&2
    exit 1
fi
if [[ ! "${REQUEST_COUNT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: qwen_multibatch requires --request greater than zero." >&2
    exit 1
fi
if [[ "${NDEVICE}" != "1" ]]; then
    echo "Error: qwen_multibatch requires exactly one device." >&2
    exit 1
fi
if [[ "${MTP}" == "true" || "${LORA}" == "true" ]]; then
    echo "Error: qwen_multibatch does not support MTP or LoRA mode." >&2
    exit 1
fi
if [[ ",${STEP}," == *,quant,* ]]; then
    echo "Error: qwen_multibatch does not provide a quantization workflow." >&2
    exit 1
fi

cd "${SCRIPT_DIR}"

TEST_VENV_ACTIVE=0
VENV_DIR="qwen_multibatch_venv"
trap 'cleanup_python_venv "${VENV_DIR}"' EXIT
setup_python_venv "${VENV_DIR}" "${SCRIPT_DIR}/requirements.txt" "${VENV_DIR} demo"
check_step_python_packages || exit 1

if should_run_step "build"; then
    echo "Start model compilation (${MODEL_NAME}-${MODEL_SIZE}, graph batch ${BATCH})."
    BUILD_ARGS=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --batch "${BATCH}"
        --ndevice "${NDEVICE}"
    )
    if [[ -n "${CONTEXT_LENGTH}" ]]; then
        BUILD_ARGS+=(--context_length "${CONTEXT_LENGTH}")
    fi
    if [[ -n "${PREFILL_LENGTH}" ]]; then
        BUILD_ARGS+=(--prefill_length "${PREFILL_LENGTH}")
    fi
    python3 build.py "${BUILD_ARGS[@]}"
fi

if should_run_step "demo"; then
    if ! should_skip_download; then
        echo "Download pre-compiled model (${MODEL_NAME}-${MODEL_SIZE}, graph batch ${BATCH})."
        GET_MODEL_ARGS=(
            --type hmm
            --model_name "${MODEL_NAME}"
            --model_size "${MODEL_SIZE}"
            --batch "${BATCH}"
            --ndevice "${NDEVICE}"
        )
        if [[ -n "${QUANT_TYPE}" ]]; then
            GET_MODEL_ARGS+=(--quant_type "${QUANT_TYPE}")
        fi
        python3 get_model.py "${GET_MODEL_ARGS[@]}"
    fi

    echo "Execute multi-batch demo with ${REQUEST_COUNT} requests."
    python3 demo.py --request "${REQUEST_COUNT}" "${DO_ARGMAX_ARGS[@]}"
fi
