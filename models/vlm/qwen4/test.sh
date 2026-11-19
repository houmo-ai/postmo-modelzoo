#!/usr/bin/env bash
# Copyright (c) 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CALLER_DIR="$PWD"
MODELS_DIR="$SCRIPT_DIR"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
[[ -f "${MODELS_DIR}/test_common.sh" ]] || {
    echo "Error: test_common.sh not found." >&2
    exit 1
}
source "${MODELS_DIR}/test_common.sh"

SKIP_DOWNLOAD="false"
MODEL_NAME="qwen3.8"
MODEL_SIZE="flash-next"
NDEVICE=4
DEVICE_IDS=""
CONFIG_PATH="${SCRIPT_DIR}/config.yaml"
MODEL_DIR=""
QUESTION="请描述这张图片。"
MODE="image"
IMAGE_PATHS=()
MAX_NEW_TOKENS=32
RUN_GET_MODEL=false
RUN_QUANT=false
RUN_BUILD=false
RAW_MODEL_DIR="${CALLER_DIR}/Qwen3.8-Flash-Next"
HMONNX_DIR=""
CONTEXT_LENGTH=""
PREFILL_LENGTH=""
NCORE=2
JOBS=""
COMPONENT="all"
PTQ_EXTRA_ARGS=()
EXPORT_FROM_QUANTED_MODEL=false
RUN_DEMO=false
STEP_EXPLICIT=false

show_help() {
    cat <<'HELP'
Usage: bash test.sh [options]
  -s, --step              Step to run: get_model, quant, build, demo (default), or all.
                          all = quant + build + demo; uses the freshly built models.
                          quant/all download raw weights unless --skip_download is set.
                          Demo downloads the HMM package first unless --skip_download is set.
  -name, --model_name     Model name. Default: qwen3.8.
  -size, --model_size     Model size. Default: flash-next.
  -c, --config            Model configuration. Default: models/vlm/qwen4/config.yaml.
  --ndevice               Number of XH2 devices for LLM compilation/inference. Default: 4.
  --device_ids            Comma-separated runtime device IDs. Default: 0,1,2,3.
  --model_dir             HMM package extraction/demo directory. Default: output/xh2.
  --raw-model-dir         Local raw/quantized HF checkpoint. Default: Qwen3.8-Flash-Next.
  --hmonnx-dir            Quantized ONNX package. Default: <model_dir>/hmquant.
  --context_length        Export/download context capacity, e.g. 256k; compilation keeps ONNX capacity.
  --prefill_length        Export/download Prefill chunk length; compilation keeps ONNX length.
  --ncore                 Compiler core count only. Default: 2; HMM download uses config.yaml.
  --j                     Compiler parallel jobs.
  --component             Build all (default), visual, prefill, or decode. Visual uses one device.
  --export-from-quanted-model  Skip quantization and export the HF checkpoint.
  --dump-golden           Generate Golden after export.
  --overwrite             Replace existing PTQ export/output directories.
  --mode                  image (default) or text. Text mode does not load Vision HMMs.
  --image_path            Image path; may be repeated. Default: data/pic/beach.jpeg.
  --question              Image description instruction or text prompt passed to demo.py.
  --max-new-tokens        Maximum generated tokens. Default: 32.
  --skip_download         Skip implicit raw/HMM downloads.
  -h, --help              Show this help message.
HELP
    exit 0
}

add_steps() {
    local value="$1" item
    IFS=',' read -r -a items <<< "${value}"
    for item in "${items[@]}"; do
        case "${item}" in
            get_model) RUN_GET_MODEL=true ;;
            quant) RUN_QUANT=true ;;
            build) RUN_BUILD=true ;;
            demo) RUN_DEMO=true ;;
            all) RUN_QUANT=true; RUN_BUILD=true; RUN_DEMO=true ;;
            *) echo "Error: Unsupported step '${item}', use get_model, quant, build, demo, or all." >&2; exit 2 ;;
        esac
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--step)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            STEP_EXPLICIT=true
            add_steps "$2"
            shift 2
            ;;
        -name|--model_name|--model-name)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            MODEL_NAME="$2"; shift 2
            ;;
        -size|--model_size|--model-size)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            MODEL_SIZE="$2"; shift 2
            ;;
        -c|--config)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            CONFIG_PATH="$2"; shift 2
            ;;
        --ndevice)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            NDEVICE="$2"; shift 2
            ;;
        --device_ids|--device-ids)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            DEVICE_IDS="$2"; shift 2
            ;;
        --model_dir|--model-dir)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            MODEL_DIR="$2"; shift 2
            ;;
        --raw-model-dir|--raw_model_dir)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            RAW_MODEL_DIR="$2"; shift 2 ;;
        --hmonnx-dir|--hmonnx_dir)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            HMONNX_DIR="$2"; shift 2 ;;
        --context_length|--prefill_length|--ncore|--j|--component)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            case "$1" in
                --context_length) CONTEXT_LENGTH="$2" ;;
                --prefill_length) PREFILL_LENGTH="$2" ;;
                --ncore) NCORE="$2" ;;
                --j) JOBS="$2" ;;
                --component) COMPONENT="$2" ;;
            esac
            shift 2 ;;
        --export-from-quanted-model|--dump-golden|--overwrite)
            if [[ "$1" == "--export-from-quanted-model" ]]; then EXPORT_FROM_QUANTED_MODEL=true; fi
            PTQ_EXTRA_ARGS+=("$1"); shift ;;
        --question)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            QUESTION="$2"; shift 2
            ;;
        --mode)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            case "$2" in image|text) MODE="$2" ;; *) echo "Error: --mode must be image or text." >&2; exit 2 ;; esac
            shift 2
            ;;
        --image_path|--image-path)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            IMAGE_PATHS+=("$2"); shift 2
            ;;
        --max-new-tokens)
            [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'." >&2; exit 2; }
            MAX_NEW_TOKENS="$2"; shift 2
            ;;
        --skip_download|--skip-download)
            SKIP_DOWNLOAD=true; shift
            ;;
        -h|--help) show_help ;;
        *) echo "Error: Unknown parameter '$1'. Use --help for supported options." >&2; exit 2 ;;
    esac
done

# With no explicit --step, download the package and run the demo by default.
if [[ "${STEP_EXPLICIT}" == "false" ]]; then
    RUN_DEMO=true
fi

if [[ "${MODEL_NAME}" != "qwen3.8" || "${MODEL_SIZE}" != "flash-next" ]]; then
    echo "Error: Only qwen3.8 flash-next is supported." >&2
    exit 1
fi
if [[ ! "${NDEVICE}" =~ ^[0-9]+$ || "${NDEVICE}" -le 0 ]]; then
    echo "Error: --ndevice must be positive." >&2
    exit 1
fi
if [[ ! "${MAX_NEW_TOKENS}" =~ ^[0-9]+$ || "${MAX_NEW_TOKENS}" -le 0 ]]; then
    echo "Error: --max-new-tokens must be a positive integer." >&2
    exit 1
fi
if [[ -z "${DEVICE_IDS}" ]]; then
    DEVICE_IDS="$(seq -s, 0 "$((NDEVICE - 1))")"
fi
if [[ "$(tr ',' '\n' <<< "${DEVICE_IDS}" | sort -u | wc -l)" -ne "${NDEVICE}" ]] \
    || [[ "$(tr ',' '\n' <<< "${DEVICE_IDS}" | grep -Ec '^[0-9]+$')" -ne "${NDEVICE}" ]]; then
    echo "Error: --device_ids must contain exactly ${NDEVICE} unique non-negative IDs." >&2
    exit 1
fi
if [[ "${RUN_GET_MODEL}" == "true" && ( "${RUN_QUANT}" == "true" || "${RUN_BUILD}" == "true" ) ]]; then
    echo "Error: get_model downloads HMMs; run it separately from quant/build." >&2
    exit 2
fi
if [[ "${SKIP_DOWNLOAD}" == "true" && "${RUN_GET_MODEL}" == "true" ]]; then
    echo "Error: --skip_download cannot be combined with --step get_model." >&2
    exit 2
fi

if [[ "${RUN_BUILD}" == "true" && "${RUN_QUANT}" != "true" && ( -n "${CONTEXT_LENGTH}" || -n "${PREFILL_LENGTH}" ) ]]; then
    echo "Error: build cannot change context/prefill lengths; re-export with ptq.py first." >&2
    exit 2
fi

check_houmo_target xh2
if [[ "${CONFIG_PATH}" != /* ]]; then CONFIG_PATH="${CALLER_DIR}/${CONFIG_PATH}"; fi
if [[ -n "${MODEL_DIR}" && "${MODEL_DIR}" != /* ]]; then MODEL_DIR="${CALLER_DIR}/${MODEL_DIR}"; fi
if [[ "${RAW_MODEL_DIR}" != /* ]]; then RAW_MODEL_DIR="${CALLER_DIR}/${RAW_MODEL_DIR}"; fi
if [[ -n "${HMONNX_DIR}" && "${HMONNX_DIR}" != /* ]]; then HMONNX_DIR="${CALLER_DIR}/${HMONNX_DIR}"; fi
for index in "${!IMAGE_PATHS[@]}"; do
    if [[ "${IMAGE_PATHS[index]}" != /* ]]; then
        IMAGE_PATHS[index]="${CALLER_DIR}/${IMAGE_PATHS[index]}"
    fi
done
[[ -f "${CONFIG_PATH}" ]] || { echo "Error: Config not found: ${CONFIG_PATH}" >&2; exit 1; }

cd "${SCRIPT_DIR}"
# Let the shared dependency checker see the selected local stages.
should_run_step() {
    case "$1" in
        quant) [[ "$RUN_QUANT" == true ]] ;;
        build) [[ "$RUN_BUILD" == true ]] ;;
        demo) [[ "$RUN_DEMO" == true ]] ;;
        *) return 1 ;;
    esac
}
check_step_python_packages
PYTHON_BIN="${TEST_VENV_PYTHON:-$(command -v python3)}"
[[ -n "${PYTHON_BIN}" ]] || { echo "Error: python3 not found." >&2; exit 1; }

download_model() {
    local args=(--config "${CONFIG_PATH}" --type hmm --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --ndevice "${NDEVICE}")
    if [[ -n "${MODEL_DIR}" ]]; then args+=(--extract_dir "${MODEL_DIR}"); fi
    if [[ -n "${CONTEXT_LENGTH}" ]]; then args+=(--context_length "${CONTEXT_LENGTH}"); fi
    if [[ -n "${PREFILL_LENGTH}" ]]; then args+=(--prefill_length "${PREFILL_LENGTH}"); fi
    echo "Download Qwen3.8-Flash-Next HMM package."
    "${PYTHON_BIN}" get_model.py "${args[@]}"
}

if [[ "${RUN_GET_MODEL}" == "true" ]]; then
    download_model
elif [[ "${RUN_DEMO}" == "true" && "${RUN_BUILD}" != "true" && "${SKIP_DOWNLOAD}" != "true" ]]; then
    download_model
fi

OUTPUT_DIR="${MODEL_DIR:-${SCRIPT_DIR}/output/xh2}"
HMONNX_DIR="${HMONNX_DIR:-${OUTPUT_DIR}/hmquant}"
PTQ_ARGS=(--config "${CONFIG_PATH}" --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}"
          --model_dir "${RAW_MODEL_DIR}" --output_dir "${HMONNX_DIR}")
BUILD_ARGS=(--config "${CONFIG_PATH}" --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}"
            --model_dir "${HMONNX_DIR}" --output_dir "${OUTPUT_DIR}"
            --ndevice "${NDEVICE}" --ncore "${NCORE}" --component "${COMPONENT}")
if [[ -n "${CONTEXT_LENGTH}" ]]; then
    PTQ_ARGS+=(--context_length "${CONTEXT_LENGTH}")
fi
if [[ -n "${PREFILL_LENGTH}" ]]; then
    PTQ_ARGS+=(--prefill_length "${PREFILL_LENGTH}")
fi
if [[ -n "${JOBS}" ]]; then BUILD_ARGS+=(--j "${JOBS}"); fi
if [[ "${RUN_QUANT}" == "true" ]]; then
    check_gpu require
    if [[ "${SKIP_DOWNLOAD}" != "true" && "${EXPORT_FROM_QUANTED_MODEL}" != "true" ]]; then
        echo "Download Qwen3.8-Flash-Next raw checkpoint to ${RAW_MODEL_DIR}."
        "${PYTHON_BIN}" get_model.py --config "${CONFIG_PATH}" --type raw \
            --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" \
            --raw-model-dir "${RAW_MODEL_DIR}"
    fi
    "${PYTHON_BIN}" ptq.py "${PTQ_ARGS[@]}" "${PTQ_EXTRA_ARGS[@]}"
fi
if [[ "${RUN_BUILD}" == "true" ]]; then
    "${PYTHON_BIN}" build.py "${BUILD_ARGS[@]}" --stage build
fi

if [[ "${RUN_DEMO}" == "true" ]]; then
    demo_args=(
        --config "${CONFIG_PATH}"
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --ndevice "${NDEVICE}"
        --device_ids "${DEVICE_IDS}"
        --question "${QUESTION}"
        --mode "${MODE}"
        --max-new-tokens "${MAX_NEW_TOKENS}"
        --do-argmax true
    )
    if [[ -n "${MODEL_DIR}" ]]; then demo_args+=(--model_dir "${MODEL_DIR}"); fi
    if [[ ${#IMAGE_PATHS[@]} -gt 0 ]]; then demo_args+=(--image_path "${IMAGE_PATHS[@]}"); fi
    echo "Run Qwen3.8-Flash-Next HMM inference."
    "${PYTHON_BIN}" demo.py "${demo_args[@]}"
fi
