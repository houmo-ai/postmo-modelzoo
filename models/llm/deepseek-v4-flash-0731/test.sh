#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
[[ -f "${MODELS_DIR}/test_common.sh" ]] || {
    echo "Error: test_common.sh not found." >&2
    exit 1
}
source "${MODELS_DIR}/test_common.sh"

COMMON_PARSE_ARGS_DEFINITION="$(declare -f parse_args)"
eval "${COMMON_PARSE_ARGS_DEFINITION/parse_args/common_parse_args}"
unset COMMON_PARSE_ARGS_DEFINITION

STEP="demo"
CONFIG_PATH="./configs/deepseek-v4-flash-0731.yml"
CONFIG_PATH_EXPLICIT="false"
MODEL_SPECS_PATH="./model_specs.yml"
MODEL_PATH=""
DEVICE="0,1,2,3"
DEVICE_EXPLICIT="false"
SKIP_DOWNLOAD="false"

show_model_help() {
    echo "  -c, --config            HMATC configuration. Default: ./configs/deepseek-v4-flash-0731.yml."
    echo "  --model_specs           Download/release specification. Default: ./model_specs.yml."
    echo "  --model                 Artifact root; mutually exclusive with explicit --config."
    echo "  --backend               Runtime backend: hmm (default)."
    echo "  -d, --device            Runtime device IDs. Default: 0,1,2,3."
    echo "  --ndevice               Override build and download device count."
}

parse_args() {
    local common_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -c|--config)
                [[ $# -ge 2 ]] || {
                    echo "Error: Missing value for '$1'" >&2
                    exit 2
                }
                CONFIG_PATH="$2"
                CONFIG_PATH_EXPLICIT="true"
                shift 2
                ;;
            --model_specs|--model-specs)
                [[ $# -ge 2 ]] || {
                    echo "Error: Missing value for '$1'" >&2
                    exit 2
                }
                MODEL_SPECS_PATH="$2"
                shift 2
                ;;
            --model)
                [[ $# -ge 2 ]] || {
                    echo "Error: Missing value for '$1'" >&2
                    exit 2
                }
                MODEL_PATH="$2"
                shift 2
                ;;
            -d|--device)
                [[ $# -ge 2 ]] || {
                    echo "Error: Missing value for '$1'" >&2
                    exit 2
                }
                DEVICE="$2"
                DEVICE_EXPLICIT="true"
                shift 2
                ;;
            *)
                common_args+=("$1")
                shift
                ;;
        esac
    done
    common_parse_args "${common_args[@]}"
    if [[ -n "${NDEVICE}" && "${DEVICE_EXPLICIT}" == "false" ]]; then
        DEVICE="$(get_devices_param "${NDEVICE}")"
    fi
    if [[ "${CONFIG_PATH_EXPLICIT}" == "true" && -n "${MODEL_PATH}" ]]; then
        echo "Error: --model and --config are mutually exclusive" >&2
        exit 2
    fi
}

run_get_model() {
    local file_type="$1"
    local args=(
        --model_specs "${MODEL_SPECS_PATH}"
        --config "${CONFIG_PATH}"
        --type "${file_type}"
    )
    [[ -z "${MODEL_NAME}" ]] || args+=(--model_name "${MODEL_NAME}")
    [[ -z "${MODEL_SIZE}" ]] || args+=(--model_size "${MODEL_SIZE}")
    [[ -z "${NDEVICE}" ]] || args+=(--ndevice "${NDEVICE}")
    "${TEST_VENV_PYTHON}" get_model.py "${args[@]}"
}

parse_args "$@"
if [[ -n "${BACKEND:-}" && "${BACKEND}" != "hmm" ]]; then
    echo "Error: Unsupported backend: ${BACKEND}; only hmm is supported." >&2
    exit 2
fi
cd "${SCRIPT_DIR}"
[[ -f "${CONFIG_PATH}" ]] || {
    echo "Error: Config not found: ${CONFIG_PATH}" >&2
    exit 1
}
[[ -f "${MODEL_SPECS_PATH}" ]] || {
    echo "Error: Model specs not found: ${MODEL_SPECS_PATH}" >&2
    exit 1
}

TEST_VENV_ACTIVE=0
dir_path="deepseek_v4_flash_venv"
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${dir_path}"; fi' EXIT
export PYTHONPATH="${PYTHONPATH:-}"
setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "DeepSeek-V4 Flash demo"
check_step_python_packages || exit 1

if should_run_step "quant"; then
    if ! should_skip_download; then
        echo "Download raw DeepSeek model."
        run_get_model raw
    fi
    echo "Export DeepSeek HMONNX from the configured quantized checkpoint."
    run_hmatc quant -c "${CONFIG_PATH}"
fi

if should_run_step "build"; then
    echo "Start DeepSeek compilation."
    build_args=(-c "${CONFIG_PATH}")
    [[ -z "${NDEVICE}" ]] || build_args+=(--ndevice "${NDEVICE}")
    run_hmatc build "${build_args[@]}"
fi

if should_run_step "demo"; then
    if [[ "${STEP}" == "demo" && -z "${MODEL_PATH}" ]] && ! should_skip_download; then
        echo "Download pre-compiled DeepSeek model."
        run_get_model hmm
    fi
    demo_args=(--device "${DEVICE}")
    if [[ -n "${MODEL_PATH}" ]]; then
        demo_args+=(--model "${MODEL_PATH}")
    else
        demo_args+=(-c "${CONFIG_PATH}")
    fi
    "${TEST_VENV_PYTHON}" demo.py "${demo_args[@]}"
fi
