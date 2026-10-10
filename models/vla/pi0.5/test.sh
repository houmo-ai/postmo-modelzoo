#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
if [[ ! -f "${MODELS_DIR}/test_common.sh" ]]; then
    echo "Error: test_common.sh not found." >&2
    exit 1
fi
source "${MODELS_DIR}/test_common.sh"

COMMON_PARSE_ARGS_DEFINITION="$(declare -f parse_args)"
eval "${COMMON_PARSE_ARGS_DEFINITION/parse_args/common_parse_args}"
unset COMMON_PARSE_ARGS_DEFINITION

STEP="demo"
CONFIG_PATH="./configs/pi0.5-libero.yml"
MODEL_SPECS_PATH="./model_specs.yml"
MODEL_PATH=""
CONFIG_EXPLICIT=0
MODEL_EXPLICIT=0
DEVICE="0"

show_model_help() {
    echo "  -c, --config            HMATC configuration. Default: ./configs/pi0.5-libero.yml."
    echo "  --model_specs           Download specification. Default: ./model_specs.yml."
    echo "  --model                 Compiled output directory passed to policy demo.py."
    echo "  -d, --device            Single integer chip ID, for example 0. Default: 0."
}

parse_args() {
    local common_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -c|--config)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                CONFIG_PATH="$2"
                CONFIG_EXPLICIT=1
                shift 2
                ;;
            --model_specs|--model-specs)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                MODEL_SPECS_PATH="$2"
                shift 2
                ;;
            --model)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                MODEL_PATH="$2"
                MODEL_EXPLICIT=1
                shift 2
                ;;
            -d|--device)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                DEVICE="$2"
                shift 2
                ;;
            *)
                common_args+=("$1")
                shift
                ;;
        esac
    done
    common_parse_args "${common_args[@]}"
}

parse_args "$@"
if [[ "${CONFIG_EXPLICIT}" -eq 1 && "${MODEL_EXPLICIT}" -eq 1 ]]; then
    echo "Error: --config and --model are mutually exclusive." >&2
    exit 2
fi
cd "${SCRIPT_DIR}"
[[ -f "${CONFIG_PATH}" ]] || { echo "Error: Config not found: ${CONFIG_PATH}" >&2; exit 1; }
[[ -f "${MODEL_SPECS_PATH}" ]] || { echo "Error: Model specs not found: ${MODEL_SPECS_PATH}" >&2; exit 1; }

TEST_VENV_ACTIVE=0
VENV_DIR="pi05_venv"
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${VENV_DIR}"; fi' EXIT
if [[ -f "${SCRIPT_DIR}/requirements.txt" ]]; then
    export PYTHONPATH="${PYTHONPATH:-}"
    setup_python_venv \
        "${VENV_DIR}" \
        "${SCRIPT_DIR}/requirements.txt" \
        "PI0.5 example"
fi

if should_run_step "quant"; then
    if ! should_skip_download; then
        "${TEST_VENV_PYTHON}" get_model.py --model_specs "${MODEL_SPECS_PATH}" --type raw
    fi
    run_hmatc quant -c "${CONFIG_PATH}"
fi

if should_run_step "build"; then
    run_hmatc build -c "${CONFIG_PATH}"
fi

if should_run_step "demo"; then
    if [[ "${STEP}" == "demo" ]] && ! should_skip_download; then
        if [[ "${MODEL_EXPLICIT}" -eq 1 ]]; then
            DEMO_MODEL_PATH="${MODEL_PATH}"
        else
            DEMO_MODEL_PATH="output/xh2"
        fi
        "${TEST_VENV_PYTHON}" get_model.py \
            --model_specs "${MODEL_SPECS_PATH}" \
            --type hmm \
            --extract_dir "${DEMO_MODEL_PATH}"
    fi
    if [[ "${MODEL_EXPLICIT}" -eq 1 ]]; then
        "${TEST_VENV_PYTHON}" demo.py --model "${MODEL_PATH}" --device "${DEVICE}"
    else
        "${TEST_VENV_PYTHON}" demo.py --config "${CONFIG_PATH}" --device "${DEVICE}"
    fi
fi
