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
CONFIG_PATH="./configs/ornith-1.0-35b-a3b.yml"
MODEL_SPECS_PATH="./model_specs.yml"
MODEL_PATH=""
DEVICE=""
SKIP_DOWNLOAD="false"
SYSTEM_PROMPT_ARGS=()

show_model_help() {
    echo "  -c, --config            HMATC configuration."
    echo "                          Default: ./configs/ornith-1.0-35b-a3b.yml."
    echo "  --model_specs           Download/release specification. Default: ./model_specs.yml."
    echo "  --model                 Compiled artifact directory passed to demo.py."
    echo "                          Omit to use demo.py's default: output/xh2."
    echo "  --ndevice               Override get_model.py release lookup device count."
    echo "  -d, --device            Up to 4 demo runtime device IDs, e.g. 0, 1, or 0,1,2,3."
    echo "  --backend               Demo backend: hmm or hmonnx. Default: hmm."
    echo "  --context_length        Override get_model.py release lookup context length."
    echo "  --prefill_length        Override get_model.py release lookup prefill length."
    echo "  --system_prompt, --system-prompt"
    echo "                          System prompt passed to demo.py."
}

parse_args() {
    local common_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -c|--config)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                CONFIG_PATH="$2"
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

run_get_model() {
    local file_type="$1"
    local args=(--model_specs "${MODEL_SPECS_PATH}" --config "${CONFIG_PATH}" --type "${file_type}")
    [[ -z "${MODEL_NAME:-}" ]] || args+=(--model_name "${MODEL_NAME}")
    [[ -z "${MODEL_SIZE:-}" ]] || args+=(--model_size "${MODEL_SIZE}")
    [[ -z "${BATCH:-}" ]] || args+=(--batch "${BATCH}")
    [[ -z "${NDEVICE:-}" ]] || args+=(--ndevice "${NDEVICE}")
    [[ -z "${CONTEXT_LENGTH:-}" ]] || args+=(--context_length "${CONTEXT_LENGTH}")
    [[ -z "${PREFILL_LENGTH:-}" ]] || args+=(--prefill_length "${PREFILL_LENGTH}")
    [[ -z "${QUANT_TYPE:-}" ]] || args+=(--quant_type "${QUANT_TYPE}")
    "${TEST_VENV_PYTHON}" get_model.py "${args[@]}"
}

parse_args "$@"
cd "${SCRIPT_DIR}"
[[ -f "${CONFIG_PATH}" ]] || { echo "Error: Config not found: ${CONFIG_PATH}" >&2; exit 1; }
[[ -f "${MODEL_SPECS_PATH}" ]] || { echo "Error: Model specs not found: ${MODEL_SPECS_PATH}" >&2; exit 1; }

TEST_VENV_ACTIVE=0
dir_path="ornith_venv"
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${dir_path}"; fi' EXIT
if [[ -f "${SCRIPT_DIR}/requirements.txt" ]]; then
    export PYTHONPATH="${PYTHONPATH:-}"
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "Ornith demo"
    gptq_requirements="${HOUMO_EXAMPLES_PATH:-}/hmodel/gptqmodel/requirements.txt"
    if [[ -n "${HOUMO_EXAMPLES_PATH:-}" && -f "${gptq_requirements}" ]]; then
        "${TEST_VENV_PYTHON}" -m pip install -r "${gptq_requirements}"
    fi
fi

check_step_python_packages || exit 1

if should_run_step "quant"; then
    if ! should_skip_download; then
        echo "Download raw model."
        run_get_model raw
    fi
    echo "Start model quantization through the xh2modelzoo unified interface."
    run_hmatc quant -c "${CONFIG_PATH}"
fi

if should_run_step "build"; then
    echo "Start model compilation."
    run_hmatc build -c "${CONFIG_PATH}"
fi

if should_run_step "demo"; then
    if [[ "${STEP}" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model."
        run_get_model hmm
    fi
    demo_args=(--backend "${BACKEND:-hmm}")
    if [[ -n "${MODEL_PATH}" ]]; then
        demo_args+=(--model "${MODEL_PATH}")
    fi
    if [[ -n "${DEVICE}" ]]; then
        demo_args+=(--device "${DEVICE}")
    elif [[ -n "${NDEVICE:-}" ]]; then
        demo_args+=(--device "$(get_devices_param "${NDEVICE}")")
    fi
    demo_args+=("${SYSTEM_PROMPT_ARGS[@]}")
    echo "Execute Python demo."
    "${TEST_VENV_PYTHON}" demo.py "${demo_args[@]}"
fi
