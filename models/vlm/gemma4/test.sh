#!/usr/bin/env bash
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
CONFIG_PATH="./configs/gemma4-e2b.yml"
CONFIG_PATH_EXPLICIT="false"
MODEL_SPECS_PATH="./model_specs.yml"
MODEL_PATH=""
SKIP_DOWNLOAD="false"
SYSTEM_PROMPT_ARGS=()
DEMO_ARGS=()

show_model_help() {
    echo "                          Optional -name/-size override get_model.py when set; defaults come from --config."
    echo "  -c, --config            Configuration file path relative to the Gemma4 directory."
    echo "                          Default: ./configs/gemma4-e2b.yml. Choices: configs/gemma4-e2b.yml, gemma4-e4b.yml,"
    echo "                          gemma4-26b-a4b.yml, gemma4-26b-a4b-mtp.yml,"
    echo "                          gemma4-31b.yml, gemma4-31b-mtp.yml."
    echo "  --model_specs           Download/release specification. Default: ./model_specs.yml."
    echo "  --model                 Explicit Demo model directory; mutually exclusive with --config."
    echo "  -d, --device            Comma-separated runtime device IDs passed to demo.py. Default: 0."
    echo "  --question              Question passed to demo.py."
    echo "  --image                 Image path passed to demo.py; pass an empty string for text-only input."
    echo "  --audio                 Audio path passed to demo.py; pass an empty string for text-only input."
    echo "  --max-new-tokens        Maximum generated tokens passed to demo.py."
    echo "  --enable-thinking       Enable thinking mode in demo.py."
    echo "  --ndevice               Override get_model.py download device count. Not forwarded to demo.py."
    echo "  --context_length        Override the context length used by get_model.py."
    echo "  --prefill_length        Override the prefill length used by get_model.py."
    echo "  --system_prompt, --system-prompt"
    echo "                          System prompt passed to demo.py. Demo step only."
}

parse_args() {
    local common_args=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -c|--config)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                CONFIG_PATH="$2"
                CONFIG_PATH_EXPLICIT="true"
                shift 2
                ;;
            --model_specs|--model-specs)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                MODEL_SPECS_PATH="$2"
                shift 2
                ;;
            --model)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                MODEL_PATH="$2"
                shift 2
                ;;
            -d|--device)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                DEMO_ARGS+=(--device "$2")
                shift 2
                ;;
            --question|--image|--audio|--max-new-tokens)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                DEMO_ARGS+=("$1" "$2")
                shift 2
                ;;
            --enable-thinking)
                DEMO_ARGS+=("$1")
                shift
                ;;
            *)
                common_args+=("$1")
                shift
                ;;
        esac
    done

    common_parse_args "${common_args[@]}"

    if [[ "${CONFIG_PATH_EXPLICIT}" == "true" && -n "${MODEL_PATH}" ]]; then
        echo "Error: --model and --config are mutually exclusive" >&2
        exit 1
    fi
}

parse_args "$@"

run_get_model() {
    local file_type="$1"
    local get_model_args=(--config "${CONFIG_PATH}" --model_specs "${MODEL_SPECS_PATH}" --type "${file_type}")

    if [[ -n "${MODEL_NAME:-}" ]]; then
        get_model_args+=(--model_name "${MODEL_NAME}")
    fi
    if [[ -n "${MODEL_SIZE:-}" ]]; then
        get_model_args+=(--model_size "${MODEL_SIZE}")
    fi
    if [[ -n "${BATCH:-}" ]]; then
        get_model_args+=(--batch "${BATCH}")
    fi
    if [[ -n "${NDEVICE:-}" ]]; then
        get_model_args+=(--ndevice "${NDEVICE}")
    fi
    if [[ -n "${CONTEXT_LENGTH:-}" ]]; then
        get_model_args+=(--context_length "${CONTEXT_LENGTH}")
    fi
    if [[ -n "${PREFILL_LENGTH:-}" ]]; then
        get_model_args+=(--prefill_length "${PREFILL_LENGTH}")
    fi

    "${TEST_VENV_PYTHON}" get_model.py "${get_model_args[@]}"
}

cd "${SCRIPT_DIR}"

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Error: Config file not found: ${CONFIG_PATH}" >&2
    exit 1
fi
if [[ ! -f "${MODEL_SPECS_PATH}" ]]; then
    echo "Error: Model specs file not found: ${MODEL_SPECS_PATH}" >&2
    exit 1
fi

TEST_VENV_ACTIVE=0
dir_path="gemma4_venv"
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${dir_path}"; fi' EXIT

if [[ -f "${SCRIPT_DIR}/requirements.txt" ]]; then
    export PYTHONPATH="${PYTHONPATH:-}"
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "Gemma4 demo"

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
    echo "Start model quantization."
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

    echo "Execute python demo."
    if [[ -n "${MODEL_PATH}" ]]; then
        demo_args=(--model "${MODEL_PATH}")
    else
        demo_args=(-c "${CONFIG_PATH}")
    fi
    demo_args+=("${DEMO_ARGS[@]}")
    demo_args+=("${SYSTEM_PROMPT_ARGS[@]}")
    "${TEST_VENV_PYTHON}" demo.py "${demo_args[@]}"
fi
