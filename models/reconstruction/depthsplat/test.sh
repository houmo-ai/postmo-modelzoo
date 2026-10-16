#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../../test_common.sh
source "${SCRIPT_DIR}/../../test_common.sh"

COMMON_PARSE_ARGS_DEFINITION="$(declare -f parse_args)"
eval "${COMMON_PARSE_ARGS_DEFINITION/parse_args/common_parse_args}"
unset COMMON_PARSE_ARGS_DEFINITION

STEP="demo"
VARIANT="2v"

show_help() {
    echo "Usage: $0 [options]"
    echo "Options:"
    echo "  -s, --step              Step to run: demo (default), quant, build, or all."
    echo "                          Supports comma-separated values or repeated flags."
    echo "  --variant               Model variant: 2v (default) or 6v."
    echo "  --skip_download         Use previously downloaded models and data."
    echo "  -h, --help              Show this help message."
    exit 0
}

parse_args() {
    local common_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --variant)
                if [[ $# -lt 2 || "$2" == -* ]]; then
                    echo "Error: --variant requires 2v or 6v." >&2
                    exit 1
                fi
                VARIANT="$2"
                shift 2
                ;;
            *)
                common_args+=("$1")
                shift
                ;;
        esac
    done
    common_parse_args "${common_args[@]}"
    case "${VARIANT}" in
        2v|6v) ;;
        *) echo "Error: Unsupported variant '${VARIANT}' (expected 2v or 6v)." >&2; exit 1 ;;
    esac
}
parse_args "$@"

cd "${SCRIPT_DIR}"
CONFIG_PATH="${SCRIPT_DIR}/config_${VARIANT}.yml"
TEST_VENV_ACTIVE=0
VENV_DIR="${SCRIPT_DIR}/output_venv"
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${VENV_DIR}"; fi' EXIT
export PYTHONPATH="${PYTHONPATH:-}"
setup_python_venv "${VENV_DIR}" "${SCRIPT_DIR}/requirements.txt" "DepthSplat demo"

if should_run_step quant; then
    if ! should_skip_download; then
        echo "Download raw model and data."
        "${TEST_VENV_PYTHON}" get_model.py --type raw --variant "${VARIANT}"
    fi
    echo "Start model quantization."
    run_hmatc quant -c "${CONFIG_PATH}"
fi

if should_run_step build; then
    echo "Start model compilation."
    run_hmatc build -c "${CONFIG_PATH}"
fi

if should_run_step demo; then
    if [[ "${STEP}" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model and data."
        "${TEST_VENV_PYTHON}" get_model.py --type hmm --variant "${VARIANT}"
    fi
    echo "Execute Python demo."
    "${TEST_VENV_PYTHON}" demo.py --variant "${VARIANT}"
fi
