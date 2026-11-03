#!/usr/bin/env bash
# Copyright (c) 2026 HOUMO AI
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

CONFIG_PATH="./config.yaml"
MODEL_PATH=""
parse_args() {
    local common_args=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -c|--config)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                CONFIG_PATH="$2"
                shift 2
                ;;
            --model_dir)
                [[ $# -ge 2 ]] || { echo "Error: Missing value for '$1'" >&2; exit 2; }
                MODEL_PATH="$2"
                shift 2
                ;;
            *) common_args+=("$1"); shift ;;
        esac
    done
    common_parse_args "${common_args[@]}"
}

STEP=demo
SKIP_DOWNLOAD=false
MODEL_NAME=xing4.0
MODEL_SIZE=29b-a4b
NDEVICE=1
show_model_help() {
    echo '                          Xing4.0-29B-A4B; quantization requires local raw weights.'
    echo '  -c, --config            Model configuration. Default: ./config.yaml.'
    echo '  --context_length        Override export/build context capacity.'
    echo '  --prefill_length        Override export/build Prefill chunk length.'
    echo '  --model_dir             HMM directory for demo; defaults to config output_dir.'
}
parse_args "$@"
[[ "$MODEL_NAME" == xing4.0 && "$MODEL_SIZE" == 29b-a4b ]] || {
    echo 'Error: Only xing4.0 29b-a4b is supported.' >&2; exit 1;
}
check_houmo_target xh2
cd "$SCRIPT_DIR"
[[ -f "$CONFIG_PATH" ]] || { echo "Error: Config not found: $CONFIG_PATH" >&2; exit 1; }
if [[ -n "${BACKEND:-}" && "$BACKEND" != hmm ]]; then
    echo "Error: test.sh supports backend hmm; use demo.py directly for hmonnx." >&2
    exit 2
fi
TEST_VENV_ACTIVE=0
dir_path=xing4_0_venv
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${dir_path}"; fi' EXIT
export PYTHONPATH="${PYTHONPATH:-}"
setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "Xing4.0 demo"
check_step_python_packages
PTQ_ARGS=(--config "$CONFIG_PATH" --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE")
BUILD_ARGS=(--config "$CONFIG_PATH" --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE" --ndevice "$NDEVICE")
if [[ -n "$CONTEXT_LENGTH" ]]; then
    PTQ_ARGS+=(--context_length "$CONTEXT_LENGTH")
    context_tokens="$("${TEST_VENV_PYTHON}" -c 'import sys; from hmatc.utils.utils import parse_context_length; print(parse_context_length(sys.argv[1]))' "$CONTEXT_LENGTH")"
    BUILD_ARGS+=(--context_length "$context_tokens")
fi
if [[ -n "$PREFILL_LENGTH" ]]; then
    PTQ_ARGS+=(--prefill_length "$PREFILL_LENGTH")
    BUILD_ARGS+=(--prefill_length "$PREFILL_LENGTH")
fi
if should_run_step quant; then
    check_gpu require
    [[ -f Xing4.0-29B-A4B/config.json ]] || {
        echo 'Prepare the original HF model at ./Xing4.0-29B-A4B (a symlink is supported).' >&2
        exit 1
    }
    echo "Start Xing4.0 quantization and HMONNX export."
    "${TEST_VENV_PYTHON}" ptq.py "${PTQ_ARGS[@]}"
fi
if should_run_step build; then
    echo "Start Xing4.0 compilation."
    "${TEST_VENV_PYTHON}" build.py "${BUILD_ARGS[@]}" --stage build
fi
if should_run_step demo; then
    DEMO_ARGS=()
    if [[ -n "$MODEL_PATH" ]]; then DEMO_ARGS+=(--model_dir "$MODEL_PATH"); fi
    if [[ "$STEP" == demo ]] && ! should_skip_download; then
        DOWNLOAD_ARGS=(--config "$CONFIG_PATH" --type hmm --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE" --ndevice "$NDEVICE")
        if [[ -n "$CONTEXT_LENGTH" ]]; then DOWNLOAD_ARGS+=(--context_length "$CONTEXT_LENGTH"); fi
        if [[ -n "$PREFILL_LENGTH" ]]; then DOWNLOAD_ARGS+=(--prefill_length "$PREFILL_LENGTH"); fi
        if [[ -n "$MODEL_PATH" ]]; then DOWNLOAD_ARGS+=(--extract_dir "$MODEL_PATH"); fi
        "${TEST_VENV_PYTHON}" get_model.py "${DOWNLOAD_ARGS[@]}"
    fi
    echo "Execute Xing4.0 demo."
    "${TEST_VENV_PYTHON}" demo.py --config "$CONFIG_PATH" --backend hmm --model_name "$MODEL_NAME" --model_size "$MODEL_SIZE" \
        --ndevice "$NDEVICE" --max-new-tokens 256 --do-argmax true "${DEMO_ARGS[@]}" "${SYSTEM_PROMPT_ARGS[@]}"
fi
