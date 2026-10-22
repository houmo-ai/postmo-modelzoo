#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
source "${MODELS_DIR}/test_common.sh"

STEP="demo"
SKIP_DOWNLOAD="false"
MODEL_NAME="minicpm-v-4.7"
MODEL_SIZE="35b-a3b"
NDEVICE=1
DSPARK="false"

show_help() {
    cat <<'HELP'
Usage: test.sh [options]
  -s, --step              Step to run: demo (default). Downloads HMM before Demo.
  -name, --model_name      Model name: minicpm-v-4.7.
  -size, --model_size      Model size: 1b or 35b-a3b (default).
  --ndevice               Device count: 1. Prebuilt packages are single-device.
  --system_prompt, --system-prompt
                          System prompt passed to demo.py.
  --dspark                Download the DSpark package (35b-a3b-dspark, 128k) and run demo.py --dspark.
  --skip_download         Run Demo using existing local model resources.
  -h, --help              Show this help message.
HELP
    exit 0
}

# --dspark is model specific; strip it before the shared parser rejects it.
COMMON_ARGS=()
for arg in "$@"; do
    if [[ "$arg" == "--dspark" ]]; then
        DSPARK="true"
    else
        COMMON_ARGS+=("$arg")
    fi
done
parse_args "${COMMON_ARGS[@]}"

if [[ "$STEP" != "demo" ]]; then
    echo "MiniCPM-V 4.7 currently supports get_model + demo only; use -s demo." >&2
    exit 1
fi
if [[ "$NDEVICE" != "1" ]]; then
    echo "MiniCPM-V 4.7 prebuilt packages require --ndevice 1." >&2
    exit 1
fi
if [[ "$MODEL_NAME" != "minicpm-v-4.7" || ! "$MODEL_SIZE" =~ ^(1b|35b-a3b)$ ]]; then
    echo "Supported models: minicpm-v-4.7 with size 1b or 35b-a3b." >&2
    exit 1
fi
if [[ "$DSPARK" == "true" && "$MODEL_SIZE" != "35b-a3b" ]]; then
    echo "--dspark only supports minicpm-v-4.7 35b-a3b." >&2
    exit 1
fi

cd "${SCRIPT_DIR}"

TEST_VENV_ACTIVE=0
dir_path="minicpm_venv"
if [ -f "${SCRIPT_DIR}/requirements.txt" ]; then
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "${dir_path} demo"
fi

check_step_python_packages || exit 1

if should_run_step "demo"; then
    if ! should_skip_download; then
        echo "Download pre-compiled model (${MODEL_NAME}-${MODEL_SIZE})."
        GET_MODEL_ARGS=(
            --type hmm
            --model_name "${MODEL_NAME}"
            --model_size "${MODEL_SIZE}"
        )
        if [[ "$DSPARK" == "true" ]]; then
            GET_MODEL_ARGS+=(--dspark)
        fi
        python3 get_model.py "${GET_MODEL_ARGS[@]}"
    fi
    echo "Execute Python demo (${MODEL_NAME}-${MODEL_SIZE})."
    DEMO_ARGS=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --ndevice "${NDEVICE}"
        --question "介绍下存算一体的技术优势。"
        --max-new-tokens 50
    )
    if [[ "$DSPARK" == "true" ]]; then
        DEMO_ARGS+=(--dspark)
    fi
    if [[ ${#SYSTEM_PROMPT_ARGS[@]} -gt 0 ]]; then
        DEMO_ARGS+=(--system-prompt "${SYSTEM_PROMPT_ARGS[1]}")
    fi
    python3 demo.py "${DEMO_ARGS[@]}"
fi

if [[ "${TEST_VENV_ACTIVE:-0}" -eq "1" ]]; then
    cleanup_python_venv "${dir_path}"
fi
