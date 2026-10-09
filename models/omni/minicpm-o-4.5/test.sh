#!/usr/bin/env bash
set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
source "${MODELS_DIR}/test_common.sh"

COMMON_PARSE_ARGS_DEFINITION="$(declare -f parse_args)"
eval "${COMMON_PARSE_ARGS_DEFINITION/parse_args/common_parse_args}"
unset COMMON_PARSE_ARGS_DEFINITION

STEP="demo"
MODEL_NAME="minicpm-o-4.5"
MODEL_SIZE="9b"
MODE="offline"

show_model_help() {
    echo "                          Name/size is fixed to minicpm-o-4.5-9b."
    echo "  --mode                  offline (demo.py) or stream (full-duplex demo_stream.py). Default: offline."
    echo "                          Selects the exported/compiled/downloaded models and the demo script."
}

parse_args() {
    local common_args=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            --mode)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                MODE="$2"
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

case "${MODE}" in
    offline)
        DEMO_SCRIPT="demo.py"
        ;;
    stream)
        DEMO_SCRIPT="demo_stream.py"
        ;;
    *)
        echo "Error: Unsupported mode '${MODE}', support: offline, stream." >&2
        exit 1
        ;;
esac

check_houmo_target "xh2"

cd "${SCRIPT_DIR}"

TEST_VENV_ACTIVE=0
dir_path="minicpmo_venv"
if [ -f "${SCRIPT_DIR}/requirements.txt" ]; then
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "${dir_path} demo"
fi

check_step_python_packages || exit 1

echo "=============================================="
echo "Model: ${MODEL_NAME}-${MODEL_SIZE}"
echo "Mode: ${MODE}"
echo "Step: ${STEP}"
echo "=============================================="

if should_run_step "quant"; then
    if ! check_gpu require; then
        exit 1
    fi

    if ! should_skip_download; then
        echo "Download raw model."
        python3 get_model.py --type raw --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}"
    fi
    echo "Start model quantization."
    python3 ptq.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --mode "${MODE}" --overwrite
fi

if should_run_step "build"; then
    echo "Start model compilation."
    python3 build.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --mode "${MODE}"
fi

if should_run_step "demo"; then
    if [[ "$STEP" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model."
        python3 get_model.py --type hmm --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --mode "${MODE}"
    fi
    echo "Execute demo ${DEMO_SCRIPT}."
    demo_args=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --generate_audio
    )
    if [[ "${MODE}" == "stream" ]]; then
        # The stream package ships the default voice cache; a missing or stale
        # cache falls back to running the reference audio pipeline.
        demo_args+=(--ref_audio_cache "output/${HOUMO_TARGET}/ref_audio_cache/system_ref_audio_2.pt")
    fi
    python3 "${DEMO_SCRIPT}" "${demo_args[@]}"
fi

if [[ "${TEST_VENV_ACTIVE:-0}" -eq "1" ]]; then
    cleanup_python_venv "${dir_path}"
fi

echo "✅ Script execution completed successfully."
exit 0
