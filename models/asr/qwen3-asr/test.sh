#!/usr/bin/env bash
set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
source "${MODELS_DIR}/test_common.sh"

STEP="demo"
SKIP_DOWNLOAD="false"
MODEL_SIZE="0.6b"
MODEL_NAME="qwen3-asr"

show_model_help() {
    echo "                          Names: qwen3-asr (default), qwen3-forcedaligner."
    echo "                          Sizes: qwen3-asr 0.6b/1.7b; qwen3-forcedaligner 0.6b only. Default: 0.6b."
    echo "  --system_prompt, --system-prompt"
    echo "                          System prompt passed to demo.py. qwen3-asr demo only; ignored for qwen3-forcedaligner."
    echo "  --do-argmax             Use Argmax decoding in demo.py. Consumed by the qwen3-asr demo only."
    echo "  --backend              Runtime backend passed to demo.py. Demo step only. Choices: hmm, hmonnx."
    echo "                          If omitted, demo.py uses hmm."
}

parse_args "$@"

check_houmo_target "xh2"

cd "${SCRIPT_DIR}"

TEST_VENV_ACTIVE=0
dir_path="qwen3_asr_venv"
if [ -f "${SCRIPT_DIR}/requirements.txt" ]; then
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "${dir_path} demo"
fi

check_step_python_packages || exit 1

DEMO_SCRIPT="demo.py"
case "$MODEL_NAME" in
    qwen3-asr)
        case "$MODEL_SIZE" in
            0.6b)
                ;;
            1.7b)
                ;;
            *)
                echo "Error: Unsupported model_size '$MODEL_SIZE' for model '$MODEL_NAME'" >&2
                echo "Supported combinations: qwen3-asr with 0.6b or 1.7b; qwen3-forcedaligner with 0.6b"
                exit 1
                ;;
        esac
        ;;
    qwen3-forcedaligner)
        case "$MODEL_SIZE" in
            0.6b)
                ;;
            *)
                echo "Error: Unsupported model_size '$MODEL_SIZE' for model '$MODEL_NAME'" >&2
                echo "Supported combinations: qwen3-asr with 0.6b or 1.7b; qwen3-forcedaligner with 0.6b"
                exit 1
                ;;
        esac
        ;;
    *)
        echo "Error: Unknown model '$MODEL_NAME'" >&2
        echo "Supported model_name values: qwen3-asr, qwen3-forcedaligner"
        exit 1
        ;;
esac

echo "=============================================="
echo "Model: ${MODEL_NAME}"
echo "Step: ${STEP}"
echo "=============================================="

if should_run_step "quant"; then
    if ! check_gpu require; then
        exit 1
    fi

    if ! should_skip_download; then
        echo "Download raw model."
        python3 get_model.py --type raw --model_size "${MODEL_SIZE}" --model_name "${MODEL_NAME}"
    fi
    echo "Start model quantization."
    python3 ptq.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}"
fi

if should_run_step "build"; then
    echo "Start model compilation."
    python3 build.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}"
fi

if should_run_step "demo"; then
    if [[ "$STEP" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model."
        python3 get_model.py --type hmm --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}"
    fi
    echo "Execute demo ${DEMO_SCRIPT}"
    demo_args=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
    )
    if [ "${MODEL_NAME}" = "qwen3-asr" ]; then
        demo_args+=("${SYSTEM_PROMPT_ARGS[@]}")
        demo_args+=("${DO_ARGMAX_ARGS[@]}")
    fi
    if [[ -n "${BACKEND}" ]]; then
        demo_args+=(--backend "${BACKEND}")
    fi
    python3 demo.py "${demo_args[@]}"
    if [ "${MODEL_NAME}" = "qwen3-asr" ] && [ "${BACKEND:-hmm}" != "hmonnx" ]; then
        python3 "${HOUMO_EXAMPLES_PATH}/tools/llm_perf/convert_embed.py" --path "output/${HOUMO_TARGET}/hmquant/quant_embedding.pt"
        echo "Execute cpp demo."
        cd cpp && ./build_linux.sh && cd ..
        if [ "$MODEL_SIZE" = "0.6b" ]; then
            tokenizer_path="Qwen3-ASR-0.6B"
        elif [ "$MODEL_SIZE" = "1.7b" ]; then
            tokenizer_path="Qwen3-ASR-1.7B"
        fi
        ./bin/demo \
        --encode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_encode.hmm" \
        --prefill "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_prefill.hmm" \
        --decode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_decode.hmm" \
        --embedding "output/${HOUMO_TARGET}/hmquant/quant_embedding.bin" \
        --tokenizer "${tokenizer_path}" \
        --audio "${HOUMO_EXAMPLES_PATH}/data/audio/audio.mp3"
        if command -v llm_perf &>/dev/null; then
            echo "Execute performance case (${MODEL_NAME}-${MODEL_SIZE})."
            cd "${SCRIPT_DIR}"
            devices_param=$(get_devices_param "${NDEVICE}")
            llm_perf --encode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_encode.hmm" \
                --prefill "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_prefill.hmm" \
                --decode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_decode.hmm" \
                --no_warm_up
        fi
    fi
fi

if [[ "${TEST_VENV_ACTIVE:-0}" -eq "1" ]]; then
    cleanup_python_venv "${dir_path}"
fi
