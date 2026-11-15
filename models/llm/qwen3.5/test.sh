#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
source "${MODELS_DIR}/test_common.sh"

show_model_help() {
    echo "                          Names: qwen3.5, qwen3.6, qwen3.8. Default: qwen3.6."
    echo "                          Sizes: qwen3.5 0.8b/2b/4b/9b/122b-a10b; qwen3.6 27b/35b-a3b; qwen3.8 27b."
    echo "                          Default size: 35b-a3b."
    echo "  --mtp                   Enable MTP. If name/size are omitted, defaults to qwen3.8-27b."
    echo "                          Used by get_model.py, ptq.py, build.py, and python/demo_mtp.py."
    echo "  --dflash                Enable DFlash2 mode (qwen3.8-27b). Demo uses python/demo_dflash.py."
    echo "                          Released CI package: --dflash --ndevice 2 --context_length 256k."
    echo "  --argmax                Download token-argmax HMM packages (qwen3.8-27b) and run scheme B demo."
    echo "  --lora                   Enable LoRA; only qwen3.6-35b-a3b. Quant, build, and demo."
    echo "  --ndevice               Number of devices for python demos, cpp demo, and postmo_perf. Default: 1."
    echo "  --context_length        Context length for get_model.py and build.py, such as 128k, 256k, or a token count."
    echo "                          Default: MTP 128k; DFlash2 128k (256k when ndevice>1); otherwise config.yaml."
    echo "  --quant_type            Quantization type passed to get_model.py. Quant and demo-only download."
    echo "  --system_prompt, --system-prompt"
    echo "                          System prompt for python/demo.py and python/demo_mtp.py. Demo step only."
    echo "  --do-argmax             Argmax for python/demo.py and python/demo_prefix_caching.py. Not passed to MTP demo."
}

STEP="demo"
SKIP_DOWNLOAD="false"
MODEL_NAME="qwen3.6"
MODEL_SIZE="35b-a3b"
NDEVICE=1
MTP="false"
DFLASH="false"
ARGMAX="false"
LOAD_MODE=""

MODEL_NAME_EXPLICIT="false"
MODEL_SIZE_EXPLICIT="false"
for arg in "$@"; do
    case "${arg}" in
        -name|--model_name)
            MODEL_NAME_EXPLICIT="true"
            ;;
        -size|--model_size)
            MODEL_SIZE_EXPLICIT="true"
            ;;
    esac
done

parse_args "$@"

if [ -z "${CONTEXT_LENGTH}" ] && [ "${MTP}" = "true" ]; then
    CONTEXT_LENGTH="128k"
fi

if [ "${MTP}" = "true" ] && [ "${LORA}" != "true" ]; then
    if [ "${MODEL_NAME_EXPLICIT}" = "false" ]; then
        MODEL_NAME="qwen3.8"
    fi
    if [ "${MODEL_SIZE_EXPLICIT}" = "false" ]; then
        MODEL_SIZE="27b"
    fi
fi

if [ "${DFLASH}" = "true" ] && { [ "${MTP}" = "true" ] || [ "${LORA}" = "true" ] || [ "${ARGMAX}" = "true" ]; }; then
    echo "Error: DFlash2 mode cannot be combined with MTP, LoRA, or argmax." >&2
    exit 1
fi

if [ "${DFLASH}" = "true" ]; then
    if [ "${MODEL_NAME_EXPLICIT}" = "false" ]; then
        MODEL_NAME="qwen3.8"
    fi
    if [ "${MODEL_SIZE_EXPLICIT}" = "false" ]; then
        MODEL_SIZE="27b"
    fi
    if [ -z "${CONTEXT_LENGTH}" ]; then
        if [ "${NDEVICE}" -gt 1 ]; then
            CONTEXT_LENGTH="256k"
        else
            CONTEXT_LENGTH="128k"
        fi
    fi
fi

if [ "${ARGMAX}" = "true" ]; then
    if [ "${MODEL_NAME_EXPLICIT}" = "false" ]; then
        MODEL_NAME="qwen3.8"
    fi
    if [ "${MODEL_SIZE_EXPLICIT}" = "false" ]; then
        MODEL_SIZE="27b"
    fi
fi

context_length_tokens() {
    local value="${1,,}"
    if [[ "${value}" =~ ^[0-9]+$ ]]; then
        echo "${value}"
        return 0
    fi
    if [[ "${value}" =~ ^([0-9]+)k$ ]]; then
        echo $((10#${BASH_REMATCH[1]} * 1024))
        return 0
    fi
    echo "Error: Unsupported context length '${1}'; use values such as 128k, 256k, or an integer token count." >&2
    return 1
}

CONTEXT_LENGTH_TOKENS=""
CONTEXT_LENGTH_DOWNLOAD=""
if [ -n "${CONTEXT_LENGTH}" ]; then
    CONTEXT_LENGTH_TOKENS="$(context_length_tokens "${CONTEXT_LENGTH}")"
    if (( CONTEXT_LENGTH_TOKENS % 1024 == 0 )); then
        CONTEXT_LENGTH_DOWNLOAD="$((CONTEXT_LENGTH_TOKENS / 1024))k"
    else
        CONTEXT_LENGTH_DOWNLOAD="${CONTEXT_LENGTH_TOKENS}"
    fi
fi

if [ "${LORA}" = "true" ] && { [ "${MODEL_NAME}" != "qwen3.6" ] || [ "${MODEL_SIZE}" != "35b-a3b" ]; }; then
    echo "Error: LoRA mode is only provided for qwen3.6-35b-a3b." >&2
    exit 1
fi

case "${MODEL_NAME}:${MODEL_SIZE}" in
    qwen3.5:0.8b)
        ;;
    qwen3.5:2b)
        ;;
    qwen3.5:4b)
        ;;
    qwen3.5:9b)
        ;;
    qwen3.5:122b-a10b)
        LOAD_MODE="--LazyMode"
        ;;
    qwen3.6:27b)
        ;;
    qwen3.6:35b-a3b)
        LOAD_MODE="--LazyMode"
        ;;
    qwen3.8:27b)
        ;;
    *)
        echo "Error: Unsupported model combination '${MODEL_NAME}-${MODEL_SIZE}'." >&2
        echo "       qwen3.5 supports: 0.8b, 2b, 4b, 9b, 122b-a10b" >&2
        echo "       qwen3.6 supports: 27b, 35b-a3b" >&2
        echo "       qwen3.8 supports: 27b, " >&2
        exit 1
        ;;
esac

cd "${SCRIPT_DIR}"

TEST_VENV_ACTIVE=0
dir_path="qwen3.5_venv"
if [ -f "${SCRIPT_DIR}/requirements.txt" ]; then
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "${dir_path} demo"
    gptq_requirements="${HOUMO_EXAMPLES_PATH}/hmodel/gptqmodel/requirements.txt"
    if [ -f "${gptq_requirements}" ]; then
        pip3 install -r "${gptq_requirements}"
    fi
fi

check_step_python_packages || exit 1

if should_run_step "quant"; then
    if ! check_gpu require; then
        exit 1
    fi

    if ! should_skip_download; then
        echo "Download raw model (${MODEL_NAME}-${MODEL_SIZE})."
        GET_MODEL_ARGS=(--type raw --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}")
        if [ -n "${QUANT_TYPE}" ]; then
            GET_MODEL_ARGS+=(--quant_type "${QUANT_TYPE}")
        fi
        if [ -n "${CONTEXT_LENGTH}" ]; then
            GET_MODEL_ARGS+=(--context_length "${CONTEXT_LENGTH_DOWNLOAD}")
        fi
        if [ "${LORA}" = "true" ]; then
            GET_MODEL_ARGS+=(--lora)
        fi
        python3 get_model.py "${GET_MODEL_ARGS[@]}"
    fi
    echo "Start model quantization (${MODEL_NAME}-${MODEL_SIZE})."
    PTQ_ARGS=(--model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}")
    if [ "${LORA}" = "true" ]; then
        PTQ_ARGS+=(--lora)
    fi
    if [ "${MTP}" = "true" ]; then
        PTQ_ARGS+=(--mtp)
    fi
    if [ "${DFLASH}" = "true" ]; then
        PTQ_ARGS+=(--dflash)
        if [ -n "${CONTEXT_LENGTH}" ]; then
            PTQ_ARGS+=(--context_length "${CONTEXT_LENGTH}")
        fi
    fi
    python3 ptq.py "${PTQ_ARGS[@]}"
fi

if should_run_step "build"; then
    echo "Start model compilation (${MODEL_NAME}-${MODEL_SIZE})."
    BUILD_ARGS=(--model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}")
    if [ "${LORA}" = "true" ]; then
        BUILD_ARGS+=(--lora)
    fi
    if [ "${MTP}" = "true" ]; then
        BUILD_ARGS+=(--mtp)
    fi
    if [ "${DFLASH}" = "true" ]; then
        BUILD_ARGS+=(--dflash --ndevice "${NDEVICE}")
    fi
    if [ -n "${CONTEXT_LENGTH}" ]; then
        BUILD_ARGS+=(--context_length "${CONTEXT_LENGTH_TOKENS}")
    fi
    python3 build.py "${BUILD_ARGS[@]}"
fi

if should_run_step "demo"; then
    if [[ "$STEP" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model (${MODEL_NAME}-${MODEL_SIZE})."
        GET_MODEL_ARGS=(--type hmm --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}")
        if [ "${MTP}" = "true" ]; then
            GET_MODEL_ARGS+=(--mtp)
        fi
        if [ "${LORA}" = "true" ]; then
            GET_MODEL_ARGS+=(--lora)
        fi
        if [ "${DFLASH}" = "true" ]; then
            GET_MODEL_ARGS+=(--dflash --ndevice "${NDEVICE}")
        fi
        if [ "${ARGMAX}" = "true" ]; then
            GET_MODEL_ARGS+=(--argmax)
        fi
        if [ -n "${QUANT_TYPE}" ]; then
            GET_MODEL_ARGS+=(--quant_type "${QUANT_TYPE}")
        fi
        if [ -n "${CONTEXT_LENGTH}" ]; then
            GET_MODEL_ARGS+=(--context_length "${CONTEXT_LENGTH_DOWNLOAD}")
        fi
        python3 get_model.py "${GET_MODEL_ARGS[@]}"
    fi

    echo "Execute demo."
    demo_args=(--model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --ndevice "${NDEVICE}")
    if [ "${DFLASH}" = "true" ]; then
        echo "Execute DFlash2 demo (${MODEL_NAME}-${MODEL_SIZE})."
        if [ -n "${CONTEXT_LENGTH}" ]; then
            demo_args+=(--context_length "${CONTEXT_LENGTH_DOWNLOAD}")
        fi
        python3 python/demo_dflash.py "${demo_args[@]}" --perf
    elif [ "${MTP}" = "true" ]; then
        if [ "${LORA}" = "true" ]; then
            demo_args+=(--lora)
        fi

        demo_args+=("${SYSTEM_PROMPT_ARGS[@]}")
        if [ "${ARGMAX}" = "true" ]; then
            demo_args+=(
                --token-argmax-single "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_token_argmax_s1.hmm"
                --token-argmax-sequence "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_token_argmax_s5.hmm"
            )
        fi
        python3 python/demo_mtp.py "${demo_args[@]}"
    else
        if [ "${LORA}" = "true" ]; then
            demo_args+=(--lora)
        fi
        demo_args+=("${SYSTEM_PROMPT_ARGS[@]}" "${DO_ARGMAX_ARGS[@]}")
        if [ "${ARGMAX}" = "true" ]; then
            demo_args+=(
                --do-argmax --topk 1 --topp 1
                --token-argmax-single "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_token_argmax_s1.hmm"
            )
        fi
        python3 python/demo.py "${demo_args[@]}"
        if [[ "${MODEL_NAME}" == "qwen3.6" && "${MODEL_SIZE}" == "35b-a3b" ]]; then
            echo "Execute video demo (${MODEL_NAME}-${MODEL_SIZE})."
            python3 python/demo_video.py "${demo_args[@]}"
        fi
        if [ "${LORA}" = "true" ]; then
            echo "Skip prefix caching, cpp demo, and postmo_perf in LoRA mode."
        else
            python3 python/demo_prefix_caching.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --ndevice "${NDEVICE}" "${DO_ARGMAX_ARGS[@]}"

            python3 "${HOUMO_EXAMPLES_PATH}/tools/postmo_perf/convert_embed.py" --path "output/${HOUMO_TARGET}/hmquant/quant_embedding.pt"
            echo "Execute cpp demo."
            cd cpp && ./build_linux.sh && cd ..
            if [[ "${NDEVICE}" -eq 1 ]]; then
                ./bin/demo --config config.yaml \
                    --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" \
                    --prompt "描述这些图片" \
                    --image_path "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg"
            fi
            if command -v postmo_perf &>/dev/null; then
                echo "Execute performance case (${MODEL_NAME}-${MODEL_SIZE})."
                visual_prefix="output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_visual"
                visual_model_path=""
                for gear in 1536 704 384 196 96; do
                    if [ -f "${visual_prefix}_m${gear}.hmm" ]; then
                        visual_model_path="${visual_prefix}_m${gear}.hmm"
                        break
                    fi
                done
                if [ -z "${visual_model_path}" ]; then
                    for path in "${visual_prefix}"_*.hmm; do
                        if [ -f "${path}" ]; then
                            visual_model_path="${path}"
                            break
                        fi
                    done
                fi
                if [ -z "${visual_model_path}" ] && [ -f "${visual_prefix}.hmm" ]; then
                    visual_model_path="${visual_prefix}.hmm"
                fi
                if [ -z "${visual_model_path}" ]; then
                    echo "Error: No dynamic visual model found for '${MODEL_NAME}-${MODEL_SIZE}'." >&2
                    exit 1
                fi
                devices_param=$(get_devices_param "${NDEVICE}")
                if [[ "${NDEVICE}" -gt 1 ]]; then
                    model_suffix="hmms"
                else
                    model_suffix="hmm"
                fi
                postmo_perf llm --model_name "${MODEL_NAME}-${MODEL_SIZE}" \
                    --devices "${devices_param}" \
                    --input 256,1024,2048 \
                    --output 256,256,256 \
                    --loop 1 --batch 1 ${LOAD_MODE} \
                    --prefill "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_prefill.${model_suffix}" \
                    --decode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_decode.${model_suffix}" \
                    --visual "${visual_model_path}" \
                    --embedding "output/${HOUMO_TARGET}/hmquant/quant_embedding.bin"
            fi
        fi
    fi
fi

if [[ "${TEST_VENV_ACTIVE:-0}" -eq "1" ]]; then
    cleanup_python_venv "${dir_path}"
fi
