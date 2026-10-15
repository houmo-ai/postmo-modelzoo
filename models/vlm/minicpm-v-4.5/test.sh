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
MODEL_NAME="minicpm-v-4.5"
MODEL_SIZE="8b"
NDEVICE=1

show_model_help() {
    echo "                          Name/size is fixed to minicpm-v-4.5-8b."
    echo "  --ndevice               Number of devices for get_model.py, build.py, demo.py, and postmo_perf. Default: 1."
}

parse_args "$@"
cd "${SCRIPT_DIR}"

run_get_model() {
    local file_type="$1"
    local get_model_args=(
        --type "${file_type}"
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --ndevice "${NDEVICE}"
    )
    python3 get_model.py "${get_model_args[@]}"
}

TEST_VENV_ACTIVE=0
dir_path="minicpm_venv"
setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "${dir_path} quant build"
check_step_python_packages || exit 1

if should_run_step "quant"; then
    check_gpu require || exit 1
    if ! should_skip_download; then
        run_get_model raw
    fi
    python3 ptq.py
fi

if should_run_step "build"; then
    build_args=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --ndevice "${NDEVICE}"
    )
    python3 build.py "${build_args[@]}"
fi

if should_run_step "demo"; then
    if [[ "$STEP" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model."
        run_get_model hmm
    fi
    echo "Execute python demo."
    demo_args=(
        --model_name "${MODEL_NAME}"
        --model_size "${MODEL_SIZE}"
        --ndevice "${NDEVICE}"
    )
    python3 demo.py "${demo_args[@]}"

    python3 "${HOUMO_EXAMPLES_PATH}/tools/postmo_perf/convert_embed.py" --path "output/${HOUMO_TARGET}/hmquant/quant_embedding.pt"
    if command -v postmo_perf &>/dev/null; then
        echo "Execute performance case (${MODEL_NAME}-${MODEL_SIZE})."
        cd "${SCRIPT_DIR}"
        if [[ "${NDEVICE}" -gt 1 ]]; then
            model_suffix="hmms"
        else
            model_suffix="hmm"
        fi
        devices_param=$(get_devices_param "${NDEVICE}")
        postmo_perf llm --model_name "${MODEL_NAME}-${MODEL_SIZE}" --devices "${devices_param}" \
            --input 256,1024,2048 --output 256,256,256 --loop 1 --batch 1 \
            --prefill "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_prefill.${model_suffix}" \
            --decode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_decode.${model_suffix}" \
            --visual "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_visual_1x.hmm" \
            --embedding "output/${HOUMO_TARGET}/hmquant/quant_embedding.bin"
        postmo_perf llm --model_name "${MODEL_NAME}-${MODEL_SIZE}" --devices "${devices_param}" \
            --input 256,1024,2048 --output 256,256,256 --loop 1 --batch 1 \
            --prefill "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_prefill.${model_suffix}" \
            --decode "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_decode.${model_suffix}" \
            --visual "output/${HOUMO_TARGET}/${MODEL_NAME}-${MODEL_SIZE}_visual_6x.hmm" \
            --embedding "output/${HOUMO_TARGET}/hmquant/quant_embedding.bin"
    fi

fi

if [[ "${TEST_VENV_ACTIVE:-0}" -eq "1" ]]; then
    cleanup_python_venv "${dir_path}"
fi
