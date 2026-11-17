#!/usr/bin/env bash
# Copyright (c) 2026 HOUMO AI
#
# File: test.sh
# Description:
#   Select a Sol-H3 static profile and run download, quantization, build or demo.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0
#
# Sol-H3 licensing:
# This file's Apache-2.0 license covers the HOUMO integration code only.
# Model weights and separately downloaded author sources retain their own terms.
# See models/media_gen/minimax-h3/README.MD, repository-root NOTICE and
# THIRD_PARTY_NOTICES, under "MiniMax Sol-H3", for sources and conditions.

set -e

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
MODELS_DIR="${SCRIPT_DIR}"
while [[ ! -f "${MODELS_DIR}/test_common.sh" && "${MODELS_DIR}" != "/" ]]; do
    MODELS_DIR="$(dirname "${MODELS_DIR}")"
done
source "${MODELS_DIR}/test_common.sh"

STEP="demo"
SKIP_DOWNLOAD="false"
MODEL_NAME="minimax-h3"
MODEL_SIZE="33b"
CONFIG_PATH="./configs/sol-h3-landscape-5s-1344x768.yml"
CONFIG_PATH_EXPLICIT="false"
RESOLUTION="1344x768"
DURATION="5s"
REFERENCES_FILE=""
show_model_help() {
    echo "                          Default model_name: minimax-h3; model_size: 33b."
    echo "                          Default: ./configs/sol-h3-landscape-5s-1344x768.yml."
    echo "                          Prepare the source inventory and calibration inputs first."
    echo "  --resolution            Video width x height: 1344x768 (default), 768x1344."
    echo "  --duration              Video duration: 5s (default), 15s; also accepts 5, 15."
    echo "  --references-file       Prompt/media JSON passed to demo_sol_h3.py (alias: --references_file)."
    echo "                          Relative JSON paths are resolved from this example directory."
}
# Consume Sol-H3-only options locally; forward common options unchanged.
COMMON_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resolution)
            if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for parameter '$1'" >&2
                exit 1
            fi
            RESOLUTION="$2"
            shift 2
            ;;
        --duration)
            if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing value for parameter '$1'" >&2
                exit 1
            fi
            DURATION="$2"
            shift 2
            ;;
        --references-file|--references_file)
            if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                echo "Error: Missing reference JSON path for '$1'" >&2
                exit 1
            fi
            REFERENCES_FILE="$2"
            shift 2
            ;;
        *)
            COMMON_ARGS+=("$1")
            shift
            ;;
    esac
done
parse_args "${COMMON_ARGS[@]}"
DURATION="${DURATION%s}s"

check_houmo_target "xh2"

cd "${SCRIPT_DIR}"

case "${RESOLUTION}" in
    1344x768) ORIENTATION=landscape ;;
    768x1344) ORIENTATION=portrait ;;
    *) echo "Error: Unsupported resolution: ${RESOLUTION}" >&2; exit 1 ;;
esac
case "${DURATION}" in
    5s|15s) ;;
    *) echo "Error: Unsupported duration: ${DURATION}" >&2; exit 1 ;;
esac
if [[ "${CONFIG_PATH_EXPLICIT}" != true ]]; then
    MODEL_VARIANT="${ORIENTATION}-${DURATION}-${RESOLUTION}"
    CONFIG_PATH="./configs/sol-h3-${MODEL_VARIANT}.yml"
    echo "Selected variant: ${MODEL_VARIANT}; config: ${CONFIG_PATH}"
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
    echo "Error: HMATC config file not found: ${CONFIG_PATH}" >&2
    exit 1
fi
if [[ ! -f model_specs.yml ]]; then
    echo "Error: Model specs file not found: model_specs.yml" >&2
    exit 1
fi

if should_run_step "demo" && [[ -n "${REFERENCES_FILE}" && ! -f "${REFERENCES_FILE}" ]]; then
    echo "Error: Reference JSON file not found: ${REFERENCES_FILE}" >&2
    exit 1
fi


TEST_VENV_ACTIVE=0
dir_path="minimax_h3_venv"
trap 'if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]]; then cleanup_python_venv "${dir_path}"; fi' EXIT
if [ -f "${SCRIPT_DIR}/requirements.txt" ]; then
    setup_python_venv "${dir_path}" "${SCRIPT_DIR}/requirements.txt" "${dir_path} demo"
fi

check_step_python_packages || exit 1

if should_run_step "quant"; then
    if ! check_gpu require; then
        exit 1
    fi

    if ! should_skip_download; then
        echo "Download raw model (${CONFIG_PATH})."
        "${TEST_VENV_PYTHON}" get_model.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --config "${CONFIG_PATH}" --type raw
    fi

    # Use the same development source layout as the Qwen3.5 example.
    GPTQMODEL_DIR="${HOUMO_EXAMPLES_PATH:-$(dirname "${MODELS_DIR}")}/hmodel/gptqmodel"
    AUTOROUND_DIR="${GPTQMODEL_DIR}/third_party/auto-round"
    for source_dir in "${GPTQMODEL_DIR}" "${AUTOROUND_DIR}"; do
        if [[ ! -f "${source_dir}/setup.py" && ! -f "${source_dir}/pyproject.toml" ]]; then
            echo "Error: Quantization backend source not found: ${source_dir}" >&2
            exit 1
        fi
    done
    # Keep Sol-H3's pinned dependencies; optional GPTQ CUDA kernels are unused.
    BUILD_CUDA_EXT=0 "${TEST_VENV_PYTHON}" -m pip install \
        --no-deps --no-build-isolation \
        -e "${GPTQMODEL_DIR}" -e "${AUTOROUND_DIR}"

    echo "Start model quantization (${CONFIG_PATH})."
    run_hmatc quant -c "${CONFIG_PATH}"
fi

if should_run_step "build"; then
    echo "Start model compilation (${CONFIG_PATH})."
    run_hmatc build -c "${CONFIG_PATH}"
fi

if should_run_step "demo"; then
    if [[ "$STEP" == "demo" ]] && ! should_skip_download; then
        echo "Download pre-compiled model (${CONFIG_PATH})."
        "${TEST_VENV_PYTHON}" get_model.py --model_name "${MODEL_NAME}" --model_size "${MODEL_SIZE}" --config "${CONFIG_PATH}" --type hmm
    fi

    echo "Execute demo."
    DEMO_ARGS=(--config "${CONFIG_PATH}")
    if [[ -n "${REFERENCES_FILE}" ]]; then
        DEMO_ARGS+=(--references-file "${REFERENCES_FILE}")
    fi
    "${TEST_VENV_PYTHON}" demo_sol_h3.py "${DEMO_ARGS[@]}"
fi

if [[ "${TEST_VENV_ACTIVE:-0}" -eq "1" ]]; then
    cleanup_python_venv "${dir_path}"
fi

