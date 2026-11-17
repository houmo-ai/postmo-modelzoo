#!/usr/bin/env bash

if [[ -n "${IMODELZOO_TEST_COMMON_SH:-}" ]]; then
    return 0
fi
IMODELZOO_TEST_COMMON_SH=1
declare -Ag IMODELZOO_PYTHON_PACKAGE_CHECK_CACHE=()

show_model_help() {
    :
}

show_help() {
    echo "Usage: $0 [options]"
    echo "Options:"
    echo "  -s, --step              Step to run. Default: demo. Choices: demo, build, quant, all."
    echo "                          Supports comma-separated values or repeated flags, e.g. -s quant,build or -s quant -s build."
    echo "  -name, --model_name     Optional release/download model name; default is example-specific."
    echo "  -size, --model_size     Optional release/download model size; default is example-specific."
    echo "  -c, --config            Model YAML config path; default is example-specific."
    show_model_help
    echo "  --skip_download         If specified, all dependencies must have been fully downloaded previously without this flag. Already downloaded dependencies won't be re-downloaded regardless of this parameter."
    echo "  -h, --help              Show this help message."
    exit 0
}

parse_args() {
    local step_explicit=0
    local normalized_steps=""
    local raw_step=

    STEP="${STEP:-demo}"
    MODEL_SIZE="${MODEL_SIZE:-}"
    MODEL_NAME="${MODEL_NAME:-}"
    CONFIG_PATH="${CONFIG_PATH:-}"
    MULTI_BATCH="${MULTI_BATCH:-false}"
    BATCH="${BATCH:-}"
    MTP="${MTP:-false}"
    LORA="${LORA:-false}"
    DFLASH="${DFLASH:-false}"
    ARGMAX="${ARGMAX:-false}"
    NDEVICE="${NDEVICE:-}"
    CONTEXT_LENGTH="${CONTEXT_LENGTH:-}"
    PREFILL_LENGTH="${PREFILL_LENGTH:-}"
    IMAGE_SIZES=()
    SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-false}"
    QUANT_TYPE="${QUANT_TYPE:-}"
    DEMO_MODE="${DEMO_MODE:-}"
    BACKEND="${BACKEND:-}"
    SYSTEM_PROMPT_ARGS=()
    DO_ARGMAX_ARGS=()

    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help)
                show_help
                ;;
            -c|--config|--config_path|--config-path)
                if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                    echo "Error: Missing model config YAML path for '$1'" >&2
                    return 1
                fi
                CONFIG_PATH="$2"
                CONFIG_PATH_EXPLICIT="true"
                shift 2
                ;;
            -s|--step)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                if [[ "${step_explicit}" -eq 0 ]]; then
                    STEP=""
                    step_explicit=1
                fi
                if [[ -n "${STEP}" ]]; then
                    STEP+=",$2"
                else
                    STEP="$2"
                fi
                shift 2
                ;;
            --multi_batch)
                MULTI_BATCH="true"
                shift
                ;;
            --mtp)
                MTP="true"
                shift
                ;;
            --lora)
                LORA="true"
                shift
                ;;
            --dflash)
                DFLASH="true"
                shift
                ;;
            --argmax)
                ARGMAX="true"
                shift
                ;;
            -b|--batch)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                BATCH="$2"
                shift 2
                ;;
            --ndevice)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                NDEVICE="$2"
                shift 2
                ;;
            --context_length)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                CONTEXT_LENGTH="$2"
                shift 2
                ;;
            --prefill_length)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                PREFILL_LENGTH="$2"
                shift 2
                ;;
            --image_sizes)
                shift
                while [[ $# -gt 0 ]] && [[ ! "$1" =~ ^- ]]; do
                    IMAGE_SIZES+=("$1")
                    shift
                done
                ;;
            --skip_download)
                SKIP_DOWNLOAD="true"
                shift
                ;;
            --system_prompt|--system-prompt)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                SYSTEM_PROMPT_ARGS=(--system_prompt "$2")
                shift 2
                ;;
            --do-argmax)
                DO_ARGMAX_ARGS=(--do-argmax)
                shift
                ;;
            -size|--model_size)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                MODEL_SIZE="$2"
                shift 2
                ;;
            -name|--model_name)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                MODEL_NAME="$2"
                shift 2
                ;;
            --quant_type)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                QUANT_TYPE="$2"
                shift 2
                ;;
            --demo_mode)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                DEMO_MODE="$2"
                shift 2
                ;;
            --backend)
                if [[ $# -lt 2 ]]; then
                    echo "Error: Missing value for parameter '$1'" >&2
                    show_help
                fi
                BACKEND="$2"
                shift 2
                ;;
            *)
                echo "Error: Unknown parameter '$1'" >&2
                show_help
                ;;
        esac
    done

    for raw_step in ${STEP//,/ }; do
        case "${raw_step}" in
            all)
                STEP="all"
                return 0
                ;;
            demo|build|quant)
                case ",${normalized_steps}," in
                    *,${raw_step},*)
                        ;;
                    *)
                        if [[ -n "${normalized_steps}" ]]; then
                            normalized_steps+=",${raw_step}"
                        else
                            normalized_steps="${raw_step}"
                        fi
                        ;;
                esac
                ;;
            *)
                echo "Error: Unsupported step '${raw_step}', support: all, demo, build, quant." >&2
                show_help
                ;;
        esac
    done

    STEP="${normalized_steps:-demo}"

    # If batch > 1, auto-enable multi_batch
    if [[ -n "${BATCH}" ]] && [[ "${BATCH}" -gt 1 ]]; then
        MULTI_BATCH="true"
    fi
}

should_run_step() {
    local step="$1"
    local selected_step=

    if [[ "${STEP:-all}" == "all" ]]; then
        return 0
    fi

    for selected_step in ${STEP//,/ }; do
        if [[ "${selected_step}" == "${step}" ]]; then
            return 0
        fi
    done

    return 1
}

should_skip_download() {
    [[ "${SKIP_DOWNLOAD:-false}" == "true" ]]
}

check_houmo_target() {
    local expected_target="$1"
    local current_target="${HOUMO_TARGET:-}"

    if [[ -z "${expected_target}" ]]; then
        echo "Error: Missing expected HOUMO_TARGET value." >&2
        return 1
    fi

    if [[ -z "${current_target}" || "${current_target}" != "${expected_target}" ]]; then
        echo "Only supports HOUMO_TARGET as ${expected_target}." >&2
        return 1
    fi

    return 0
}

link_subdirs() {
    if [[ $# -ne 2 ]]; then
        echo "link_subdirs <source_dir> <target_dir>"
        return 1
    fi

    local src_dir="$1"
    local dest_dir="$2"

    if [[ ! -d "${src_dir}" ]]; then
        echo "error: ${src_dir} unavailable!"
        return 1
    fi

    mkdir -p "${dest_dir}"

    for subdir in "${src_dir}"/*/; do
        [[ -d "${subdir}" ]] || continue
        local subdir_name
        local link_path
        local abs_subdir

        subdir_name=$(basename "${subdir}")
        link_path="${dest_dir}/${subdir_name}"
        if [[ -e "${link_path}" ]]; then
            rm -rf "${link_path}"
        fi

        abs_subdir=$(realpath "${subdir}")
        ln -s "${abs_subdir}" "${link_path}"
    done
}

ensure_hmatc_venv_launcher() {
    local venv_python="$1"
    local launcher_path

    launcher_path="$(dirname "${venv_python}")/hmatc"
    if [[ -e "${launcher_path}" || -L "${launcher_path}" ]]; then
        return 0
    fi

    # A parent environment's console script has a parent-Python shebang. Keep a
    # child-local launcher so bare `hmatc` resolves model-specific dependencies.
    printf '%s\n' \
        '#!/usr/bin/env bash' \
        'set -e' \
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"' \
        'exec "${SCRIPT_DIR}/python3" -m hmatc "$@"' \
        > "${launcher_path}"
    chmod +x "${launcher_path}"
    hash -r
}

setup_python_venv() {
    local venv_dir="$1"
    local requirements_file="${2:-requirements.txt}"
    local venv_label="${3:-${venv_dir} demo}"
    local python_exe=
    local system_site_packages=
    local venv_python=
    local venv_site_packages=
    local distutils_src=
    local distutils_dst=
    local current_python_version=
    local venv_python_version=
    local recreate_venv=0
    local requirements_ptq_file=
    local has_quant_step=0

    TEST_VENV_ACTIVE=0
    TEST_VENV_DIR="${venv_dir}"

    if [[ ! -f "${requirements_file}" ]]; then
        return 1
    fi

    python_exe=$(command -v python3)
    if [[ -z "${python_exe}" ]]; then
        echo "Error: python3 not found." >&2
        return 1
    fi

    # Check if quant step is included
    if should_run_step "quant"; then
        has_quant_step=1
    fi
    # Check for requirements_ptq.txt in the same directory as requirements_file
    requirements_ptq_file="$(dirname "${requirements_file}")/requirements_ptq.txt"

    echo "⚠ Create python3 venv for ${venv_label}."
    system_site_packages=$("${python_exe}" -c "import site; print(site.getsitepackages()[0])")
    current_python_version=$("${python_exe}" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")

    if [[ -d "${venv_dir}" ]]; then
        if [[ -x "${venv_dir}/bin/python3" && -f "${venv_dir}/pyvenv.cfg" ]]; then
            venv_python_version=$("${venv_dir}/bin/python3" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || true)
            if [[ -n "${venv_python_version}" && "${venv_python_version}" == "${current_python_version}" ]]; then
                echo "Reuse existing python venv: ${venv_dir}"
                venv_python="${venv_dir}/bin/python3"
            else
                recreate_venv=1
            fi
        else
            recreate_venv=1
        fi

        if [[ "${recreate_venv}" -eq 1 ]]; then
            echo "Remove incompatible python venv: ${venv_dir}"
            rm -rf "${venv_dir}"
        fi
    fi

    if [[ -n "${venv_python}" ]]; then
        venv_site_packages=$("${venv_python}" -c "import site; print(site.getsitepackages()[0])")
        if [[ "${python_exe}" == */opt/venv* ]]; then
            distutils_src="${system_site_packages}/setuptools/_distutils"
            distutils_dst="${venv_site_packages}/distutils"
            if [[ -d "${distutils_src}" && ! -e "${distutils_dst}" ]]; then
                ln -sf "${distutils_src}" "${distutils_dst}"
            fi
        fi
    elif [[ "${python_exe}" == */opt/venv* ]]; then
        virtualenv --python="${python_exe}" --extra-search-dir="${system_site_packages}" "${venv_dir}"
        venv_python="${venv_dir}/bin/python3"
        venv_site_packages=$("${venv_python}" -c "import site; print(site.getsitepackages()[0])")
        {
            echo 'export ORIGINAL_PYTHONPATH=$PYTHONPATH'
            echo "export PYTHONPATH=${venv_site_packages}:\$ORIGINAL_PYTHONPATH:${system_site_packages}"
        } >> "${venv_dir}/bin/activate"
        {
            echo 'export PYTHONPATH=$ORIGINAL_PYTHONPATH'
            echo 'unset ORIGINAL_PYTHONPATH'
        } >> "${venv_dir}/bin/deactivate"
        sed -i 's/include-system-site-packages = true/include-system-site-packages = false/g' "${venv_dir}/pyvenv.cfg"

        distutils_src="${system_site_packages}/setuptools/_distutils"
        distutils_dst="${venv_site_packages}/distutils"
        if [[ -d "${distutils_src}" && ! -e "${distutils_dst}" ]]; then
            ln -sf "${distutils_src}" "${distutils_dst}"
        fi
    else
        virtualenv --python="${python_exe}" --system-site-packages "${venv_dir}"
        venv_python="${venv_dir}/bin/python3"
        venv_site_packages=$("${venv_python}" -c "import site; print(site.getsitepackages()[0])")
    fi

    source "${venv_dir}/bin/activate"
    ensure_hmatc_venv_launcher "${venv_python}"

    # If quant step is included and requirements_ptq.txt exists, install it too
    if [[ "${has_quant_step}" -eq 1 ]] && [[ -f "${requirements_ptq_file}" ]]; then
        echo "Installing additional PTQ requirements from ${requirements_ptq_file}"
        "${venv_python}" -m pip install -r "${requirements_ptq_file}"
    fi
    "${venv_python}" -m pip install -r "${requirements_file}"

    TEST_VENV_ACTIVE=1
    TEST_VENV_PYTHON="${venv_python}"
    TEST_VENV_SITE_PACKAGES=$("${venv_python}" -c "import site; print(site.getsitepackages()[0])")
    return 0
}

run_hmatc() {
    if [[ "${TEST_VENV_ACTIVE:-0}" -ne 1 ]] \
        || [[ -z "${TEST_VENV_PYTHON:-}" ]] \
        || [[ ! -x "${TEST_VENV_PYTHON}" ]]; then
        echo "Error: setup_python_venv must run before run_hmatc." >&2
        return 1
    fi
    "${TEST_VENV_PYTHON}" -m hmatc "$@"
}

cleanup_python_venv() {
    local venv_dir="${1:-${TEST_VENV_DIR:-}}"
    local delete_venv="${2:-false}"

    if [[ "${TEST_VENV_ACTIVE:-0}" -eq 1 ]] && declare -F deactivate >/dev/null 2>&1; then
        deactivate
    fi
    if [[ "${delete_venv}" == "true" ]] && [[ -n "${venv_dir}" && -d "${venv_dir}" ]]; then
        rm -rf "${venv_dir}"
    fi

    TEST_VENV_ACTIVE=0
}

check_python_package() {
    local package_pattern="$1"

    if [[ -v "IMODELZOO_PYTHON_PACKAGE_CHECK_CACHE[${package_pattern}]" ]]; then
        return "${IMODELZOO_PYTHON_PACKAGE_CHECK_CACHE[${package_pattern}]}"
    fi

    echo "================================"
    echo "Checking python3 package: ${package_pattern}"
    if ! command -v python3 &>/dev/null || ! command -v pip3 &>/dev/null; then
        echo "⚠ Not found python3 or pip3."
        IMODELZOO_PYTHON_PACKAGE_CHECK_CACHE["${package_pattern}"]=2
        return 2
    fi

    if pip3 list --format=columns 2>/dev/null | grep -E "^${package_pattern}" >/dev/null 2>&1; then
        echo "✓ Found python3 package: ${package_pattern}"
        pip3 list --format=columns 2>/dev/null | grep -E "^${package_pattern}" | while read -r line; do
            echo "  - ${line}"
        done
        IMODELZOO_PYTHON_PACKAGE_CHECK_CACHE["${package_pattern}"]=0
        return 0
    fi

    echo "✗ Not found package: ${package_pattern}"
    IMODELZOO_PYTHON_PACKAGE_CHECK_CACHE["${package_pattern}"]=1
    return 1
}

check_gpu() {
    local mode="${1:-warn}"
    local gpu_count=0

    echo "Checking GPU..."
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        if [[ "${mode}" == "require" ]]; then
            echo "Error: NVIDIA driver (nvidia-smi) not found; GPU is required." >&2
        else
            echo "⚠ Not install NVIDIA GPU driver."
        fi
        return 1
    fi

    gpu_count=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [[ "${gpu_count}" -gt 0 ]]; then
        TEST_GPU_COUNT="${gpu_count}"
        echo "Found NVIDIA GPU, count: ${gpu_count}"
        return 0
    fi

    if [[ "${mode}" == "require" ]]; then
        echo "Error: No NVIDIA GPU device detected; GPU is required." >&2
    else
        echo "⚠ Not found NVIDIA GPU device."
    fi
    return 1
}

is_asic() {
    ls /dev/xh2a* 2>/dev/null | grep -q .
}

require_python_package() {
    local package_pattern="$1"
    local step_name="$2"
    local package_status=0

    if [[ -z "${package_pattern}" || -z "${step_name}" ]]; then
        echo "Error: Missing package pattern or step name for package validation." >&2
        return 1
    fi

    if check_python_package "${package_pattern}"; then
        return 0
    fi

    package_status=$?
    if [[ "${package_status}" -eq 2 ]]; then
        echo "Error: ${step_name} requires python3, pip3, and package '${package_pattern}'." >&2
    else
        echo "Error: ${step_name} requires python package '${package_pattern}'." >&2
    fi
    return 1
}

check_step_python_packages() {
    if should_run_step "quant"; then
        require_python_package "(hmquant|xhquanttool)" "quant" || return 1
    fi

    if should_run_step "build"; then
        require_python_package "houmo_tcim" "build" || return 1
    fi

    if should_run_step "demo"; then
        require_python_package "houmo_tcim_runtime" "demo" || return 1
    fi

    return 0
}

get_devices_param() {
    local ndevice="${1:-1}"
    local devices=""
    local i

    for ((i=0; i<ndevice; i++)); do
        if [[ -n "${devices}" ]]; then
            devices+=","
        fi
        devices+="${i}"
    done

    echo "${devices}"
}
