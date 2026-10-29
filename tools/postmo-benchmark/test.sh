#!/usr/bin/env bash
# Scored-dataset smoke matrix: gsm8k/mmlu-pro/mrcr x dense/mtp/dflash.
#
# Models are pulled with postmo-download (JFrog, v1.6.0 1-chip artifacts)
# unless the extract dir is already populated, then each cell runs
# `llm bench --start-local-server` so scoring lands in postmo.eval.
#
# Usage:   ./test.sh
# Env:     HOUMO_EXAMPLES_PATH   houmo-examples root (default: repo root;
#                                datasets at $HOUMO_EXAMPLES_PATH/data/datasets)
#          DEVICE_ID=0           XH2 device index
#          GSM8K_SAMPLES=1 MMLU_PRO_SAMPLES=1 MRCR_SAMPLES=1
#          MRCR_NEEDLES="2"      needle buckets for mrcr
#          BENCH_TIMEOUT=1200    per-attempt cap (s) for a single bench cell
#          PULL_TIMEOUT=1800     per-model postmo-download cap; PIP_TIMEOUT=300
#          NUM_SHOTS=5           few-shot count for gsm8k/mmlu-pro
#          MODES="dense mtp dflash" / DATASETS="gsm8k mmlu-pro mrcr" to subset
#          SKIP_PULL=1           fail instead of pulling missing models
#          KEEP_PKG_CACHE=1      keep the downloaded zips in artifacts/.postmo-download
#          DRY_RUN=1             print the bench commands without running them
# Exits 1 when any cell FAILs (bench or model pull); SKIP entries such as
# missing datasets or insufficient device memory do not fail the run.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT}"

# In a modelzoo checkout the examples root is two levels up from this script;
# CI does not export HOUMO_EXAMPLES_PATH, so default instead of failing.
HOUMO_EXAMPLES_PATH="${HOUMO_EXAMPLES_PATH:-$(cd "${ROOT}/../.." && pwd)}"
DATA_ROOT="${HOUMO_EXAMPLES_PATH}/data/datasets"
DEVICE="${DEVICE_ID:-0}"
PKG_CACHE="artifacts/.postmo-download"
SUMMARY="results/test-summary.txt"

mkdir -p results artifacts
: > "${SUMMARY}"

HM_SMI="$(command -v hm_smi || echo /usr/local/houmo-sdk/tools/hm_smi/hm_smi)"

ACTIVE_PID=""
stop_active() {
    local signal="$1"
    trap - INT TERM
    if [ -n "${ACTIVE_PID}" ]; then
        kill -TERM -- "-${ACTIVE_PID}" 2>/dev/null || true
        wait "${ACTIVE_PID}" 2>/dev/null || true
    fi
    exit "${signal}"
}
trap 'stop_active 130' INT
trap 'stop_active 143' TERM

# Keep long-running commands in their own process group so interruption also
# stops their children (download workers and the local benchmark server).
run_command() {
    setsid "$@" &
    ACTIVE_PID=$!
    local status=0
    wait "${ACTIVE_PID}" || status=$?
    ACTIVE_PID=""
    return "${status}"
}

check_mem() {
    local need_gb="$1"
    run_command timeout 60 "${HM_SMI}" --all --fields DDR_Memory_Free 2>/dev/null \
        | awk -v need_mb="$((need_gb * 1024))" -v dev="${DEVICE}" '
            /DDR_Memory_Free/ {
                gsub(/[^0-9.]/, "", $NF);
                if (idx == dev && $NF + 0 < need_mb) { bad = 1 }
                idx++
            }
            # fail when the device index was never seen (deviceless runner)
            END { exit (bad || idx <= dev) ? 1 : 0 }
        '
}

# Any FAIL line marks the whole run failed; the exit code below reflects it
# since run_all.py-style CI only checks the script's exit status.
FAILED=0

record() {
    case "$1" in FAIL*) FAILED=1 ;; esac
    echo "$1" | tee -a "${SUMMARY}"
}

# Retry once after a settle delay: device memory from the previous process
# may still be releasing, surfacing as a transient alloc failure on load.
bench_retry() {
    local attempt
    for attempt in 1 2; do
        "$@" && return 0
        [ "${attempt}" -lt 2 ] || break
        echo "== attempt ${attempt} failed; settling 20s before retry"
        sleep 20
    done
    return 1
}

# postmo-download is an environment dependency; in a modelzoo checkout it
# ships under utils/python/postmo_download, so install it on demand for CI
# runners that lack it.
ensure_postmo_download() {
    command -v postmo-download >/dev/null 2>&1 && return 0
    local pkg="${HOUMO_EXAMPLES_PATH}/utils/python/postmo_download"
    if [ -f "${pkg}/pyproject.toml" ]; then
        echo "== postmo-download missing; pip install ${pkg}"
        run_command timeout -k 10 "${PIP_TIMEOUT:-300}" python3 -m pip install --quiet "${pkg}" \
            && command -v postmo-download >/dev/null 2>&1 && return 0
    fi
    return 1
}

ensure_model() {
    # mode | registry --size | extract dir name
    local mode="$1" size="$2" mdir="$3"
    local model_dir="artifacts/${mdir}"
    if [ -d "${model_dir}/hmquant" ]; then
        echo "== ${mdir}: reusing existing artifacts/${mdir}"
        return 0
    fi
    if [ "${SKIP_PULL:-0}" = "1" ] || [ "${DRY_RUN:-0}" = "1" ]; then
        record "SKIP ${mode}: ${model_dir} missing (SKIP_PULL/DRY_RUN)"
        return 1
    fi
    if ! ensure_postmo_download; then
        record "FAIL ${mode}: postmo-download unavailable"
        return 1
    fi
    echo "== ${mdir}: postmo-download pull (this can take a while)"
    if ! timeout --foreground -k 30 "${PULL_TIMEOUT:-1800}" postmo-download pull \
            --source jfrog \
            --name qwen3.8 --size "${size}" --target xh2 --version 1.6.0 \
            --quant-type w4a8 --prefill-len 256 --context-len 128k \
            --batch 1 --device 1 --core 2 --non-interactive \
            --download-dir "${PKG_CACHE}" --extract-dir "${model_dir}"; then
        record "FAIL ${mode}: postmo-download pull"
        return 1
    fi
    [ "${KEEP_PKG_CACHE:-0}" = "1" ] || rm -rf "${PKG_CACHE}"
    return 0
}

run_dataset() {
    local key="$1" mode="$2" mdir="$3" ds="$4" ds_dir="$5" n="$6"
    shift 6
    local path="${DATA_ROOT}/${ds_dir}"
    if [ ! -d "${path}" ]; then
        record "SKIP ${key}-${ds}: dataset not found at ${path}"
        return 0
    fi
    echo "== ${key}-${ds}: bench (${n} samples)"
    if [ "${DRY_RUN:-0}" = "1" ]; then
        echo "  python3 -m postmo_bench llm bench --dataset ${ds}" \
            "--dataset-path ${path} --num-samples ${n} $*" \
            "--start-local-server --mode ${mode}" \
            "--model-dir artifacts/${mdir} --devices ${DEVICE}" \
            "--save-result --result-dir results --label ${key}-${ds}"
        record "DRY ${key}-${ds}"
        return 0
    fi
    bench_retry run_command timeout -k 30 "${BENCH_TIMEOUT:-1200}" python3 -m postmo_bench llm bench \
        --dataset "${ds}" --dataset-path "${path}" \
        --num-samples "${n}" "$@" \
        --start-local-server --mode "${mode}" \
        --model-dir "artifacts/${mdir}" --devices "${DEVICE}" \
        --save-result --result-dir results --label "${key}-${ds}" \
        && record "PASS ${key}-${ds}" || record "FAIL ${key}-${ds}"
}

# Registry spec per mode: extract dirs match artifacts/qwen3.8-27b*-1chip.
MODE_SPECS=(
    "dense|27b|qwen3.8-27b-1chip|20"
    "mtp|27b-mtp|qwen3.8-27b-mtp-1chip|18"
    "dflash|27b-dflash2|qwen3.8-27b-dflash2-1chip|20"
)

run_mode() {
    local mode="$1" size="$2" mdir="$3" need_gb="$4"
    local key="qwen3.8-27b-${mode}"
    echo "== ${key}: memory check (need ~${need_gb}GB free on device ${DEVICE})"
    if ! check_mem "${need_gb}"; then
        record "SKIP ${key}: insufficient free device memory (<${need_gb}GB)"
        return
    fi
    ensure_model "${mode}" "${size}" "${mdir}" || return
    for ds in ${DATASETS:-gsm8k mmlu-pro mrcr}; do
        case "${ds}" in
            gsm8k)
                run_dataset "${key}" "${mode}" "${mdir}" gsm8k \
                    openai___gsm8k "${GSM8K_SAMPLES:-1}" \
                    --num-shots "${NUM_SHOTS:-5}" ;;
            mmlu-pro)
                run_dataset "${key}" "${mode}" "${mdir}" mmlu-pro \
                    TIGER-Lab___mmlu-pro "${MMLU_PRO_SAMPLES:-1}" \
                    --num-shots "${NUM_SHOTS:-5}" ;;
            mrcr)
                # shellcheck disable=SC2086
                run_dataset "${key}" "${mode}" "${mdir}" mrcr \
                    openai___mrcr "${MRCR_SAMPLES:-1}" \
                    --needles ${MRCR_NEEDLES:-2} ;;
            *)
                record "SKIP ${key}-${ds}: unknown dataset";;
        esac
    done
}

for spec in "${MODE_SPECS[@]}"; do
    IFS='|' read -r mode size mdir need_gb <<< "${spec}"
    if [ -n "${MODES:-}" ] && ! [[ " ${MODES} " =~ " ${mode} " ]]; then
        continue
    fi
    run_mode "${mode}" "${size}" "${mdir}" "${need_gb}"
done

echo "== matrix done; summary:"
cat "${SUMMARY}"
if [ "${FAILED}" -ne 0 ]; then
    echo "== FAIL entries present in summary; exiting 1" >&2
    exit 1
fi
