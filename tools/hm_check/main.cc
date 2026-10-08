/*
 * Copyright (c) 2025 HOUMO AI
 *
 * File: main.cc
 * Description:
 *   HM System Check Tool - Main application for checking system status,
 * hardware information, and performance testing for HOUMO AI devices.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "argparse.hpp"
#include "hm_sys.h"
#include "models.h"
#include "tcim/tcim_runtime.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <regex>
#include <thread>

using namespace std::chrono;

#define COLOR_RED "\x1b[91;20m"
#define COLOR_GREEN "\x1b[92;20m"
#define COLOR_YELLOW "\x1b[93;20m"
#define COLOR_RESET "\x1b[0m"

static const int INDENT = 2;       // Indentation spaces
static const int COL_PADDING = 4;  // Column padding
static constexpr double PCIE_BANDWIDTH_THRESHOLD = 0.8;
static constexpr const char *COMPUTE_MODE = "bFP16";
static constexpr const char *COMPUTE_UNIT = "TFLOPS";
static std::string HOUMO_TARGET = "xh2";

// Auto-reset retry configuration, mirroring tcim_runtime_lite's autoreset docs.
//   TIMEOUT            : task timed out, auto-reset finished, safe to retry
//   UNAVAILABLE        : device is resetting, wait and retry
//   ERR_KERNEL         : queued tasks aborted by the reset, wait and retry
//   RESOURCE_EXHAUSTED : resources not fully released during reset, wait and retry
//   RECOVERING         : runtime in recovery/reset phase, retry after reset
// ERR_FATAL is not retriable: the device must be reset manually via hm_smi -rd.
static constexpr int32_t TIMEOUT_MAX_RETRIES = 5;
// A formal concurrent measurement is accepted only if the whole round is
// reset-free; otherwise all workers rerun the same workload together.
static constexpr int32_t MEASUREMENT_MAX_RETRIES = 5;
static constexpr double RESET_RETRY_WAIT_SECONDS = 5.0;
static constexpr double RESET_RETRY_TIMEOUT_SECONDS = 10.0;

typedef enum CheckStatus { PASS = 0, FAIL, WARN } checkStatus_t;

typedef struct CheckItem {
    std::string name;
    CheckStatus status;
    std::string message;
    std::string description;
} checkItem_t;

typedef struct HmVerInfo {
    std::string sdk_build_time{"unavailable"};
    std::string sdk_version{"unavailable"};
    std::string driver_version{"unavailable"};
    std::string runtime_version{"unavailable"};
    std::string runtime_build_time{"unavailable"};
} hmVerInfo_t;

typedef struct HmDeviceInfo {
    int64_t device_id;
    std::string vendor;
    std::string serial_number;
    std::string device_name;
    int32_t core_count;
    float max_compute_tflops{0};  // bFP16 peak performance
    float compute_tflops{0};      // measured bFP16 performance
    std::string firmware_version;
    std::string ddr_size;  // formatted in MB
    std::string dvfs_mode;
    std::string pcie_bandwidth{"unavailable"};  // negotiated link information
    std::string pcie_bdf{"unavailable"};
    std::string temperature;                 // in C
    std::string avail_mem;                   // in MB
    std::string used_mem;                    // in MB
    std::string total_mem;                   // in MB
    std::string core_util_rate;              // in %
    std::vector<std::string> per_core_util;  // in %
    float avg_ipu_frequency{0};              // in MHz
    float max_ipu_frequency{1400.00};        // in MHz
    std::string board_power;                 // in W
    std::string ipu_voltage;                 // in mV
    float ddr_bandwidth_read{0};             // in GB/s
    float ddr_bandwidth_write{0};            // in GB/s
    float pcie_bandwidth_H2D{0};
    float pcie_bandwidth_D2H{0};
    bool compute_reset{false};   // auto-reset occurred during compute test
    bool ddr_read_reset{false};  // auto-reset occurred during DDR read test
    bool ddr_write_reset{false}; // auto-reset occurred during DDR write test
} hmDeviceInfo_t;

typedef struct StatsInfo {
    int32_t repeat{0};
    int64_t start_timestamp{0};
    int64_t end_timestamp{0};
    bool success{false};
} statsInfo_t;

struct DeviceField {
    std::string key;
    std::string value;
};

std::vector<DeviceField> build_device_fields(const hmDeviceInfo_t &d) {
    std::vector<DeviceField> f;
    char buf[32];
    // f.push_back({"ID", std::to_string((long long)d.device_id)});
    f.push_back({"Name", d.device_name});
    f.push_back({"Vendor", d.vendor});
    f.push_back({"Serial", d.serial_number});
    f.push_back({"Firmware", d.firmware_version});
    memset(buf, 0, sizeof(buf));
    sprintf(buf, "%.2f MHz", d.avg_ipu_frequency);
    f.push_back({"Cur IPU Freq", std::string(buf)});
    f.push_back({"Core Count", std::to_string(d.core_count)});
    memset(buf, 0, sizeof(buf));
    sprintf(buf, "%.2f %s@%s", d.max_compute_tflops, COMPUTE_UNIT,
            COMPUTE_MODE);
    f.push_back({"Max Compute", std::string(buf)});
    // memset(buf, 0, sizeof(buf));
    // sprintf(buf, "%.2f %s@%s", d.compute_tflops, COMPUTE_UNIT,
    //         COMPUTE_MODE);
    // f.push_back({"Measured Compute", std::string(buf)});
    f.push_back({"DDR", d.ddr_size});
    f.push_back({"Mem Total", d.total_mem});
    f.push_back({"Mem Used", d.used_mem});
    f.push_back({"Mem Avail", d.avail_mem});
    f.push_back({"Core Util", d.core_util_rate});
    f.push_back({"DVFS Mode", d.dvfs_mode});
    f.push_back({"PCIe BDF", d.pcie_bdf});
    f.push_back({"PCIe BW", d.pcie_bandwidth});
    f.push_back({"Temp", d.temperature});
    // f.push_back({"DDR Read", std::to_string(d.ddr_bandwidth_read) + "
    // GB/s"}); f.push_back({"DDR Write", std::to_string(d.ddr_bandwidth_write)
    // + " GB/s"});
    return f;
}

class CheckReport {
public:
    void Add(const std::string &name, CheckStatus status,
             const std::string &msg = "", const std::string &desc = "") {
        items.push_back({name, status, msg, desc});
    }

    void Print() const {
        constexpr const char *separator =
            "===================================="
            "=========================================";
        printf("\n%s\n", separator);
        printf("System Check Report\n");
        printf("%s\n", separator);
        printf("  %-38s %-8s %-22s %s\n", "Check", "Status", "Value",
               "Details");
        printf("  %-38s %-8s %-22s %s\n",
               "--------------------------------------", "--------",
               "----------------------", "--------------------");
        for (const auto &item : items) {
            const char *status_text = "[WARN]";
            const char *status_color = COLOR_YELLOW;
            switch (item.status) {
            case CheckStatus::PASS:
                status_text = "[PASS]";
                status_color = COLOR_GREEN;
                break;
            case CheckStatus::FAIL:
                status_text = "[FAIL]";
                status_color = COLOR_RED;
                break;
            case CheckStatus::WARN:
                break;
            }
            printf("  %-38s %s%-6s%s   %-22s %s\n", item.name.c_str(),
                   status_color, status_text, COLOR_RESET, item.message.c_str(),
                   item.description.c_str());
        }
        printf("%s\n", separator);
    }

    struct Summary {
        int pass{0};
        int warn{0};
        int fail{0};
    };

    Summary GetSummary() const {
        Summary s;
        for (const auto &i : items) {
            switch (i.status) {
            case CheckStatus::PASS:
                s.pass++;
                break;
            case CheckStatus::WARN:
                s.warn++;
                break;
            case CheckStatus::FAIL:
                s.fail++;
                break;
            }
        }
        return s;
    }

    bool HasFail() const {
        for (const auto &i : items)
            if (i.status == CheckStatus::FAIL)
                return true;
        return false;
    }

private:
    std::vector<CheckItem> items;
};

static void print_devices_aligned(const std::vector<hmDeviceInfo_t> &devices) {
    const size_t N = devices.size();
    if (N == 0)
        return;

    // Generate fields for each device
    std::vector<std::vector<DeviceField>> all;
    for (auto &d : devices)
        all.push_back(build_device_fields(d));

    const size_t ROWS = all[0].size();

    // Calculate maximum width for each column (including indentation)
    std::vector<int> col_width(N, 0);
    for (size_t c = 0; c < N; ++c) {
        for (size_t r = 0; r < ROWS; ++r) {
            int len = INDENT + all[c][r].key.size() + 2 +
                      all[c][r].value.size();  // "  key: value"
            col_width[c] = std::max(col_width[c], len);
        }
    }

    printf("\n========== Devices ==========\n\n");

    // Print the header row
    for (size_t i = 0; i < N; ++i)
        printf("Device %zu:%-*s", devices[i].device_id,
               col_width[i] - (int)std::string("Device X:").size() +
                   COL_PADDING,
               "");
    printf("\n");

    // Print each field row
    for (size_t r = 0; r < ROWS; ++r) {
        for (size_t c = 0; c < N; ++c) {
            printf("%*s%-*s: %-*s", INDENT, "", (int)all[c][r].key.size(),
                   all[c][r].key.c_str(),
                   (int)(col_width[c] - INDENT - all[c][r].key.size() - 2),
                   all[c][r].value.c_str());
            printf("%*s", COL_PADDING, "");  // Column spacing
        }
        printf("\n");
    }

    printf("\n=============================\n");
}

// Remove leading and trailing spaces
static inline std::string trim(const std::string &s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    size_t e = s.find_last_not_of(" \t\r\n");
    return (b == std::string::npos) ? "" : s.substr(b, e - b + 1);
}

// Keep text returned by sysfs-backed HAL APIs on one line. Some HAL versions
// preserve an embedded newline while concatenating PCIe link speed and width.
static std::string normalize_inline_text(std::string s) {
    for (char &c : s) {
        if (c == '\r' || c == '\n' || c == '\t') {
            c = ' ';
        }
    }
    return trim(s);
}

static std::string fmt_hex_or_unavail(int value) {
    if (value < 0)
        return "unavailable";
    char buf[32];
    sprintf(buf, "0x%x", value);
    return std::string(buf);
}

static std::string fmt_percent_or_unavail(float v) {
    if (v < 0.0f)
        return "unavailable";
    char buf[32];
    sprintf(buf, "%.2f %%", v);
    return std::string(buf);
}

static std::string fmt_mvolt_or_unavail(float v) {
    if (v < 0.0f)
        return "unavailable";
    char buf[32];
    sprintf(buf, "%.2f mV", v);
    return std::string(buf);
}

static std::string fmt_temp_or_unavail(float v) {
    if (v < 0.0f)
        return "unavailable";
    char buf[32];
    sprintf(buf, "%.2f C", v);
    return std::string(buf);
}

static std::string get_dvfs_mode(int device_id) {
    enum hm_dvfs_mode mode;
    if (hm_sys_get_dvfs_mode(device_id, &mode) != 0) {
        return "unavailable";
    }
    if (mode == HM_DVFS_PERFORMANCE) {
        return "performance";
    }
    if (mode == HM_DVFS_ONDEMAND) {
        return "ondemand";
    }
    return "unknown";
}

static void get_device_identity(hmDeviceInfo_t &device) {
    const int device_id = device.device_id;
    device.vendor = fmt_hex_or_unavail(hm_sys_get_vendor_id(device_id));
    char buf[128] = {0};
    device.serial_number =
        hm_sys_get_device_sn(device_id, buf, sizeof(buf)) == 0 ? buf
                                                               : "unavailable";

    memset(buf, 0, sizeof(buf));
    device.device_name =
        hm_sys_get_device_name(device_id, buf, sizeof(buf)) == 0
            ? buf
            : "unavailable";

    memset(buf, 0, sizeof(buf));
    if (hm_sys_get_device_version(device_id, buf, sizeof(buf)) != 0) {
        device.firmware_version = "unavailable";
    } else {
        device.firmware_version = buf[0] == 'v' ? buf : "v" + std::string(buf);
    }
}

static void get_device_capacity(hmDeviceInfo_t &device) {
    const int device_id = device.device_id;
#if !defined(_WIN32)
    device.core_count = std::max(0, hm_sys_get_core_count(device_id));
#else
    device.core_count = 2;
#endif
    device.max_compute_tflops =
        std::max(0, hm_sys_get_computing_power(device_id));
    uint64_t ddr = 0;
    device.ddr_size = hm_sys_get_ddr_size(device_id, &ddr) == 0
                          ? std::to_string(ddr / (1024 * 1024)) + " MB"
                          : "unavailable";
}

static void get_device_runtime_state(hmDeviceInfo_t &device) {
    const int device_id = device.device_id;
    device.core_util_rate =
        fmt_percent_or_unavail(hm_sys_get_ipu_utili_rate(device_id));
    device.per_core_util.clear();
    for (int core = 0; core < device.core_count; ++core) {
        const float utilization =
            hm_sys_get_ipu_core_utili_rate(device_id, core);
        device.per_core_util.push_back(fmt_percent_or_unavail(utilization));
    }

    uint64_t freq = 0;
    device.avg_ipu_frequency =
        hm_sys_get_ipu_frequency(device_id, &freq) == 0 ? float(freq) / 1e6 : 0;
    device.dvfs_mode = get_dvfs_mode(device_id);

    float voltage = 0.0f;
    device.ipu_voltage = fmt_mvolt_or_unavail(
        hm_sys_get_ipu_voltage(device_id, &voltage) == 0 ? voltage : -1.f);

    float temp = 0.0f;
    device.temperature = fmt_temp_or_unavail(
        hm_sys_get_temperature(device_id, &temp) == 0 ? temp : -1.f);
}

static void get_device_memory(hmDeviceInfo_t &device) {
    struct hm_mem_info mem{};
    if (hm_sys_get_mem_info(device.device_id, &mem) == 0) {
        device.total_mem = std::to_string(mem.mem_total) + " MB";
        device.used_mem = std::to_string(mem.mem_used) + " MB";
        device.avail_mem = std::to_string(mem.mem_avail) + " MB";
    } else {
        device.total_mem = device.used_mem = device.avail_mem = "unavailable";
    }
}

static void get_device_pcie_info(hmDeviceInfo_t &device) {
#if !defined(_WIN32)
    char buf[128] = {0};
    memset(buf, 0, sizeof(buf));
    device.pcie_bdf = hm_sys_get_bdf(device.device_id, buf, sizeof(buf)) == 0
                          ? trim(buf)
                          : "unavailable";
    memset(buf, 0, sizeof(buf));
    device.pcie_bandwidth =
        hm_sys_get_bandwidth(device.device_id, buf, sizeof(buf)) == 0
            ? normalize_inline_text(buf)
            : "unavailable";
#else
    (void)device;
#endif
}

static void get_device_info(hmDeviceInfo_t &device) {
    get_device_identity(device);
    get_device_capacity(device);
    get_device_runtime_state(device);
    get_device_memory(device);
    get_device_pcie_info(device);
}

static void get_runtime_info(hmVerInfo_t &hmVerInfo) {
    std::string text = tcim::GetVersion();
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        if (line.rfind("- Build Time:", 0) == 0) {
            auto pos = line.find(":");
            if (pos != std::string::npos) {
                line = trim(line.substr(pos + 1));
                hmVerInfo.runtime_build_time = line;
            }
        } else if (line.rfind("- Version:", 0) == 0) {
            auto pos = line.find(":");
            if (pos != std::string::npos) {
                hmVerInfo.runtime_version = trim(line.substr(pos + 1));
            }
        } else if (hmVerInfo.runtime_version == "unavailable" &&
                   line.front() != '-') {
            hmVerInfo.runtime_version = line;
        }
    }
}

/* Print SDK / driver / firmware information */
static void get_version_info(hmVerInfo_t &hmVerInfo) {
    char buf[128] = {0};
    hmVerInfo.sdk_build_time =
        hm_sys_get_buildtime(buf, sizeof(buf)) == 0 ? buf : "unavailable";

    memset(buf, 0, sizeof(buf));
    hmVerInfo.sdk_version =
        hm_sys_get_version(buf, sizeof(buf)) == 0 ? buf : "unavailable";
// windows not support get_driver_version
// #if defined(__linux__) && defined(__x86_64__)
#if !defined(_WIN32)
    memset(buf, 0, sizeof(buf));
    hmVerInfo.driver_version =
        hm_sys_get_driver_version(buf, sizeof(buf)) == 0 ? buf : "unavailable";
#else
    hmVerInfo.driver_version = "skipped";
#endif
    get_runtime_info(hmVerInfo);
}

static bool fill_float16_tensor(const tcim::TensorInfo &info,
                                tcim::Tensor &tensor, std::mt19937 &rng) {
    auto fp32_tensor = tcim::Tensor::CreateHostTensor(
        info.AsContiguous().AsType(tcim::DataType::FLOAT32));
    if (fp32_tensor.Data() == nullptr) {
        return false;
    }

    std::uniform_real_distribution<float> distribution(0, 1.0f);
    auto *data = static_cast<float *>(fp32_tensor.Data());
    const int64_t element_count = fp32_tensor.MemSize() / sizeof(float);
    for (int64_t index = 0; index < element_count; ++index) {
        data[index] = distribution(rng);
    }
    return fp32_tensor.CastTo(tensor) == tcim::Status::OK;
}

static void fill_int8_tensor(tcim::Tensor &tensor, std::mt19937 &rng) {
    std::uniform_int_distribution<int32_t> distribution(-128, 127);
    auto *data = static_cast<int8_t *>(tensor.Data());
    for (size_t index = 0; index < tensor.MemSize(); ++index) {
        data[index] = distribution(rng);
    }
}

static bool fill_input_tensor(const tcim::TensorInfo &info,
                              tcim::Tensor &tensor, std::mt19937 &rng) {
    memset(tensor.Data(), 0, tensor.MemSize());
    if (info.DataType() == tcim::DataType::FLOAT16) {
        return fill_float16_tensor(info, tensor, rng);
    }
    if (info.DataType() == tcim::DataType::INT8) {
        fill_int8_tensor(tensor, rng);
    }
    return true;
}

static tcim::Status set_input_data(tcim::Module &module) {
    std::random_device rd;
    std::mt19937 rng(rd());
    for (size_t i = 0; i < module.GetInputNum(); ++i) {
        const auto name = module.GetInputName(i);
        const auto info = module.GetInputInfo(name);
        auto tensor = tcim::Tensor::CreateHostTensor(info.AsContiguous());
        if (tensor.Data() == nullptr || !fill_input_tensor(info, tensor, rng)) {
            return tcim::Status::ERR_UNDEFINED;
        }
        const auto status = module.SetInput(name, tensor);
        if (status != tcim::Status::OK) {
            return status;
        }
    }
    return tcim::Status::OK;
}

class Barrier {
public:
    explicit Barrier(unsigned count)
        : threshold(count), count(count), generation(0) {}

    bool Wait() {
        std::unique_lock<std::mutex> lock(mtx);
        if (cancelled) {
            return false;
        }
        unsigned gen = generation;

        if (--count == 0) {
            generation++;
            count = threshold;
            cv.notify_all();
        } else {
            cv.wait(lock,
                    [this, gen] { return cancelled || gen != generation; });
        }
        return !cancelled;
    }

    void Cancel() {
        std::lock_guard<std::mutex> lock(mtx);
        cancelled = true;
        cv.notify_all();
    }

private:
    std::mutex mtx;
    std::condition_variable cv;
    const unsigned threshold;
    unsigned count;
    unsigned generation;
    bool cancelled{false};
};

static bool is_reset_retriable_status(tcim::Status status) {
    switch (status) {
    case tcim::Status::TIMEOUT:
    case tcim::Status::UNAVAILABLE:
    case tcim::Status::ERR_KERNEL:
    case tcim::Status::RESOURCE_EXHAUSTED:
    case tcim::Status::RECOVERING:
        return true;
    default:
        return false;
    }
}

// Runs the queued inference work (Run + Sync) with auto-reset recovery.
// Transient reset statuses are retried after a short wait; ERR_FATAL and any
// other non-retriable status surface immediately. Sets reset_occurred if a
// reset was observed. This helper is used for warmup only; formal concurrent
// measurements are retried as a whole by run_model.
static tcim::Status
run_with_reset_retry(int32_t tid, const std::function<tcim::Status()> &work,
                     std::atomic<bool> &reset_occurred) {
    int32_t timeout_retries = 0;
    std::optional<steady_clock::time_point> reset_deadline;
    while (true) {
        const auto status = work();
        if (status == tcim::Status::OK || !is_reset_retriable_status(status)) {
            return status;
        }
        reset_occurred.store(true);
        printf("%s[WARNING]%s Infer %d: device auto-reset occurred during "
               "input/run/sync (status=%d), retrying in %.1fs...\n",
               COLOR_YELLOW, COLOR_RESET, tid, static_cast<int>(status),
               RESET_RETRY_WAIT_SECONDS);
        if (status == tcim::Status::TIMEOUT) {
            if (++timeout_retries > TIMEOUT_MAX_RETRIES) {
                return status;
            }
        } else {
            if (!reset_deadline) {
                reset_deadline =
                    steady_clock::now() +
                    duration_cast<steady_clock::duration>(
                        duration<double>(RESET_RETRY_TIMEOUT_SECONDS));
            } else if (steady_clock::now() >= *reset_deadline) {
                return status;
            }
        }
        std::this_thread::sleep_for(duration<double>(RESET_RETRY_WAIT_SECONDS));
    }
}

static bool run_warmup(tcim::Module &module, int32_t warmup, int32_t tid,
                       std::atomic<bool> &reset_occurred) {
    tcim::Module::RunOption option;
    option.Rounds(1);
    auto work = [&]() {
        // Auto-reset preserves the module and stream, but inputs must be
        // prepared again before retrying inference.
        const auto input_status = set_input_data(module);
        if (input_status != tcim::Status::OK) {
            return input_status;
        }
        for (int32_t index = 0; index < warmup; ++index) {
            const auto status = module.Run(false, option);
            if (status != tcim::Status::OK) {
                return status;
            }
        }
        return module.Sync();
    };
    const auto status = run_with_reset_retry(tid, work, reset_occurred);
    if (status != tcim::Status::OK) {
        printf("%s[ERROR] Failed to run/sync warmup, error code: %d%s\n",
               COLOR_RED, static_cast<int>(status), COLOR_RESET);
        return false;
    }
    return true;
}

static bool run_measurement(tcim::Module &module, int32_t rounds,
                            statsInfo_t &stats, int32_t tid,
                            std::atomic<bool> &reset_occurred) {
    tcim::Module::RunOption option;
    option.Rounds(rounds);
    auto work = [&]() {
        stats.start_timestamp =
            duration_cast<microseconds>(steady_clock::now().time_since_epoch())
                .count();
        bool peer_reset = false;
        for (int32_t index = 0; index < stats.repeat; ++index) {
            if (reset_occurred.load()) {
                peer_reset = true;
                break;
            }
            const auto status = module.Run(false, option);
            if (status != tcim::Status::OK) {
                return status;
            }
        }
        // Stop submitting new work after a peer reports reset, then sync once
        // so this worker safely drains or observes the reset status of work it
        // already queued before exiting the discarded round.
        const auto sync_status = module.Sync();
        if (sync_status != tcim::Status::OK) {
            return sync_status;
        }
        return peer_reset ? tcim::Status::RECOVERING : tcim::Status::OK;
    };
    // Do not retry an individual worker here. A reset invalidates the common
    // concurrency window, so run_model discards and retries the entire round.
    const auto status = work();
    stats.end_timestamp =
        duration_cast<microseconds>(steady_clock::now().time_since_epoch())
            .count();
    stats.success = status == tcim::Status::OK;
    if (!stats.success) {
        if (is_reset_retriable_status(status)) {
            reset_occurred.store(true);
        }
        printf("%s[ERROR] Infer %d failed to run/sync measurement, error code: "
               "%d%s\n",
               COLOR_RED, tid, static_cast<int>(status), COLOR_RESET);
    }
    return stats.success;
}

static void infer(int32_t tid, const EmbeddedModel &model, int32_t warmup,
                  int32_t rounds, statsInfo_t &stats, std::atomic<bool> &failed,
                  std::atomic<bool> &reset_occurred,
                  tcim::Module::WeightManager &wm, Barrier &barrier) {
    const auto abort_startup = [&failed, &barrier]() {
        failed.store(true);
        barrier.Cancel();
    };

    std::this_thread::sleep_for(std::chrono::milliseconds(100 * tid));
    printf("[INFO] Infer %d started, warmup: %d, rounds: %d, repeat: %d\n", tid,
           warmup, rounds, stats.repeat);
    auto option = tcim::Module::Option(wm);
    auto module = tcim::Module::LoadFromMem(model.data, model.size, option);
    if (module.GetInitStatus() != tcim::Status::OK) {
        printf("%s[ERROR] Failed to load model: %s%s\n", COLOR_RED,
               model.name.c_str(), COLOR_RESET);
        abort_startup();
        return;
    }
    tcim::Stream stream(true);
    const auto status = module.SetStream(stream);
    if (status != tcim::Status::OK) {
        printf("%s[ERROR] Failed to set stream, and error code: %d%s\n",
               COLOR_RED, status, COLOR_RESET);
        abort_startup();
        return;
    }
    // Warmup runs before the barrier and may trigger a transient auto-reset.
    // Use a dedicated flag so a warmup-only reset does not mark the formal
    // measurement result as unreliable.
    std::atomic<bool> warmup_reset{false};
    if (!run_warmup(module, warmup, tid, warmup_reset)) {
        if (warmup_reset.load()) {
            reset_occurred.store(true);
        }
        abort_startup();
        return;
    }
    // Input preparation is outside the measurement interval. Synchronize all
    // workers only after every worker has prepared its input so the accepted
    // round starts with the requested concurrency.
    const auto input_status = set_input_data(module);
    if (input_status != tcim::Status::OK) {
        if (is_reset_retriable_status(input_status)) {
            reset_occurred.store(true);
        }
        printf("%s[ERROR] Failed to set measurement input, error code: %d%s\n",
               COLOR_RED, static_cast<int>(input_status), COLOR_RESET);
        abort_startup();
        return;
    }
    if (!barrier.Wait()) {
        return;
    }
    // reset_occurred is shared and starts false; warmup used a separate flag.
    // Never clear it here: it coordinates every worker's exit and tells
    // run_model to discard and retry the complete concurrent round.
    if (!run_measurement(module, rounds, stats, tid, reset_occurred)) {
        failed.store(true);
    }
}

static std::string get_backend_name() {
    if (HOUMO_TARGET == "xh1") {
        return "Xh1HdiBackend";
    } else if (HOUMO_TARGET == "xh2") {
        return "Xh2HalBackend";
    } else {
        throw std::runtime_error("Invalid target");
    }
}

static void launch_inference_threads(
    const EmbeddedModel &model, int32_t samples, int32_t rounds,
    tcim::Module::WeightManager &weight_manager,
    std::vector<statsInfo_t> &stats, std::atomic<bool> &failed,
    std::atomic<bool> &reset_occurred) {
    constexpr int32_t warmup = 1;
    const int32_t thread_num = static_cast<int32_t>(stats.size());
    const int32_t repeat = samples / thread_num;
    const int32_t remainder = samples % thread_num;
    Barrier barrier(thread_num);
    std::vector<std::thread> threads;
    for (int32_t index = 0; index < thread_num; ++index) {
        stats[index].repeat = repeat + (index < remainder ? 1 : 0);
        threads.emplace_back(infer, index, std::cref(model), warmup, rounds,
                             std::ref(stats[index]), std::ref(failed),
                             std::ref(reset_occurred),
                             std::ref(weight_manager), std::ref(barrier));
    }
    for (auto &thread : threads) {
        thread.join();
    }
}

static std::optional<double>
calculate_elapsed_time(const std::vector<statsInfo_t> &stats) {
    int64_t min_timestamp = std::numeric_limits<int64_t>::max();
    int64_t max_timestamp = std::numeric_limits<int64_t>::min();
    for (const auto &item : stats) {
        if (!item.success) {
            return std::nullopt;
        }
        min_timestamp = std::min(min_timestamp, item.start_timestamp);
        max_timestamp = std::max(max_timestamp, item.end_timestamp);
    }
    const double elapsed_ms = (max_timestamp - min_timestamp) / 1000.0;
    return elapsed_ms > 0.0 ? std::optional<double>(elapsed_ms) : std::nullopt;
}

struct ModelRunResult {
    std::optional<double> elapsed;
    bool reset_occurred{false};
};

static ModelRunResult run_model(const EmbeddedModel &model,
                                int32_t device_id, int32_t core_count,
                                int32_t samples, int32_t rounds) {
    if (core_count <= 0 || samples <= 0 || rounds <= 0) {
        printf("%s[ERROR] Invalid performance test parameters: cores=%d, "
               "samples=%d, rounds=%d%s\n",
               COLOR_RED, core_count, samples, rounds, COLOR_RESET);
        return {};
    }

    const int32_t thread_num = std::min(core_count * 2, samples);
    bool any_reset = false;
    for (int32_t attempt = 0; attempt <= MEASUREMENT_MAX_RETRIES; ++attempt) {
        auto device_manager =
            tcim::DevManager::Create(device_id, get_backend_name());
        auto weight_manager =
            tcim::Module::WeightManager::CreateWeightManager(device_manager);
        std::vector<statsInfo_t> stats(thread_num);
        std::atomic<bool> failed{false};
        std::atomic<bool> reset_occurred{false};
        launch_inference_threads(model, samples, rounds, weight_manager, stats,
                                 failed, reset_occurred);
        any_reset = any_reset || reset_occurred.load();
        if (!failed.load()) {
            return {calculate_elapsed_time(stats), any_reset};
        }
        if (!reset_occurred.load()) {
            return {std::nullopt, any_reset};
        }
        if (attempt == MEASUREMENT_MAX_RETRIES) {
            printf("%s[ERROR] Unable to obtain a reset-free concurrent "
                   "measurement after %d retries%s\n",
                   COLOR_RED, MEASUREMENT_MAX_RETRIES, COLOR_RESET);
            return {std::nullopt, any_reset};
        }
        printf("%s[WARNING]%s Discarding concurrent measurement attempt %d "
               "because a device auto-reset occurred; retrying the entire "
               "round in %.1fs...\n",
               COLOR_YELLOW, COLOR_RESET, attempt + 1,
               RESET_RETRY_WAIT_SECONDS);
        std::this_thread::sleep_for(
            duration<double>(RESET_RETRY_WAIT_SECONDS));
    }
    return {std::nullopt, any_reset};
}

typedef enum PCIE_TRANSFER_TYPE {
    H2H = 0,  // 0x00
    H2D = 1,  // 0x01
    D2H = 2,  // 0x10
    D2D = 3   // 0x11
} pcieTransferType_t;

static std::optional<double>
pcie_theoretical_bandwidth_gbps(const std::string &link_info) {
    static const std::regex speed_pattern(R"((\d+(?:\.\d+)?)\s*GT/s)",
                                          std::regex::icase);
    static const std::regex lane_pattern(R"((?:x\s*(\d+)|(\d+)\s*lane))",
                                         std::regex::icase);

    std::smatch speed_match;
    std::smatch lane_match;
    if (!std::regex_search(link_info, speed_match, speed_pattern) ||
        !std::regex_search(link_info, lane_match, lane_pattern)) {
        return std::nullopt;
    }

    try {
        const double transfer_rate = std::stod(speed_match[1].str());
        const std::string lane_count =
            lane_match[1].matched ? lane_match[1].str() : lane_match[2].str();
        const int lanes = std::stoi(lane_count);
        if (transfer_rate <= 0.0 || lanes <= 0) {
            return std::nullopt;
        }

        double encoding_efficiency = 242.0 / 256.0;
        if (transfer_rate <= 5.0) {
            encoding_efficiency = 0.8;  // PCIe 1.x / 2.x
        } else if (transfer_rate <= 32.0) {
            encoding_efficiency = 128.0 / 130.0;  // PCIe 3.x / 4.x / 5.x
        }
        return transfer_rate * encoding_efficiency * lanes / 8.0;
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

struct PcieBuffers {
    std::vector<tcim::Buffer> sources;
    std::vector<tcim::Buffer> destinations;
};

static std::optional<PcieBuffers> create_pcie_buffers(int32_t device_id,
                                                      int32_t block_size,
                                                      int32_t thread_num,
                                                      pcieTransferType_t type) {
    PcieBuffers buffers;
    for (int32_t index = 0; index < thread_num; ++index) {
        auto source = !(type & 0b10)
                          ? tcim::Buffer::CreateHostBuffer(block_size)
                          : tcim::Buffer::CreateDeviceBuffer(
                                block_size, device_id, get_backend_name());
        auto destination = !(type & 0b01)
                               ? tcim::Buffer::CreateHostBuffer(block_size)
                               : tcim::Buffer::CreateDeviceBuffer(
                                     block_size, device_id, get_backend_name());
        if (source.GetInitStatus() != tcim::Status::OK) {
            printf(
                "%s[ERROR] Failed to create source buffer, error code: %d%s\n",
                COLOR_RED, source.GetInitStatus(), COLOR_RESET);
            return std::nullopt;
        }
        if (destination.GetInitStatus() != tcim::Status::OK) {
            printf("%s[ERROR] Failed to create destination buffer, error code: "
                   "%d%s\n",
                   COLOR_RED, destination.GetInitStatus(), COLOR_RESET);
            return std::nullopt;
        }
        buffers.sources.emplace_back(source);
        buffers.destinations.emplace_back(destination);
    }
    return buffers;
}

static bool warmup_pcie_buffers(PcieBuffers &buffers, int32_t warmup) {
    for (size_t buffer_index = 0; buffer_index < buffers.sources.size();
         ++buffer_index) {
        for (int32_t iteration = 0; iteration < warmup; ++iteration) {
            const auto status = buffers.sources[buffer_index].CopyTo(
                buffers.destinations[buffer_index]);
            if (status != tcim::Status::OK) {
                printf("%s[ERROR] PCIe warmup failed, error code: %d%s\n",
                       COLOR_RED, status, COLOR_RESET);
                return false;
            }
        }
    }
    return true;
}

static std::optional<double> measure_pcie_copy(tcim::Buffer &source,
                                               tcim::Buffer &destination,
                                               int32_t loops) {
    const auto start = steady_clock::now();
    for (int32_t iteration = 0; iteration < loops; ++iteration) {
        const auto status = source.CopyTo(destination);
        if (status != tcim::Status::OK) {
            printf("%s[ERROR] PCIe copy failed, error code: %d%s\n", COLOR_RED,
                   status, COLOR_RESET);
            return std::nullopt;
        }
    }
    return duration<double>(steady_clock::now() - start).count();
}

static std::optional<double> measure_parallel_pcie_copy(PcieBuffers &buffers,
                                                        int32_t loops) {
    const int32_t thread_num = static_cast<int32_t>(buffers.sources.size());
    std::vector<std::thread> threads;
    std::vector<double> durations(thread_num, 0.0);
    std::atomic<bool> failed{false};
    Barrier barrier(thread_num);
    for (int32_t index = 0; index < thread_num; ++index) {
        threads.emplace_back([&, index]() {
            if (!barrier.Wait()) {
                return;
            }
            const auto elapsed = measure_pcie_copy(
                buffers.sources[index], buffers.destinations[index], loops);
            if (elapsed) {
                durations[index] = *elapsed;
            } else {
                failed.store(true);
            }
        });
    }
    for (auto &thread : threads) {
        thread.join();
    }
    if (failed.load()) {
        return std::nullopt;
    }
    return *std::max_element(durations.begin(), durations.end());
}

static double pcie_transfer_bandwidth(int32_t warmup, int32_t loops,
                                      int32_t device_id, int32_t block_size,
                                      int32_t thread_num,
                                      pcieTransferType_t type) {
    auto buffers = create_pcie_buffers(device_id, block_size, thread_num, type);
    if (!buffers || !warmup_pcie_buffers(*buffers, warmup)) {
        return -1;
    }
    std::optional<double> total_time;
    if (thread_num == 1) {
        total_time = measure_pcie_copy(buffers->sources[0],
                                       buffers->destinations[0], loops);
    } else {
        total_time = measure_parallel_pcie_copy(*buffers, loops);
    }
    if (!total_time || *total_time <= 0.0) {
        return -1;
    }
    return static_cast<double>(block_size) * loops * thread_num /
           (1e9 * *total_time);  // GB/s
}

static std::string format_bandwidth(double bandwidth_gbps) {
    if (!std::isfinite(bandwidth_gbps) || bandwidth_gbps <= 0.0) {
        return "unavailable";
    }
    char value[32];
    snprintf(value, sizeof(value), "%.2f GB/s", bandwidth_gbps);
    return value;
}

static void
add_pcie_bandwidth_check(CheckReport &report, const hmDeviceInfo_t &device,
                         const std::string &direction, double measured_gbps,
                         const std::optional<double> &theoretical_gbps,
                         double threshold) {
    const std::string name = "Device" + std::to_string(device.device_id) +
                             " Measured PCIe " + direction;
    const std::string value = format_bandwidth(measured_gbps);

    if (!theoretical_gbps) {
        report.Add(name, CheckStatus::FAIL, value,
                   "Cannot parse PCIe link info: " + device.pcie_bandwidth);
        return;
    }
    if (!std::isfinite(measured_gbps) || measured_gbps <= 0.0) {
        report.Add(name, CheckStatus::FAIL, value,
                   "PCIe " + direction + " measurement failed");
        return;
    }

    const double minimum_gbps = *theoretical_gbps * threshold;
    char details[128];
    snprintf(details, sizeof(details),
             "Threshold >= %.2f GB/s (%.0f%% of theoretical %.2f GB/s)",
             minimum_gbps, threshold * 100.0, *theoretical_gbps);
    const auto status =
        measured_gbps >= minimum_gbps ? CheckStatus::PASS : CheckStatus::WARN;
    report.Add(name, status, value, details);
}

struct Options {
    int32_t repeat{128};
    bool verbose{false};
    std::string target{"xh2"};
};

static bool parse_options(int argc, char **argv, Options &options) {
    argparse::ArgumentParser parser(
        "hm-version", "Show device and SDK/Libs version information");
    parser.add_argument("-r", "--repeat")
        .default_value(128)
        .help("Number of repeat iterations")
        .scan<'i', int32_t>();
    parser.add_argument("--verbose")
        .default_value(false)
        .implicit_value(true)
        .help("Print detailed device information");
    parser.add_argument("--target", "-t")
        .default_value(std::string("xh2"))
        .choices("xh2")
        .help("Target device");
    try {
        parser.parse_args(argc, argv);
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl << parser;
        return false;
    }
    options.verbose = parser.get<bool>("verbose");
    options.repeat = parser.get<int32_t>("repeat");
    options.target = parser.get<std::string>("target");
    if (options.repeat <= 0) {
        fprintf(stderr, "--repeat must be greater than zero\n");
        return false;
    }
    return true;
}

static std::optional<std::vector<hmDeviceInfo_t>> discover_devices() {
    struct hm_device_info info{};
    const uint32_t result = hm_sys_get_device_info(&info);
    const uint32_t device_count = info.num_devices ? info.num_devices : result;
    if (device_count == 0) {
        printf("Not found device\n");
        return std::nullopt;
    }
    if (device_count > HM_MAX_DEVICES) {
        fprintf(stderr, "Invalid device count: %u (maximum: %u)\n",
                device_count, static_cast<unsigned>(HM_MAX_DEVICES));
        return std::nullopt;
    }

    printf("Found %u device(s)\n", device_count);
    std::vector<hmDeviceInfo_t> devices(device_count);
    for (uint32_t index = 0; index < device_count; ++index) {
        devices[index].device_id = static_cast<int32_t>(info.device_ids[index]);
        get_device_info(devices[index]);
    }
    return devices;
}

static bool versions_match(const hmVerInfo_t &version) {
    if (version.driver_version == "unavailable" ||
        version.sdk_version == "unavailable" ||
        version.runtime_version == "unavailable") {
        return false;
    }
    return version.sdk_version == version.driver_version &&
           version.sdk_version == version.runtime_version;
}

static bool run_compute_test(std::vector<hmDeviceInfo_t> &devices,
                             int32_t repeat) {
    printf("===== Computing Power Test =====\n");
    const std::string model_name = HOUMO_TARGET + "_compute";
    const auto model = get_model(model_name);
    if (!model) {
        fprintf(stderr, "Failed to find embedded model: %s\n",
                model_name.c_str());
        return false;
    }
    for (auto &device : devices) {
        const auto result =
            run_model(*model, device.device_id, device.core_count, repeat, 1);
        device.compute_reset = result.reset_occurred;
        if (result.elapsed) {
            device.compute_tflops =
                model->compute_tflops_per_run * repeat * 1000.0 / *result.elapsed;
            printf("Device %d Computing Power: %.2f %s@%s\n",
                   static_cast<int>(device.device_id), device.compute_tflops,
                   COMPUTE_UNIT, COMPUTE_MODE);
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
        } else {
            printf("Device %d Computing Power: unavailable\n",
                   static_cast<int>(device.device_id));
        }
    }
    printf("=============================\n\n");
    return true;
}

static float calculate_ddr_bandwidth(int64_t bytes_per_run, int32_t samples,
                                     int32_t rounds,
                                     const std::optional<double> &elapsed) {
    if (!elapsed) {
        return 0;
    }
    return bytes_per_run * samples * rounds * 1000.0 / (*elapsed * 1e9);
}

static void run_device_ddr_test(hmDeviceInfo_t &device,
                                const EmbeddedModel &read_model,
                                const EmbeddedModel &write_model) {
    constexpr int32_t rounds = 100;
    const int32_t samples = device.core_count * 4;
    auto result = run_model(read_model, device.device_id, device.core_count,
                             samples, rounds);
    device.ddr_read_reset = result.reset_occurred;
    device.ddr_bandwidth_read = calculate_ddr_bandwidth(
        read_model.read_data_size, samples, rounds, result.elapsed);
    printf("Device %d DDR Read Bandwidth: %s\n",
           static_cast<int>(device.device_id),
           format_bandwidth(device.ddr_bandwidth_read).c_str());
    if (result.elapsed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }

    result = run_model(write_model, device.device_id, device.core_count,
                        samples, rounds);
    device.ddr_write_reset = result.reset_occurred;
    device.ddr_bandwidth_write = calculate_ddr_bandwidth(
        write_model.write_data_size, samples, rounds, result.elapsed);
    printf("Device %d DDR Write Bandwidth: %s\n",
           static_cast<int>(device.device_id),
           format_bandwidth(device.ddr_bandwidth_write).c_str());
    if (result.elapsed) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
}

static bool run_ddr_test(std::vector<hmDeviceInfo_t> &devices) {
    printf("===== DDR Bandwidth Test =====\n");
    const auto read_model = get_model(HOUMO_TARGET + "_bandwidth_read");
    const auto write_model = get_model(HOUMO_TARGET + "_bandwidth_write");
    if (!read_model || !write_model) {
        fprintf(stderr, "Failed to find embedded DDR bandwidth models\n");
        return false;
    }
    for (auto &device : devices) {
        run_device_ddr_test(device, *read_model, *write_model);
    }
    printf("=============================\n\n");
    return true;
}

static void print_pcie_link_estimate(const hmDeviceInfo_t &device) {
    const auto theoretical =
        pcie_theoretical_bandwidth_gbps(device.pcie_bandwidth);
    printf("  Device %-3d Link: %s\n", static_cast<int>(device.device_id),
           device.pcie_bandwidth.c_str());
    if (!theoretical) {
        printf("             Theoretical: unavailable (parse failed)\n");
        return;
    }
    printf("             Theoretical: %.2f GB/s, 80%% threshold: %.2f GB/s\n",
           *theoretical, *theoretical * PCIE_BANDWIDTH_THRESHOLD);
}

static void run_pcie_test(std::vector<hmDeviceInfo_t> &devices) {
    constexpr int32_t block_size = 1024 * 1024;
    constexpr int32_t thread_num = 8;
    constexpr int32_t warmup = 1;
    constexpr int32_t loops = 100;
    printf("===== PCIe Bandwidth Test =====\n");
    for (auto &device : devices) {
        print_pcie_link_estimate(device);
        device.pcie_bandwidth_H2D = pcie_transfer_bandwidth(
            warmup, loops, device.device_id, block_size, thread_num, H2D);
        printf("  Device %-3d H2D: %s\n", static_cast<int>(device.device_id),
               format_bandwidth(device.pcie_bandwidth_H2D).c_str());
        device.pcie_bandwidth_D2H = pcie_transfer_bandwidth(
            warmup, loops, device.device_id, block_size, thread_num, D2H);
        printf("  Device %-3d D2H: %s\n", static_cast<int>(device.device_id),
               format_bandwidth(device.pcie_bandwidth_D2H).c_str());
    }
    printf("=============================\n\n");
}

static void print_verbose_info(const hmVerInfo_t &version,
                               const std::vector<hmDeviceInfo_t> &devices) {
    printf("===== Detail version info =====\n\n");
    printf("Driver Info:\n");
    printf("  SDK Build Time       : %s\n", version.sdk_build_time.c_str());
    printf("  SDK Version          : %s\n", version.sdk_version.c_str());
    printf("  Device Driver Version: %s\n\n", version.driver_version.c_str());
    printf("TCIM Runtime Info:\n");
    printf("  Runtime Build Time   : %s\n", version.runtime_build_time.c_str());
    printf("  Runtime Version      : %s\n", version.runtime_version.c_str());
    print_devices_aligned(devices);
}

static CheckStatus threshold_status(double value, double minimum) {
    if (!std::isfinite(value) || value <= 0) {
        return CheckStatus::FAIL;
    }
    return value < minimum ? CheckStatus::WARN : CheckStatus::PASS;
}

static void add_version_checks(CheckReport &report, const hmVerInfo_t &version,
                               const std::vector<hmDeviceInfo_t> &devices) {
    CheckStatus driver_status = version.driver_version != "unavailable"
                                    ? CheckStatus::PASS
                                    : CheckStatus::FAIL;
    std::string details;
    if (version.driver_version == "skipped") {
        driver_status = CheckStatus::WARN;
        details = "Windows not supported yet.";
    }
    report.Add("Driver Version", driver_status, version.driver_version,
               details);
    report.Add("SDK Version",
               version.sdk_version != "unavailable" ? CheckStatus::PASS
                                                    : CheckStatus::FAIL,
               version.sdk_version);
    report.Add("Runtime Version",
               version.runtime_version != "unavailable" ? CheckStatus::PASS
                                                        : CheckStatus::FAIL,
               version.runtime_version);
    for (const auto &device : devices) {
        report.Add("Device" + std::to_string(device.device_id) +
                       " Firmware Version",
                   device.firmware_version != "unavailable" ? CheckStatus::PASS
                                                            : CheckStatus::FAIL,
                   device.firmware_version);
    }
    const bool match = versions_match(version);
    report.Add("Version Consistency",
               match ? CheckStatus::PASS : CheckStatus::WARN,
               match ? "Match" : "Mismatch", "Maybe cause unknown problems.");
}

static void add_frequency_checks(CheckReport &report,
                                 const std::vector<hmDeviceInfo_t> &devices) {
    for (const auto &device : devices) {
        CheckStatus status = threshold_status(device.avg_ipu_frequency,
                                              0.99 * device.max_ipu_frequency);
        if (device.dvfs_mode == "ondemand" && status == CheckStatus::WARN) {
            status = CheckStatus::PASS;
        }
        const std::string details =
            status == CheckStatus::WARN
                ? "Expected at least 99% of the maximum frequency in "
                  "performance mode"
                : "";
        char value[32];
        snprintf(value, sizeof(value), "%.2f MHz", device.avg_ipu_frequency);
        report.Add("Device" + std::to_string(device.device_id) +
                       " Cur IPU Freq",
                   status, value, details);
    }
}

static void add_performance_checks(CheckReport &report,
                                   const std::vector<hmDeviceInfo_t> &devices) {
    static const std::string reset_desc =
        "Device auto-reset occurred in a discarded attempt; the reported "
        "value comes from a complete reset-free retry.";
    for (const auto &device : devices) {
        char value[32];
        snprintf(value, sizeof(value), "%.2f %s@%s", device.compute_tflops,
                 COMPUTE_UNIT, COMPUTE_MODE);
        auto status = threshold_status(device.compute_tflops,
                                       0.75 * device.max_compute_tflops);
        std::string compute_details;
        if (device.compute_reset && device.compute_tflops > 0) {
            status = CheckStatus::WARN;
            compute_details = reset_desc;
        } else if (status == CheckStatus::WARN) {
            compute_details = "bFP16 computing power is below 75% of the maximum";
        }
        report.Add("Device" + std::to_string(device.device_id) +
                       " Measured Compute",
                   status, value, compute_details);

        status = threshold_status(device.ddr_bandwidth_read, 0.95 * 125.0);
        std::string read_details;
        if (device.ddr_read_reset && device.ddr_bandwidth_read > 0) {
            status = CheckStatus::WARN;
            read_details = reset_desc;
        } else if (status == CheckStatus::WARN) {
            read_details = "DDR read bandwidth is below 95% of 125 GB/s";
        }
        report.Add("Device" + std::to_string(device.device_id) +
                       " Measured DDR Read",
                   status, format_bandwidth(device.ddr_bandwidth_read),
                   read_details);

        status = threshold_status(device.ddr_bandwidth_write, 0.95 * 120.0);
        std::string write_details;
        if (device.ddr_write_reset && device.ddr_bandwidth_write > 0) {
            status = CheckStatus::WARN;
            write_details = reset_desc;
        } else if (status == CheckStatus::WARN) {
            write_details = "DDR write bandwidth is below 95% of 120 GB/s";
        }
        report.Add("Device" + std::to_string(device.device_id) +
                       " Measured DDR Write",
                   status, format_bandwidth(device.ddr_bandwidth_write),
                   write_details);
    }
}

static void add_pcie_checks(CheckReport &report,
                            const std::vector<hmDeviceInfo_t> &devices) {
    for (const auto &device : devices) {
        const auto theoretical =
            pcie_theoretical_bandwidth_gbps(device.pcie_bandwidth);
        add_pcie_bandwidth_check(report, device, "H2D",
                                 device.pcie_bandwidth_H2D, theoretical,
                                 PCIE_BANDWIDTH_THRESHOLD);
        add_pcie_bandwidth_check(report, device, "D2H",
                                 device.pcie_bandwidth_D2H, theoretical,
                                 PCIE_BANDWIDTH_THRESHOLD);
    }
}

static CheckReport build_report(const hmVerInfo_t &version,
                                const std::vector<hmDeviceInfo_t> &devices) {
    CheckReport report;
    add_version_checks(report, version, devices);
    add_frequency_checks(report, devices);
    add_performance_checks(report, devices);
    add_pcie_checks(report, devices);
    return report;
}

static void print_summary(const CheckReport::Summary &summary) {
    printf("\n===== Check Summary =====\n");
    printf("  %sPASS%s : %d\n", COLOR_GREEN, COLOR_RESET, summary.pass);
    printf("  %sWARN%s : %d\n", COLOR_YELLOW, COLOR_RESET, summary.warn);
    printf("  %sFAIL%s : %d\n", COLOR_RED, COLOR_RESET, summary.fail);
    printf("=========================\n\n");
}

int main(int argc, char **argv) {
    Options options;
    if (!parse_options(argc, argv, options)) {
        return 1;
    }
    HOUMO_TARGET = options.target;

    auto devices = discover_devices();
    if (!devices) {
        return 1;
    }

    hmVerInfo_t version;
    get_version_info(version);
    if (!run_compute_test(*devices, options.repeat) ||
        !run_ddr_test(*devices)) {
        return 1;
    }
    run_pcie_test(*devices);
    if (options.verbose) {
        print_verbose_info(version, *devices);
    }

    auto report = build_report(version, *devices);
    report.Print();
    print_summary(report.GetSummary());
    return report.HasFail() ? 1 : 0;
}
