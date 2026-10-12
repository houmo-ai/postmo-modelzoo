/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: device_monitor.cc
 * Description:
 *   Device Monitor Implementation File - monitor multiple devices' temperature,
 * power, frequency and memory.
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

#include "utils/device_monitor/device_monitor.h"

#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>

#ifdef _WIN32
#include <direct.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {
constexpr size_t LOG_FILE_MAX_SIZE = 1024 * 1024 * 100;  // 100MB per log file
constexpr size_t LOG_FILE_MAX_BACKUPS = 5;               // up to 5 backup files

// Global loggers map and mutex for thread safety
std::unordered_map<std::string, std::shared_ptr<spdlog::logger>> g_device_loggers;
std::mutex g_logger_mutex;

std::string current_time_tag(
    const std::chrono::system_clock::time_point& time) {
  const std::time_t now_time = std::chrono::system_clock::to_time_t(time);
  std::tm local_tm{};
#if defined(_WIN32)
  localtime_s(&local_tm, &now_time);
#else
  localtime_r(&now_time, &local_tm);
#endif
  std::ostringstream oss;
  oss << std::put_time(&local_tm, "%Y_%m_%d_%H_%M_%S");
  return oss.str();
}

bool reserve_log_file(const std::string& path) {
#ifdef _WIN32
  const int fd = _open(path.c_str(), _O_CREAT | _O_EXCL | _O_WRONLY,
                       _S_IREAD | _S_IWRITE);
  if (fd >= 0) {
    _close(fd);
    return true;
  }
#else
  const int fd = open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
  if (fd >= 0) {
    close(fd);
    return true;
  }
#endif
  if (errno == EEXIST) {
    return false;
  }
  throw std::runtime_error("Failed to reserve device log file " + path +
                           ": " + std::strerror(errno));
}

std::string reserve_time_tag(const std::string& log_dir,
                             const std::vector<int>& device_ids) {
  const auto now = std::chrono::system_clock::now();
  for (int offset = 0;; ++offset) {
    const std::string tag =
        current_time_tag(now + std::chrono::seconds(offset));
    std::vector<std::string> reserved_paths;
    bool conflict = false;
    for (int device_id : device_ids) {
      const std::string path = log_dir + "device_" +
                               std::to_string(device_id) + "_" + tag + ".log";
      if (std::find(reserved_paths.begin(), reserved_paths.end(), path) !=
          reserved_paths.end()) {
        continue;
      }
      if (!reserve_log_file(path)) {
        conflict = true;
        break;
      }
      reserved_paths.push_back(path);
    }
    if (!conflict) {
      return tag;
    }
    for (const std::string& path : reserved_paths) {
      std::remove(path.c_str());
    }
  }
}

void create_log_dir(const std::string& log_dir) {
#ifdef _WIN32
  if (_access(log_dir.c_str(), 0) == -1) {
    _mkdir(log_dir.c_str());
  }
#else
  struct stat st = {0};
  if (stat(log_dir.c_str(), &st) == -1) {
    mkdir(log_dir.c_str(), 0755);
  }
#endif
}

/**
 * @brief Initialize a dedicated logger for specified device (thread-safe)
 * @param dev_index Device index
 * @return Pointer to device logger, returns nullptr on failure
 */
std::shared_ptr<spdlog::logger> init_device_logger(int dev_index,
                                                       const std::string& log_dir,
                                                       const std::string& time_tag) {
  std::lock_guard<std::mutex> lock(g_logger_mutex);
  const std::string logger_name =
      "device_" + std::to_string(dev_index) + "_" + time_tag;

  // Check if already initialized to avoid duplicate creation
  auto it = g_device_loggers.find(logger_name);
  if (it != g_device_loggers.end()) {
    return it->second;
  }

  try {
    create_log_dir(log_dir);
    // 1. Construct log filename (e.g., logs/device_0_2026_10_12_15_30_01.log)
    std::string log_filename = log_dir + "device_" + std::to_string(dev_index) +
                               "_" + time_tag + ".log";

    // 2. Create file sink (rotating by size, thread-safe)
    auto file_sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
        log_filename, LOG_FILE_MAX_SIZE, LOG_FILE_MAX_BACKUPS);

    // 3. Configure log format (including device ID, timestamp, level, content)
    std::string log_pattern = "[%Y-%m-%d %H:%M:%S.%e] [DEVICE-" +
                              std::to_string(dev_index) + "] [%^%l%$] %v";
    file_sink->set_pattern(log_pattern);

    // 4. Create logger
    std::vector<spdlog::sink_ptr> sinks{file_sink};
    auto logger = std::make_shared<spdlog::logger>(logger_name, sinks.begin(),
                                                  sinks.end());

    // 6. Configure log level and flush policy
    logger->set_level(spdlog::level::info);
    logger->flush_on(
        spdlog::level::info);  // Flush immediately for info and above
    logger->set_error_handler([dev_index](const std::string& msg) {
      std::cerr << "DEVICE-" << dev_index << " Log error: " << msg << std::endl;
    });

    // 7. Store in global map
    g_device_loggers[logger_name] = logger;

    spdlog::info("DEVICE-{} Logger initialization complete, log file: {}",
                 dev_index, log_filename);
    return logger;
  } catch (const spdlog::spdlog_ex& ex) {
    std::cerr << "DEVICE-" << dev_index
              << " Logger initialization failed: " << ex.what() << std::endl;
    return nullptr;
  }
}

/**
 * @brief Get logger for specified device (automatic initialization)
 * @param dev_index Device index
 * @return Logger pointer
 */
inline std::shared_ptr<spdlog::logger> get_device_logger(
    int dev_index, const std::string& log_dir, const std::string& time_tag) {
  auto logger = init_device_logger(dev_index, log_dir, time_tag);
  if (!logger) {
    // Fall back to default logger
    return spdlog::default_logger();
  }
  return logger;
}

void cleanup_resources() {
  std::lock_guard<std::mutex> log_lock(g_logger_mutex);
  for (auto& [dev_idx, logger] : g_device_loggers) {
    logger->flush();
    spdlog::drop(logger->name());
  }
  g_device_loggers.clear();
  spdlog::shutdown();
}

// Device-specific log macros
#define DEVICE_LOG_INFO(dev_index, log_dir, time_tag, ...)         \
  do {                                                             \
    auto logger = get_device_logger(dev_index, log_dir, time_tag); \
    if (logger) {                                                  \
      logger->info(__VA_ARGS__);                                   \
    }                                                              \
  } while (0)
}  // namespace

DeviceMonitor::DeviceMonitor(std::vector<int> devices, uint32_t interval_ms)
    : interval_ms_(interval_ms), deviceIds(std::move(devices)) {}

DeviceMonitor::~DeviceMonitor() = default;

namespace {
template <typename T>
void update_running_avg(double& avg, uint32_t count, T value) {
  avg = (static_cast<double>(value) + avg * (count - 1)) / count;
}
}  // namespace

void DeviceMonitor::start() {
  if (deviceIds.empty()) {
    hm_device_info dev_info = {0};
    int ret = hm_sys_get_device_info(&dev_info);
    if (ret <= 0 || dev_info.num_devices <= 0) {
      throw std::runtime_error(
          "Failed to get device info, No M50 devices finded!");
    }
    for (int id = 0; id < dev_info.num_devices; ++id) {
      deviceIds.push_back(dev_info.device_ids[id]);
    }
  }

  create_log_dir(log_dir_);
  time_tag_ = reserve_time_tag(log_dir_, deviceIds);

  // Initialize statistics for selected devices
  for (int dev_id : deviceIds) {
    DeviceStats stats{};
    memset(&stats, 0, sizeof(stats));
    stats.dev_id = dev_id;
    device_stats_map_[dev_id] = stats;
  }

  g_thread_ = std::thread([this]() {
    create_log_dir(log_dir_);
    if (!running_.load()) running_.store(true);

    auto next_time = std::chrono::steady_clock::now();
    while (running_.load()) {
      for (int dev_id : deviceIds) {
        float temperature = 0.0f;
        float power = 0.0f;
        float ipu_freq = 0.0f;
        hm_mem_info mem_info = {0};

        int ret = hm_sys_check_device_index(dev_id);
        if (ret != 0) {
          std::cerr << "Device " << dev_id << ": invalid index" << std::endl;
          continue;
        }

        if (hm_sys_get_temperature(dev_id, &temperature) != 0) {
          temperature = device_stats_map_[dev_id].temperature;
          continue;
        }
        if (hm_sys_get_board_power(dev_id, &power) != 0) {
          power = device_stats_map_[dev_id].power;
          continue;
        }
        uint64_t freq = 0;
        if (hm_sys_get_ipu_frequency(dev_id, &freq) != 0) {
          ipu_freq = device_stats_map_[dev_id].ipu_freq;
          continue;
        } else {
          ipu_freq = static_cast<float>(freq) / 1000000.f;
        }
        if (hm_sys_get_mem_info(dev_id, &mem_info) != 0) {
          mem_info = device_stats_map_[dev_id].mem_info;
          continue;
        }

        std::lock_guard<std::mutex> lock(mtx_);
        auto& device_stats = device_stats_map_[dev_id];
        device_stats.temperature = temperature;
        device_stats.power = power;
        device_stats.ipu_freq = ipu_freq;
        device_stats.mem_info = mem_info;

        // Update statistics
        if (device_stats.times == 0) {
          device_stats.temperature_min = device_stats.temperature;
          device_stats.power_min = device_stats.power;
          device_stats.ipu_freq_min = device_stats.ipu_freq;
          device_stats.mem_used_min = device_stats.mem_info.mem_used;
        }

        device_stats.times++;
        device_stats.temperature_max =
            std::max(device_stats.temperature, device_stats.temperature_max);
        device_stats.temperature_min =
            std::min(device_stats.temperature, device_stats.temperature_min);
        device_stats.temperature_avg =
            (device_stats.temperature +
             device_stats.temperature_avg * (device_stats.times - 1)) /
            device_stats.times;

        device_stats.power_max =
            std::max(device_stats.power, device_stats.power_max);
        device_stats.power_min =
            std::min(device_stats.power, device_stats.power_min);
        device_stats.power_avg =
            (device_stats.power +
             device_stats.power_avg * (device_stats.times - 1)) /
            device_stats.times;

        device_stats.ipu_freq_max =
            std::max(device_stats.ipu_freq, device_stats.ipu_freq_max);
        device_stats.ipu_freq_min =
            std::min(device_stats.ipu_freq, device_stats.ipu_freq_min);
        device_stats.ipu_freq_avg =
            (device_stats.ipu_freq +
             device_stats.ipu_freq_avg * (device_stats.times - 1)) /
            device_stats.times;

        device_stats.mem_used_max =
            std::max(device_stats.mem_used_max, device_stats.mem_info.mem_used);
        device_stats.mem_used_min =
            std::min(device_stats.mem_used_min, device_stats.mem_info.mem_used);
        update_running_avg(device_stats.mem_used_avg, device_stats.times,
                           device_stats.mem_info.mem_used);

        DEVICE_LOG_INFO(
            device_stats.dev_id, log_dir_, time_tag_,
            "Device_id: {:d}, Temperature: {:.2f}°C, BoardPower: "
            "{:.2f}W, IPU Freq: {:.2f}MHz, Mem Used: {:d}MB, Mem "
            "Avail: {:d}MB, max_power : {:.2f}W",
            device_stats.dev_id, device_stats.temperature, device_stats.power,
            device_stats.ipu_freq, device_stats.mem_info.mem_used,
            device_stats.mem_info.mem_avail, device_stats.power_max);
      }

      next_time += std::chrono::milliseconds(interval_ms_);
      std::unique_lock<std::mutex> lock(mtx_);
      cv_.wait_until(lock, next_time, [&]() {
        return !running_.load(std::memory_order_relaxed);
      });
    }
  });
}

void DeviceMonitor::stop() {
  running_.store(false, std::memory_order_relaxed);
  cv_.notify_one();
  if (g_thread_.joinable()) {
    g_thread_.join();
  }
}

void DeviceMonitor::cleanup() { cleanup_resources(); }

std::unordered_map<int, DeviceStats> DeviceMonitor::getDeviceStats() {
  std::lock_guard<std::mutex> lock(mtx_);
  for (int dev_id : deviceIds) {
    auto& device_stats = device_stats_map_[dev_id];
    hm_sys_get_mem_info(device_stats.dev_id, &device_stats.mem_info);
  }
  return device_stats_map_;
}

std::unordered_map<int, DeviceStats> DeviceMonitor::getFinalDeviceStats() {
  if (g_thread_.joinable()) {
    g_thread_.join();
  }

  // Return final statistics
  std::lock_guard<std::mutex> lock(mtx_);
  return device_stats_map_;
}

float DeviceMonitor::getMaxTemperature() {
  std::lock_guard<std::mutex> lock(mtx_);
  if (device_stats_map_.empty()) {
    return -1.0f;  // Return -1 to indicate no device data
  }

  float max_temp = std::numeric_limits<float>::lowest();
  bool found_valid_temp = false;

  for (const auto& pair : device_stats_map_) {
    const DeviceStats& stats = pair.second;
    if (stats.times == 0 || !std::isfinite(stats.temperature_max)) {
      continue;
    }

    if (!found_valid_temp || stats.temperature_max > max_temp) {
      max_temp = stats.temperature_max;
      found_valid_temp = true;
    }
  }

  return found_valid_temp ? max_temp : -1.0f;
}

float DeviceMonitor::getCurrentTemperature() {
  std::lock_guard<std::mutex> lock(mtx_);
  if (device_stats_map_.empty()) {
    return -1.0f;  // Return -1 to indicate no device data
  }

  float max_temp = std::numeric_limits<float>::lowest();
  bool found_valid_temp = false;

  for (const auto& pair : device_stats_map_) {
    const DeviceStats& stats = pair.second;
    if (stats.times == 0 || !std::isfinite(stats.temperature)) {
      continue;
    }

    if (!found_valid_temp || stats.temperature > max_temp) {
      max_temp = stats.temperature;
      found_valid_temp = true;
    }
  }

  return found_valid_temp ? max_temp : -1.0f;
}
