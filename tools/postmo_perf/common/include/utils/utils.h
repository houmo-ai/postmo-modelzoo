/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: utils.h
 * Description:
 *   Shared CLI helpers and types for postmo_perf tools.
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
#ifndef __UTILS_H__
#define __UTILS_H__

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#define COLOR_RED "\x1b[91;20m"
#define COLOR_GREEN "\x1b[92;20m"
#define COLOR_YELLOW "\x1b[93;20m"
#define COLOR_BLUE "\x1b[94;20m"
#define COLOR_MAGENT "\x1b[95;20m"
#define COLOR_CYAN "\x1b[96;20m"
#define COLOR_RESET "\x1b[0m"

namespace fs = std::filesystem;

typedef enum { PERFCMD = 0, PERFYAML, PERFINVAILD } PerfConfigType;

static constexpr float kAlarmTemperatureThreshold = 80.0f;
static constexpr float kShutdownTemperatureThreshold = 100.0f;

static PerfConfigType ParsePerfRunType(int argc, char* argv[]) {
  if (argc == 1) {
    return PerfConfigType::PERFINVAILD;
  }

  if (argc == 2) {
    std::string arg = argv[1];
    if (arg == "-h" || arg == "--help") {
      return PerfConfigType::PERFINVAILD;
    }
  }

  if (argc == 3) {
    const std::string arg = argv[1];
    if (arg == "-c" || arg == "--config") {
      return PerfConfigType::PERFYAML;
    }
  }

  return PerfConfigType::PERFCMD;
}

static std::unordered_map<std::string, std::string> parse_args(int argc,
                                                               char* argv[]) {
  std::unordered_map<std::string, std::string> args;
  std::set<std::string> flags = {"no_warm_up", "LazyMode", "skip_perf"};

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-c" || arg == "--config" || arg == "-h" || arg == "--help") {
      throw std::invalid_argument("Invalid args!");
    }
  }

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.substr(0, 2) == "--") {
      std::string key = arg.substr(2);
      if (flags.find(key) != flags.end()) {
        args[key] = "";
        continue;
      }
      if (i + 1 >= argc) {
        throw std::invalid_argument("Missing value for argument: " + arg);
      }
      std::string value = argv[++i];
      args[key] = value;
    } else {
      throw std::invalid_argument("Invalid argument format: " + arg +
                                  " (use --key value)");
    }
  }

  return args;
}

static fs::path validate_path(
    std::unordered_map<std::string, std::string>& args,
    const std::string& arg_name) {
  fs::path path;
  if (args.find(arg_name) != args.end()) {
    if (args[arg_name].empty()) {
      throw std::invalid_argument("Missing " + arg_name + " value (use --" +
                                  arg_name + " <value>).");
    }
    std::string path_str = args[arg_name];
    path = fs::u8path(path_str);

    if (!fs::exists(path)) {
      throw std::invalid_argument(arg_name +
                                  " path does not exist: " + path.u8string());
    }
  } else {
    throw std::invalid_argument("Missing arg : " + arg_name + ", (use --" +
                                arg_name + " to set arg).");
  }
  return path;
}

static int validate_setting(std::unordered_map<std::string, std::string>& args,
                            const std::string& arg_name) {
  int value;
  if (args.find(arg_name) != args.end()) {
    if (args[arg_name].empty()) {
      throw std::invalid_argument("Missing " + arg_name + " value (use --" +
                                  arg_name + " <value>).");
    }

    value = stoi(args[arg_name]);
    if (value <= 0) {
      throw std::invalid_argument("Invalid " + arg_name + " value (use --" +
                                  arg_name + " <value> to set valid value).");
    }
  } else {
    throw std::invalid_argument("Missing arg : " + arg_name + ", (use --" +
                                arg_name + " to set arg).");
  }
  return value;
}

static double validate_positive_double(
    std::unordered_map<std::string, std::string>& args,
    const std::string& arg_name) {
  const auto it = args.find(arg_name);
  if (it == args.end()) {
    throw std::invalid_argument("Missing arg : " + arg_name + ", (use --" +
                                arg_name + " to set arg).");
  }
  const std::string& text = it->second;
  if (text.empty() ||
      std::any_of(text.begin(), text.end(),
                  [](unsigned char c) { return std::isspace(c) != 0; })) {
    throw std::invalid_argument(arg_name +
                                " must be a finite number greater than zero");
  }

  char* end = nullptr;
  errno = 0;
  const double value = std::strtod(text.c_str(), &end);
  if (errno == ERANGE || end != text.c_str() + text.size() ||
      !std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(arg_name +
                                " must be a finite number greater than zero");
  }
  return value;
}

static std::vector<int> validate_multi_setting(
    std::unordered_map<std::string, std::string>& args,
    const std::string& arg_name) {
  if (args.find(arg_name) == args.end()) {
    throw std::invalid_argument("Missing arg : " + arg_name + ", (use --" +
                                arg_name + " to set arg).");
  }

  if (args[arg_name].empty()) {
    throw std::invalid_argument("Missing " + arg_name + " value (use --" +
                                arg_name + " <value>).");
  }

  std::vector<int> values;
  std::stringstream ss(args[arg_name]);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item.erase(std::remove_if(item.begin(), item.end(),
                              [](unsigned char c) { return std::isspace(c); }),
               item.end());
    if (item.empty()) {
      throw std::invalid_argument(
          "Invalid " + arg_name +
          " value, empty item in comma-separated list.");
    }
    int value = stoi(item);
    if ((arg_name == "devices" && value < 0) ||
        (arg_name != "devices" && value <= 0)) {
      throw std::invalid_argument("Invalid " + arg_name + " value (use --" +
                                  arg_name + " <value> to set valid value).");
    }
    values.push_back(value);
  }

  if (values.empty()) {
    throw std::invalid_argument("Invalid " + arg_name +
                                " value, no valid item found.");
  }

  return values;
}

static std::string format_int_list(const std::vector<int>& values) {
  std::ostringstream oss;
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << values[i];
  }
  return oss.str();
}

inline std::string format_double(double value, int precision = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision);
  oss << value;
  return oss.str();
}

struct HostMemoryInfo {
  size_t virtual_memory;
  size_t physical_memory;
};

static void CheckDeviceTemperature(float temperature) {
  std::cout << "Device temperature: " << temperature << " C" << std::endl;
  if (temperature > kAlarmTemperatureThreshold &&
      temperature < kShutdownTemperatureThreshold) {
    std::cout << COLOR_YELLOW
              << "Device temperature beyond 80.0 C, Temperature Warning!"
              << COLOR_RESET << std::endl;
  }
  if (temperature >= kShutdownTemperatureThreshold) {
    throw std::runtime_error(
        "Device temperature beyond 100.0 C, Shutdown the demo!");
  }
}

#endif  // __UTILS_H__
