/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: perf_dumper.h
 * Description:
 *   perf_dumper Header File - Defines the PerfDumper class for perf results.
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
#ifndef __PERF_DUMPER_H__
#define __PERF_DUMPER_H__

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cctype>
#include <codecvt>
#include <fstream>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "utils/device_monitor/device_monitor.h"
#include "utils/host_monitor/host_monitor.h"
#include "utils/utils.h"
#ifdef POSTMO_PERF_LLM
#include "utils/llm_utils.h"
#endif
#ifdef POSTMO_PERF_ASR
#include "asr/PerfAsr.h"
#include "asr/asr_settings.h"
#endif
#ifdef POSTMO_PERF_TTS
#include "tts/PerfTts.h"
#endif

class PerfDumper {
 public:
  PerfDumper();

  void setYamlFile(const std::string &yaml_file, bool run_yaml_perf);
  void setLogDevices(const std::vector<int> &devices);
  PerfDumper(const PerfDumper &it) = delete;
  PerfDumper &operator=(const PerfDumper &it) = delete;
  PerfDumper(PerfDumper &&it) noexcept = default;
  PerfDumper &operator=(PerfDumper &&it) noexcept = default;

#ifdef POSTMO_PERF_LLM
  void dumpPerf(const PerfSettings &perf_settings,
                const InferenceMetricsWithLoadTime &results,
                const HostMemoryInfo &host_mem_info,
                const HostMemoryInfo &max_host_mem_info,
                const std::unordered_map<int, DeviceStats> &post_init_dev_stats,
                const std::unordered_map<int, DeviceStats> &end_device_stats,
                bool embedding_only = false);

  void showPerfBrief(
      const PerfSettings &perf_settings,
      const InferenceMetricsWithLoadTime &results,
      const HostMemoryInfo &host_mem_info,
      const HostMemoryInfo &max_host_mem_info,
      const std::unordered_map<int, DeviceStats> &post_init_dev_stats,
      const std::unordered_map<int, DeviceStats> &end_device_stats);

  void writePerfBrief(
      const PerfSettings &perf_settings,
      const InferenceMetricsWithLoadTime &results,
      const HostMemoryInfo &host_mem_info,
      const HostMemoryInfo &max_host_mem_info,
      const std::unordered_map<int, DeviceStats> &post_init_dev_stats,
      const std::unordered_map<int, DeviceStats> &end_device_stats,
      std::string perf_intruduction);
#endif

#ifdef POSTMO_PERF_ASR
  void dumpAsrPerf(
      const AsrPerfSettings &perf_settings, const AsrTranscribeResult &results,
      int n_chunks, const HostMemoryInfo &host_mem_info,
      const HostMemoryInfo &max_host_mem_info,
      const std::unordered_map<int, DeviceStats> &post_init_dev_stats,
      const std::unordered_map<int, DeviceStats> &end_device_stats);
#endif

#ifdef POSTMO_PERF_TTS
  void dumpTtsPerf(
      const TtsPerfSettings &perf_settings, const TtsPerfResult &results,
      const HostMemoryInfo &host_mem_info,
      const HostMemoryInfo &max_host_mem_info,
      const std::unordered_map<int, DeviceStats> &post_init_dev_stats,
      const std::unordered_map<int, DeviceStats> &end_device_stats);

  void writeTtsPerfBrief(const TtsPerfSettings &perf_settings,
                         const TtsPerfResult &results, int loop_index);
#endif

  void generateYamlFile();

  void writeEmbeddingPerf(const YAML::Node& record);

  ~PerfDumper();

 private:
  std::string dump_file = "";
  YAML::Node root;
  bool init_yaml = true;
  std::string log_file;
};

#endif  // __PERF_DUMPER_H__
