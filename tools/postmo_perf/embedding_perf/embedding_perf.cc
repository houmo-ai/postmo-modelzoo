/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: embedding_perf.cc
 * Description:
 *   Embedding subcommand orchestration and reporting.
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

#include "embedding/embedding_runner.h"
#include "postmo_perf_entrypoints.h"
#include "utils/perf_dumper/perf_dumper.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#ifdef _MSC_VER
#include <Windows.h>
#endif

namespace embedding_perf {
namespace {
Arguments ParseArguments(int argc, char* argv[]) {
  Arguments args;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option.size() <= 2 || option.substr(0, 2) != "--") {
      throw std::invalid_argument("Expected --key value, got: " + option);
    }
    const std::string key = option.substr(2);
    std::string value;
    if (key != "no_warm_up" && key != "LazyMode") {
      if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0) {
        throw std::invalid_argument("Missing value for " + option);
      }
      value = argv[++i];
    }
    if (!args.emplace(key, value).second) {
      throw std::invalid_argument("Duplicate option: " + option);
    }
  }
  return args;
}
void AddStage(Stage& average, const Stage& value, int loops) {
  average.prepare_ms += value.prepare_ms / loops;
  average.set_input_ms += value.set_input_ms / loops;
  average.infer_ms += value.infer_ms / loops;
  average.get_output_ms += value.get_output_ms / loops;
  average.calls = value.calls;
}
void AddSample(Sample& average, const Sample& value, int loops) {
  average.tokens = value.tokens;
  average.executed_slots = value.executed_slots;
  average.reset_ms += value.reset_ms / loops;
  average.embedding_ms += value.embedding_ms / loops;
  average.prefill_ms += value.prefill_ms / loops;
  average.visual_ms += value.visual_ms / loops;
  average.request_ms += value.request_ms / loops;
  average.execution_ms += value.execution_ms / loops;
  AddStage(average.prefill, value.prefill, loops);
  AddStage(average.visual, value.visual, loops);
}
PerfSettings ReportSettings(const Settings& settings, int tokens, size_t index) {
  PerfSettings result{};
  result.model_name = settings.model_name;
  result.prefill_path = settings.prefill;
  result.embedding_path = settings.embedding;
  result.visual_path = settings.visual;
  result.devices = {settings.device};
  result.input_tokens_len = tokens;
  result.batch_size = 1;
  result.loop_count = settings.loops;
  result.warm_up = settings.warmup;
  result.warm_up_input = settings.warmup ? tokens : 0;
  result.LazyMode = settings.lazy;
  result.interval_ms = settings.interval_ms;
  result.perf_case_index = static_cast<int>(index + 1);
  result.perf_case_total = static_cast<int>(settings.inputs.size());
  return result;
}
void ShowSample(const Sample& sample, const std::string& label) {
  std::cout << "embedding input=" << sample.tokens
      << ' ' << label << ": simulated_request=" << sample.request_ms
      << " ms, execution=" << sample.execution_ms
      << " ms, reset=" << sample.reset_ms << " ms, vision=" << sample.visual_ms
      << " ms, prefill=" << sample.prefill_ms << " ms, prefill_infer="
      << sample.prefill.infer_ms << " ms, calls=" << sample.prefill.calls
      << ", requests/s=" << (sample.request_ms > 0 ? 1000.0 / sample.request_ms : 0)
      << ", execution_requests/s=" << (sample.execution_ms > 0 ? 1000.0 / sample.execution_ms : 0)
      << '\n';
}
void RunSettings(const Settings& settings, PerfDumper& dumper, bool config) {
  const std::vector<int> devices{settings.device};
  dumper.setLogDevices(devices);
  if (!settings.dump_file.empty()) dumper.setYamlFile(settings.dump_file, config);
  DeviceMonitor monitor(devices, settings.interval_ms);
  monitor.start();
#if defined(__linux__)
  HostMonitor host(settings.interval_ms);
  host.start();
#endif
  Runner runner(settings);
  const auto post_init_stats = monitor.getDeviceStats();
  monitor.onInitFinished();
  HostMemoryInfo host_memory{}, max_host_memory{};
#if defined(__linux__)
  host_memory = host.getCurrentMemoryInfo();
#endif
  for (size_t case_index = 0; case_index < settings.inputs.size(); ++case_index) {
    const int tokens = settings.inputs[case_index];
    const auto report_settings = ReportSettings(settings, tokens, case_index);
    if (settings.warmup) {
      CheckDeviceTemperature(monitor.getCurrentTemperature());
      const auto warmup = runner.Run(tokens);
      ShowSample(warmup, "Warmup (excluded)");
    }
    Sample average;
    for (int loop = 0; loop < settings.loops; ++loop) {
      CheckDeviceTemperature(monitor.getCurrentTemperature());
      const auto sample = runner.Run(tokens);
      AddSample(average, sample, settings.loops);
      auto node = sample.ToYaml();
      node["loop_index"] = loop + 1;
      YAML::Node loop_record;
      loop_record["Case"] = report_settings.perf_case_index;
      loop_record["Prefill"] = settings.prefill;
      loop_record["Loop"] = node;
      dumper.writeEmbeddingPerf(loop_record);
      ShowSample(sample, "Loop " + std::to_string(loop + 1));
    }
    YAML::Node average_log;
    average_log["Case"] = report_settings.perf_case_index;
    average_log["Prefill"] = settings.prefill;
    average_log["Average"] = average.ToYaml();
    dumper.writeEmbeddingPerf(average_log);
    const auto end_stats = monitor.getDeviceStats();
#if defined(__linux__)
    max_host_memory = host.getMaxMemoryInfo();
#endif
    dumper.dumpPerf(report_settings, runner.Summary(average), host_memory,
                    max_host_memory, post_init_stats, end_stats, true);
    ShowSample(average, "Average");
  }
  monitor.stop();
#if defined(__linux__)
  host.stop();
#endif
}
}  // namespace
}  // namespace embedding_perf

int RunEmbeddingPerfMain(int argc, char* argv[]) {
#ifdef _MSC_VER
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif
  using namespace embedding_perf;
  if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
    ShowHelp(argv[0]);
    return 0;
  }
  try {
    if (argc < 2) throw std::invalid_argument("Embedding workload is required");
    const char* target = std::getenv("HOUMO_TARGET");
    if (!target || std::string(target) != "xh2") {
      throw std::invalid_argument("embedding requires HOUMO_TARGET=xh2");
    }
    const bool config = argc == 3 &&
        (std::string(argv[1]) == "--config" || std::string(argv[1]) == "-c");
    const auto settings = config ? ReadConfig(argv[2]) :
        std::vector<Settings>{ParseSettings(ParseArguments(argc, argv))};
    PerfDumper dumper;
    // Validate every stream before loading models. Preserve all streams in each file.
    for (const auto& setting : settings) {
      RunSettings(setting, dumper, config);
    }
    dumper.generateYamlFile();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Embedding error: " << error.what() << '\n';
    return 1;
  }
}
