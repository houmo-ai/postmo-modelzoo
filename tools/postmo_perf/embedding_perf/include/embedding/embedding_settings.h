/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: embedding_settings.h
 * Description:
 *   Embedding performance workload settings.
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

#ifndef POSTMO_PERF_EMBEDDING_SETTINGS_H_
#define POSTMO_PERF_EMBEDDING_SETTINGS_H_

#include <string>
#include <unordered_map>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace embedding_perf {
struct Settings {
  std::string model_name;
  std::string prefill;
  std::string embedding;
  std::string visual;
  std::string dump_file;
  std::vector<int> inputs;
  int device = 0;
  int loops = 1;
  int interval_ms = 500;
  bool warmup = true;
  bool lazy = false;
};
using Arguments = std::unordered_map<std::string, std::string>;
Settings ParseSettings(const Arguments& args);
std::vector<Settings> ReadConfig(const std::string& path);
void ShowHelp(const char* program);
}  // namespace embedding_perf
#endif  // POSTMO_PERF_EMBEDDING_SETTINGS_H_
