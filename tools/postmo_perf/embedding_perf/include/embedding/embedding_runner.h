/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: embedding_runner.h
 * Description:
 *   Simulated Prefill embedding benchmark with optional Vision.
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

#ifndef POSTMO_PERF_EMBEDDING_RUNNER_H_
#define POSTMO_PERF_EMBEDDING_RUNNER_H_

#include <memory>
#include "embedding/embedding_settings.h"
#include "utils/perf_tracker/inference_perf_tracker.h"

namespace embedding_perf {
struct Stage {
  double prepare_ms = 0;
  double set_input_ms = 0;
  double infer_ms = 0;
  double get_output_ms = 0;
  int calls = 0;
  YAML::Node ToYaml() const;
};
struct Sample {
  int tokens = 0;
  int executed_slots = 0;
  double reset_ms = 0;
  double embedding_ms = 0;
  double prefill_ms = 0;
  double visual_ms = 0;
  double request_ms = 0;
  double execution_ms = 0;
  Stage prefill;
  Stage visual;
  YAML::Node ToYaml() const;
};
class Runner {
 public:
  explicit Runner(const Settings& settings);
  ~Runner();
  void ValidateLength(int tokens) const;
  Sample Run(int tokens);
  InferenceMetricsWithLoadTime Summary(const Sample& sample) const;
 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace embedding_perf
#endif  // POSTMO_PERF_EMBEDDING_RUNNER_H_
