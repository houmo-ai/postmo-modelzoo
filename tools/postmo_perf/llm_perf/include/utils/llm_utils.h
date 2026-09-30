/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: llm_utils.h
 * Description:
 *   LLM/VLM performance helper types and CLI usage.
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
#ifndef __LLM_UTILS_H__
#define __LLM_UTILS_H__

#include <chrono>
#include <cstdint>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "half/half.hpp"
#include "utils/perf_tracker/inference_perf_tracker.h"
#include "utils/utils.h"

using float16 = half_float::half;

static void ShowLlmHelp(char* argv[]) {
  std::cout << "postmo_perf llm - A tool for LLM and VLM performance tests with "
               "flexible configuration options.\n\n";
  std::cout << "Release Time : " << __DATE__ << " " << __TIME__ << "\n\n";
  std::cout
      << "Usage: " << argv[0]
      << " --key value [options...]\n\n"
         "LLM/VLM Options:\n"
         "  -c, --config      FILE      use yaml file to start postmo_perf llm, "
         "cat template perf_config.yaml for more message\n"
         "Or:\n"
         "  --prefill         FILE      Prefill model file (required).\n"
         "  --decode          FILE      Decode model file (required).\n"
         "  --visual          FILE      Visual model file (optional, only "
         "for VLM).\n"
         "  --embedding       FILE      Embedding weight file (.bin, "
         "required).\n"
         "  --input           NUM[,NUM...] Number of input tokens, supports "
         "comma-separated groups (range: 1-max_context_length).\n"
         "  --output          NUM[,NUM...] Number of tokens to generate, "
         "supports comma-separated groups and must match input group count "
         "(range: 1-(max_context_length-input)).\n"
         "  --model_name      TEXT      Model name used in dump/log output "
         "(optional, command-line only).\n"
         "  --devices         NUM[,NUM...]      Device ids for init "
         "dev_manager .\n"
         "  --loop            NUM       Loop test rounds (range: 1-1000000).\n"
         "  --batch           NUM       Batch size (range: 1-batch_num, only "
         "xh2 "
         "supported for multi-batch).\n"
         "  --no_warm_up                Disable warm-up (flag, no value "
         "required).\n"
         "  --warm_up_input   NUM       set warm_up input tokens when "
         "warm_up enabled(optional, if not set, default is equal to input).\n"
         "  --warm_up_output  NUM       set warm_up decode times when "
         "warm_up enabled(optional, if not set, default is equal to output).\n"
         "  --LazyMode                  Enable lazy mode (flag, no value "
         "required).\n"
         "  --interval        NUM       Sampling interval in milliseconds for "
         "device/host monitoring (range: 100-60000).\n"
         "  --skip_perf                 skip prefill and decode performance "
         "test\n"
         "  --dump_file       FILE      Dump perf result to file (optional).\n"
         "  -h, --help                  Show this help message.\n\n"
         "Use postmo_perf asr or postmo_perf tts for ASR/TTS tests.\n\n"
         "Examples:\n"
         "  "
      << argv[0]
      << " --prefill prefill.hmm --decode decode.hmm --embedding embed.bin "
         "--input 256 --output 100\n"
         "  "
      << argv[0] << " -c perf_config.yaml\n";
}

struct PerfInfos {
  uint32_t input_tokens;
  uint32_t stop_tokens;
  uint32_t decode_count;
};

static std::vector<int> generateRandomVector(int len, const int max_value) {
  std::vector<int> result;
  if (len <= 0) {
    return result;
  }

  unsigned seed = std::chrono::system_clock::now().time_since_epoch().count();
  std::mt19937 generator(seed);
  std::uniform_int_distribution<int> distribution(0, max_value - 1);
  result.reserve(len);
  for (int i = 0; i < len; ++i) {
    result.push_back(distribution(generator));
  }
  return result;
}

template <typename T>
static int eigen_argmax(const T* ptr, std::size_t n) {
  using Eigen::Tensor;
  using Eigen::TensorMap;
  TensorMap<Tensor<const T, 1>> tm(static_cast<const T*>(ptr), n);
  Eigen::Tensor<Eigen::Index, 0> t = tm.argmax();
  Eigen::Index idx = t(0);
  return static_cast<int>(idx);
}

class HmllmInferBase {
 public:
  HmllmInferBase() = default;
  virtual ~HmllmInferBase() = default;
  virtual void perf_llm(const uint32_t input_tokens_len,
                        const uint32_t stop_tokens_len) = 0;
  virtual std::shared_ptr<InferencePerformanceTracker> get_perf_tracker() = 0;
};

typedef struct perf_settings {
  struct PerfCase {
    int input_tokens_len;
    int stop_tokens_len;
  };

  std::string model_name;
  std::string prefill_path;
  std::string decode_path;
  std::string visual_path;
  std::string embedding_path;
  std::vector<PerfCase> perf_cases;
  int input_tokens_len;
  int stop_tokens_len;
  std::vector<int> devices;
  int batch_size;
  int loop_count;
  bool warm_up;
  uint32_t warm_up_input;
  uint32_t warm_up_output;
  bool LazyMode;
  bool skip_perf;
  uint32_t interval_ms;
  int perf_case_index = 1;
  int perf_case_total = 1;
} PerfSettings;

struct DeviceCtcInfo {
  int dev_id;
  int group_id;
  int chip_id;
};

#endif  // __LLM_UTILS_H__
