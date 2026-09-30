/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: asr_settings.h
 * Description:
 *   ASR performance CLI settings.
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
#ifndef ASR_SETTINGS_H
#define ASR_SETTINGS_H

#include <cstdint>
#include <string>
#include <vector>

typedef struct asr_perf_settings {
  struct AsrPerfCase {
    int chunk;
    int token_per_second;
  };

  std::string model_name;
  std::string encode_path;
  std::string prefill_path;
  std::string decode_path;
  std::vector<AsrPerfCase> perf_cases;
  std::vector<int> devices;
  int chunk = 1;
  float audio_len_seconds = 0.0f;
  int token_per_second = 3;
  int loop_count = 1;
  bool warm_up = true;
  uint32_t interval_ms = 500;
  int perf_case_index = 1;
  int perf_case_total = 1;
} AsrPerfSettings;

#endif  // ASR_SETTINGS_H
