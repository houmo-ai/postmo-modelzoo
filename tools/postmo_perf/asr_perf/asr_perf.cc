/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: asr_perf.cc
 * Description:
 *   ASR Performance Testing Tool - Main application for ASR perf.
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
#include "run_asr.h"

#include "postmo_perf_entrypoints.h"

#ifdef _MSC_VER
#include <Windows.h>
#endif

static PerfDumper perf_dumper = PerfDumper();

static void ShowAsrHelp(char* argv[]) {
  std::cout << "postmo_perf asr - ASR simulated performance tests.\n\n";
  std::cout << "Release Time : " << __DATE__ << " " << __TIME__ << "\n\n";
  std::cout
      << "Usage: " << argv[0]
      << " --key value [options...]\n\n"
         "  -c, --config      FILE      use yaml file to start postmo_perf asr\n"
         "Or:\n"
         "  --encode          FILE      Encoder model file (required).\n"
         "  --prefill         FILE      Prefill model file (required).\n"
         "  --decode          FILE      Decode model file (required).\n"
         "  --chunk           NUM       Number of encoder chunks "
         "(default: 1; audio_len is derived from encoder_window).\n"
         "  --token_per_second NUM      Simulated decode tokens per second "
         "(default: 3).\n"
         "  --devices         NUM[,NUM...]      Device ids.\n"
         "  --loop            NUM       Loop test rounds (range: 1-1000000).\n"
         "  --no_warm_up                Disable warm-up.\n"
         "  --interval        NUM       Sampling interval in ms for "
         "monitoring.\n"
         "  --model_name      TEXT      Model name used in dump/log output.\n"
         "  --dump_file       FILE      Dump perf result to file (optional).\n"
         "  -h, --help                  Show this help message.\n";
}

int RunAsrPerfMain(int argc, char* argv[]) {
#ifdef _MSC_VER
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif
  try {
    PerfConfigType runtype = ParsePerfRunType(argc, argv);
    if (runtype == PerfConfigType::PERFCMD) {
      auto args = parse_args(argc, argv);
      return RunAsr(args, perf_dumper, false);
    } else if (runtype == PerfConfigType::PERFYAML) {
      return RunAsrConfig(argc, argv, perf_dumper);
    } else {
      ShowAsrHelp(argv);
      return -1;
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    ShowAsrHelp(argv);
    return 1;
  }

  return 0;
}
