/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: tts_perf.cc
 * Description:
 *   TTS Performance Testing Tool - Main application for TTS perf.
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
#include "run_tts.h"

#include "postmo_perf_entrypoints.h"

#ifdef _MSC_VER
#include <Windows.h>
#endif

static PerfDumper perf_dumper = PerfDumper();

static void ShowTtsHelp(char* argv[]) {
  std::cout << "postmo_perf tts - Qwen3-TTS streaming fixed-frame performance tests."
            << "\n\n";
  std::cout << "Release Time : " << __DATE__ << " " << __TIME__ << "\n\n";
  std::cout
      << "Usage: " << argv[0]
      << " --key value [options...]\n\n"
         "  -c, --config      FILE      use yaml file to start postmo_perf tts\n"
         "Or:\n"
         "  --text_projection FILE      TextProjection model file "
         "(required).\n"
         "  --talker_prefill FILE        Talker prefill model file "
         "(required).\n"
         "  --talker_decode FILE         Talker decode model file "
         "(required).\n"
         "  --code_predictor_prefill FILE CodePredictor prefill model file "
         "(required).\n"
         "  --code_predictor_decode FILE CodePredictor decode model file "
         "(required).\n"
         "  --stateful_decoder FILE      StatefulDecoder model file "
         "(required).\n"
         "  --embedding FILE             Talker codec embedding file "
         "(required).\n"
         "  --code_embedding FILE        CodePredictor embedding file "
         "(required).\n"
         "  --text_embedding FILE        Text token embedding file "
         "(required).\n"
         "  --tts_audio_length NUM       Requested audio length in seconds; "
         "must be finite and > 0 (required).\n"
         "  --token_per_second NUM       Simulated text tokens per second "
         "(comma-separated positive integers, default: 3).\n"
         "  --devices NUM                Single device id (default: CLI, "
         "HOUMO_VISIBLE_DEVICES, or 0).\n"
         "  --loop NUM                   Loop test rounds (default: 1).\n"
         "  --no_warm_up                 Disable warm-up.\n"
         "  --interval NUM               Monitoring interval in ms "
         "(default: 500).\n"
         "  --model_name TEXT            Model name (default: qwen3-tts).\n"
         "  --output_wav FILE            Save the final loop waveform.\n"
         "  --dump_file FILE             Dump TTS performance results to "
         "YAML.\n"
         "  -h, --help                  Show this help message.\n";
}

int RunTtsPerfMain(int argc, char* argv[]) {
#ifdef _MSC_VER
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif
  try {
    PerfConfigType runtype = ParsePerfRunType(argc, argv);
    if (runtype == PerfConfigType::PERFCMD) {
      auto args = parse_args(argc, argv);
      return RunTts(args, perf_dumper, false);
    } else if (runtype == PerfConfigType::PERFYAML) {
      return RunTtsConfig(argc, argv, perf_dumper);
    } else {
      ShowTtsHelp(argv);
      return -1;
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    ShowTtsHelp(argv);
    return 1;
  }

  return 0;
}
