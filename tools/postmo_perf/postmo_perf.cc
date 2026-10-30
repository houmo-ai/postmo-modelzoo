/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: postmo_perf.cc
 * Description:
 *   Unified entry point for LLM/VLM, ASR, TTS and embedding performance.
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

#include <iostream>
#include <string>
#include <vector>

#include "postmo_perf_entrypoints.h"

namespace {

void ShowHelp(const char* program) {
  std::cout << "postmo_perf - unified performance tool entrypoint\n\n"
            << "Usage:\n"
            << "  " << program << " <llm|asr|tts|embedding|reranker> [options...]\n\n"
            << "Commands:\n"
            << "  llm    Run LLM/VLM performance tests\n"
            << "  asr    Run ASR performance tests\n"
            << "  tts    Run TTS performance tests\n"
            << "  embedding  Run simulated embedding performance tests\n"
            << "  reranker   Run simulated reranker performance tests\n\n"
            << "Examples:\n"
            << "  " << program << " llm --help\n"
            << "  " << program << " asr --help\n"
            << "  " << program << " tts --help\n"
            << "  " << program << " embedding --help\n";
}

using PerfEntrypoint = int (*)(int, char**);

PerfEntrypoint ResolveEntrypoint(const std::string& command) {
  if (command == "llm") return RunLlmPerfMain;
  if (command == "asr") return RunAsrPerfMain;
  if (command == "tts") return RunTtsPerfMain;
  if (command == "embedding") return RunEmbeddingPerfMain;
  if (command == "reranker") return RunRerankerPerfMain;
  return nullptr;
}

int Dispatch(PerfEntrypoint entrypoint, const std::string& display_name,
             int argc, char* argv[]) {
  std::vector<std::string> arguments;
  arguments.reserve(static_cast<size_t>(argc - 1));
  arguments.push_back(display_name);
  for (int index = 2; index < argc; ++index) {
    arguments.emplace_back(argv[index]);
  }

  std::vector<char*> entry_argv;
  entry_argv.reserve(arguments.size() + 1);
  for (std::string& argument : arguments) {
    entry_argv.push_back(argument.data());
  }
  entry_argv.push_back(nullptr);
  return entrypoint(static_cast<int>(arguments.size()), entry_argv.data());
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc < 2) {
    ShowHelp(argv[0]);
    return 1;
  }

  const std::string command = argv[1];
  if (command == "-h" || command == "--help") {
    ShowHelp(argv[0]);
    return 0;
  }

  const PerfEntrypoint entrypoint = ResolveEntrypoint(command);
  if (entrypoint == nullptr) {
    std::cerr << "Unknown command: " << command << "\n\n";
    ShowHelp(argv[0]);
    return 1;
  }

  return Dispatch(entrypoint, std::string(argv[0]) + " " + command, argc,
                  argv);
}
