/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: embedding_settings.cc
 * Description:
 *   Strict CLI and YAML parsing for simulated embedding workloads.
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

#include "embedding/embedding_settings.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace embedding_perf {
namespace {
int Integer(const std::string& text, int minimum, const std::string& key) {
  size_t used = 0;
  long long value = 0;
  try {
    value = std::stoll(text, &used);
  } catch (const std::exception&) {
    throw std::invalid_argument(key + " must be an integer");
  }
  if (used != text.size() || value < minimum ||
      value > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Invalid " + key + ": " + text);
  }
  return static_cast<int>(value);
}
std::vector<int> Integers(const std::string& text, int minimum,
                          const std::string& key) {
  if (text.empty() || text.back() == ',') {
    throw std::invalid_argument("Empty value in " + key);
  }
  std::vector<int> result;
  std::istringstream stream(text);
  std::string value;
  while (std::getline(stream, value, ',')) {
    result.push_back(Integer(value, minimum, key));
  }
  return result;
}
std::string Required(const Arguments& args, const std::string& key) {
  const auto it = args.find(key);
  if (it == args.end() || it->second.empty()) {
    throw std::invalid_argument("Missing --" + key);
  }
  return it->second;
}
std::string Artifact(const Arguments& args, const std::string& key,
                     const std::string& extension) {
  const std::string value = Required(args, key);
  const auto path = std::filesystem::u8path(value);
  if (!std::filesystem::is_regular_file(path) || path.extension() != extension) {
    throw std::invalid_argument(key + " must be an existing " + extension +
                                " file: " + value);
  }
  return value;
}
bool Flag(const Arguments& args, const std::string& key) {
  const auto it = args.find(key);
  if (it == args.end()) return false;
  if (it->second.empty() || it->second == "true") return true;
  if (it->second == "false") return false;
  throw std::invalid_argument(key + " must be a flag or YAML boolean");
}
std::string YamlValue(const YAML::Node& value, const std::string& key) {
  if (value.IsScalar()) return value.as<std::string>();
  if (value.IsNull() && (key == "no_warm_up" || key == "LazyMode")) return "";
  if (value.IsSequence() && (key == "input" || key == "devices")) {
    std::string text;
    for (const auto& item : value) {
      if (!item.IsScalar()) {
        throw std::invalid_argument("Invalid YAML item in " + key);
      }
      const auto scalar = item.as<std::string>();
      if (scalar.empty()) {
        throw std::invalid_argument("Empty YAML item in " + key);
      }
      if (!text.empty()) text += ',';
      text += scalar;
    }
    return text;
  }
  throw std::invalid_argument("Invalid YAML value for " + key);
}
}  // namespace

Settings ParseSettings(const Arguments& args) {
  const std::set<std::string> allowed = {
      "prefill", "embedding", "visual", "input", "devices",
      "model_name", "ModelName",
      "loop", "interval", "batch", "no_warm_up", "LazyMode", "dump_file"};
  for (const auto& item : args) {
    if (!allowed.count(item.first)) {
      throw std::invalid_argument("Unsupported embedding option: " + item.first);
    }
  }
  Settings settings;
  settings.prefill = Artifact(args, "prefill", ".hmm");
  if (args.count("model_name")) {
    settings.model_name = Required(args, "model_name");
  } else if (args.count("ModelName")) {
    settings.model_name = Required(args, "ModelName");
  } else {
    settings.model_name =
        std::filesystem::u8path(settings.prefill).stem().u8string();
  }
  settings.embedding = Artifact(args, "embedding", ".bin");
  const auto bytes = std::filesystem::file_size(std::filesystem::u8path(settings.embedding));
  if (!bytes || bytes % 2 || bytes > std::numeric_limits<uint32_t>::max()) {
    throw std::invalid_argument("embedding must be a nonempty raw FP16 table smaller than 4 GiB");
  }
  if (args.count("visual")) settings.visual = Artifact(args, "visual", ".hmm");
  settings.inputs = Integers(Required(args, "input"), 1, "input");
  std::string devices = "0";
  const char* visible = std::getenv("HOUMO_VISIBLE_DEVICES");
  if (visible && *visible) devices = visible;
  if (args.count("devices")) devices = args.at("devices");
  const auto selected = Integers(devices, 0, "devices");
  if (selected.size() != 1) {
    throw std::invalid_argument("embedding currently requires exactly one device");
  }
  settings.device = selected.front();
  if (args.count("batch") && Integer(args.at("batch"), 1, "batch") != 1) {
    throw std::invalid_argument("embedding currently requires batch=1");
  }
  if (args.count("loop")) settings.loops = Integer(args.at("loop"), 1, "loop");
  if (args.count("interval")) {
    settings.interval_ms = Integer(args.at("interval"), 1, "interval");
    if (settings.interval_ms < 300 || settings.interval_ms > 60000) {
      throw std::invalid_argument("interval must be between 300 and 60000 ms");
    }
  }
  settings.warmup = !Flag(args, "no_warm_up");
  settings.lazy = Flag(args, "LazyMode");
  if (args.count("dump_file")) settings.dump_file = Required(args, "dump_file");
  return settings;
}

std::vector<Settings> ReadConfig(const std::string& path) {
  const YAML::Node root = YAML::LoadFile(path);
  if (!root.IsMap()) throw std::invalid_argument("Config must be a YAML map");
  for (const auto& item : root) {
    const std::string key = item.first.as<std::string>();
    if (key != "Streams" && key != "dump_file") {
      throw std::invalid_argument("Unsupported embedding config key: " + key);
    }
  }
  const auto streams = root["Streams"];
  if (!streams.IsSequence() || streams.size() == 0) {
    throw std::invalid_argument("Config requires a nonempty Streams sequence");
  }
  std::vector<Settings> settings;
  for (const auto& stream : streams) {
    if (!stream.IsMap()) throw std::invalid_argument("Each stream must be a map");
    Arguments args;
    for (const auto& item : stream) {
      const auto key = item.first.as<std::string>();
      if (!args.emplace(key, YamlValue(item.second, key)).second) {
        throw std::invalid_argument("Duplicate embedding key: " + key);
      }
    }
    if (root["dump_file"]) {
      if (args.count("dump_file")) {
        throw std::invalid_argument("Set dump_file at root or stream, not both");
      }
      args["dump_file"] = root["dump_file"].as<std::string>();
    }
    settings.push_back(ParseSettings(args));
  }
  for (const auto& stream : settings) {
    if (stream.dump_file != settings.front().dump_file) {
      throw std::invalid_argument("All streams must use the same dump_file");
    }
  }
  return settings;
}

void ShowHelp(const char* program) {
  std::cout << "Usage: " << program << " --config FILE\n"
      << "   or: " << program << " --prefill FILE.hmm"
      << " --embedding FILE.bin --input N[,N...] [options]\n\n"
      << "  --model_name TEXT   Report name (default: Prefill filename stem)\n"
      << "  --visual FILE.hmm   Optional fixed-gear Vision, once per request\n"
      << "  --devices ID        One device: CLI > HOUMO_VISIBLE_DEVICES > 0\n"
      << "  --loop N            Formal loops per input case (default 1)\n"
      << "  --batch 1           Only batch 1 is supported\n"
      << "  --no_warm_up        Disable one warmup per input case\n"
      << "  --LazyMode          Enable host lazy loading\n"
      << "  --interval MS       Monitor interval 300..60000 (default 500)\n"
      << "  --dump_file FILE    YAML average results for each input case\n"
      << "  -h, --help          Show help\n\n"
      << "Simulated inputs, seed 42. input is total valid Prefill tokens.\n"
      << "Vision and Prefill use independent synthetic inputs. No tokenizer,\n"
      << "image processing, visual scatter, pooling or normalization.\n";
}
}  // namespace embedding_perf
