/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: reranker_runner.cc
 * Description:
 *   Shared simulated Prefill and fixed-gear Vision execution.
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

#include "reranker/reranker_runner.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <stdexcept>
#include <utility>
#include "utils/HmEmbedding.h"
#include "utils/tcim_runtime_utils.h"

namespace reranker_perf {
namespace {
using Clock = std::chrono::steady_clock;
double Elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
template <typename Function>
void Timed(double& duration, Function function) {
  const auto start = Clock::now();
  function();
  duration += Elapsed(start);
}
bool Starts(const std::string& value, const std::string& prefix) {
  return value.rfind(prefix, 0) == 0;
}
bool IsKv(const std::string& name) {
  static const std::regex pattern(R"(^model_layers_\d+_self_attn_[kv]cache_input$)");
  return std::regex_match(name, pattern);
}
bool IsState(const std::string& name) {
  return Starts(name, "past_conv_cache_") || Starts(name, "past_recurrent_state_");
}
bool IsPosition(const std::string& name) {
  return name == "position_ids" || name == "time_position_ids" ||
         name == "height_position_ids" || name == "hight_position_ids" ||
         name == "width_position_ids";
}
size_t Elements(const tcim::TensorInfo& info) {
  size_t elements = 1;
  for (const auto dim : info.Shape()) {
    if (dim <= 0 || static_cast<uint64_t>(dim) >
        std::numeric_limits<size_t>::max() / elements) {
      throw std::invalid_argument("Only positive static tensor shapes are supported");
    }
    elements *= static_cast<size_t>(dim);
  }
  return elements;
}
template <typename T>
void FillTyped(tcim::Tensor& tensor, const std::function<double(size_t)>& value) {
  auto* data = static_cast<T*>(tensor.Buffer().Data());
  for (size_t i = 0; i < Elements(tensor.Info()); ++i) {
    data[i] = static_cast<T>(value(i));
  }
}
void Fill(tcim::Tensor& tensor, const std::function<double(size_t)>& value) {
  switch (tensor.Info().DataType()) {
    case tcim::DataType::FLOAT16: FillTyped<float16>(tensor, value); break;
    case tcim::DataType::FLOAT32: FillTyped<float>(tensor, value); break;
    case tcim::DataType::INT32: FillTyped<int32_t>(tensor, value); break;
    default: throw std::invalid_argument("Synthetic inputs require FLOAT16/FLOAT32/INT32");
  }
}
void CheckLength(int tokens, int context, int chunk) {
  if (tokens < 1 || tokens > context ||
      static_cast<int64_t>((tokens - 1) / chunk + 1) * chunk >
          context) {
    throw std::invalid_argument("input must be positive and padded input must fit graph context capacity " +
                                std::to_string(context));
  }
}
struct LoadedGraph {
  // Keep managers alive until the module and all its tensors are destroyed.
  tcim::DevManager devices;
  tcim::Module::WeightManager weights;
  tcim::Module module;
  std::map<std::string, tcim::Tensor> inputs;
  std::set<std::string> outputs;
  double load_ms = 0;

  LoadedGraph(const std::string& path, int device, bool lazy)
      : devices(tcim::DevManager::Create(std::vector<int>{device})),
        weights(tcim::Module::WeightManager::CreateWeightManager(devices)) {
    tcim::Module::Option option(weights);
    option.EnableHostLazyLoading(lazy);
    option.EnableIOLazyMode(true);
    Timed(load_ms, [&] { CHECK_TCIM_RET_STATUS(module.LoadModel(path, option)); });
    for (int i = 0; i < module.GetOutputNum(); ++i) {
      outputs.insert(module.GetOutputName(i));
    }
    if (outputs.empty()) throw std::invalid_argument("Model must have an output");
  }
  void AddHostInput(const std::string& name) {
    const auto info = module.GetInputInfo(name).AsContiguous();
    Elements(info);
    auto tensor = tcim::Tensor::CreateHostTensor(info);
    std::memset(tensor.Buffer().Data(), 0, tensor.MemSize());
    inputs.emplace(name, std::move(tensor));
  }
  void SetHostInputs() {
    for (const auto& input : inputs) {
      CHECK_TCIM_RET_STATUS(module.SetInput(input.first, input.second));
    }
  }
  void Infer() {
    CHECK_TCIM_RET_STATUS(module.Run());
    CHECK_TCIM_RET_STATUS(module.Sync());
  }
  void Fetch(const std::string& name) {
    auto tensor = module.GetDevOutput(name).ToHost(true);
    if (tensor.MemSize() == 0) throw std::runtime_error("Empty model output: " + name);
  }

};
struct State {
  std::string input;
  std::string output;
  tcim::Tensor buffers[2];
  tcim::Tensor zeros;
  int direction = 0;
};
}  // namespace

class Runner::Impl {
 public:
  LoadedGraph prefill;
  std::unique_ptr<LoadedGraph> visual;
  std::unique_ptr<HmEmbedding> embedding;
  std::map<std::string, tcim::Tensor> cache_zeros;
  std::vector<State> states;
  std::string data_name;
  std::string output_name;
  int chunk = 0;
  int hidden = 0;
  int context = 0;
  double embedding_load_ms = 0;

  explicit Impl(const Settings& value)
      : prefill(value.prefill, value.device, value.lazy) {
    InitPrefill();
    // Metadata-dependent validation precedes embedding and optional Vision loads.
    for (const int tokens : value.inputs) CheckLength(tokens, context, chunk);
    const auto bytes = std::filesystem::file_size(std::filesystem::u8path(value.embedding));
    const uint64_t row_bytes = static_cast<uint64_t>(hidden) * sizeof(float16);
    if (!bytes || bytes % row_bytes || bytes > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("embedding must be a raw FP16 table with complete rows, <4GiB");
    }
    Timed(embedding_load_ms, [&] {
      embedding = std::make_unique<HmEmbedding>(value.embedding, hidden, chunk);
    });
    if (!value.visual.empty()) {
      visual = std::make_unique<LoadedGraph>(value.visual, value.device, value.lazy);
      InitVisual();
    }
  }

  void InitState(const std::string& name) {
    std::string output = name;
    if (Starts(name, "past_conv_cache_")) {
      output.replace(0, std::string("past_conv_cache_").size(), "conv_cache_out_");
    } else {
      output.replace(0, std::string("past_recurrent_state_").size(), "recurrent_state_out_");
    }
    prefill.AddHostInput(name);
    auto zeros = prefill.inputs.at(name);
    prefill.inputs.erase(name);
    if (!prefill.outputs.count(output)) {
      if (Starts(name, "past_conv_cache_")) {
        throw std::invalid_argument("Missing state output: " + output);
      }
      // Some compiled Prefill graphs update recurrent state internally.
      cache_zeros.emplace(name, zeros);
      return;
    }
    const auto in = prefill.module.GetInputInfo(name);
    const auto out = prefill.module.GetOutputInfo(output);
    if (!(in == out)) {
      throw std::invalid_argument("State input/output mismatch: " + name);
    }
    auto first = prefill.module.GetDevInput(name);
    auto second = first.Clone(false);
    states.push_back({name, output, {first, second}, zeros, 0});
  }

  void InitPrefill() {
    std::set<std::string> names;
    for (int i = 0; i < prefill.module.GetInputNum(); ++i) {
      names.insert(prefill.module.GetInputName(i));
    }
    if (!names.count("input_1") || !names.count("valid_length") ||
        !names.count("current_length")) {
      throw std::invalid_argument("Prefill requires input_1, valid_length and current_length");
    }
    data_name = "input_1";
    const auto info = prefill.module.GetInputInfo(data_name);
    const auto& shape = info.Shape();
    if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 ||
        shape[1] > std::numeric_limits<int>::max() ||
        shape[2] > std::numeric_limits<int>::max() ||
        info.DataType() != tcim::DataType::FLOAT16) {
      throw std::invalid_argument("input_1 must be static FP16 [1, prefill_length, hidden]");
    }
    chunk = static_cast<int>(shape[1]);
    hidden = static_cast<int>(shape[2]);
    if (static_cast<int64_t>(chunk) * hidden > std::numeric_limits<int>::max()) {
      throw std::invalid_argument("Prefill embedding scratch exceeds supported element count");
    }
    for (const auto& name : names) {
      const auto input_info = prefill.module.GetInputInfo(name);
      if (IsKv(name)) {
        const auto& cache_shape = input_info.Shape();
        if (cache_shape.size() != 4 || cache_shape[0] != 1 || cache_shape[2] <= 0 ||
            cache_shape[2] > std::numeric_limits<int>::max()) {
          throw std::invalid_argument("Unsupported KV cache shape: " + name);
        }
        const int capacity = static_cast<int>(cache_shape[2]);
        context = context == 0 ? capacity : std::min(context, capacity);
        prefill.AddHostInput(name);
        cache_zeros.emplace(name, prefill.inputs.at(name));
        prefill.inputs.erase(name);
      } else if (IsState(name)) {
        InitState(name);
      } else {
        const bool deepstack = Starts(name, "deepstack_image_embed_");
        if (name != data_name && name != "valid_length" && name != "current_length" &&
            !IsPosition(name) && name != "linear_attn_mask" && !deepstack) {
          throw std::invalid_argument("Unsupported Prefill input: " + name);
        }
        prefill.AddHostInput(name);
        auto& tensor = prefill.inputs.at(name);
        Fill(tensor, [](size_t) { return 0.0; });
        const auto count = Elements(tensor.Info());
        if ((name == "valid_length" || name == "current_length") &&
            (count != 1 || input_info.DataType() != tcim::DataType::INT32)) {
          throw std::invalid_argument("Length inputs must be INT32 scalars");
        }
        if (IsPosition(name) && count != static_cast<size_t>(chunk)) {
          throw std::invalid_argument("Position input must contain prefill_length elements: " + name);
        }
        if (name == "linear_attn_mask" && count != static_cast<size_t>(chunk)) {
          throw std::invalid_argument("linear_attn_mask must contain prefill_length elements");
        }
        if (deepstack && input_info.Shape() != shape) {
          throw std::invalid_argument("DeepStack shape must match input_1");
        }
      }
    }
    if (!context) throw std::invalid_argument("Cannot derive context capacity from KV inputs");
    const bool has_position_axis = names.count("time_position_ids") ||
        names.count("height_position_ids") || names.count("hight_position_ids") ||
        names.count("width_position_ids");
    if (has_position_axis && (!names.count("time_position_ids") ||
        (!names.count("height_position_ids") && !names.count("hight_position_ids")) ||
        !names.count("width_position_ids"))) {
      throw std::invalid_argument("Three-axis position inputs must include all three axes");
    }
    output_name = prefill.outputs.count("score_logits") ? "score_logits" :
                  (prefill.outputs.count("logits") ? "logits" : prefill.module.GetOutputName(0));
    const auto output_info = prefill.module.GetOutputInfo(output_name);
    const auto output_shape = output_info.Shape();
    if (output_shape.size() != 3 || output_shape[0] != 1 || output_shape[1] != 1 ||
        output_shape[2] < 1 ||
        (output_info.DataType() != tcim::DataType::FLOAT16 &&
         output_info.DataType() != tcim::DataType::FLOAT32)) {
      throw std::invalid_argument("Reranker requires a floating score/logits output [1,1,C]");
    }
  }

  void InitVisual() {
    const std::set<std::string> allowed = {"pixel_values", "position_ids",
        "position_weights", "rotary_position_ids", "attention_mask"};
    for (int i = 0; i < visual->module.GetInputNum(); ++i) {
      const auto name = visual->module.GetInputName(i);
      if (!allowed.count(name)) throw std::invalid_argument("Unsupported Vision input: " + name);
      visual->AddHostInput(name);
      auto& tensor = visual->inputs.at(name);
      if (name == "pixel_values") {
        Fill(tensor, [](size_t index) { return (static_cast<int>(index % 31) - 15) / 32.0; });
      } else if (name == "position_weights") {
        Fill(tensor, [](size_t) { return 0.25; });
      } else {
        // Safe repeated position zero; additive mask zero means full capacity is valid.
        Fill(tensor, [](size_t) { return 0.0; });
      }
    }
    if (!visual->inputs.count("pixel_values")) {
      throw std::invalid_argument("Vision requires pixel_values");
    }
  }

  void Reset() {
    for (const auto& input : cache_zeros) {
      CHECK_TCIM_RET_STATUS(prefill.module.SetInput(input.first, input.second));
    }
    for (auto& state : states) {
      state.direction = 0;
      for (auto& buffer : state.buffers) CHECK_TCIM_RET_STATUS(state.zeros.CopyTo(buffer));
    }
  }
  void BindStates() {
    for (auto& state : states) {
      CHECK_TCIM_RET_STATUS(prefill.module.SetDevInput(state.input, state.buffers[state.direction]));
      CHECK_TCIM_RET_STATUS(prefill.module.SetDevOutput(state.output, state.buffers[1 - state.direction]));
    }
  }
  void Prepare(int past, int current, const std::vector<int>& ids, Sample& result) {
    Timed(result.embedding_ms, [&] {
      const auto* data = embedding->EmbeddingTokens(ids);
      auto& tensor = prefill.inputs.at(data_name);
      std::memset(tensor.Buffer().Data(), 0, tensor.MemSize());
      // A one-token lookup returns a row pointer, not a padded chunk.
      std::memcpy(tensor.Buffer().Data(), data,
                  static_cast<size_t>(current) * hidden * sizeof(float16));
    });
    Timed(result.prefill.prepare_ms, [&] {
      for (auto& input : prefill.inputs) {
        const auto& name = input.first;
        if (name == "valid_length") {
          Fill(input.second, [=](size_t) { return static_cast<double>(past); });
        } else if (name == "current_length") {
          Fill(input.second, [=](size_t) { return static_cast<double>(current); });
        } else if (IsPosition(name)) {
          Fill(input.second, [=](size_t i) { return static_cast<double>(past + std::min<int>(i, current - 1)); });
        } else if (name == "linear_attn_mask") {
          Fill(input.second, [=](size_t i) { return i < static_cast<size_t>(current) ? 1.0 : 0.0; });
        }
      }
    });
  }

  Sample Run(int tokens) {
    Sample result;
    result.tokens = tokens;
    result.executed_slots = ((tokens - 1) / chunk + 1) * chunk;
    // Recreate the same token sequence for every loop and warmup, outside timing.
    std::mt19937 rng(42);
    std::vector<int> ids(tokens);
    for (auto& id : ids) id = static_cast<int>(rng() % embedding->get_vocab_size());
    const auto request_start = Clock::now();
    Timed(result.reset_ms, [&] { Reset(); });
    const auto execution_start = Clock::now();
    if (visual) {
      const auto start = Clock::now();
      Timed(result.visual.set_input_ms, [&] { visual->SetHostInputs(); });
      Timed(result.visual.infer_ms, [&] { visual->Infer(); });
      Timed(result.visual.get_output_ms, [&] {
        for (const auto& name : visual->outputs) visual->Fetch(name);
      });
      result.visual.calls = 1;
      result.visual_ms = Elapsed(start);
    }
    const auto start = Clock::now();
    for (int past = 0; past < tokens;) {
      const int current = std::min(chunk, tokens - past);
      const std::vector<int> part(ids.begin() + past, ids.begin() + past + current);
      Prepare(past, current, part, result);
      Timed(result.prefill.set_input_ms, [&] {
        BindStates();
        prefill.SetHostInputs();
      });
      Timed(result.prefill.infer_ms, [&] { prefill.Infer(); });
      // Commit direction only after both Run and Sync succeed.
      for (auto& state : states) state.direction = 1 - state.direction;
      if (past + current == tokens) {
        Timed(result.prefill.get_output_ms, [&] { prefill.Fetch(output_name); });
      }
      ++result.prefill.calls;
      past += current;
    }
    result.prefill_ms = Elapsed(start);
    result.execution_ms = Elapsed(execution_start);
    result.request_ms = Elapsed(request_start);
    return result;
  }
};

Runner::Runner(const Settings& settings) : impl_(std::make_unique<Impl>(settings)) {
  for (const int tokens : settings.inputs) ValidateLength(tokens);
}
Runner::~Runner() = default;
void Runner::ValidateLength(int tokens) const {
  CheckLength(tokens, impl_->context, impl_->chunk);
}
Sample Runner::Run(int tokens) {
  ValidateLength(tokens);
  return impl_->Run(tokens);
}
InferenceMetricsWithLoadTime Runner::Summary(const Sample& sample) const {
  InferenceMetricsWithLoadTime result{};
  result.prefill_load_time = impl_->prefill.load_ms;
  result.vision_load_time = impl_->visual ? impl_->visual->load_ms : 0;
  for (int index = 0; index < impl_->prefill.module.GetInputNum(); ++index) {
    const auto name = impl_->prefill.module.GetInputName(index);
    if (IsKv(name) || IsState(name)) {
      result.kvcache_mem += impl_->prefill.module.GetInputInfo(name).MemSize();
    }
  }
  result.kvcache_mem /= 1024.0 * 1024.0;
  auto& metrics = result.metrics;
  metrics.batch_size = 1;
  metrics.input_seq_length = sample.tokens;
  metrics.num_images = sample.visual.calls;
  // LLM uses seconds for e2e_latency. Report model execution, excluding reset.
  metrics.e2e_time = sample.execution_ms / 1000.0;
  auto& prefill = metrics.prefill_perf_infos;
  prefill.total_time = sample.prefill_ms;
  prefill.embedding_time = sample.embedding_ms;
  prefill.setinput_time = sample.prefill.set_input_ms;
  prefill.infer_time = sample.prefill.infer_ms;
  prefill.getoutput_time = sample.prefill.get_output_ms;
  prefill.total_speed = sample.prefill_ms > 0 ? sample.tokens * 1000.0 / sample.prefill_ms : 0;
  prefill.infer_speed = sample.prefill.infer_ms > 0 ? sample.tokens * 1000.0 / sample.prefill.infer_ms : 0;
  auto& vision = metrics.vision_perf_infos;
  vision.vision_total_time = sample.visual_ms;
  vision.setinput_time = sample.visual.set_input_ms;
  vision.infer_time = sample.visual.infer_ms;
  vision.getoutput_time = sample.visual.get_output_ms;
  vision.vision_total_speed = sample.visual_ms > 0 ? sample.visual.calls * 1000.0 / sample.visual_ms : 0;
  vision.vision_infer_speed = sample.visual.infer_ms > 0 ? sample.visual.calls * 1000.0 / sample.visual.infer_ms : 0;
  return result;
}
YAML::Node Stage::ToYaml() const {
  YAML::Node node;
  node["prepare_ms"] = prepare_ms;
  node["set_input_ms"] = set_input_ms;
  node["infer_ms"] = infer_ms;
  node["get_output_ms"] = get_output_ms;
  node["calls"] = calls;
  return node;
}
YAML::Node Sample::ToYaml() const {
  YAML::Node node;
  node["valid_input_tokens"] = tokens;
  node["executed_token_slots"] = executed_slots;
  node["reset_ms"] = reset_ms;
  node["embedding_ms"] = embedding_ms;
  node["prefill_ms"] = prefill_ms;
  node["visual_ms"] = visual_ms;
  node["simulated_request_ms"] = request_ms;
  node["execution_ms"] = execution_ms;
  node["execution_requests_per_second"] = execution_ms > 0 ? 1000.0 / execution_ms : 0;
  node["requests_per_second"] = request_ms > 0 ? 1000.0 / request_ms : 0;
  node["prefill_tokens_per_second"] = prefill_ms > 0 ? tokens * 1000.0 / prefill_ms : 0;
  node["prefill_infer_tokens_per_second"] = prefill.infer_ms > 0 ? tokens * 1000.0 / prefill.infer_ms : 0;
  node["prefill"] = prefill.ToYaml();
  node["visual"] = visual.ToYaml();
  return node;
}
}  // namespace reranker_perf
