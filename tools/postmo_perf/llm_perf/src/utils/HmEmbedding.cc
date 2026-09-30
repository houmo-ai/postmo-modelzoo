/*
 * Copyright (c) 2026 HOUMO AI
 *
 * File: HmEmbedding.cc
 * Description:
 *   HmEmbedding Implementation - Handles embedding operations for token IDs to
 * embedding vectors conversion.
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
#include "utils/HmEmbedding.h"

HmEmbedding::HmEmbedding(const std::string& embeddingWeightPath,
                         const int& embedding_len, const int& prefill_len)
    : HmEmbedding(
          LoadSharedWeights(embeddingWeightPath, embedding_len, prefill_len)) {}

SharedEmbeddingWeights HmEmbedding::LoadSharedWeights(
    const std::string& embedding_weight_path, int embedding_len,
    int prefill_len) {
  if (embedding_len <= 0 || prefill_len <= 0) {
    throw std::invalid_argument(
        "embedding_len and prefill_len must be positive");
  }

  try {
    uint32_t n_bytes = 0;
    auto data = readEmbeddingWeight<float16>(
        embedding_weight_path, n_bytes, prefill_len * embedding_len);
    const uint32_t vocab_size =
        n_bytes / (sizeof(float16) * embedding_len);
    std::cout << "[INFO] vocab_size: " << vocab_size
              << ", embedding_length: " << embedding_len
              << ", prefill_length: " << prefill_len << "\n";
    if (vocab_size == 0 ||
        (vocab_size * embedding_len * sizeof(float16) > n_bytes)) {
      throw std::runtime_error(
          "Invalid embedding weight file: vocab size must be positive and file "
          "size mismatch.");
    }

    if (vocab_size * embedding_len * sizeof(float16) < n_bytes) {
      std::cout << "[Warning] embedding weight file size is not a multiple of "
                   "embedding vector size. Some data may be ignored.\n";
    }

    auto weights =
        std::shared_ptr<HmEmbeddingWeights>(new HmEmbeddingWeights());
    weights->data = std::unique_ptr<const float16[]>(data.release());
    weights->vocab_size = vocab_size;
    weights->prefill_length = prefill_len;
    weights->embedding_length = embedding_len;
    return weights;
  } catch (const std::exception& e) {
    throw std::runtime_error("readEmbeddingWeight Error:" +
                             std::string(e.what()));
  }
}

HmEmbedding::HmEmbedding(SharedEmbeddingWeights weights)
    : shared_weights(std::move(weights)) {
  if (!shared_weights) {
    throw std::invalid_argument("shared embedding weights must not be null");
  }
  vocab_size = shared_weights->vocab_size;
  prefill_length = shared_weights->prefill_length;
  embedding_length = shared_weights->embedding_length;
  ptr = std::make_unique<float16[]>(prefill_length * embedding_length);
}

HmEmbedding::~HmEmbedding() {
  shared_weights.reset();
  ptr.reset();
}

const float16* HmEmbedding::EmbeddingTokens(const std::vector<int>& ids) {
  if (ids.empty()) {
    return nullptr;
  }

  uint64_t num_tokens = ids.size();

  if (num_tokens == 1) {
    int offset = ids[0] * embedding_length;
    return shared_weights->data.get() + offset;
  }

  std::fill(ptr.get(), ptr.get() + prefill_length * embedding_length,
            float16(0));
  for (uint32_t index = 0; index < ids.size(); index++) {
    const int token_id = ids[index];
    const uint64_t src_offset =
        static_cast<uint64_t>(token_id) * embedding_length;
    const uint64_t dst_offset = static_cast<uint64_t>(index) * embedding_length;

    std::copy(shared_weights->data.get() + src_offset,
              shared_weights->data.get() + src_offset + embedding_length,
              ptr.get() + dst_offset);
  }

  return ptr.get();
}
