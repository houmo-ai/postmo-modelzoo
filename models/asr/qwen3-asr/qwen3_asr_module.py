# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_asr_module.py
# Description:
#   Model-local Qwen3-ASR execution, cache ownership, and logical chunking.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

"""Model-local Qwen3-ASR execution, cache ownership, and logical chunking."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from postmo_engine.backend import PostMoBackend
from postmo_engine.core import (
    DecodeInputs, DecodeOutputs, ModuleSessionState, PostMoModule,
    PrefillInputs, PrefillOutputs, SessionStatus,
)

from qwen3_asr_signature import parse_qwen3_asr_encode_signature, parse_qwen3_asr_signature
from qwen3_asr_types import Qwen3AsrEncodeInputs, Qwen3AsrEncodeOutputs


class Qwen3AsrModule(PostMoModule):
    """Execute batch-one graphs through an injected Backend only."""

    def __init__(
        self, backend: PostMoBackend, encode_path, prefill_path, decode_path,
        *, weight_manager=None, perf=None,
    ):
        if perf is not None and perf is not backend.perf:
            raise ValueError("perf must be the injected backend's tracker")
        self.backend = backend
        self.perf = backend.perf
        self.session_state = ModuleSessionState()
        self.encode_signature = parse_qwen3_asr_encode_signature(backend.model_info(encode_path))
        self.prefill_signature = parse_qwen3_asr_signature(backend.model_info(prefill_path))
        self.decode_signature = parse_qwen3_asr_signature(backend.model_info(decode_path))
        prefill, decode = self.prefill_signature, self.decode_signature
        if prefill.embedding_size != decode.embedding_size or decode.prefill_length != 1:
            raise ValueError("Prefill/Decode widths must match and Decode must consume one token")
        if self.encode_signature.embeddings.shape[2] != prefill.embedding_size:
            raise ValueError("encoder and language embedding widths differ")
        if {spec.name: spec for spec in prefill.caches} != {spec.name: spec for spec in decode.caches}:
            raise ValueError("Prefill/Decode KV cache names, shapes, and dtypes must match")
        if prefill.logits.shape != decode.logits.shape:
            raise ValueError("Prefill/Decode logits shapes differ")
        self.weight_manager = weight_manager if weight_manager is not None else backend.create_weight_manager(0)
        backend.prepare_model_group(
            self.weight_manager,
            model_paths=(prefill_path, decode_path),
        )
        self.encode_model = backend.load_model(
            encode_path, model_category="asr", model_role="encode", weight_manager=self.weight_manager,
        )
        self.prefill_model = backend.load_model(
            prefill_path, model_category="asr", model_role="prefill", weight_manager=self.weight_manager,
        )
        self.decode_model = backend.load_model(
            decode_path, model_category="asr", model_role="decode", weight_manager=self.weight_manager,
            dummy_inputs=prefill.kv_inputs,
        )
        for name in prefill.kv_inputs:
            backend.bind_device_input(self.decode_model, name, backend.get_device_input(self.prefill_model, name))
        self.clear_session()

    @property
    def embedding_size(self) -> int:
        return self.prefill_signature.embedding_size

    @property
    def encode_feature_length(self) -> int:
        return self.encode_signature.features.shape[2]

    @property
    def prefill_length(self) -> int:
        return self.prefill_signature.prefill_length

    @property
    def context_max_length(self) -> int:
        return self.prefill_signature.context_max_length

    @property
    def context_length(self) -> int:
        return self.session_state.context_length

    def clear_session(self) -> None:
        self.session_state.status = SessionStatus.EXECUTING
        try:
            for name in self.prefill_signature.kv_inputs:
                self.backend.zero_tensor(self.backend.get_device_input(self.prefill_model, name))
        except Exception:
            self._mark_invalid()
            raise
        self.session_state = ModuleSessionState()

    def encode(self, inputs: Qwen3AsrEncodeInputs) -> Qwen3AsrEncodeOutputs:
        self._require_valid_session()
        if not isinstance(inputs, Qwen3AsrEncodeInputs):
            raise TypeError("inputs must be Qwen3AsrEncodeInputs")
        length = inputs.feature_length
        signature = self.encode_signature
        if isinstance(length, bool) or not isinstance(length, Integral) or not 0 < length <= self.encode_feature_length:
            raise ValueError("feature_length must be an integer within encoder capacity")
        if isinstance(inputs.chunk_index, bool) or not isinstance(inputs.chunk_index, Integral) or inputs.chunk_index < 0:
            raise ValueError("chunk_index must be a non-negative integer")
        features = np.asarray(inputs.features)
        if features.shape != (*signature.features.shape[:2], length):
            raise ValueError("features must be unpadded [1, mel, feature_length]")
        padded = np.zeros(signature.features.shape, dtype=signature.features.dtype)
        padded[:, :, :length] = features
        self._begin_execution()
        try:
            self.backend.set_host_inputs(self.encode_model, {
                signature.features.name: padded,
                signature.feature_length.name: np.full(signature.feature_length.shape, length, dtype="int32"),
            })
            self.backend.run(self.encode_model)
            embeddings = np.asarray(self.backend.get_output(self.encode_model, signature.embeddings.name))
            output = Qwen3AsrEncodeOutputs(
                embeddings=embeddings, feature_length=int(length), chunk_index=int(inputs.chunk_index),
            )
            self._mark_valid()
            return output
        except Exception:
            self._mark_invalid()
            raise

    def _language_step(self, model, signature, embeddings, past_length):
        current = embeddings.shape[1]
        padded = np.zeros(signature.embeddings.shape, dtype=signature.embeddings.dtype)
        padded[:, :current] = embeddings
        self.backend.set_host_inputs(model, {
            signature.embeddings.name: padded,
            signature.valid_length.name: np.full(signature.valid_length.shape, past_length, dtype="int32"),
            signature.current_length.name: np.full(signature.current_length.shape, current, dtype="int32"),
        })
        self.backend.run(model)
        return self.backend.get_output(model, signature.logits.name)

    def prefill(self, inputs: PrefillInputs) -> PrefillOutputs:
        self._require_valid_session()
        if not isinstance(inputs, PrefillInputs):
            raise TypeError("inputs must be PrefillInputs")
        if inputs.positions is not None or inputs.attention_mask is not None:
            raise ValueError("Qwen3-ASR graphs derive positions and masks from runtime lengths")
        length = inputs.input_length
        if isinstance(length, bool) or not isinstance(length, Integral) or length <= 0:
            raise ValueError("input_length must be a positive integer")
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.shape != (1, length, self.embedding_size):
            raise ValueError("Prefill embeddings must match [1, input_length, embedding_size]")
        if length > self.remaining_context:
            raise ValueError("input exceeds model context capacity")
        self._begin_execution()
        try:
            for start in range(0, length, self.prefill_length):
                logits = self._language_step(
                    self.prefill_model, self.prefill_signature,
                    embeddings[:, start:start + self.prefill_length], self.context_length + start,
                )
            output = PrefillOutputs(logits=logits)
            self.session_state.context_length += int(length)
            self._mark_valid()
            return output
        except Exception:
            self._mark_invalid()
            raise

    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        self._require_valid_session()
        if not isinstance(inputs, DecodeInputs):
            raise TypeError("inputs must be DecodeInputs")
        if inputs.position is not None:
            raise ValueError("Qwen3-ASR Module owns the decode position")
        if self.remaining_context <= 0:
            raise ValueError("input exceeds model context capacity")
        embedding = np.asarray(inputs.embedding)
        if embedding.shape in ((self.embedding_size,), (1, self.embedding_size)):
            embedding = embedding.reshape(1, 1, self.embedding_size)
        if embedding.shape != (1, 1, self.embedding_size):
            raise ValueError("Decode embedding must have shape [1, 1, embedding_size]")
        self._begin_execution()
        try:
            logits = self._language_step(self.decode_model, self.decode_signature, embedding, self.context_length)
            output = DecodeOutputs(logits=logits)
            self.session_state.context_length += 1
            self._mark_valid()
            return output
        except Exception:
            self._mark_invalid()
            raise
