# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_forcealigner_module.py
# Description:
#   Qwen3 Forced Aligner encoder and one-shot Prefill Module implementation.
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

"""Backend-only Qwen3 Forced Aligner execution and session ownership."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from postmo_engine.backend import PostMoBackend
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    ModuleSessionState,
    PostMoModule,
    SessionStatus,
    UnsupportedFeatureError,
)
from postmo_engine.perf import PerfTracker

from qwen3_forcealigner_signature import (
    parse_qwen3_forcealigner_encode_signature,
    parse_qwen3_forcealigner_prefill_signature,
)
from qwen3_forcealigner_types import (
    Qwen3ForceAlignEncodeInputs,
    Qwen3ForceAlignEncodeOutputs,
    Qwen3ForceAlignPrefillInputs,
    Qwen3ForceAlignPrefillOutputs,
)


class Qwen3ForceAlignerModule(PostMoModule):
    """Execute the batch-one encoder and one-shot full-sequence aligner."""

    def __init__(
        self,
        backend: PostMoBackend,
        encode_path: str | Path,
        prefill_path: str | Path,
        *,
        weight_manager: Any | None = None,
        perf: PerfTracker | None = None,
    ) -> None:
        if perf is not None and perf is not backend.perf:
            raise ValueError("perf must be the injected backend's tracker")
        self.backend = backend
        self.perf = backend.perf
        self.session_state = ModuleSessionState()
        self.encode_signature = parse_qwen3_forcealigner_encode_signature(
            backend.model_info(encode_path)
        )
        self.prefill_signature = parse_qwen3_forcealigner_prefill_signature(
            backend.model_info(prefill_path)
        )
        if (
            self.encode_signature.embeddings.shape[2]
            != self.prefill_signature.embedding_size
        ):
            raise ValueError("encoder and aligner embedding widths differ")
        self.weight_manager = (
            weight_manager
            if weight_manager is not None
            else backend.create_weight_manager(0)
        )
        self.encode_model = backend.load_model(
            encode_path,
            model_category="asr",
            model_role="encode",
            weight_manager=self.weight_manager,
        )
        self.prefill_model = backend.load_model(
            prefill_path,
            model_category="asr",
            model_role="forced_aligner_prefill",
            weight_manager=self.weight_manager,
        )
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
                cache = self.backend.get_device_input(self.prefill_model, name)
                self.backend.zero_tensor(cache)
        except Exception:
            self._mark_invalid()
            raise
        self.session_state = ModuleSessionState()

    def encode(
        self, inputs: Qwen3ForceAlignEncodeInputs
    ) -> Qwen3ForceAlignEncodeOutputs:
        self._require_valid_session()
        if not isinstance(inputs, Qwen3ForceAlignEncodeInputs):
            raise TypeError("inputs must be Qwen3ForceAlignEncodeInputs")
        length = inputs.feature_length
        if (
            isinstance(length, bool)
            or not isinstance(length, Integral)
            or not 0 < length <= self.encode_feature_length
        ):
            raise ValueError("feature_length must be an integer within encoder capacity")
        signature = self.encode_signature
        features = np.asarray(inputs.features)
        if features.shape != (*signature.features.shape[:2], length):
            raise ValueError("features must be unpadded [1, mel, feature_length]")
        padded = np.zeros(signature.features.shape, dtype=signature.features.dtype)
        padded[:, :, :length] = features
        self._begin_execution()
        try:
            self.backend.set_host_inputs(
                self.encode_model,
                {
                    signature.features.name: padded,
                    signature.feature_length.name: np.full(
                        signature.feature_length.shape, length, dtype="int32"
                    ),
                },
            )
            self.backend.run(self.encode_model)
            embeddings = np.asarray(
                self.backend.get_output(self.encode_model, signature.embeddings.name)
            )
            output = Qwen3ForceAlignEncodeOutputs(
                embeddings=embeddings,
                feature_length=int(length),
            )
            self._mark_valid()
            return output
        except Exception:
            self._mark_invalid()
            raise

    def prefill(
        self, inputs: Qwen3ForceAlignPrefillInputs
    ) -> Qwen3ForceAlignPrefillOutputs:
        self._require_valid_session()
        if not isinstance(inputs, Qwen3ForceAlignPrefillInputs):
            raise TypeError("inputs must be Qwen3ForceAlignPrefillInputs")
        if self.context_length != 0:
            raise ValueError("forced aligner Prefill is one-shot; call clear_session()")
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.ndim != 3 or embeddings.shape[0] != 1:
            raise ValueError("Prefill embeddings must have shape [1, T, embedding_size]")
        length = inputs.input_length
        if (
            isinstance(length, bool)
            or not isinstance(length, Integral)
            or not 0 < length <= self.prefill_length
        ):
            raise ValueError("Prefill sequence length must be within graph capacity")
        if embeddings.shape[1] != length:
            raise ValueError("input_length does not match the embedding sequence")
        if embeddings.shape[2] != self.embedding_size:
            raise ValueError("Prefill embedding width does not match the graph")
        input_ids = np.asarray(inputs.input_ids)
        if input_ids.shape != (1, length):
            raise ValueError("input_ids must have shape [1, T] matching embeddings")

        signature = self.prefill_signature
        padded = np.zeros(signature.embeddings.shape, dtype=signature.embeddings.dtype)
        padded[:, :length] = embeddings
        self._begin_execution()
        try:
            self.backend.set_host_inputs(
                self.prefill_model,
                {
                    signature.embeddings.name: padded,
                    signature.past_length.name: np.zeros(
                        signature.past_length.shape, dtype="int32"
                    ),
                    signature.current_length.name: np.full(
                        signature.current_length.shape, length, dtype="int32"
                    ),
                },
            )
            self.backend.run(self.prefill_model)
            logits = np.asarray(
                self.backend.get_output(self.prefill_model, signature.logits.name)
            )
            if logits.shape != signature.logits.shape:
                raise ValueError("runtime aligner output does not match graph signature")
            output = Qwen3ForceAlignPrefillOutputs(
                logits=logits[:, :length, :],
                input_ids=input_ids,
            )
            self.session_state.context_length = int(length)
            self._mark_valid()
            return output
        except Exception:
            self._mark_invalid()
            raise

    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        raise UnsupportedFeatureError("Qwen3 Forced Aligner does not support Decode")
