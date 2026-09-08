# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_asr_signature.py
# Description:
#   Validate the exported Qwen3-ASR encoder and in-place KV graph ABI.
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

"""Validate the exported Qwen3-ASR encoder and in-place KV graph ABI."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np


_DTYPE_ALIASES = {
    "FP16": "float16",
    "FP32": "float32",
    "FLOAT16": "float16",
    "FLOAT32": "float32",
    "INT8": "int8",
    "INT16": "int16",
    "INT32": "int32",
    "UINT8": "uint8",
    "UINT16": "uint16",
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Qwen3AsrEncodeSignature:
    features: TensorSpec
    feature_length: TensorSpec
    embeddings: TensorSpec


@dataclass(frozen=True)
class Qwen3AsrGraphSignature:
    embeddings: TensorSpec
    valid_length: TensorSpec
    current_length: TensorSpec
    logits: TensorSpec
    caches: tuple[TensorSpec, ...]

    @property
    def kv_inputs(self) -> tuple[str, ...]:
        return tuple(spec.name for spec in self.caches)

    @property
    def prefill_length(self) -> int:
        return self.embeddings.shape[1]

    @property
    def embedding_size(self) -> int:
        return self.embeddings.shape[2]

    @property
    def context_max_length(self) -> int:
        return self.caches[0].shape[2]


def _specs(model_info: str) -> tuple[dict[str, TensorSpec], dict[str, TensorSpec]]:
    payload = json.loads(model_info)
    groups = []
    for key in ("input", "output"):
        specs = {}
        for item in payload[key]:
            raw_dtype = str(item["dtype"]).upper()
            dtype = _DTYPE_ALIASES.get(raw_dtype, str(item["dtype"]).lower())
            spec = TensorSpec(
                str(item["name"]),
                tuple(int(value) for value in item["shape"]),
                np.dtype(dtype).name,
            )
            if spec.name in specs or any(value <= 0 for value in spec.shape):
                raise ValueError(f"invalid or duplicate graph tensor: {spec.name}")
            specs[spec.name] = spec
        groups.append(specs)
    return groups[0], groups[1]


def _require(specs: dict[str, TensorSpec], *names: str) -> TensorSpec:
    matches = [specs[name] for name in names if name in specs]
    if len(matches) != 1:
        raise ValueError(f"graph must expose exactly one of {names}")
    return matches[0]


def _length(spec: TensorSpec) -> None:
    if spec.shape not in ((), (1,)) or spec.dtype != "int32":
        raise ValueError(f"runtime length {spec.name!r} must be a scalar int32")


def parse_qwen3_asr_encode_signature(model_info: str) -> Qwen3AsrEncodeSignature:
    inputs, outputs = _specs(model_info)
    features = _require(inputs, "input_features")
    length = _require(inputs, "feature_lens")
    _length(length)
    if len(inputs) != 2 or len(outputs) != 1:
        raise ValueError("encoder must expose two inputs and one output")
    embeddings = next(iter(outputs.values()))
    if len(features.shape) != 3 or features.shape[0] != 1 or features.dtype not in ("float16", "float32"):
        raise ValueError("encoder features must be floating point [1, mel, time]")
    if len(embeddings.shape) != 3 or embeddings.shape[0] != 1:
        raise ValueError("encoder output must have shape [1, time, embedding_size]")
    if embeddings.dtype not in ("float16", "float32"):
        raise ValueError("encoder embeddings must be floating point")
    return Qwen3AsrEncodeSignature(features, length, embeddings)


def parse_qwen3_asr_signature(model_info: str) -> Qwen3AsrGraphSignature:
    inputs, outputs = _specs(model_info)
    embeddings = _require(inputs, "input_embeds", "input_1")
    # Both length inputs must survive export/compilation, not become constants.
    past = _require(inputs, "past_seq_length", "valid_length")
    current = _require(inputs, "current_input_length", "current_length")
    _length(past)
    _length(current)
    logits = _require(outputs, "last_hidden_state", "logits")
    if len(embeddings.shape) != 3 or embeddings.shape[0] != 1:
        raise ValueError("language embeddings must have shape [1, time, embedding_size]")
    if embeddings.dtype not in ("float16", "float32"):
        raise ValueError("language embeddings must be floating point")
    caches = tuple(spec for name, spec in inputs.items() if re.fullmatch(
        r"model_layers_\d+_self_attn_[kv]cache_input", name
    ))
    if not caches or len(inputs) != len(caches) + 3:
        raise ValueError("language graph must expose embeddings, runtime lengths, and in-place KV caches")
    names = {spec.name for spec in caches}
    for spec in caches:
        partner = (
            spec.name.replace("_kcache_", "_vcache_")
            if "_kcache_" in spec.name else spec.name.replace("_vcache_", "_kcache_")
        )
        if partner not in names or len(spec.shape) != 4 or spec.shape[0] != 1:
            raise ValueError(f"invalid KV cache pair: {spec.name}")
        if spec.shape[2] != caches[0].shape[2]:
            raise ValueError("KV caches must have consistent capacity")
    if embeddings.shape[1] > caches[0].shape[2]:
        raise ValueError("graph sequence length exceeds KV capacity")
    if logits.dtype not in ("float16", "float32") or len(logits.shape) not in (2, 3):
        raise ValueError("language output must be floating-point logits")
    if logits.shape[0] != 1 or (len(logits.shape) == 3 and logits.shape[1] != 1):
        raise ValueError("language graph must return only the last valid token logits")
    return Qwen3AsrGraphSignature(embeddings, past, current, logits, caches)
