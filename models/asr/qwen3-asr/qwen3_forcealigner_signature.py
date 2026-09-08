# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_forcealigner_signature.py
# Description:
#   Qwen3 Forced Aligner encoder and Prefill graph signature validation.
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

"""Validate Qwen3 Forced Aligner encoder and full-sequence Prefill ABIs."""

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
_COMPILED_CACHE = re.compile(
    r"model_layers_(?P<layer>\d+)_(?:.*_)?(?P<kind>[kv])cache_input"
)
_EXPORTED_CACHE = re.compile(
    r"past_(?P<kind>key|value)_cache_(?P<layer>\d+)"
)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Qwen3ForceAlignEncodeSignature:
    features: TensorSpec
    feature_length: TensorSpec
    embeddings: TensorSpec


@dataclass(frozen=True)
class Qwen3ForceAlignPrefillSignature:
    embeddings: TensorSpec
    past_length: TensorSpec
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
                name=str(item["name"]),
                shape=tuple(int(value) for value in item["shape"]),
                dtype=np.dtype(dtype).name,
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


def _validate_length(spec: TensorSpec) -> None:
    if spec.shape not in ((), (1,)) or spec.dtype != "int32":
        raise ValueError(f"runtime length {spec.name!r} must be a scalar int32")


def _cache_identity(name: str) -> tuple[int, str] | None:
    match = _COMPILED_CACHE.fullmatch(name)
    if match:
        return int(match.group("layer")), match.group("kind")
    match = _EXPORTED_CACHE.fullmatch(name)
    if match:
        kind = "k" if match.group("kind") == "key" else "v"
        return int(match.group("layer")), kind
    return None


def parse_qwen3_forcealigner_encode_signature(
    model_info: str,
) -> Qwen3ForceAlignEncodeSignature:
    inputs, outputs = _specs(model_info)
    features = _require(inputs, "input_features")
    feature_length = _require(inputs, "feature_lens")
    _validate_length(feature_length)
    if len(inputs) != 2 or len(outputs) != 1:
        raise ValueError("encoder must expose input_features, feature_lens, and one output")
    embeddings = next(iter(outputs.values()))
    if (
        len(features.shape) != 3
        or features.shape[0] != 1
        or features.dtype not in ("float16", "float32")
    ):
        raise ValueError("encoder features must be floating point [1, mel, time]")
    if (
        len(embeddings.shape) != 3
        or embeddings.shape[0] != 1
        or embeddings.dtype not in ("float16", "float32")
    ):
        raise ValueError("encoder output must be floating point [1, time, embedding_size]")
    return Qwen3ForceAlignEncodeSignature(features, feature_length, embeddings)


def parse_qwen3_forcealigner_prefill_signature(
    model_info: str,
) -> Qwen3ForceAlignPrefillSignature:
    inputs, outputs = _specs(model_info)
    embeddings = _require(inputs, "input_embeds", "input_1")
    past_length = _require(inputs, "past_seq_length", "valid_length")
    current_length = _require(inputs, "current_input_length", "current_length")
    logits = _require(outputs, "hidden_states", "last_hidden_state", "logits")
    _validate_length(past_length)
    _validate_length(current_length)
    if (
        len(embeddings.shape) != 3
        or embeddings.shape[0] != 1
        or embeddings.dtype not in ("float16", "float32")
    ):
        raise ValueError("aligner embeddings must be floating point [1, time, embedding_size]")
    if (
        len(logits.shape) != 3
        or logits.shape[0] != 1
        or logits.shape[1] != embeddings.shape[1]
        or logits.dtype not in ("float16", "float32")
    ):
        raise ValueError("aligner output must be full-sequence floating point [1, time, vocab]")

    cache_items = [
        (name, spec, identity)
        for name, spec in inputs.items()
        if (identity := _cache_identity(name)) is not None
    ]
    if not cache_items or len(inputs) != len(cache_items) + 3:
        raise ValueError("aligner graph must expose embeddings, runtime lengths, and KV caches")
    identities = [identity for _, _, identity in cache_items]
    if len(set(identities)) != len(identities):
        raise ValueError("aligner graph contains duplicate KV cache identities")
    identity_set = set(identities)
    caches = tuple(spec for _, spec, _ in cache_items)
    capacity = caches[0].shape[2] if len(caches[0].shape) == 4 else 0
    for name, spec, (layer, kind) in cache_items:
        partner = (layer, "v" if kind == "k" else "k")
        if (
            partner not in identity_set
            or len(spec.shape) != 4
            or spec.shape[0] != 1
            or spec.shape[2] != capacity
        ):
            raise ValueError(f"invalid KV cache pair: {name}")
    if capacity <= 0 or embeddings.shape[1] > capacity:
        raise ValueError("aligner sequence length exceeds KV cache capacity")
    return Qwen3ForceAlignPrefillSignature(
        embeddings, past_length, current_length, logits, caches
    )
