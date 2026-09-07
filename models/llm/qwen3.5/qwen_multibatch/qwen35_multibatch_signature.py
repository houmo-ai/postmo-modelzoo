# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_multibatch_signature.py
# Description:
#   Name-based signature parsing for Qwen3.5 multi-batch graphs.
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

"""Name-based signature parsing for the Qwen3.5 multi-batch graphs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


_DTYPES = {
    "FLOAT16": "float16",
    "FLOAT32": "float32",
    "INT32": "int32",
    "INT16": "int16",
    "INT8": "int8",
}
_BATCH_SUFFIX = re.compile(r"_batch([1-9][0-9]*)$")


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class Qwen35MultiBatchSignature:
    inputs: dict[str, TensorSpec]
    outputs: dict[str, TensorSpec]
    embeddings: TensorSpec
    logits: TensorSpec
    time_positions: dict[int, TensorSpec]
    height_positions: dict[int, TensorSpec]
    width_positions: dict[int, TensorSpec]
    valid_lengths: dict[int, TensorSpec]
    current_lengths: dict[int, TensorSpec]
    attention_masks: dict[int, TensorSpec]
    kv_inputs: tuple[str, ...]
    conv_inputs: tuple[str, ...]
    recurrent_inputs: tuple[str, ...]
    kv_outputs: tuple[str, ...]
    conv_outputs: tuple[str, ...]
    recurrent_outputs: tuple[str, ...]
    prefill_length: int
    context_max_length: int
    batch_size: int


def _spec(item: dict[str, Any]) -> TensorSpec:
    dtype = str(item["dtype"]).upper()
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported tensor dtype: {item['dtype']!r}")
    return TensorSpec(str(item["name"]), tuple(int(x) for x in item["shape"]), _DTYPES[dtype])


def _base_name(name: str) -> str:
    return _BATCH_SUFFIX.sub("", name)


def _slot(name: str) -> int:
    match = _BATCH_SUFFIX.search(name)
    return 0 if match is None else int(match.group(1))


def _collect(specs: dict[str, TensorSpec], prefix: str) -> dict[int, TensorSpec]:
    return {_slot(name): spec for name, spec in specs.items() if _base_name(name).startswith(prefix)}


def parse_signature(model_info: str) -> Qwen35MultiBatchSignature:
    payload = json.loads(model_info)
    input_specs = {_spec(item).name: _spec(item) for item in payload["input"]}
    output_specs = {_spec(item).name: _spec(item) for item in payload["output"]}
    if "logits" not in output_specs:
        raise ValueError("graph is missing logits output")
    embeddings = input_specs.get("input_1") or input_specs.get("embeddings")
    if embeddings is None or len(embeddings.shape) != 3:
        raise ValueError("graph is missing a rank-3 input_1 embedding port")
    custom = json.loads(payload.get("info", {}).get("custom_msg") or "{}")
    context = int(custom.get("context_length") or 0)
    if context <= 0:
        for name, spec in input_specs.items():
            if "model_layers" in name and len(spec.shape) >= 3:
                context = int(spec.shape[-2])
                break
    if context <= 0:
        raise ValueError("unable to determine context length")
    def collect(names: tuple[str, ...]) -> dict[int, TensorSpec]:
        for prefix in names:
            found = _collect(input_specs, prefix)
            if found:
                return found
        return {}
    return Qwen35MultiBatchSignature(
        inputs=input_specs,
        outputs=output_specs,
        embeddings=embeddings,
        logits=output_specs["logits"],
        time_positions=collect(("time_position_ids",)),
        height_positions=collect(("hight_position_ids", "height_position_ids")),
        width_positions=collect(("width_position_ids",)),
        valid_lengths=collect(("valid_length",)),
        current_lengths=collect(("current_length",)),
        attention_masks=collect(("linear_attn_mask", "attention_mask")),
        kv_inputs=tuple(name for name in input_specs if "model_layers" in name),
        conv_inputs=tuple(name for name in input_specs if "past_conv_cache" in name),
        recurrent_inputs=tuple(name for name in input_specs if "past_recurrent_state" in name),
        kv_outputs=tuple(name for name in output_specs if "model_layers" in name),
        conv_outputs=tuple(name for name in output_specs if name.startswith("conv_cache_out_")),
        recurrent_outputs=tuple(name for name in output_specs if name.startswith("recurrent_state_out_")),
        prefill_length=int(embeddings.shape[1]),
        context_max_length=context,
        batch_size=int(embeddings.shape[0]),
    )
