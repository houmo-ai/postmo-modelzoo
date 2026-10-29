# Copyright (c) 2026 HOUMO AI
#
# File: graphs.py
# Description:
#   HMM graph signature parsing. Reads ``load_model_info`` JSON and
#   classifies inputs/outputs by role so the engine can bind device tensors
#   and build host inputs without any schema registry.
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
"""HMM graph signature parsing.

Reads ``load_model_info`` JSON and classifies inputs/outputs by role so the
engine can bind device tensors and build host inputs without any schema
registry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

_DTYPE_MAP = {
    "FLOAT16": np.float16,
    "FLOAT32": np.float32,
    "INT64": np.int64,
    "INT32": np.int32,
    "INT16": np.int16,
    "INT8": np.int8,
    "UINT8": np.uint8,
    "BOOL": np.bool_,
    # aliases seen on some toolchains
    "F16": np.float16,
    "F32": np.float32,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
}


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype


@dataclass(frozen=True)
class GraphSignature:
    embeddings: TensorSpec
    time_positions: TensorSpec
    height_positions: TensorSpec
    width_positions: TensorSpec
    valid_length: TensorSpec
    current_length: TensorSpec
    attention_mask: TensorSpec
    logits: TensorSpec
    kv_inputs: tuple[str, ...]
    conv_inputs: tuple[str, ...]
    recurrent_inputs: tuple[str, ...]
    conv_outputs: tuple[str, ...]
    recurrent_outputs: tuple[str, ...]
    prefill_length: int
    context_max_length: int
    embedding_size: int
    vocab_size: int | None = None
    argmax_block_size: int | None = None


def _tensor_item(item: dict[str, Any]) -> dict[str, Any]:
    info = item.get("info")
    if isinstance(info, dict) and "name" in info:
        return info
    return item


def _spec(item: dict[str, Any]) -> TensorSpec:
    item = _tensor_item(item)
    dtype = str(item["dtype"]).upper()
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"unsupported tensor dtype: {item['dtype']!r}")
    return TensorSpec(
        name=str(item["name"]),
        shape=tuple(int(v) for v in item["shape"]),
        dtype=_DTYPE_MAP[dtype],
    )


def _require(inputs: dict[str, dict[str, Any]], *names: str) -> dict[str, Any]:
    for name in names:
        if name in inputs:
            return inputs[name]
    raise ValueError(f"graph is missing required input {names[0]!r}")


def _find_output(outputs: dict[str, dict[str, Any]], keyword: str) -> dict[str, Any] | None:
    for name, item in outputs.items():
        if keyword in name:
            return item
    return None


def parse_signature(model_info: str) -> GraphSignature:
    payload = json.loads(model_info)
    inputs = {_tensor_item(i)["name"]: _tensor_item(i) for i in payload["input"]}
    outputs = {_tensor_item(i)["name"]: _tensor_item(i) for i in payload["output"]}
    inv_block = _find_output(outputs, "token_inv_block")
    vocab_size = None
    if "logits" in outputs:
        logits = _spec(outputs["logits"])
        if logits.shape:
            vocab_size = int(logits.shape[-1])
    elif inv_block is not None:
        logits = _spec(inv_block)
    else:
        raise ValueError("graph is missing logits output")
    embeddings = _spec(_require(inputs, "input_1", "embeddings"))
    if len(embeddings.shape) != 3:
        raise ValueError(f"embedding input must be rank 3, got {embeddings.shape}")
    kv_inputs = tuple(n for n in inputs if "model_layers" in n)
    conv_inputs = tuple(n for n in inputs if "conv_cache" in n)
    recurrent_inputs = tuple(n for n in inputs if "recurrent_state" in n)
    conv_outputs = tuple(n for n in outputs if n.startswith("conv_cache_out_"))
    recurrent_outputs = tuple(n for n in outputs if n.startswith("recurrent_state_out_"))
    custom = json.loads(payload.get("info", {}).get("custom_msg") or "{}")
    if vocab_size is None and custom.get("vocab_size"):
        vocab_size = int(custom["vocab_size"])
    argmax_block_size = int(custom["block_size"]) if custom.get("block_size") else None
    if argmax_block_size is None and vocab_size:
        for item in (*inputs.values(), *outputs.values()):
            shape = tuple(int(v) for v in item.get("shape") or ())
            if len(shape) == 4 and shape[-2] * shape[-1] == vocab_size:
                argmax_block_size = int(shape[-1])
                break
    prefill_length = int(embeddings.shape[1])
    context_max_length = int(custom.get("context_length") or 0)
    if context_max_length <= 0 and kv_inputs:
        context_max_length = int(tuple(inputs[kv_inputs[0]]["shape"])[2])
    if context_max_length <= 0:
        raise ValueError("unable to determine context_max_length")
    return GraphSignature(
        embeddings=embeddings,
        time_positions=_spec(_require(inputs, "time_position_ids")),
        height_positions=_spec(_require(inputs, "hight_position_ids", "height_position_ids")),
        width_positions=_spec(_require(inputs, "width_position_ids")),
        valid_length=_spec(_require(inputs, "valid_length")),
        current_length=_spec(_require(inputs, "current_length")),
        attention_mask=_spec(_require(inputs, "linear_attn_mask", "attention_mask")),
        logits=logits,
        kv_inputs=kv_inputs,
        conv_inputs=conv_inputs,
        recurrent_inputs=recurrent_inputs,
        conv_outputs=conv_outputs,
        recurrent_outputs=recurrent_outputs,
        prefill_length=prefill_length,
        context_max_length=context_max_length,
        embedding_size=int(embeddings.shape[-1]),
        vocab_size=vocab_size,
        argmax_block_size=argmax_block_size,
    )


def custom_msg(model_info: str) -> dict[str, Any]:
    payload = json.loads(model_info)
    raw = (payload.get("info") or {}).get("custom_msg") or "{}"
    return json.loads(raw) if isinstance(raw, str) else (raw or {})


def model_suffixes(rt: Any) -> tuple[str, ...]:
    return tuple(getattr(rt, "MODEL_SUFFIXES", (".hmm", ".hmms")))
