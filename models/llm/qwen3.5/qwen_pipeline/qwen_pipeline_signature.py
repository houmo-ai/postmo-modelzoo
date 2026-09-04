# Copyright (c) 2026 HOUMO AI
#
# File: qwen_pipeline_signature.py
# Description:
#   Runtime-independent Qwen3.8 Pipeline graph signatures.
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

"""Runtime-independent Qwen3.8 pipeline graph signature."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from postmo_engine.backend import PostMoBackend


@dataclass(frozen=True)
class QwenPipelineSignature:
    embeddings: str
    embedding_shape: tuple[int, ...]
    valid_length: str
    current_length: str
    attention_mask: str
    positions: tuple[str, str, str]
    states: tuple[str, ...]
    logits: str | None
    boundary: str | None
    prefill_length: int
    embedding_size: int


def parse_signature(backend: PostMoBackend, model: Any) -> QwenPipelineSignature:
    names = backend.input_names(model)
    infos = {name: backend.input_info(model, name) for name in names}
    embedding = next(
        (name for name in names if len(tuple(infos[name].shape)) == 3), None
    )
    if embedding is None:
        raise ValueError("pipeline graph has no rank-3 embedding input")
    def required(*candidates: str) -> str:
        for name in candidates:
            if name in names:
                return name
        raise ValueError(f"pipeline graph is missing input {candidates[0]!r}")
    outputs = backend.output_names(model)
    return QwenPipelineSignature(
        embeddings=embedding,
        embedding_shape=tuple(infos[embedding].shape),
        valid_length=required("valid_length"),
        current_length=required("current_length"),
        attention_mask=required("linear_attn_mask", "attention_mask"),
        positions=(
            required("time_position_ids"),
            required("hight_position_ids", "height_position_ids"),
            required("width_position_ids"),
        ),
        states=tuple(name for name in names if "cache" in name or "recurrent_state" in name),
        logits="logits" if "logits" in outputs else None,
        boundary=next(
            (name for name in outputs if "cache" not in name and "recurrent_state" not in name and name != "logits"),
            None,
        ),
        prefill_length=int(infos[embedding].shape[1]),
        embedding_size=int(infos[embedding].shape[2]),
    )
