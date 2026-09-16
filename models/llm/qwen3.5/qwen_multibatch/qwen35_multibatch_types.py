# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_multibatch_types.py
# Description:
#   Model-local request and state types for Qwen3.5 continuous batching.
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

"""Model-local types for the Qwen3.5 four-slot PostMo example."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from postmo_engine.core import StopReason
from postmo_engine.sampling import SamplingContext


@dataclass(frozen=True)
class Qwen35PreparedRequest:
    input_ids: Any
    embeddings: Any
    positions: Any
    attention_mask: Any
    vision_values: Any | None = None
    image_grid_thw: Any | None = None

    @property
    def input_length(self) -> int:
        return int(self.input_ids.shape[-1])

    @property
    def uses_vision(self) -> bool:
        return self.vision_values is not None


@dataclass(frozen=True)
class Qwen35BatchRequest:
    request_id: str
    prompt: str
    max_new_tokens: int
    images: tuple[Any, ...] = ()
    image_after: bool = False


@dataclass
class Qwen35SequenceState:
    request_id: str
    prepared: Qwen35PreparedRequest
    max_new_tokens: int
    slot_id: int
    sampling: SamplingContext
    sampled_tokens: list[int] = field(default_factory=list)
    visible_tokens: list[int] = field(default_factory=list)
    emitted_text: str = ""
    emitted_token_count: int = 0
    sequence_no: int = 0
    finished: bool = False
    stop_reason: StopReason | None = None


@dataclass(frozen=True)
class Qwen35BatchDecodeResult:
    sequence_ids: tuple[str, ...]
    logits: Any
