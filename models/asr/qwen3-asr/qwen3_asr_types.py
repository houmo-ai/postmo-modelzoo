# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_asr_types.py
# Description:
#   Model-local, runtime-independent Qwen3-ASR request and encode types.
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

"""Model-local, runtime-independent Qwen3-ASR request and encode types."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Qwen3AsrRequest:
    request_id: str
    audio: str | Path | np.ndarray
    max_new_tokens: int | None = None
    system_prompt: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if self.audio is None:
            raise ValueError("audio must not be empty")
        if self.max_new_tokens is not None and (
            isinstance(self.max_new_tokens, bool)
            or not isinstance(self.max_new_tokens, int)
            or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be a positive integer")
        if self.system_prompt is not None and not isinstance(self.system_prompt, str):
            raise TypeError("system_prompt must be a string or None")


@dataclass(frozen=True)
class Qwen3AsrFeatureChunk:
    input_features: np.ndarray
    feature_length: int
    chunk_index: int


@dataclass(frozen=True)
class Qwen3AsrPreparedRequest:
    input_ids: np.ndarray
    feature_chunks: tuple[Qwen3AsrFeatureChunk, ...]
    audio_length_s: float


@dataclass(frozen=True)
class Qwen3AsrEncodeInputs:
    features: np.ndarray
    feature_length: int
    chunk_index: int = 0


@dataclass(frozen=True)
class Qwen3AsrEncodeOutputs:
    embeddings: np.ndarray
    feature_length: int
    chunk_index: int = 0
