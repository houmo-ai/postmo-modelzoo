# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_forcedaligner_types.py
# Description:
#   Runtime-independent request, stage, and result types for Qwen3 ForcedAligner.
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

"""Model-local, runtime-independent Qwen3 ForcedAligner types."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from postmo_engine.core import OutputChunk


@dataclass(frozen=True)
class Qwen3ForceAlignRequest:
    request_id: str
    audio: str | Path | np.ndarray
    text: str
    language: str = "Chinese"

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if self.audio is None:
            raise ValueError("audio must not be empty")
        if not isinstance(self.audio, (str, Path, np.ndarray)):
            raise TypeError("audio must be a path or numpy array")
        if isinstance(self.audio, str) and not self.audio:
            raise ValueError("audio path must not be empty")
        if isinstance(self.audio, np.ndarray) and self.audio.size == 0:
            raise ValueError("audio must not be empty")
        if not isinstance(self.text, str) or not self.text:
            raise ValueError("text must be a non-empty string")
        if not isinstance(self.language, str) or not self.language:
            raise ValueError("language must be a non-empty string")


@dataclass(frozen=True)
class Qwen3ForceAlignPreparedRequest:
    input_ids: np.ndarray
    features: np.ndarray
    feature_length: int
    words: tuple[str, ...]
    audio_length_s: float


@dataclass(frozen=True)
class Qwen3ForceAlignEncodeInputs:
    features: np.ndarray
    feature_length: int


@dataclass(frozen=True)
class Qwen3ForceAlignEncodeOutputs:
    embeddings: np.ndarray
    feature_length: int


@dataclass(frozen=True)
class Qwen3ForceAlignPrefillInputs:
    embeddings: np.ndarray
    input_ids: np.ndarray
    input_length: int


@dataclass(frozen=True)
class Qwen3ForceAlignPrefillOutputs:
    logits: np.ndarray
    input_ids: np.ndarray


@dataclass(frozen=True)
class Qwen3ForceAlignedWord:
    text: str
    start_time: float
    end_time: float


@dataclass(frozen=True)
class Qwen3ForceAlignOutputChunk(OutputChunk):
    word: Qwen3ForceAlignedWord | None = None
