# Copyright (c) 2026 HOUMO AI
#
# File: qwen_dflash_types.py
# Description:
#   Qwen3.8-27B DFlash2 speculative decoding value types.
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

"""DFlash2 speculative decoding result and state value types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from postmo_engine.sampling import SamplingContext, SamplingParams


@dataclass(frozen=True)
class DflashPrefillResult:
    logits: np.ndarray


@dataclass(frozen=True)
class DflashDraftResult:
    candidate_ids: np.ndarray
    first_scores: np.ndarray
    transition_scores: np.ndarray


@dataclass(frozen=True)
class DflashVerifyResult:
    logits: np.ndarray


@dataclass
class DflashGenerationState:
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    sampling: SamplingContext = field(
        default_factory=lambda: SamplingContext.create(SamplingParams())
    )
    input_tokens: int = 0
    dflash_rounds: int = 0
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    accepted_draft_tokens: int = 0


@dataclass
class DflashMultimodalPrepared:
    """Tokenized multimodal input plus the raw vision payload for merging."""

    input_ids: np.ndarray
    pixel_values: Any | None = None
    image_grid_thw: Any | None = None
    prepared: Any | None = None