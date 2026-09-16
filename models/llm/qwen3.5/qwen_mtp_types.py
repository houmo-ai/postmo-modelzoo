# Copyright (c) 2026 HOUMO AI
#
# File: qwen_mtp_types.py
# Description:
#   Qwen3.6 MTP model-local request, state, and stage data types.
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

"""Qwen MTP model-local request, state, and stage data."""

from dataclasses import dataclass, field

import numpy as np
from postmo_engine.sampling import SamplingContext


@dataclass(frozen=True)
class QwenMtpPreparedRequest:
    input_ids: np.ndarray


@dataclass(frozen=True)
class QwenMtpPrefillInputs:
    token_ids: np.ndarray
    embeddings: np.ndarray


@dataclass
class QwenMtpGenerationState:
    sampling: SamplingContext = field(default_factory=SamplingContext.create)
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    pending_token: int | None = None
    draft_anchor_hidden: np.ndarray | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class MtpPrefillResult:
    logits: np.ndarray
    anchor_hidden: np.ndarray


@dataclass(frozen=True)
class MtpStepResult:
    logits: np.ndarray
    hidden: np.ndarray


@dataclass(frozen=True)
class DraftResult:
    tokens: tuple[int, ...]
    probabilities: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class VerifyResult:
    draft_tokens: tuple[int, ...]
    accepted_count: int
    next_token: int
    next_hidden: np.ndarray
