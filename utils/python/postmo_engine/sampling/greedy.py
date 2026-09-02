# Copyright (c) 2026 HOUMO AI
#
# File: greedy.py
# Description:
#   Greedy token sampling with the Houmo logits-processing semantics.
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

"""Deterministic token selection with optional logits processing.

The sampler preserves the existing Houmo greedy pipeline: repetition penalty,
presence penalty, top-k, temperature, top-p, and final argmax. These options
remain deterministic; they do not enable random sampling.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from postmo_engine.core import SampleResult


@dataclass(frozen=True)
class GreedySamplingParams:
    """Configuration for deterministic argmax token selection."""

    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_tokens_to_keep: int = 1

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be greater than 0")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be greater than 0 or None")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in the interval (0, 1]")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be greater than 0")
        if self.min_tokens_to_keep <= 0:
            raise ValueError("min_tokens_to_keep must be greater than 0")


class GreedySampler:
    """Apply optional processing and deterministically select with argmax."""

    def __init__(self, params: GreedySamplingParams | None = None) -> None:
        self.params = params or GreedySamplingParams()

    def sample(
        self,
        logits: Any,
        previous_tokens: Any | None = None,
    ) -> SampleResult:
        values = self._last_vocabulary(logits)
        if values.size == 0:
            raise ValueError("logits must not be empty")
        if not np.isfinite(values).any():
            raise ValueError("logits must contain at least one finite value")
        previous_tokens = [] if previous_tokens is None else list(previous_tokens)
        if self.params.top_k == 1:
            processed = values.copy()
            self._apply_penalties(processed, previous_tokens)
            return SampleResult(token_id=int(np.argmax(processed)))
        return SampleResult(token_id=int(np.argmax(self.processed_probs(values, previous_tokens))))

    def processed_probs(
        self,
        logits: Any,
        previous_tokens: Any | None = None,
    ) -> np.ndarray:
        """Return normalized probabilities used by the final argmax."""
        processed = self._last_vocabulary(logits).copy()
        if processed.size == 0:
            raise ValueError("logits must not be empty")
        if not np.isfinite(processed).any():
            raise ValueError("logits must contain at least one finite value")
        previous_tokens = [] if previous_tokens is None else list(previous_tokens)
        self._apply_penalties(processed, previous_tokens)
        self._apply_top_k(processed)
        self._apply_temperature(processed)
        probabilities = self._softmax(processed)
        self._apply_top_p(probabilities)
        return probabilities

    def _apply_penalties(self, logits: np.ndarray, previous_tokens) -> None:
        if not previous_tokens:
            return
        apply_repetition = self.params.repetition_penalty != 1.0
        apply_presence = self.params.presence_penalty != 0.0
        if not apply_repetition and not apply_presence:
            return
        vocabulary_size = logits.shape[0]
        for token_id in {int(token) for token in previous_tokens}:
            if not 0 <= token_id < vocabulary_size:
                continue
            value = logits[token_id]
            if apply_repetition:
                value = (
                    value * self.params.repetition_penalty
                    if value < 0
                    else value / self.params.repetition_penalty
                )
            if apply_presence:
                value -= self.params.presence_penalty
            logits[token_id] = value

    def _apply_top_k(self, logits: np.ndarray) -> None:
        top_k = self.params.top_k
        vocabulary_size = logits.shape[0]
        if top_k is None or top_k >= vocabulary_size:
            return
        keep_indices = np.argpartition(logits, vocabulary_size - top_k)[
            vocabulary_size - top_k :
        ]
        remove = np.ones(vocabulary_size, dtype=bool)
        remove[keep_indices] = False
        logits[remove] = -np.inf

    def _apply_temperature(self, logits: np.ndarray) -> None:
        if self.params.temperature != 1.0:
            logits /= self.params.temperature

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        maximum = np.max(logits)
        probabilities = np.exp(logits - maximum)
        total = probabilities.sum()
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("logits do not produce a valid probability distribution")
        probabilities /= total
        return probabilities

    def _apply_top_p(self, probabilities: np.ndarray) -> None:
        if self.params.top_p >= 1.0:
            return
        descending = np.argsort(-probabilities)
        cumulative = np.cumsum(probabilities[descending])
        cutoff = int(np.searchsorted(cumulative, self.params.top_p, side="left"))
        cutoff = max(cutoff, self.params.min_tokens_to_keep - 1)
        cutoff = min(cutoff, probabilities.size - 1)
        keep = np.zeros(probabilities.shape[0], dtype=bool)
        keep[descending[: cutoff + 1]] = True
        probabilities[~keep] = 0.0
        probabilities /= probabilities.sum()

    @staticmethod
    def _last_vocabulary(logits: Any) -> np.ndarray:
        values = np.asarray(logits, dtype=np.float32)
        if values.ndim == 0:
            raise ValueError("logits must have a vocabulary dimension")
        return values.reshape(-1, values.shape[-1])[-1]
