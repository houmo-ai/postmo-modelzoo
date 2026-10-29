# Copyright (c) 2026 HOUMO AI
#
# File: greedy.py
# Description:
#   Stateless token selection supporting deterministic argmax and random sampling.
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

"""Stateless token selection with a shared argmax/random-sampling pipeline."""

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from postmo_engine.argmax import rebuild_from_metadata
from postmo_engine.core import SampleResult


@dataclass(frozen=True)
class SamplingParams:
    """Request-level token-selection configuration."""

    do_argmax: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_tokens_to_keep: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.do_argmax, bool):
            raise TypeError("do_argmax must be a boolean")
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
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise TypeError("seed must be an integer or None")


@dataclass
class SamplingContext:
    """Per-request sampling state owned by an Engine or sequence state."""

    params: SamplingParams = field(default_factory=SamplingParams)
    previous_tokens: tuple[int, ...] = ()
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    @classmethod
    def create(
        cls,
        params: SamplingParams | None = None,
        *,
        stream_id: int = 0,
    ) -> "SamplingContext":
        selected = params or SamplingParams()
        if isinstance(stream_id, bool) or not isinstance(stream_id, int) or stream_id < 0:
            raise ValueError("stream_id must be a non-negative integer")
        seed = (
            None
            if selected.seed is None
            else np.random.SeedSequence([selected.seed, stream_id])
        )
        return cls(params=selected, rng=np.random.default_rng(seed))

    def with_previous_tokens(self, tokens: Any) -> "SamplingContext":
        return replace(
            self,
            previous_tokens=tuple(int(token) for token in tokens),
        )


class TokenSampler:
    """Apply logits processing and select with argmax or RNG sampling."""

    def argmax(
        self,
        logits: Any,
        context: SamplingContext,
        metadata: dict[str, Any] | None = None,
    ) -> SampleResult:
        token_ids = rebuild_from_metadata(metadata)
        if token_ids is not None:
            return SampleResult(token_id=int(token_ids.reshape(-1)[-1]))
        probabilities = self.processed_probs(logits, context)
        return SampleResult(token_id=int(np.argmax(probabilities)))

    def sample(self, logits: Any, context: SamplingContext) -> SampleResult:
        """Sample by default, or select argmax when explicitly requested."""
        if context.params.do_argmax:
            return self.argmax(logits, context)
        probabilities = self.processed_probs(logits, context)
        token_id = int(context.rng.choice(probabilities.size, p=probabilities))
        return SampleResult(token_id=token_id)

    def processed_probs(
        self,
        logits: Any,
        context: SamplingContext,
    ) -> np.ndarray:
        processed = self._last_vocabulary(logits).copy()
        if processed.size == 0:
            raise ValueError("logits must not be empty")
        if not np.isfinite(processed).any():
            raise ValueError("logits must contain at least one finite value")
        self._apply_penalties(
            processed,
            context.previous_tokens,
            context.params,
        )
        self._apply_top_k(processed, context.params)
        self._apply_temperature(processed, context.params)
        probabilities = self._softmax(processed)
        self._apply_top_p(probabilities, context.params)
        return probabilities

    @staticmethod
    def _apply_penalties(
        logits: np.ndarray,
        previous_tokens: tuple[int, ...],
        params: SamplingParams,
    ) -> None:
        if not previous_tokens:
            return
        apply_repetition = params.repetition_penalty != 1.0
        apply_presence = params.presence_penalty != 0.0
        if not apply_repetition and not apply_presence:
            return
        vocabulary_size = logits.shape[0]
        for token_id in set(previous_tokens):
            if not 0 <= token_id < vocabulary_size:
                continue
            value = logits[token_id]
            if apply_repetition:
                value = (
                    value * params.repetition_penalty
                    if value < 0
                    else value / params.repetition_penalty
                )
            if apply_presence:
                value -= params.presence_penalty
            logits[token_id] = value

    @staticmethod
    def _apply_top_k(logits: np.ndarray, params: SamplingParams) -> None:
        top_k = params.top_k
        vocabulary_size = logits.shape[0]
        if top_k is None or top_k >= vocabulary_size:
            return
        keep_indices = np.argpartition(logits, vocabulary_size - top_k)[
            vocabulary_size - top_k :
        ]
        remove = np.ones(vocabulary_size, dtype=bool)
        remove[keep_indices] = False
        logits[remove] = -np.inf

    @staticmethod
    def _apply_temperature(logits: np.ndarray, params: SamplingParams) -> None:
        if params.temperature != 1.0:
            logits /= params.temperature

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        maximum = np.max(logits)
        probabilities = np.exp(logits - maximum)
        total = probabilities.sum()
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("logits do not produce a valid probability distribution")
        probabilities /= total
        return probabilities

    @staticmethod
    def _apply_top_p(
        probabilities: np.ndarray,
        params: SamplingParams,
    ) -> None:
        if params.top_p >= 1.0:
            return
        descending = np.argsort(-probabilities)
        cumulative = np.cumsum(probabilities[descending])
        cutoff = int(np.searchsorted(cumulative, params.top_p, side="left"))
        cutoff = max(cutoff, params.min_tokens_to_keep - 1)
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


def is_pure_greedy(params: SamplingParams) -> bool:
    """True when host argmax matches the on-device argmax result exactly.

    The on-device argmax selects ``argmax(logits)`` without any logits
    processing (temperature / top-k / top-p / penalties).  Those steps only
    match host greedy when they are at their identity defaults and the caller
    explicitly requested argmax.
    """
    return bool(
        params.do_argmax
        and params.temperature == 1.0
        and params.top_p == 1.0
        and params.presence_penalty == 0.0
        and params.repetition_penalty == 1.0
        and (params.top_k is None or params.top_k == 1)
    )


GreedySamplingParams = SamplingParams


class GreedySampler:
    """Compatibility wrapper for the former stateful sampling API."""

    def __init__(self, params: SamplingParams | None = None) -> None:
        self.params = params or SamplingParams()
        self._context = SamplingContext.create(self.params)
        self._sampler = TokenSampler()

    def sample(
        self,
        logits: Any,
        previous_tokens: Any | None = None,
    ) -> SampleResult:
        context = self._context.with_previous_tokens(
            () if previous_tokens is None else previous_tokens
        )
        return self._sampler.sample(logits, context)

    def argmax(
        self,
        logits: Any,
        previous_tokens: Any | None = None,
    ) -> SampleResult:
        context = self._context.with_previous_tokens(
            () if previous_tokens is None else previous_tokens
        )
        return self._sampler.argmax(logits, context)

    def processed_probs(
        self,
        logits: Any,
        previous_tokens: Any | None = None,
    ) -> np.ndarray:
        context = self._context.with_previous_tokens(
            () if previous_tokens is None else previous_tokens
        )
        return self._sampler.processed_probs(logits, context)
