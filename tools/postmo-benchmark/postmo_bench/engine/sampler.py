# Copyright (c) 2026 HOUMO AI
#
# File: sampler.py
# Description:
#   Host-side token sampling (argmax / temperature / top-k / top-p /
#   penalties). Semantics mirror the former postmo_engine greedy sampler
#   exactly so results stay comparable with the vendored engine.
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
"""Host-side token sampling (argmax / temperature / top-k / top-p / penalties).

Semantics mirror the former postmo_engine greedy sampler exactly so results
stay comparable with the vendored engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SamplingParams:
    do_argmax: bool = False
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0
    min_tokens_to_keep: int = 1
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature must be greater than 0")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be greater than 0 or None")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in the interval (0, 1]")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be greater than 0")


def is_pure_greedy(params: SamplingParams) -> bool:
    """True when host argmax matches on-device argmax (identity processing)."""
    return bool(
        params.do_argmax
        and params.temperature == 1.0
        and params.top_p == 1.0
        and params.presence_penalty == 0.0
        and params.repetition_penalty == 1.0
        and (params.top_k is None or params.top_k == 1)
    )


def _last_vocabulary(logits: Any) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    if values.ndim == 0:
        raise ValueError("logits must have a vocabulary dimension")
    return values.reshape(-1, values.shape[-1])[-1]


def _apply_penalties(logits: np.ndarray, previous: tuple[int, ...], p: SamplingParams) -> None:
    if not previous:
        return
    apply_repetition = p.repetition_penalty != 1.0
    apply_presence = p.presence_penalty != 0.0
    if not apply_repetition and not apply_presence:
        return
    for token_id in set(previous):
        if not 0 <= token_id < logits.shape[0]:
            continue
        value = logits[token_id]
        if apply_repetition:
            value = value * p.repetition_penalty if value < 0 else value / p.repetition_penalty
        if apply_presence:
            value -= p.presence_penalty
        logits[token_id] = value


def _apply_top_k(logits: np.ndarray, p: SamplingParams) -> None:
    if p.top_k is None or p.top_k >= logits.shape[0]:
        return
    keep = np.argpartition(logits, logits.shape[0] - p.top_k)[logits.shape[0] - p.top_k :]
    mask = np.ones(logits.shape[0], dtype=bool)
    mask[keep] = False
    logits[mask] = -np.inf


def _softmax(logits: np.ndarray) -> np.ndarray:
    maximum = np.max(logits)
    probabilities = np.exp(logits - maximum)
    total = probabilities.sum()
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("logits do not produce a valid probability distribution")
    return probabilities / total


def _apply_top_p(probabilities: np.ndarray, p: SamplingParams) -> None:
    if p.top_p >= 1.0:
        return
    descending = np.argsort(-probabilities)
    cumulative = np.cumsum(probabilities[descending])
    cutoff = int(np.searchsorted(cumulative, p.top_p, side="left"))
    cutoff = max(cutoff, p.min_tokens_to_keep - 1)
    cutoff = min(cutoff, probabilities.size - 1)
    keep = np.zeros(probabilities.shape[0], dtype=bool)
    keep[descending[: cutoff + 1]] = True
    probabilities[~keep] = 0.0
    probabilities /= probabilities.sum()


def processed_probs(logits: Any, params: SamplingParams, previous: tuple[int, ...] = ()) -> np.ndarray:
    processed = _last_vocabulary(logits).copy()
    if processed.size == 0:
        raise ValueError("logits must not be empty")
    if not np.isfinite(processed).any():
        raise ValueError("logits must contain at least one finite value")
    _apply_penalties(processed, previous, params)
    _apply_top_k(processed, params)
    if params.temperature != 1.0:
        processed /= params.temperature
    probabilities = _softmax(processed)
    _apply_top_p(probabilities, params)
    return probabilities


def sample(logits: Any, params: SamplingParams, previous: tuple[int, ...], rng: np.random.Generator) -> int:
    if params.do_argmax:
        return int(np.argmax(processed_probs(logits, params, previous)))
    probabilities = processed_probs(logits, params, previous)
    return int(rng.choice(probabilities.size, p=probabilities))


def make_rng(params: SamplingParams, stream_id: int = 0) -> np.random.Generator:
    seed = None if params.seed is None else np.random.SeedSequence([params.seed, stream_id])
    return np.random.default_rng(seed)
