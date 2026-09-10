# Copyright (c) 2026 HOUMO AI
#
# File: qwen_prefix_engine.py
# Description:
#   Qwen3.5 Prefix Caching orchestration for PostMo Engine.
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

"""Qwen3.5 Prefix Caching Engine using model-local PostMo components."""

from __future__ import annotations

from collections.abc import Iterator

from postmo_engine.core import (
    CapabilityAccess,
    EngineCapabilities,
    OutputChunk,
    RequestResult,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import GreedySampler, GreedySamplingParams

from qwen_engine import Qwen35Engine
from qwen_types import Qwen35Request

_E2E_SCOPE = "llm.e2e"
_TTFT_SCOPE = "llm.ttft"
_PREFILL_SCOPE = "llm.prefill"
_DECODE_SCOPE = "llm.decode"


class Qwen35PrefixCachingEngine(Qwen35Engine):
    """Reuse an exact previously committed logical prompt prefix."""

    def __init__(self, *args, enable_prefix_cache: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self._cached_input_ids: tuple[int, ...] = ()
        self._cached_images: tuple[str, ...] = ()
        self._prefix_snapshots: dict[int, dict] = {}
        self._cached_image_grid: tuple[int, ...] = ()
        self._cached_vision = None

    @classmethod
    def from_model_dir(cls, *args, enable_prefix_cache: bool = True, **kwargs):
        engine = super().from_model_dir(*args, **kwargs)
        engine.enable_prefix_cache = bool(enable_prefix_cache)
        return engine

    @property
    def capabilities(self) -> EngineCapabilities:
        base = super().capabilities
        features = dict(base.features)
        reasons = dict(base.reasons)
        features["prefix_cache"] = (
            CapabilityAccess.AVAILABLE
            if self.enable_prefix_cache
            else CapabilityAccess.BLOCKED
        )
        if self.enable_prefix_cache:
            reasons.pop("prefix_cache", None)
        else:
            reasons["prefix_cache"] = "Prefix Cache is disabled for this engine"
        return EngineCapabilities(features=features, reasons=reasons)

    @staticmethod
    def _common_prefix(left: tuple[int, ...], right: tuple[int, ...]) -> int:
        length = 0
        for previous, current in zip(left, right):
            if previous != current:
                break
            length += 1
        return length

    def _prepare(self, request: Qwen35Request, image_key: tuple[str, ...]):
        prepared = self.process.preprocess(
            request.prompt,
            images=request.images,
            system_prompt=request.system_prompt,
            user_content=request.user_content,
            enable_thinking=request.enable_thinking,
            image_after=request.image_after,
        )
        rope_delta = 0
        if prepared.uses_vision:
            image_grid = tuple(int(value) for value in prepared.image_grid_thw.reshape(-1))
            if (
                self.enable_prefix_cache
                and image_key == self._cached_images
                and image_grid == self._cached_image_grid
                and self._cached_vision is not None
            ):
                vision = self._cached_vision
            else:
                vision = self.module.run_vision(
                    prepared.vision_values,
                    prepared.image_grid_thw,
                )
                if self.enable_prefix_cache:
                    self._cached_vision = vision.copy()
                    self._cached_image_grid = image_grid
            prepared = self.process.merge_vision(prepared, vision)
            positions, rope_delta = self.process.build_vision_positions(prepared)
            prepared = prepared.__class__(
                input_ids=prepared.input_ids,
                embeddings=prepared.embeddings,
                positions=positions,
                attention_mask=prepared.attention_mask,
                vision_values=prepared.vision_values,
                image_grid_thw=prepared.image_grid_thw,
            )
        return prepared, rope_delta

    def generate(self, request: Qwen35Request) -> Iterator[OutputChunk]:
        if not isinstance(request, Qwen35Request):
            raise TypeError("request must be a Qwen35Request")
        self.last_result = None
        self.perf.start(_E2E_SCOPE)
        self.perf.start(_TTFT_SCOPE)
        e2e_open = ttft_open = True
        visible: list[int] = []
        sampled: list[int] = []
        emitted_token_count = 0
        emitted_text = ""
        sequence_no = 0
        decode_count = 0
        stop_reason = StopReason.MAX_NEW_TOKENS
        max_new_tokens = request.max_new_tokens or self.module.context_max_length
        try:
            self.capabilities.require("text")
            if request.images:
                self.capabilities.require("vision")
            if request.keep_history:
                self.capabilities.require("keep_history")
            if not request.keep_history:
                self.clear_session()
            image_key = tuple(str(value) for value in request.images)
            prepared, rope_delta = self._prepare(request, image_key)
            input_ids = tuple(int(value) for value in prepared.input_ids.reshape(-1))
            restored = 0
            if (
                self.enable_prefix_cache
                and self._cached_images == image_key
                and self._cached_input_ids
            ):
                matched = self._common_prefix(self._cached_input_ids, input_ids)
                reusable = [
                    length for length in self._prefix_snapshots
                    if length <= matched and length < len(input_ids)
                ]
                restored = max(reusable, default=0)
                if restored:
                    self.module.restore_prefix_state(self._prefix_snapshots[restored])
                self._prefix_snapshots = {
                    length: snapshot for length, snapshot in self._prefix_snapshots.items()
                    if length <= restored
                }
            if restored:
                suffix = prepared.__class__(
                    input_ids=prepared.input_ids[:, restored:],
                    embeddings=prepared.embeddings[:, restored:],
                    positions=prepared.positions[:, restored:] - restored,
                    attention_mask=prepared.attention_mask[:, restored:],
                    vision_values=prepared.vision_values,
                    image_grid_thw=prepared.image_grid_thw,
                )
                prefill_inputs = self.process.build_prefill_inputs(suffix)
            else:
                prefill_inputs = self.process.build_prefill_inputs(prepared)
            with self.perf.scope(_PREFILL_SCOPE):
                outputs = self.module.prefill(
                    prefill_inputs,
                    snapshot_callback=(lambda length, snapshot: self._prefix_snapshots.__setitem__(length, snapshot))
                    if self.enable_prefix_cache else None,
                )
            if self.enable_prefix_cache:
                self._cached_input_ids = input_ids
                self._cached_images = image_key
            token = self.sampler.sample(
                self.process.process_prefill_outputs(outputs),
                previous_tokens=sampled,
            ).token_id
            sampled.append(token)
            self.perf.end(_TTFT_SCOPE)
            ttft_open = False
            if token in self.process.eos_token_ids:
                stop_reason = StopReason.EOS
            else:
                visible.append(token)
                delta = self.process.decode_text(tuple(visible), emitted_text)
                if delta:
                    chunk_tokens = tuple(visible[emitted_token_count:])
                    emitted_token_count = len(visible)
                    emitted_text += delta
                    sequence_no += 1
                    self.perf.end(_E2E_SCOPE)
                    e2e_open = False
                    yield OutputChunk(
                        request.request_id,
                        sequence_no,
                        delta,
                        chunk_tokens,
                        False,
                    )
                    self.perf.start(_E2E_SCOPE)
                    e2e_open = True
            while token not in self.process.eos_token_ids and len(sampled) < max_new_tokens:
                if self.module.remaining_context <= 0:
                    stop_reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope(_DECODE_SCOPE):
                    token = self.sampler.sample(
                        self.process.process_decode_outputs(
                            self.module.decode(
                                self.process.build_decode_inputs(
                                    token,
                                    position=self.module.context_length + rope_delta,
                                )
                            )
                        ),
                        previous_tokens=sampled,
                    ).token_id
                decode_count += 1
                sampled.append(token)
                if token in self.process.eos_token_ids:
                    stop_reason = StopReason.EOS
                    break
                visible.append(token)
                delta = self.process.decode_text(tuple(visible), emitted_text)
                if delta:
                    chunk_tokens = tuple(visible[emitted_token_count:])
                    emitted_token_count = len(visible)
                    emitted_text += delta
                    sequence_no += 1
                    self.perf.end(_E2E_SCOPE)
                    e2e_open = False
                    yield OutputChunk(
                        request.request_id,
                        sequence_no,
                        delta,
                        chunk_tokens,
                        False,
                    )
                    self.perf.start(_E2E_SCOPE)
                    e2e_open = True
            remainder = self.process.decode_text(tuple(visible), emitted_text, final=True)
            if remainder:
                chunk_tokens = tuple(visible[emitted_token_count:])
                emitted_token_count = len(visible)
                sequence_no += 1
                self.perf.end(_E2E_SCOPE)
                e2e_open = False
                yield OutputChunk(
                    request.request_id,
                    sequence_no,
                    remainder,
                    chunk_tokens,
                    False,
                )
                self.perf.start(_E2E_SCOPE)
                e2e_open = True
            if stop_reason is StopReason.MAX_NEW_TOKENS and len(sampled) >= max_new_tokens:
                stop_reason = StopReason.MAX_NEW_TOKENS
            sequence_no += 1
            self.last_result = RequestResult(
                request.request_id, stop_reason, len(input_ids), len(sampled),
                len(visible), decode_count, sequence_no,
            )
            self.perf.set_metrics(
                "llm",
                input_tokens=len(input_ids),
                output_tokens=len(sampled),
                decode_tokens=decode_count,
                restored_prefix_tokens=restored,
            )
            self.perf.end(_E2E_SCOPE)
            e2e_open = False
            yield OutputChunk(request.request_id, sequence_no, "", (), True, stop_reason)
        finally:
            if ttft_open:
                self.perf.end(_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_E2E_SCOPE)


__all__ = ["Qwen35PrefixCachingEngine"]
