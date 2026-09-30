# Copyright (c) 2026 HOUMO AI
#
# File: qwen_prefix.py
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
from dataclasses import replace

from postmo_engine.core import (
    OutputChunk,
    RequestResult,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext

from qwen import HmQwen35Engine
from qwen_shared import HmQwen35Request, _local_dump_images

_E2E_SCOPE = "llm.e2e"
_TTFT_SCOPE = "llm.ttft"
_PREFILL_SCOPE = "llm.prefill"
_DECODE_SCOPE = "llm.decode"


class HmQwen35PrefixCachingEngine(HmQwen35Engine):
    """Reuse an exact previously committed logical prompt prefix."""

    def __init__(self, *args, enable_prefix_cache: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.enable_prefix_cache = bool(enable_prefix_cache)
        self._cached_input_ids: tuple[int, ...] = ()
        self._cached_images: tuple[str, ...] = ()
        self._prefix_snapshots: dict[int, dict] = {}
        self._cached_image_grid: tuple[int, ...] = ()
        self._cached_vision = None
        self._perf_input_tokens = 0
        self._perf_output_tokens = 0
        self._perf_decode_tokens = 0

    @classmethod
    def from_model_dir(cls, *args, enable_prefix_cache: bool = True, **kwargs):
        engine = super().from_model_dir(*args, **kwargs)
        engine.enable_prefix_cache = bool(enable_prefix_cache)
        return engine

    @staticmethod
    def _common_prefix(left: tuple[int, ...], right: tuple[int, ...]) -> int:
        length = 0
        for previous, current in zip(left, right):
            if previous != current:
                break
            length += 1
        return length

    def _prepare(self, request: HmQwen35Request, image_key: tuple[str, ...]):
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
            prepared = replace(prepared, positions=positions)
        return prepared, rope_delta

    def generate(self, request: HmQwen35Request) -> Iterator[OutputChunk]:
        if not isinstance(request, HmQwen35Request):
            raise TypeError("request must be an HmQwen35Request")
        if request.images and not self.module.vision_models:
            raise ValueError("no Qwen3.5 Vision graphs are loaded")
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
        sampling = SamplingContext.create(self.sampling_params)
        dump_session = None
        try:
            if not request.keep_history:
                self.clear_session()
            if self.checkpoint_writer is not None:
                dump_session = self.checkpoint_writer.begin(
                    request.request_id,
                    dump_type="qwen35_prefix_prefill",
                )
                system_prompt = (
                    self.process.system_prompt
                    if request.system_prompt is None
                    else request.system_prompt
                )
                dump_session.write_request(
                    prompt=request.prompt,
                    system_prompt=system_prompt,
                    images=_local_dump_images(tuple(request.images)),
                    enable_thinking=request.enable_thinking,
                    image_after=request.image_after,
                )
            image_key = tuple(str(value) for value in request.images)
            prepared, rope_delta = self._prepare(request, image_key)
            input_ids = tuple(int(value) for value in prepared.input_ids.reshape(-1))
            if dump_session is not None:
                dump_session.write_rendered_prompt(prepared.rendered_prompt)
                dump_session.write_input_ids(
                    prepared.input_ids,
                    tokenizer=None
                    if self.process.tokenizer_path is None
                    else str(self.process.tokenizer_path),
                )
            matched = 0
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
                    dump_session=dump_session,
                )
            if dump_session is not None:
                dump_session.write_execution_metadata(
                    {
                        "mode": "prefix_caching",
                        "prefix_cache_enabled": self.enable_prefix_cache,
                        "matched_tokens": matched,
                        "restored_tokens": restored,
                        "replay_tokens": matched - restored,
                        "suffix_tokens": len(input_ids) - matched,
                        "runtime_prefill_start": restored,
                        "runtime_prefill_tokens": prefill_inputs.input_length,
                    }
                )
                dump_session.complete()
                dump_session = None
            if self.enable_prefix_cache:
                self._cached_input_ids = input_ids
                self._cached_images = image_key
            token = self.process.sample_prefill_outputs(
                outputs,
                sampling.with_previous_tokens(sampled),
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
                    token = self.process.sample_decode_outputs(
                        self.module.decode(
                            self.process.build_decode_inputs(
                                token,
                                position=self.module.context_length + rope_delta,
                            )
                        ),
                        sampling.with_previous_tokens(sampled),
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
            self._perf_input_tokens += len(input_ids)
            self._perf_output_tokens += len(sampled)
            self._perf_decode_tokens += decode_count
            self.perf.set_metrics(
                "llm",
                input_tokens=self._perf_input_tokens,
                output_tokens=self._perf_output_tokens,
                decode_tokens=self._perf_decode_tokens,
                restored_prefix_tokens=restored,
            )
            self.perf.end(_E2E_SCOPE)
            e2e_open = False
            yield OutputChunk(request.request_id, sequence_no, "", (), True, stop_reason)
        finally:
            if dump_session is not None:
                dump_session.abort()
            if ttft_open:
                self.perf.end(_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_E2E_SCOPE)


__all__ = ["HmQwen35PrefixCachingEngine"]
