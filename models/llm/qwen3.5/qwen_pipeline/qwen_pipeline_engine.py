# Copyright (c) 2026 HOUMO AI
#
# File: qwen_pipeline_engine.py
# Description:
#   Qwen3.8 Pipeline PostMo request orchestration, sampling, and streaming.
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

"""PostMo Engine orchestration for the two-stage Qwen3.8 pipeline."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from postmo_engine.backend import TcimBackend
from postmo_engine.core import (
    CapabilityAccess,
    EngineCapabilities,
    EngineRequest,
    OutputChunk,
    PostMoEngine,
    RequestResult,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import GreedySampler, GreedySamplingParams

from qwen_pipeline_module import QwenPipelineModule
from qwen_pipeline_process import QwenPipelineProcess

_LLM_E2E_SCOPE = "llm.e2e"
_LLM_TTFT_SCOPE = "llm.ttft"


@dataclass(frozen=True)
class QwenPipelineEngineRequest:
    request_id: str
    prompt: str
    max_new_tokens: int
    images: tuple[Any, ...] = ()
    system_prompt: str | None = None
    image_after: bool = False


class QwenPipelineEngine(PostMoEngine):
    def __init__(self, process, module, *, sampler=None, perf=None):
        self.process = process
        self.module = module
        self.sampler = sampler or GreedySampler()
        self.perf = perf if perf is not None else module.perf
        self.last_result = None

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        model_prefix: str,
        tokenizer_path: str | Path,
        embedding_path: str | Path,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        ndevice: int = 2,
        batch: int = 1,
        sampling_params: GreedySamplingParams | None = None,
        perf: bool = False,
    ) -> "QwenPipelineEngine":
        if ndevice != 2:
            raise ValueError("QwenPipelineEngine requires ndevice=2")
        if batch != 1:
            raise ValueError("QwenPipelineEngine only supports batch=1")
        tracker = PerfTracker.create(enabled=perf)
        backend = TcimBackend(perf=tracker)
        module = QwenPipelineModule(
            backend,
            model_dir,
            model_prefix,
            vision_paths=vision_paths,
            vision_min_pixels=vision_min_pixels,
            num_position_embeddings=num_position_embeddings,
            visual_rope_cache_length=visual_rope_cache_length,
            patch_size=patch_size,
            perf=tracker,
        )
        process = QwenPipelineProcess(
            tokenizer_path,
            embedding_path,
            module.embedding_size,
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=module.vision_patch_capacity * patch_size**2,
            patch_size=patch_size,
        )
        return cls(
            process,
            module,
            sampler=GreedySampler(sampling_params),
            perf=tracker,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            features={
                "text": CapabilityAccess.AVAILABLE,
                "chunked_prefill": CapabilityAccess.AVAILABLE,
                "greedy_sampling": CapabilityAccess.AVAILABLE,
                "vision": CapabilityAccess.AVAILABLE,
                "keep_history": CapabilityAccess.BLOCKED,
            },
            reasons={
                "keep_history": "each request resets both pipeline stages",
            },
        )

    def clear_session(self) -> None:
        self.module.clear_session()

    def worker_perf_reports(self):
        """Return Backend-owned timing snapshots for the two pipeline stages."""
        return self.module.worker_perf_reports()

    def generate(self, request: EngineRequest | QwenPipelineEngineRequest) -> Iterator[OutputChunk]:
        if isinstance(request, QwenPipelineEngineRequest):
            request_id = request.request_id
            prompt = request.prompt
            max_new_tokens = request.max_new_tokens
            images = request.images
            system_prompt = request.system_prompt
            image_after = request.image_after
        elif isinstance(request, EngineRequest):
            request_id = request.request_id
            prompt = request.prompt
            max_new_tokens = request.max_new_tokens
            images = ()
            system_prompt = None
            image_after = False
        else:
            raise TypeError("request must be an EngineRequest or QwenPipelineEngineRequest")
        if system_prompt is None:
            system_prompt = "介绍一下这些图片" if images else "You are a helpful assistant."
        self.perf.start(_LLM_E2E_SCOPE)
        self.perf.start(_LLM_TTFT_SCOPE)
        e2e_open = True
        ttft_open = True
        completed = False
        try:
            self.clear_session()
            prepared = self.process.preprocess(
                prompt,
                images=images,
                system_prompt=system_prompt,
                image_after=image_after,
            )
            rope_delta = 0
            if prepared.uses_vision:
                with self.perf.scope("llm.vision"):
                    vision_output = self.module.run_vision(
                        prepared.vision_values,
                        prepared.image_grid_thw,
                    )
                prepared = self.process.merge_vision(prepared, vision_output)
                positions, rope_delta = self.process.build_vision_positions(prepared)
                prepared = prepared.__class__(
                    input_ids=prepared.input_ids,
                    embeddings=prepared.embeddings,
                    positions=positions,
                    attention_mask=prepared.attention_mask,
                    vision_values=prepared.vision_values,
                    image_grid_thw=prepared.image_grid_thw,
                )
            prefill_inputs = self.process.build_prefill_inputs(prepared)
            with self.perf.scope("llm.prefill"):
                prefill_outputs = self.module.prefill(prefill_inputs)
            token = self.sampler.sample(
                self.process.process_prefill_outputs(prefill_outputs)
            ).token_id
            sampled = [token]
            visible = []
            emitted = ""
            sequence = 0
            decode_count = 0
            stop_reason = StopReason.MAX_NEW_TOKENS
            self.perf.end(_LLM_TTFT_SCOPE)
            ttft_open = False
            while True:
                if token in self.process.eos_token_ids:
                    stop_reason = StopReason.EOS
                    break
                visible.append(token)
                delta = self.process.decode_text(tuple(visible), emitted)
                if delta:
                    emitted += delta
                    sequence += 1
                    self.perf.end(_LLM_E2E_SCOPE)
                    e2e_open = False
                    yield OutputChunk(request_id, sequence, delta, (token,), False)
                    self.perf.start(_LLM_E2E_SCOPE)
                    e2e_open = True
                if len(sampled) >= max_new_tokens:
                    break
                if self.module.remaining_context <= 0:
                    stop_reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope("llm.decode"):
                    outputs = self.module.decode(
                        self.process.build_decode_inputs(
                            token,
                            position=self.module.context_length + rope_delta,
                        )
                    )
                    decode_count += 1
                    token = self.sampler.sample(
                        self.process.process_decode_outputs(outputs),
                        previous_tokens=sampled,
                    ).token_id
                sampled.append(token)
            remainder = self.process.decode_text(tuple(visible), emitted, final=True)
            if remainder:
                sequence += 1
                self.perf.end(_LLM_E2E_SCOPE)
                e2e_open = False
                yield OutputChunk(request_id, sequence, remainder, (), False)
                self.perf.start(_LLM_E2E_SCOPE)
                e2e_open = True
            sequence += 1
            self.last_result = RequestResult(
                request_id,
                stop_reason,
                prefill_inputs.input_length,
                len(sampled),
                len(visible),
                decode_count,
                sequence,
            )
            self.perf.set_metrics(
                "llm",
                input_tokens=prefill_inputs.input_length,
                output_tokens=len(sampled),
                decode_tokens=decode_count,
            )
            completed = True
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
                e2e_open = False
            yield OutputChunk(request_id, sequence, "", (), True, stop_reason)
        finally:
            if ttft_open:
                self.perf.end(_LLM_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
            if not completed:
                self.clear_session()
