# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_asr_engine.py
# Description:
#   Model-local Qwen3-ASR audio-chunk orchestration and streaming.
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

"""Model-local Qwen3-ASR audio-chunk orchestration and streaming."""

from __future__ import annotations

from collections.abc import Iterator

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.core import (
    CapabilityAccess,
    EngineCapabilities,
    OutputChunk,
    PostMoEngine,
    RequestResult,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import GreedySampler, GreedySamplingParams
from qwen3_asr_module import Qwen3AsrModule
from qwen3_asr_process import Qwen3AsrProcess
from qwen3_asr_types import Qwen3AsrRequest


class Qwen3AsrEngine(PostMoEngine):
    """Own request loops; Process samples and Module owns device context."""

    def __init__(self, process: Qwen3AsrProcess, module: Qwen3AsrModule, *, perf=None):
        self.process = process
        self.module = module
        self.perf = perf if perf is not None else getattr(module, "perf", None)
        if self.perf is None:
            self.perf = PerfTracker.create(enabled=False)
        self.last_result: RequestResult | None = None
        self.sampler = GreedySampler(process.sampling_params)
        self._active = False

    @classmethod
    def from_paths(
        cls,
        encode_path,
        prefill_path,
        decode_path,
        embedding_path,
        processor_path,
        *,
        ndevice: int = 1,
        batch: int = 1,
        sampling_params: GreedySamplingParams | None = None,
        perf: bool | PerfTracker = False,
        backend: PostMoBackend | None = None,
    ) -> Qwen3AsrEngine:
        if isinstance(batch, bool) or not isinstance(batch, int) or batch != 1:
            raise ValueError("Qwen3AsrEngine only supports batch=1")
        if isinstance(ndevice, bool) or not isinstance(ndevice, int) or ndevice not in (1, 2):
            raise ValueError("Qwen3AsrEngine only supports ndevice=1 or 2")
        if backend is not None:
            tracker = backend.perf
            if isinstance(perf, PerfTracker) and perf is not tracker:
                raise ValueError("perf must be the injected backend's tracker")
        else:
            tracker = perf if isinstance(perf, PerfTracker) else PerfTracker.create(enabled=perf)
        with tracker.scope("asr.init"):
            if backend is None:
                backend = TcimBackend(perf=tracker)
            from hmatc.python.get_hm_devices import get_hm_devices

            weight_manager = backend.create_weight_manager(device_ids=tuple(get_hm_devices(ndevice)))
            module = Qwen3AsrModule(
                backend,
                encode_path,
                prefill_path,
                decode_path,
                weight_manager=weight_manager,
                perf=tracker,
            )
            process = Qwen3AsrProcess(
                processor_path,
                embedding_path,
                module.embedding_size,
                module.encode_feature_length,
                sampling_params=sampling_params,
                perf=tracker,
            )
        return cls(process, module, perf=tracker)

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            features={
                "asr": CapabilityAccess.AVAILABLE,
                "audio_chunking": CapabilityAccess.AVAILABLE,
                "chunked_prefill": CapabilityAccess.AVAILABLE,
                "greedy_sampling": CapabilityAccess.AVAILABLE,
                "incremental_audio": CapabilityAccess.BLOCKED,
                "keep_history": CapabilityAccess.BLOCKED,
                "continuous_batching": CapabilityAccess.BLOCKED,
            },
            reasons={
                "incremental_audio": "only complete offline audio requests are supported",
                "keep_history": "audio chunks use independent model sessions",
                "continuous_batching": "only batch-1 sequential requests are supported",
            },
        )

    @property
    def context_max_length(self) -> int:
        return self.module.context_max_length

    def clear_session(self) -> None:
        self.module.clear_session()

    def set_sampling_params(self, params: GreedySamplingParams) -> None:
        if self._active:
            raise RuntimeError("cannot change sampling during an active request")
        self.sampler = GreedySampler(params)

    def generate(self, request: Qwen3AsrRequest) -> Iterator[OutputChunk]:
        if self._active:
            raise RuntimeError("Qwen3AsrEngine already has an active request")
        self.capabilities.require("asr")
        self._active = True
        self.last_result = None
        completed = False
        ttft_open = e2e_open = False
        ttft_paused = False
        input_tokens = prefill_tokens = output_tokens = decode_tokens = 0
        visible_count = chunk_count = sequence_no = 0
        stop_reason = StopReason.ERROR
        try:
            self.clear_session()
            self.perf.reset(
                preserve_prefixes=(
                    "asr.init",
                    "asr.load",
                )
            )
            e2e_span = self.perf.start_span("asr.e2e")
            e2e_open = True
            ttft_span = self.perf.start_span("asr.ttft")
            ttft_open = True
            if not isinstance(request, Qwen3AsrRequest):
                raise TypeError("request must be a Qwen3AsrRequest")
            if not isinstance(request.request_id, str) or not request.request_id:
                raise ValueError("request_id must be a non-empty string")
            if request.audio is None:
                raise ValueError("audio must not be empty")
            limit = request.max_new_tokens
            if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
                raise ValueError("max_new_tokens must be a positive integer")
            system_prompt = request.system_prompt
            if system_prompt is None:
                system_prompt = "You are a helpful assistant."
            prepared = self.process.preprocess(request.audio, system_prompt=system_prompt)
            self.perf.set_audio_length(prepared.audio_length_s)
            for feature_chunk in prepared.feature_chunks:
                # Each audio chunk is an independent prompt and KV-cache session.
                if chunk_count:
                    self.clear_session()
                chunk_count += 1
                sampled: list[int] = []
                visible: list[int] = []
                emitted_text = ""
                emitted_count = 0
                with self.perf.scope("asr.encode"):
                    encode_inputs = self.process.build_encode_inputs(feature_chunk)
                    encode_outputs = self.module.encode(encode_inputs)
                    prefill_inputs = self.process.merge_encode(prepared, encode_outputs)
                input_tokens += len(prepared.input_ids.reshape(-1))
                with self.perf.scope("asr.prefill"):
                    outputs = self.module.prefill(prefill_inputs)
                    prefill_tokens += prefill_inputs.input_length
                    logits = self.process.process_prefill_outputs(outputs)
                    token = self.sampler.sample(logits).token_id
                if ttft_open and not ttft_paused:
                    self.perf.pause(ttft_span)
                    ttft_paused = True
                while True:
                    sampled.append(token)
                    output_tokens += 1
                    if token in self.process.eos_token_ids:
                        stop_reason = StopReason.EOS
                        break
                    visible.append(token)
                    visible_count += 1
                    delta = self.process.decode_text(tuple(visible), emitted_text)
                    if delta:
                        sequence_no += 1
                        chunk_tokens = tuple(visible[emitted_count:])
                        emitted_count = len(visible)
                        emitted_text += delta
                        self.perf.pause(e2e_span)
                        e2e_open = False
                        yield OutputChunk(request.request_id, sequence_no, delta, chunk_tokens, False)
                        self.perf.resume(e2e_span)
                        e2e_open = True
                    if limit is not None and len(sampled) >= limit:
                        stop_reason = StopReason.MAX_NEW_TOKENS
                        break
                    if self.module.remaining_context <= 0:
                        stop_reason = StopReason.CONTEXT_CAPACITY
                        break
                    with self.perf.scope("asr.decode"):
                        outputs = self.module.decode(self.process.build_decode_inputs(token))
                        decode_tokens += 1
                        logits = self.process.process_decode_outputs(outputs)
                        token = self.sampler.sample(logits, previous_tokens=tuple(sampled)).token_id
                delta = self.process.decode_text(tuple(visible), emitted_text, final=True)
                pending_tokens = tuple(visible[emitted_count:])
                if delta or pending_tokens:
                    sequence_no += 1
                    self.perf.pause(e2e_span)
                    e2e_open = False
                    yield OutputChunk(request.request_id, sequence_no, delta, pending_tokens, False)
                    self.perf.resume(e2e_span)
                    e2e_open = True
            if not chunk_count:
                raise ValueError("audio produced no feature chunks")
            self.perf.end(ttft_span)
            ttft_open = False
            sequence_no += 1
            self.last_result = RequestResult(
                request.request_id,
                stop_reason,
                input_tokens,
                output_tokens,
                visible_count,
                decode_tokens,
                sequence_no,
            )
            self.perf.set_metrics(
                "asr",
                input_tokens=input_tokens,
                prefill_tokens=prefill_tokens,
                output_tokens=output_tokens,
                decode_tokens=decode_tokens,
                chunk_count=chunk_count,
            )
            completed = True
            self.perf.pause(e2e_span)
            e2e_open = False
            yield OutputChunk(request.request_id, sequence_no, "", (), True, stop_reason)
        finally:
            try:
                if ttft_open:
                    self.perf.cancel(ttft_span)
                if e2e_open:
                    self.perf.cancel(e2e_span)
                elif completed:
                    self.perf.end(e2e_span)
                else:
                    self.perf.cancel(e2e_span)
                    self.clear_session()
            finally:
                self._active = False


__all__ = ["Qwen3AsrEngine"]
