# Copyright (c) 2026 HOUMO AI
#
# File: moss_transcribe_diarize_engine.py
# Description:
#   Model-local MOSS-Transcribe-Diarize encode fusion and streaming.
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

"""Model-local MOSS-Transcribe-Diarize encode fusion and streaming."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.core import (
    OutputChunk,
    PostMoEngine,
    RequestResult,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams
from moss_transcribe_diarize_module import MossTranscribeDiarizeModule
from moss_transcribe_diarize_process import MossTranscribeDiarizeProcess
from moss_transcribe_diarize_types import MossTranscribeDiarizeRequest


class MossTranscribeDiarizeEngine(PostMoEngine):
    """Own request loops and sampling; Module owns device context."""

    def __init__(
        self,
        process: MossTranscribeDiarizeProcess,
        module: MossTranscribeDiarizeModule,
        *,
        sampling_params: SamplingParams | None = None,
        perf=None,
    ):
        self.process = process
        self.module = module
        self.perf = perf if perf is not None else getattr(module, "perf", None)
        if self.perf is None:
            self.perf = PerfTracker.create(enabled=False)
        self.last_result: RequestResult | None = None
        self.sampling_params = sampling_params or SamplingParams()
        self._active = False

    @classmethod
    def from_model_dir(
        cls,
        model_dir,
        *,
        model_name: str | None = None,
        model_size: str | None = None,
        encode_path=None,
        prefill_path=None,
        decode_path=None,
        embedding_path=None,
        processor_path=None,
        lm_head_path=None,
        ndevice: int = 1,
        batch: int = 1,
        sampling_params: SamplingParams | None = None,
        perf: bool | PerfTracker = False,
        backend: PostMoBackend | None = None,
    ) -> MossTranscribeDiarizeEngine:
        if isinstance(batch, bool) or not isinstance(batch, int) or batch != 1:
            raise ValueError("MossTranscribeDiarizeEngine only supports batch=1")
        if isinstance(ndevice, bool) or not isinstance(ndevice, int) or ndevice not in (1, 2):
            raise ValueError("MossTranscribeDiarizeEngine only supports ndevice=1 or 2")
        if backend is not None:
            tracker = backend.perf
            if isinstance(perf, PerfTracker) and perf is not tracker:
                raise ValueError("perf must be the injected backend's tracker")
        else:
            tracker = perf if isinstance(perf, PerfTracker) else PerfTracker.create(enabled=perf)
        with tracker.scope("asr.init"):
            if backend is None:
                backend = TcimBackend(perf=tracker)
            encode_path, prefill_path, decode_path, embedding_path, processor_path, lm_head_path = (
                cls._resolve_model_assets(
                    model_dir,
                    backend,
                    model_name=model_name,
                    model_size=model_size,
                    encode_path=encode_path,
                    prefill_path=prefill_path,
                    decode_path=decode_path,
                    embedding_path=embedding_path,
                    processor_path=processor_path,
                    lm_head_path=lm_head_path,
                    ndevice=ndevice,
                )
            )
            if ".onnx" in backend.model_suffixes:
                weight_manager = backend.create_weight_manager(device_ids=tuple(range(ndevice)))
            else:
                from hmatc.python.get_hm_devices import get_hm_devices

                weight_manager = backend.create_weight_manager(
                    device_ids=tuple(get_hm_devices(ndevice))
                )
            module = MossTranscribeDiarizeModule(
                backend,
                encode_path,
                prefill_path,
                decode_path,
                weight_manager=weight_manager,
                perf=tracker,
            )
            process = MossTranscribeDiarizeProcess(
                processor_path,
                embedding_path,
                module.embedding_size,
                module.encode_feature_length,
                module.encode_token_capacity,
                lm_head_path=lm_head_path,
                perf=tracker,
            )
        return cls(
            process,
            module,
            sampling_params=sampling_params,
            perf=tracker,
        )

    @staticmethod
    def _graph_suffixes(backend: PostMoBackend, ndevice: int) -> tuple[str, ...]:
        suffixes = backend.model_suffixes
        if ndevice == 1:
            suffixes = tuple(suffix for suffix in suffixes if suffix != ".hmms")
        return suffixes

    @classmethod
    def _resolve_graph_path(
        cls,
        root: Path,
        role: str,
        *,
        explicit,
        prefix: str,
        suffixes: tuple[str, ...],
    ) -> Path:
        if explicit is not None:
            return Path(explicit)
        if ".onnx" in suffixes:
            directory = root / "hmquant" / role
            nested = directory / "hmonnx"
            search = nested if nested.is_dir() else directory
            matches = tuple(
                path
                for suffix in suffixes
                for path in (
                    *sorted(search.glob(f"hmquant_*{suffix}")),
                    *sorted(search.glob(f"*{suffix}")),
                )
            )
            unique = tuple(dict.fromkeys(matches))
            if len(unique) != 1:
                raise ValueError(f"model directory must contain one {role} HMONNX: {search}")
            return unique[0]
        matches = tuple(
            path for suffix in suffixes for path in root.glob(f"{prefix}{role}{suffix}")
        )
        if len(matches) != 1:
            raise ValueError(f"model directory must contain one {role} graph: {root}")
        return matches[0]

    @classmethod
    def _resolve_model_assets(
        cls,
        model_dir,
        backend: PostMoBackend,
        *,
        model_name: str | None,
        model_size: str | None,
        encode_path,
        prefill_path,
        decode_path,
        embedding_path,
        processor_path,
        lm_head_path,
        ndevice: int,
    ):
        root = Path(model_dir)
        uses_model_dir = any(
            path is None
            for path in (
                encode_path,
                prefill_path,
                decode_path,
                embedding_path,
                processor_path,
            )
        )
        if uses_model_dir and not root.is_dir():
            raise FileNotFoundError(f"model directory does not exist: {root}")
        prefix = ""
        if model_name is not None or model_size is not None:
            if not model_name or not model_size:
                raise ValueError("model_name and model_size must be provided together")
            prefix = f"{model_name}-{model_size}_"
        suffixes = cls._graph_suffixes(backend, ndevice)
        encode_path = cls._resolve_graph_path(
            root, "encode", explicit=encode_path, prefix=prefix, suffixes=suffixes
        )
        prefill_path = cls._resolve_graph_path(
            root, "prefill", explicit=prefill_path, prefix=prefix, suffixes=suffixes
        )
        decode_path = cls._resolve_graph_path(
            root, "decode", explicit=decode_path, prefix=prefix, suffixes=suffixes
        )
        if embedding_path is None:
            embedding_path = root / "hmquant" / "quant_embedding.pt"
        if processor_path is None:
            processor_path = root / "hmquant" / "hf_config"
        if lm_head_path is None:
            candidate = root / "hmquant" / "lm_head.pt"
            lm_head_path = candidate if candidate.is_file() else None
        return encode_path, prefill_path, decode_path, embedding_path, processor_path, lm_head_path

    @property
    def context_max_length(self) -> int:
        return self.module.context_max_length

    def clear_session(self) -> None:
        self.module.clear_session()

    def set_sampling_params(self, params: SamplingParams) -> None:
        if self._active:
            raise RuntimeError("cannot change sampling during an active request")
        self.sampling_params = params

    def generate(self, request: MossTranscribeDiarizeRequest) -> Iterator[OutputChunk]:
        if self._active:
            raise RuntimeError("MossTranscribeDiarizeEngine already has an active request")
        self._active = True
        self.last_result = None
        completed = False
        ttft_open = e2e_open = False
        ttft_paused = False
        input_tokens = prefill_tokens = output_tokens = decode_tokens = 0
        visible_count = chunk_count = sequence_no = 0
        stop_reason = StopReason.ERROR
        sampling = SamplingContext.create(self.sampling_params)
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
            if not isinstance(request, MossTranscribeDiarizeRequest):
                raise TypeError("request must be a MossTranscribeDiarizeRequest")
            if not isinstance(request.request_id, str) or not request.request_id:
                raise ValueError("request_id must be a non-empty string")
            if request.audio is None:
                raise ValueError("audio must not be empty")
            limit = request.max_new_tokens
            if limit is not None and (
                isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0
            ):
                raise ValueError("max_new_tokens must be a positive integer")
            prepared = self.process.preprocess(request.audio, prompt=request.prompt)
            self.perf.set_audio_length(prepared.audio_length_s)
            encode_outputs = []
            for feature_chunk in prepared.feature_chunks:
                chunk_count += 1
                with self.perf.scope("asr.encode"):
                    encode_inputs = self.process.build_encode_inputs(feature_chunk)
                    encode_outputs.append(self.module.encode(encode_inputs))
            prefill_inputs = self.process.merge_encode(prepared, tuple(encode_outputs))
            input_tokens += prefill_inputs.input_length
            if prefill_inputs.input_length >= self.module.context_max_length:
                raise RuntimeError("prompt leaves no room in the decoder KV cache")
            with self.perf.scope("asr.prefill"):
                outputs = self.module.prefill(prefill_inputs)
                prefill_tokens += prefill_inputs.input_length
                token = self.process.sample_prefill_outputs(outputs, sampling).token_id
            if ttft_open and not ttft_paused:
                self.perf.pause(ttft_span)
                ttft_paused = True
            sampled: list[int] = []
            visible: list[int] = []
            emitted_text = ""
            emitted_count = 0
            available = self.module.remaining_context
            if limit is None:
                limit = min(65536, max(512, int(prepared.audio_length_s * 10)))
            limit = min(int(limit), max(available, 0))
            if limit <= 0:
                stop_reason = (
                    StopReason.CONTEXT_CAPACITY
                    if available <= 0
                    else StopReason.MAX_NEW_TOKENS
                )
            while limit > 0:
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
                    yield OutputChunk(
                        request.request_id, sequence_no, delta, chunk_tokens, False
                    )
                    self.perf.resume(e2e_span)
                    e2e_open = True
                if len(sampled) >= limit:
                    stop_reason = StopReason.MAX_NEW_TOKENS
                    break
                if self.module.remaining_context <= 0:
                    stop_reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope("asr.decode"):
                    outputs = self.module.decode(self.process.build_decode_inputs(token))
                    decode_tokens += 1
                    token = self.process.sample_decode_outputs(
                        outputs,
                        sampling.with_previous_tokens(sampled),
                    ).token_id
            delta = self.process.decode_text(tuple(visible), emitted_text, final=True)
            pending_tokens = tuple(visible[emitted_count:])
            if delta or pending_tokens:
                sequence_no += 1
                self.perf.pause(e2e_span)
                e2e_open = False
                yield OutputChunk(
                    request.request_id, sequence_no, delta, pending_tokens, False
                )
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


__all__ = ["MossTranscribeDiarizeEngine"]
