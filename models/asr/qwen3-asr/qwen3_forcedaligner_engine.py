# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_forcedaligner_engine.py
# Description:
#   Model-local Qwen3 ForcedAligner request orchestration.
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

"""Model-local Qwen3 ForcedAligner request orchestration."""

from __future__ import annotations

from collections.abc import Iterator

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.core import (
    OutputChunk,
    PostMoEngine,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from qwen3_asr_assets import create_weight_manager, resolve_model_assets
from qwen3_forcedaligner_module import Qwen3ForcedAlignerModule
from qwen3_forcedaligner_process import Qwen3ForceAlignProcess
from qwen3_forcedaligner_types import Qwen3ForceAlignOutputChunk, Qwen3ForceAlignRequest


class Qwen3ForcedAlignerEngine(PostMoEngine):
    """Run encode and prefill once per forced-alignment request."""

    def __init__(
        self,
        process: Qwen3ForceAlignProcess,
        module: Qwen3ForcedAlignerModule,
        *,
        perf=None,
    ):
        self.process = process
        self.module = module
        self.perf = perf if perf is not None else getattr(module, "perf", None)
        if self.perf is None:
            self.perf = PerfTracker.create(enabled=False)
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
        embedding_path=None,
        processor_path=None,
        ndevice: int = 1,
        batch: int = 1,
        perf: bool | PerfTracker = False,
        backend: PostMoBackend | None = None,
    ) -> Qwen3ForcedAlignerEngine:
        if isinstance(batch, bool) or not isinstance(batch, int) or batch != 1:
            raise ValueError("Qwen3ForcedAlignerEngine only supports batch=1")
        if isinstance(ndevice, bool) or not isinstance(ndevice, int) or ndevice not in (1, 2):
            raise ValueError("Qwen3ForcedAlignerEngine only supports ndevice=1 or 2")
        if backend is not None:
            tracker = backend.perf
            if isinstance(perf, PerfTracker) and perf is not tracker:
                raise ValueError("perf must be the injected backend's tracker")
        else:
            tracker = perf if isinstance(perf, PerfTracker) else PerfTracker.create(enabled=perf)
        with tracker.scope("asr.init"):
            if backend is None:
                backend = TcimBackend(perf=tracker)
            encode_path, prefill_path, _, embedding_path, processor_path = resolve_model_assets(
                model_dir,
                backend,
                model_name=model_name,
                model_size=model_size,
                encode_path=encode_path,
                prefill_path=prefill_path,
                decode_path=None,
                embedding_path=embedding_path,
                processor_path=processor_path,
                ndevice=ndevice,
                require_decode=False,
            )
            module = Qwen3ForcedAlignerModule(
                backend,
                encode_path,
                prefill_path,
                weight_manager=create_weight_manager(backend, ndevice),
                perf=tracker,
            )
            process = Qwen3ForceAlignProcess(
                processor_path,
                embedding_path,
                module.embedding_size,
                module.encode_feature_length,
                module.prefill_length,
                perf=tracker,
            )
        return cls(process, module, perf=tracker)

    def clear_session(self) -> None:
        self.module.clear_session()

    def generate(self, request: Qwen3ForceAlignRequest) -> Iterator[OutputChunk]:
        if self._active:
            raise RuntimeError("Qwen3ForcedAlignerEngine already has an active request")
        self._active = True
        e2e_open = False
        completed = False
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
            if not isinstance(request, Qwen3ForceAlignRequest):
                raise TypeError("request must be a Qwen3ForceAlignRequest")
            if not isinstance(request.request_id, str) or not request.request_id:
                raise ValueError("request_id must be a non-empty string")
            if request.audio is None:
                raise ValueError("audio must not be empty")
            if not isinstance(request.text, str) or not request.text.strip():
                raise ValueError("text must be a non-empty string")
            if not isinstance(request.language, str) or not request.language.strip():
                raise ValueError("language must be a non-empty string")

            prepared = self.process.preprocess(request)
            audio_length = getattr(prepared, "audio_length_s", None)
            if audio_length is not None:
                self.perf.set_audio_length(audio_length)
            with self.perf.scope("asr.encode"):
                encode_inputs = self.process.build_encode_inputs(prepared)
                encode_outputs = self.module.encode(encode_inputs)
                merged = self.process.merge_encode(prepared, encode_outputs)
            with self.perf.scope("asr.prefill"):
                prefill_inputs = self.process.build_prefill_inputs(merged)
                prefill_outputs = self.module.prefill(prefill_inputs)
                words = self.process.postprocess(prepared, prefill_outputs)

            self.perf.set_metrics("asr", aligned_words=len(words))
            completed = True
            for sequence_no, word in enumerate(words, start=1):
                self.perf.pause(e2e_span)
                e2e_open = False
                yield Qwen3ForceAlignOutputChunk(
                    request_id=request.request_id,
                    sequence_no=sequence_no,
                    text_delta=word.text,
                    token_ids=(),
                    is_final=False,
                    word=word,
                )
                self.perf.resume(e2e_span)
                e2e_open = True
            self.perf.pause(e2e_span)
            e2e_open = False
            yield Qwen3ForceAlignOutputChunk(
                request_id=request.request_id,
                sequence_no=len(words) + 1,
                text_delta="",
                token_ids=(),
                is_final=True,
                stop_reason=StopReason.EOS,
            )
        finally:
            try:
                if e2e_open:
                    self.perf.cancel(e2e_span)
                elif completed:
                    self.perf.end(e2e_span)
                else:
                    self.perf.cancel(e2e_span)
                    self.clear_session()
            finally:
                self._active = False


__all__ = ["Qwen3ForcedAlignerEngine"]
