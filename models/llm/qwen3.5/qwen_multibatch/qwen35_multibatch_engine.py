# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_multibatch_engine.py
# Description:
#   Qwen3.5 continuous-batching request orchestration and streaming.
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

"""Batch generation orchestration for the Qwen3.5 PostMo example."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
import re

from postmo_engine.backend import TcimBackend
from postmo_engine.core import EngineRequest, OutputChunk, PostMoEngine, RequestResult, StopReason
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams
from qwen35_multibatch_module import Qwen35MultiBatchModule
from qwen35_multibatch_process import Qwen35MultiBatchProcess
from qwen35_multibatch_types import Qwen35BatchRequest, Qwen35SequenceState

_LLM_E2E_SCOPE = "llm.e2e"
_LLM_TTFT_SCOPE = "llm.ttft"


class Qwen35MultiBatchEngine(PostMoEngine):
    def __init__(self, process, module, *, sampling_params=None, perf=None):
        self.process = process
        self.module = module
        self.sampling_params = sampling_params or SamplingParams()
        self.perf = perf if perf is not None else module.perf
        self.last_results: dict[str, RequestResult] = {}
        self._sampling_stream = 0

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, *, batch: int = 4, ndevice: int = 1, device: int = 0, prefill_path=None, decode_path=None, tokenizer_path=None, embedding_path=None, vision_paths=None, perf=False, sampling_params=None):
        root = Path(model_dir)
        tracker = perf if isinstance(perf, PerfTracker) else PerfTracker.create(enabled=bool(perf), aggregate_parents=False)
        prefill_path = Path(prefill_path or next(root.glob("*prefill.hmm")))
        decode_path = Path(decode_path or next(root.glob("*decode.hmm")))
        tokenizer_path = Path(tokenizer_path or root / "hmquant" / "hf_config")
        embedding_path = Path(embedding_path or root / "hmquant" / "quant_embedding.pt")
        if vision_paths is None:
            vision_paths = {}
            for path in sorted(root.glob("**/*_visual_m*.hmm")):
                match = re.search(r"_visual_m(\d+)\.hmm$", path.name)
                if match:
                    vision_paths[int(match.group(1))] = str(path)
        backend = TcimBackend(perf=tracker)
        module = Qwen35MultiBatchModule(backend, prefill_path, decode_path, batch=batch, ndevice=ndevice, device=device, perf=tracker, vision_paths=vision_paths)
        process = Qwen35MultiBatchProcess(tokenizer_path, embedding_path, module.prefill_signature.embeddings.shape[-1])
        return cls(process, module, sampling_params=sampling_params, perf=tracker)

    def clear_session(self) -> None:
        self.module.clear_session()

    def _prepare_state(self, slot, request):
        prepared = self.process.preprocess(
            request.prompt,
            images=getattr(request, "images", ()),
            image_after=getattr(request, "image_after", False),
        )
        if prepared.uses_vision:
            vision_output = self.module.run_vision(
                prepared.vision_values,
                prepared.image_grid_thw,
            )
            prepared = self.process.merge_vision(prepared, vision_output)
            positions, rope_delta = self.process.build_vision_positions(prepared)
            prepared = prepared.__class__(
                prepared.input_ids,
                prepared.embeddings,
                positions,
                prepared.attention_mask,
                prepared.vision_values,
                prepared.image_grid_thw,
            )
            self.module.set_sequence_rope_delta(slot, rope_delta)
        with self.perf.scope("llm.prefill"):
            outputs = self.module.prefill(
                slot,
                self.process.build_prefill_inputs(prepared),
            )
        sampling = SamplingContext.create(
            self.sampling_params,
            stream_id=self._sampling_stream,
        )
        self._sampling_stream += 1
        state = Qwen35SequenceState(
            request.request_id,
            prepared,
            request.max_new_tokens,
            slot,
            sampling,
        )
        state.sampled_tokens.append(
            self.process.sample_prefill_outputs(outputs, state.sampling).token_id
        )
        if state.sampled_tokens[0] in self.process.eos_token_ids:
            state.finished, state.stop_reason = True, StopReason.EOS
        else:
            state.visible_tokens.append(state.sampled_tokens[0])
            if len(state.sampled_tokens) >= state.max_new_tokens:
                state.finished, state.stop_reason = True, StopReason.MAX_NEW_TOKENS
        return state

    def _finish_state(self, state):
        chunks = []
        remainder = self.process.decode_text(
            tuple(state.visible_tokens), state.emitted_text, final=True
        )
        if remainder:
            chunk_tokens = tuple(state.visible_tokens[state.emitted_token_count:])
            state.emitted_token_count = len(state.visible_tokens)
            state.emitted_text += remainder
            state.sequence_no += 1
            chunks.append(OutputChunk(
                state.request_id,
                state.sequence_no,
                remainder,
                chunk_tokens,
                False,
            ))
        state.sequence_no += 1
        self.last_results[state.request_id] = RequestResult(
            state.request_id,
            state.stop_reason or StopReason.MAX_NEW_TOKENS,
            state.prepared.input_length,
            len(state.sampled_tokens),
            len(state.visible_tokens),
            max(0, len(state.sampled_tokens) - 1),
            state.sequence_no,
        )
        chunks.append(OutputChunk(
            state.request_id,
            state.sequence_no,
            "",
            (),
            True,
            state.stop_reason,
        ))
        return chunks

    def _stream_chunk(self, chunk):
        """Yield one chunk without charging consumer-side output time to E2E."""
        self.perf.end(_LLM_E2E_SCOPE)
        try:
            yield chunk
        finally:
            self.perf.start(_LLM_E2E_SCOPE)

    def _validate_requests(self, requests: Sequence[EngineRequest | Qwen35BatchRequest]) -> None:
        """Validate the request collection before changing engine state."""
        if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes)):
            raise TypeError("generate expects a sequence of EngineRequest")
        if not requests:
            raise ValueError("request count must be greater than zero")
        if any(not isinstance(request, (EngineRequest, Qwen35BatchRequest)) for request in requests):
            raise TypeError("all requests must be EngineRequest or Qwen35BatchRequest instances")
        if not self.module.vision_models and any(
            getattr(request, "images", ()) for request in requests
        ):
            raise ValueError("no Qwen3.5 dynamic Vision graphs are loaded")
        if len({request.request_id for request in requests}) != len(requests):
            raise ValueError("request_id values must be unique")

    def _prepare_initial_states(self, pending, states, active) -> None:
        """Prepare the first request for each available decode slot."""
        for slot in range(self.module.batch_size):
            try:
                request = next(pending)
            except StopIteration:
                break
            state = self._prepare_state(slot, request)
            states.append(state)
            active[slot] = state

    def _finish_completed_slots(self, active) -> Iterator[OutputChunk]:
        """Finish and remove slots that reached a request or context limit."""
        for slot, state in tuple(active.items()):
            if not (state.finished or self.module.sequence_context_length(slot) >= self.module.context_max_length):
                continue
            if not state.finished:
                state.finished = True
                state.stop_reason = StopReason.CONTEXT_CAPACITY
            for chunk in self._finish_state(state):
                yield chunk
            del active[slot]

    def _replenish_slots(self, active, pending, states) -> None:
        """Fill free slots with pending requests after completed requests leave."""
        for slot in range(self.module.batch_size):
            if slot in active:
                continue
            try:
                request = next(pending)
            except StopIteration:
                break
            self.module.reset_sequence(slot)
            state = self._prepare_state(slot, request)
            states.append(state)
            active[slot] = state

    def _decode_active_slots(self, active) -> Iterator[OutputChunk]:
        """Run one decode step for every active slot and collect output chunks."""
        slots = tuple(active)
        token_ids = tuple(active[slot].sampled_tokens[-1] for slot in slots)
        with self.perf.scope("llm.decode"):
            decode_outputs = self.module.decode(
                slots,
                self.process.build_decode_inputs(token_ids),
            )
            states = tuple(active[slot] for slot in slots)
            samples = self.process.sample_decode_outputs(
                decode_outputs,
                tuple(
                    state.sampling.with_previous_tokens(state.sampled_tokens)
                    for state in states
                ),
            )

        for state, sample in zip(states, samples):
            token = sample.token_id
            state.sampled_tokens.append(token)
            if token in self.process.eos_token_ids:
                state.finished, state.stop_reason = True, StopReason.EOS
            else:
                state.visible_tokens.append(token)
                if len(state.sampled_tokens) >= state.max_new_tokens:
                    state.finished, state.stop_reason = True, StopReason.MAX_NEW_TOKENS
            delta = self.process.decode_text(tuple(state.visible_tokens), state.emitted_text)
            if delta:
                chunk_tokens = tuple(state.visible_tokens[state.emitted_token_count:])
                state.emitted_token_count = len(state.visible_tokens)
                state.emitted_text += delta
                state.sequence_no += 1
                yield OutputChunk(
                    state.request_id,
                    state.sequence_no,
                    delta,
                    chunk_tokens,
                    False,
                )

    def generate(self, requests: Sequence[EngineRequest | Qwen35BatchRequest]) -> Iterator[OutputChunk]:
        self._validate_requests(requests)
        self.last_results = {}
        self._sampling_stream = 0
        states: list[Qwen35SequenceState] = []
        active: dict[int, Qwen35SequenceState] = {}
        pending = iter(requests)
        self.perf.start(_LLM_E2E_SCOPE)
        self.perf.start(_LLM_TTFT_SCOPE)
        ttft_open = True
        e2e_open = True
        completed = False
        try:
            self.clear_session()
            self._prepare_initial_states(pending, states, active)
            self.perf.end(_LLM_TTFT_SCOPE)
            ttft_open = False
            while active:
                for chunk in self._finish_completed_slots(active):
                    yield from self._stream_chunk(chunk)

                self._replenish_slots(active, pending, states)

                if not active:
                    break
                for chunk in self._decode_active_slots(active):
                    yield from self._stream_chunk(chunk)
            self.perf.set_metrics(
                "llm",
                batch_size=self.module.batch_size,
                request_count=len(states),
                input_tokens=sum(s.prepared.input_length for s in states),
                output_tokens=sum(len(s.sampled_tokens) for s in states),
                decode_tokens=sum(max(0, len(s.sampled_tokens) - 1) for s in states),
            )
            self.perf.end(_LLM_E2E_SCOPE)
            e2e_open = False
            completed = True
            # All chunks have been yielded at their production point.
        finally:
            if ttft_open:
                self.perf.end(_LLM_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
            if not completed:
                self.clear_session()
