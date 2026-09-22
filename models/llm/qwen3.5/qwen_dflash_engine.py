# Copyright (c) 2026 HOUMO AI
#
# File: qwen_dflash_engine.py
# Description:
#   Qwen3.8-27B DFlash2 speculative decoding orchestration.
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

"""Qwen3.8-27B DFlash2 speculative decoding over PostMo components."""

from __future__ import annotations

from collections.abc import Iterator
import os
from typing import Any

import numpy as np

from postmo_engine.core import PostMoEngine, PrefillInputs
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingParams

from qwen_dflash_module import QwenDflashModule
from qwen_dflash_process import QwenDflashProcess
from qwen_dflash_types import DflashGenerationState

_E2E_SCOPE = "llm_dflash.e2e"
_TTFT_SCOPE = "llm_dflash.ttft"


class QwenDflashEngine(PostMoEngine):
    """Own the DFlash2 draft/verify scheduling; Module owns Runtime state."""

    def __init__(
        self,
        prefill_path,
        decode_path,
        draft_context_path,
        draft_context_decode_path,
        draft_decode_path,
        embedding_path,
        tokenizer_path,
        *,
        ndevice: int = 1,
        num_draft_tokens: int = 7,
        verify_length: int = 8,
        noise_token_id: int = 248070,
        sliding_window: int = 2048,
        perf: bool | PerfTracker = False,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        vision_max_pixels: int = 1536 * 32 * 32,
        patch_size: int = 16,
    ) -> None:
        if ndevice != 1:
            raise ValueError("QwenDflashEngine only supports ndevice=1")
        self.perf = perf if isinstance(perf, PerfTracker) else PerfTracker.create(bool(perf))
        from postmo_engine.backend import TcimBackend

        self.module = QwenDflashModule(
            TcimBackend(perf=self.perf),
            prefill_path,
            decode_path,
            draft_context_path,
            draft_context_decode_path,
            draft_decode_path,
            ndevice=ndevice,
            num_draft_tokens=num_draft_tokens,
            verify_length=verify_length,
            noise_token_id=noise_token_id,
            sliding_window=sliding_window,
            perf=self.perf,
            vision_paths=dict(vision_paths) if vision_paths else None,
            vision_min_pixels=vision_min_pixels,
            patch_size=patch_size,
        )
        self.process = QwenDflashProcess(
            tokenizer_path,
            embedding_path,
            self.module.embedding_size,
            noise_token_id=noise_token_id,
            block_size=self.module.block_size,
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=vision_max_pixels,
            patch_size=patch_size,
        )

    def clear_session(self) -> None:
        self.module.clear_session()

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int | None = 256,
        images: Any = None,
    ) -> Iterator[str]:
        self.perf.reset(preserve_prefixes=("llm_dflash.load",))
        self.clear_session()
        self.perf.start(_E2E_SCOPE)
        self.perf.start(_TTFT_SCOPE)
        ttft_open = True
        self._completed = False
        try:
            if images:
                num_images = (
                    len(images) if not isinstance(images, (str, bytes, os.PathLike)) else 1
                )
                self.perf.set_metrics("llm_dflash", num_images=num_images)
                prepared = self.process.preprocess_multimodal(
                    prompt, images, system_prompt=system_prompt
                )
                vision_embeddings = self.module.run_vision(
                    prepared.pixel_values, prepared.image_grid_thw
                )
                embeddings = self.process.build_multimodal_prefill(prepared, vision_embeddings)
                token_ids = prepared.input_ids
                self.module.rope_delta = self.process.vision_positions(prepared)
            else:
                token_ids = self.process.preprocess(prompt, system_prompt)
                embeddings = self.process.build_prefill_inputs(token_ids)
            prefill = self.module.prefill(
                PrefillInputs(embeddings=embeddings, input_length=int(token_ids.size)),
                feed_draft_context=True,
            )
            current = self.process.sample_prefill_token(
                prefill.logits, self.module.prefill_length, int(token_ids.size)
            )
            self.perf.end(_TTFT_SCOPE)
            ttft_open = False

            state = DflashGenerationState()
            state.input_tokens = int(token_ids.size)
            state.generated_ids.append(current)

            yield from self._emit_text(state)
            if current in self.process.stop_token_ids:
                yield from self._finalize(state)
                return

            past_seq_len = self.module.context_length

            if max_new_tokens is None:
                max_new_tokens = max(
                    0, self.module.context_max_length - self.module.context_length
                )

            while True:
                if self.module.context_length >= self.module.context_max_length:
                    break
                if len(state.generated_ids) >= max_new_tokens:
                    break
                # A speculative round emits up to block_size tokens (num_draft
                # tokens + one bonus token) and verifies a full block of
                # positions. Stop before the round when the remaining context or
                # token budget cannot fit a full block, so verify never runs on
                # out-of-bounds positions past the KV context.
                remaining_context = self.module.context_max_length - self.module.context_length
                remaining_tokens = max_new_tokens - len(state.generated_ids)
                if min(remaining_context, remaining_tokens) < self.module.block_size:
                    break

                draft_result = self.module.draft_decode(
                    current, past_seq_len, self.process.build_noise_embedding(current)
                )
                draft = self.process.select_draft(draft_result, self.module.num_draft_tokens)

                verify, target_hidden = self.module.verify(
                    current, draft, past_seq_len,
                    self.process.build_verify_block(current, draft),
                )
                accepted, next_token = self.process.verify_speculative(
                    verify, draft, verify_length=self.module.block_size
                )

                self.module.rollback_linear_cache(accepted + 1)
                emitted = accepted + 1
                self.module.commit_draft_context(target_hidden, past_seq_len, emitted)
                self.module.advance(emitted)

                state.dflash_rounds += 1
                state.proposed_tokens += len(draft)
                state.accepted_tokens += emitted
                state.accepted_draft_tokens += accepted

                for i in range(accepted):
                    draft_token = draft[i]
                    state.generated_ids.append(draft_token)
                    yield from self._emit_text(state)
                    if draft_token in self.process.stop_token_ids:
                        current = draft_token
                        yield from self._finalize(state)
                        return

                state.generated_ids.append(next_token)
                yield from self._emit_text(state)
                if next_token in self.process.stop_token_ids:
                    yield from self._finalize(state)
                    return
                current = next_token

                past_seq_len = self.module.context_length
                if len(state.generated_ids) >= max_new_tokens:
                    break

            yield from self._finalize(state)
        finally:
            if ttft_open:
                self.perf.end(_TTFT_SCOPE)
            self.perf.end(_E2E_SCOPE)
            if not self._completed:
                # A failed/interrupted run invalidates the Module session; the
                # next generate() clears it before reusing the device state.
                self.module._mark_invalid()

    def _finalize(self, state: DflashGenerationState) -> Iterator[str]:
        # Flush any text still buffered by decode_text (its end may not be a
        # stable character); without this the tail of the answer is dropped.
        yield from self._emit_text(state, final=True)
        self.perf.set_metrics(
            "llm_dflash",
            input_tokens=int(state.input_tokens),
            output_tokens=len(state.generated_ids),
            decode_tokens=max(0, len(state.generated_ids) - 1),
            draft_tokens=state.proposed_tokens,
            accepted_draft_tokens=state.accepted_draft_tokens,
            speculative_rounds=state.dflash_rounds,
            verify_tokens=state.dflash_rounds * self.module.verify_length,
        )
        state.sampling = None
        self._last_state = state
        self._completed = True

    def _emit_text(self, state: DflashGenerationState, *, final: bool = False) -> Iterator[str]:
        delta = self.process.decode_text(state, final=final)
        if delta:
            self.perf.end(_E2E_SCOPE)
            try:
                yield delta
            finally:
                self.perf.start(_E2E_SCOPE)

    @property
    def context_length(self) -> int:
        return self.module.context_length

    def stats(self) -> dict[str, float | int]:
        state = getattr(self, "_last_state", None)
        if state is None or state.dflash_rounds == 0:
            return {
                "rounds": 0,
                "proposed_tokens": 0,
                "accepted_draft_tokens": 0,
                "acceptance_rate": 0.0,
                "accepted_per_round": 0.0,
            }
        return {
            "rounds": state.dflash_rounds,
            "proposed_tokens": state.proposed_tokens,
            "accepted_draft_tokens": state.accepted_draft_tokens,
            "acceptance_rate": (
                100.0 * state.accepted_draft_tokens / state.proposed_tokens
                if state.proposed_tokens > 0
                else 0.0
            ),
            "accepted_per_round": (
                state.accepted_draft_tokens / state.dflash_rounds
                if state.dflash_rounds > 0
                else 0.0
            ),
        }