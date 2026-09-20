# Copyright (c) 2026 HOUMO AI
#
# File: qwen_mtp_engine.py
# Description:
#   Qwen3.6 MTP speculative generation orchestration for PostMo Engine.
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

"""Qwen3.5/3.6 MTP generation over model-local PostMo components."""

from __future__ import annotations

from collections.abc import Iterator

from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams

from qwen_mtp_module import Qwen36MtpModule
from qwen_mtp_process import QwenMtpProcess
from qwen_mtp_types import DraftResult, QwenMtpGenerationState, VerifyResult

_E2E_SCOPE = "llm_mtp.e2e"
_TTFT_SCOPE = "llm_mtp.ttft"


class Qwen36MtpEngine:
    """Own speculative scheduling; the Module owns Runtime state and caches."""

    def __init__(
        self,
        prefill_path,
        prefill_mtp_path,
        decode_mtp_path,
        decode_verify_path,
        embedding_path,
        tokenizer_path,
        *,
        lora_path=None,
        ndevice: int = 1,
        batch: int = 1,
        sampling_params: SamplingParams | None = None,
        perf: bool | PerfTracker = False,
        debug: bool = False,
    ) -> None:
        if batch != 1:
            raise ValueError("Qwen36MtpEngine only supports batch=1")
        self.perf = perf if isinstance(perf, PerfTracker) else PerfTracker.create(bool(perf))
        self.sampling_params = sampling_params or SamplingParams()
        from postmo_engine.backend import TcimBackend

        self.module = Qwen36MtpModule(
            TcimBackend(perf=self.perf),
            prefill_path,
            prefill_mtp_path,
            decode_mtp_path,
            decode_verify_path,
            ndevice=ndevice,
            perf=self.perf,
            debug=debug,
            lora_path=lora_path,
        )
        self.process = QwenMtpProcess(tokenizer_path, embedding_path, self.module.embedding_size, perf=self.perf)
        self.state = QwenMtpGenerationState(
            sampling=SamplingContext.create(self.sampling_params)
        )

    @property
    def context_length(self) -> int:
        return self.module.context_length

    def clear_session(self) -> None:
        self.module.clear_session()
        self.state = QwenMtpGenerationState(
            sampling=SamplingContext.create(self.sampling_params)
        )

    def _draft(self) -> DraftResult:
        drafts = []
        probabilities = []
        token = self.state.pending_token
        hidden = self.state.draft_anchor_hidden
        if token is None or hidden is None:
            raise RuntimeError("draft requires a pending token and anchor hidden state")
        with self.perf.scope("llm_mtp.draft"):
            for _ in range(self.module.draft_block_size):
                result = self.module.draft(
                    self.process.build_draft_inputs(
                        hidden,
                        token,
                    )
                )
                context = self.state.sampling.with_previous_tokens(
                    [*self.state.generated_ids, *drafts]
                )
                probabilities.append(
                    self.process.draft_probabilities(result, context)
                )
                token = self.process.sample_draft_outputs(
                    result,
                    context,
                ).token_id
                drafts.append(token)
                hidden = result.hidden
        return DraftResult(tuple(drafts), tuple(probabilities))

    def _verify(self, draft: DraftResult) -> VerifyResult:
        with self.perf.scope("llm_mtp.verify"):
            tokens = [self.state.pending_token, *draft.tokens]
            result = self.module.verify(
                self.process.build_verify_inputs(tokens)
            )
            contexts = tuple(
                self.state.sampling.with_previous_tokens(
                    [*self.state.generated_ids, *draft.tokens[:index]]
                )
                for index in range(len(draft.tokens) + 1)
            )
            return self.process.verify_speculative(result, draft, contexts)

    def generate(self, prompt: str, *, max_new_tokens: int | None = None, keep_history: bool = False, system_prompt: str | None = None) -> Iterator[str]:
        if keep_history:
            raise NotImplementedError("Qwen3.6 MTP history is not supported")
        limit = max_new_tokens or self.module.context_max_length
        if limit <= 0:
            raise ValueError("max_new_tokens must be greater than zero")
        self.perf.reset(preserve_prefixes=("llm_mtp.load",))
        self.clear_session()
        self.perf.start(_E2E_SCOPE)
        self.perf.start(_TTFT_SCOPE)
        ttft_open = e2e_open = True
        rounds = draft_total = accepted_total = 0
        try:
            request = self.process.preprocess(prompt, system_prompt or "You are a helpful assistant.")
            with self.perf.scope("llm_mtp.prefill"):
                prefill = self.module.prefill(
                    self.process.build_prefill_inputs(request)
                )
            self.state.pending_token = self.process.sample_prefill_outputs(
                prefill,
                self.state.sampling,
            ).token_id
            self.state.draft_anchor_hidden = prefill.anchor_hidden
            initial_mtp_prefill_tokens = self.module.mtp_context_length
            self.perf.end(_TTFT_SCOPE)
            ttft_open = False
            if self.state.pending_token in self.process.stop_token_ids:
                self.state.finish_reason = "stop"
                self.state.pending_token = None
            else:
                self.state.generated_ids.append(self.state.pending_token)
                text = self.process.decode_text(self.state)
                if text:
                    self.perf.end(_E2E_SCOPE)
                    e2e_open = False
                    yield text
                    self.perf.start(_E2E_SCOPE)
                    e2e_open = True
            while self.state.pending_token is not None and len(self.state.generated_ids) < limit:
                if (
                    self.module.context_length + self.module.verify_length
                    > self.module.context_max_length
                ):
                    self.state.finish_reason = "context_capacity"
                    break
                rounds += 1
                draft = self._draft()
                draft_total += len(draft.tokens)
                result = self._verify(draft)
                accepted_total += result.accepted_count
                candidates = [*result.draft_tokens[: result.accepted_count], result.next_token]
                candidates = candidates[: max(0, limit - len(self.state.generated_ids))]
                eos_index = next(
                    (index for index, token in enumerate(candidates) if token in self.process.stop_token_ids),
                    None,
                )
                visible = candidates if eos_index is None else candidates[:eos_index]
                accepted_steps = 1 + min(result.accepted_count, len(visible))
                self.module.commit_verify_cache(accepted_steps)
                continues = (
                    eos_index is None
                    and candidates
                    and candidates[-1] == result.next_token
                    and len(self.state.generated_ids) + len(visible) < limit
                )
                self.state.pending_token = result.next_token if continues else None
                self.state.draft_anchor_hidden = result.next_hidden if continues else None
                for token in visible:
                    self.state.generated_ids.append(token)
                    text = self.process.decode_text(self.state)
                    if text:
                        self.perf.end(_E2E_SCOPE)
                        e2e_open = False
                        yield text
                        self.perf.start(_E2E_SCOPE)
                        e2e_open = True
                if eos_index is not None:
                    self.state.finish_reason = "stop"
            remainder = self.process.decode_text(self.state, final=True)
            if remainder:
                self.perf.end(_E2E_SCOPE)
                e2e_open = False
                yield remainder
                self.perf.start(_E2E_SCOPE)
                e2e_open = True
            self.perf.set_metrics(
                "llm_mtp",
                input_tokens=int(request.input_ids.size),
                output_tokens=len(self.state.generated_ids),
                decode_tokens=max(0, len(self.state.generated_ids) - 1),
                mtp_prefill_tokens=initial_mtp_prefill_tokens,
                verify_tokens=rounds * self.module.verify_length,
                speculative_rounds=rounds,
                draft_tokens=draft_total,
                accepted_draft_tokens=accepted_total,
            )
            self.perf.end(_E2E_SCOPE)
            e2e_open = False
        finally:
            if ttft_open:
                self.perf.end(_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_E2E_SCOPE)


__all__ = ["Qwen36MtpEngine"]
