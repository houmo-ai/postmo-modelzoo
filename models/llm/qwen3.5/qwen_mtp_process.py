# Copyright (c) 2026 HOUMO AI
#
# File: qwen_mtp_process.py
# Description:
#   Qwen3.6 MTP CPU preprocessing, embedding, and text decoding.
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

"""Qwen MTP CPU preprocessing, embedding, and text decoding."""

from pathlib import Path

import numpy as np
from postmo_engine.sampling import SamplingContext, TokenSampler

from qwen_mtp_types import (
    DraftResult,
    MtpPrefillResult,
    MtpStepResult,
    QwenMtpGenerationState,
    QwenMtpPreparedRequest,
    VerifyResult,
)
from qwen_mtp_types import QwenMtpPrefillInputs


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _stable(character: str) -> bool:
    value = ord(character)
    return (
        0x3400 <= value <= 0x4DBF
        or 0x4E00 <= value <= 0x9FFF
        or 0xF900 <= value <= 0xFAFF
        or 0x0041 <= value <= 0x005A
        or 0x0061 <= value <= 0x007A
    )


class QwenMtpProcess:
    def __init__(
        self,
        tokenizer_path,
        embedding_path,
        embedding_size: int,
        *,
        perf,
        sampler: TokenSampler | None = None,
    ):
        from transformers import AutoTokenizer
        import torch

        self.perf = perf
        self.sampler = sampler or TokenSampler()
        self.embedding_size = int(embedding_size)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        value = torch.load(Path(embedding_path), map_location="cpu", weights_only=False)
        if isinstance(value, dict):
            value = value["weight"]
        elif hasattr(value, "weight"):
            value = value.weight
        self.embedding_weight = np.ascontiguousarray(
            _as_numpy(value).reshape(-1, self.embedding_size), dtype=np.float16
        )
        eos = self.tokenizer.eos_token_id
        values = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        self.stop_token_ids = {int(token) for token in values if token is not None}
        for token in ("<|im_end|>", "<|endoftext|>"):
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and int(token_id) >= 0:
                self.stop_token_ids.add(int(token_id))

    def preprocess(self, prompt: str, system_prompt: str | None) -> QwenMtpPreparedRequest:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        values = self.tokenizer(text, return_tensors="np", add_special_tokens=False)
        ids = np.asarray(values["input_ids"], dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ValueError("tokenizer produced an empty prompt")
        return QwenMtpPreparedRequest(np.ascontiguousarray(ids))

    def embed(self, token_ids) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= self.embedding_weight.shape[0]):
            raise ValueError("token ID is outside the embedding vocabulary")
        return np.ascontiguousarray(self.embedding_weight[ids][None, ...])

    def build_prefill_inputs(self, request: QwenMtpPreparedRequest) -> QwenMtpPrefillInputs:
        return QwenMtpPrefillInputs(
            token_ids=request.input_ids.copy(),
            embeddings=self.embed(request.input_ids),
        )

    def build_mtp_prefill_inputs(self, hidden_states, token_ids) -> dict:
        ids = np.ascontiguousarray(np.asarray(token_ids, dtype=np.int64).reshape(-1))
        return {
            "hidden_states": np.ascontiguousarray(_as_numpy(hidden_states), dtype=np.float16),
            "token_ids": ids,
            "embeddings": self.embed(ids),
        }

    def build_draft_inputs(self, hidden_state, token_id: int) -> dict:
        return {
            "hidden_state": np.ascontiguousarray(_as_numpy(hidden_state), dtype=np.float16),
            "token_embedding": self.embed([token_id]),
        }

    def build_verify_inputs(self, token_ids) -> dict:
        return {
            "embeddings": self.embed(token_ids),
        }

    def sample_prefill_outputs(
        self,
        outputs: MtpPrefillResult,
        context: SamplingContext,
    ):
        return self.sampler.sample(outputs.logits, context)

    def sample_draft_outputs(
        self,
        outputs: MtpStepResult,
        context: SamplingContext,
    ):
        return self.sampler.sample(outputs.logits, context)

    def draft_probabilities(
        self,
        outputs: MtpStepResult,
        context: SamplingContext,
    ) -> np.ndarray:
        return self.sampler.processed_probs(outputs.logits, context)

    def sample_verify_outputs(
        self,
        outputs: MtpStepResult,
        contexts: tuple[SamplingContext, ...],
    ):
        values = np.asarray(outputs.logits)
        rows = values.reshape(-1, values.shape[-1])
        if rows.shape[0] < len(contexts):
            raise ValueError("Verify logits do not cover every sampling context")
        return tuple(
            self.sampler.sample(row, context)
            for row, context in zip(rows, contexts)
        )

    def verify_speculative(
        self,
        outputs: MtpStepResult,
        draft: DraftResult,
        contexts: tuple[SamplingContext, ...],
    ) -> VerifyResult:
        values = np.asarray(outputs.logits)
        rows = values.reshape(-1, values.shape[-1])
        if rows.shape[0] < len(draft.tokens) + 1:
            raise ValueError("Verify logits do not cover Draft tokens and next token")
        target_probabilities = tuple(
            self.sampler.processed_probs(row, context)
            for row, context in zip(rows, contexts)
        )
        if contexts[0].params.do_argmax:
            accepted = 0
            for index, token in enumerate(draft.tokens):
                if int(np.argmax(target_probabilities[index])) != token:
                    break
                accepted += 1
            next_token = int(np.argmax(target_probabilities[accepted]))
        else:
            accepted = 0
            next_token = None
            for index, token in enumerate(draft.tokens):
                target = target_probabilities[index]
                proposal = draft.probabilities[index]
                proposal_value = float(proposal[token])
                acceptance = (
                    1.0
                    if proposal_value <= 0.0
                    else min(1.0, float(target[token]) / proposal_value)
                )
                if contexts[index].rng.random() <= acceptance:
                    accepted += 1
                    continue
                residual = np.maximum(target - proposal, 0.0)
                total = float(residual.sum())
                probabilities = target if total <= 0.0 else residual / total
                next_token = int(
                    contexts[index].rng.choice(probabilities.size, p=probabilities)
                )
                break
            if next_token is None:
                probabilities = target_probabilities[len(draft.tokens)]
                next_token = int(
                    contexts[-1].rng.choice(probabilities.size, p=probabilities)
                )
        return VerifyResult(
            draft.tokens,
            accepted,
            next_token,
            self.select_verify_hidden(outputs, accepted),
        )

    @staticmethod
    def select_verify_hidden(outputs: MtpStepResult, index: int) -> np.ndarray:
        return np.asarray(outputs.hidden)[:, index : index + 1, :].copy()

    def decode_text(self, state: QwenMtpGenerationState, *, final: bool = False) -> str:
        text = self.tokenizer.decode(state.generated_ids, skip_special_tokens=True)
        delta = text[len(state.emitted_text) :]
        if final or (delta and _stable(delta[-1])):
            state.emitted_text = text
            return delta
        return ""
