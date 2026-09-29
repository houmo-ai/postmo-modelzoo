# Copyright (c) 2026 HOUMO AI
#
# File: qwen_dflash_process.py
# Description:
#   Qwen3.8-27B DFlash2 CPU preprocessing, embedding, and text decoding.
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

"""Qwen3.8-27B DFlash2 CPU preprocessing, embedding, and text decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from postmo_engine.core import PostMoProcessor, UnsupportedFeatureError

from qwen_dflash_types import (
    DflashDraftResult,
    DflashGenerationState,
    DflashMultimodalPrepared,
    DflashVerifyResult,
)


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


class QwenDflashProcess(PostMoProcessor):
    def __init__(
        self,
        tokenizer_path,
        embedding_path,
        embedding_size: int,
        *,
        noise_token_id: int = 248070,
        block_size: int = 8,
        vision_min_pixels: int = 65536,
        vision_max_pixels: int = 1536 * 32 * 32,
        patch_size: int = 16,
    ):
        from transformers import AutoTokenizer
        import torch

        self.embedding_size = int(embedding_size)
        self.noise_token_id = int(noise_token_id)
        self.block_size = int(block_size)
        self.tokenizer_path = tokenizer_path
        self.vision_min_pixels = int(vision_min_pixels)
        self.vision_max_pixels = int(vision_max_pixels)
        self.patch_size = int(patch_size)
        self._q35_process = None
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

    def preprocess(self, prompt: str, system_prompt: str | None) -> np.ndarray:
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
        return np.ascontiguousarray(ids)

    def preprocess_multimodal(
        self, prompt: str, images, *, system_prompt: str | None = None,
    ) -> "DflashMultimodalPrepared":
        """Tokenize text + images and return the raw vision payload for later
        embedding merge. Reuses Qwen35Process so image preprocessing stays
        identical to the non-DFlash path."""
        if self._q35_process is None:
            from qwen_process import Qwen35Process

            self._q35_process = Qwen35Process(
                self.tokenizer_path,
                embedding_path=None,
                embedding_size=self.embedding_size,
                tokenizer=self.tokenizer,
                embedding_weight=self.embedding_weight,
                system_prompt="",
                vision_min_pixels=self.vision_min_pixels,
                vision_max_pixels=self.vision_max_pixels,
                patch_size=self.patch_size,
            )
        prepared = self._q35_process.preprocess(
            prompt, system_prompt=system_prompt or "", images=images, image_after=False
        )
        return DflashMultimodalPrepared(
            input_ids=np.asarray(prepared.input_ids, dtype=np.int64).reshape(-1),
            pixel_values=prepared.vision_values,
            image_grid_thw=prepared.image_grid_thw,
            prepared=prepared,
        )

    def build_multimodal_prefill(self, prepared: "DflashMultimodalPrepared",
                                 vision_embeddings) -> np.ndarray:
        """Merge vision embeddings into the token embeddings and return the
        final (1, seq, dim) embedding buffer used by module.prefill()."""
        merged = self._q35_process.merge_vision(prepared.prepared, vision_embeddings)
        return np.ascontiguousarray(merged.embeddings)

    def vision_positions(self, prepared: "DflashMultimodalPrepared"):
        _, rope_delta = self._q35_process.build_vision_positions(prepared.prepared)
        return int(rope_delta)

    def embed(self, token_ids) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= self.embedding_weight.shape[0]):
            raise ValueError("token ID is outside the embedding vocabulary")
        return np.ascontiguousarray(self.embedding_weight[ids][None, ...])

    def build_prefill_inputs(self, token_ids) -> np.ndarray:
        return self.embed(token_ids)

    def build_decode_inputs(self, token_id):
        """DFlash2 decodes via block draft/verify; there is no single-step
        decode input."""
        raise UnsupportedFeatureError(
            "DFlash2 uses block draft/verify; there is no single-step decode input"
        )

    def sample_prefill_outputs(self, outputs, context) -> int:
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        prefill_length = getattr(context, "prefill_length", self.block_size)
        input_length = getattr(context, "input_length", prefill_length)
        return self.sample_prefill_token(logits, prefill_length, input_length)

    def sample_decode_outputs(self, outputs, context):
        """DFlash2 selects tokens via the engine's draft/verify acceptance."""
        raise UnsupportedFeatureError(
            "DFlash2 token selection is driven by the engine's draft/verify loop"
        )

    def build_noise_embedding(self, anchor: int) -> np.ndarray:
        ids = np.full((self.block_size,), self.noise_token_id, dtype=np.int64)
        ids[0] = anchor
        return self.embed(ids)

    def build_verify_block(self, anchor: int, draft: tuple[int, ...]) -> np.ndarray:
        ids = [int(anchor)] + [int(t) for t in draft]
        # The verify graph is compiled for a fixed block_size rows; pad with the
        # noise token so num_draft_tokens (< block_size - 1) still feeds a full
        # block. Padded rows are masked out by the decode_mask in verify().
        if len(ids) < self.block_size:
            ids += [self.noise_token_id] * (self.block_size - len(ids))
        return self.embed(np.asarray(ids[: self.block_size], dtype=np.int64))

    def sample_prefill_token(self, logits, prefill_length: int, input_length: int) -> int:
        values = np.asarray(logits)
        rows = values.reshape(-1, values.shape[-1]).astype(np.float32, copy=False)
        # The last prefill chunk may be shorter than the graph length; the real
        # last token's logits live at (input_length - 1) % prefill_length.
        row_index = (int(input_length) - 1) % int(prefill_length)
        if row_index >= rows.shape[0]:
            row_index = rows.shape[0] - 1
        return int(np.argmax(rows[row_index]))

    def select_draft(self, result: DflashDraftResult, num_draft_tokens: int) -> tuple[int, ...]:
        """Greedily select the draft token sequence from the raw draft outputs."""
        candidates = np.asarray(result.candidate_ids).reshape(-1)
        first = np.asarray(result.first_scores).reshape(-1).astype(
            np.float32, copy=False
        )
        transitions = np.asarray(result.transition_scores).reshape(-1).astype(
            np.float32, copy=False
        )
        num_candidates = int(first.size)
        if num_candidates <= 0:
            raise ValueError("DFlash2 selector_first_scores is empty")
        num_transitions = int(transitions.size // (num_candidates * num_candidates))

        selected = int(np.argmax(first))
        tokens = [int(candidates[selected]) if selected < candidates.size else 0]
        for step in range(num_transitions):
            if len(tokens) >= num_draft_tokens:
                break
            base = step * num_candidates * num_candidates + selected * num_candidates
            row = transitions[base : base + num_candidates]
            selected = int(np.argmax(row))
            idx = (step + 1) * num_candidates + selected
            tokens.append(int(candidates[idx]) if idx < candidates.size else 0)
        while len(tokens) < num_draft_tokens:
            tokens.append(0)
        return tuple(tokens[:num_draft_tokens])

    def verify_speculative(
        self,
        result: DflashVerifyResult,
        draft: tuple[int, ...],
        *,
        verify_length: int,
    ) -> tuple[int, int]:
        """Compute the accepted draft count and the next token from the raw
        verify logits. ``verify_length`` is the block_size of the verify graph."""
        values = np.asarray(result.logits)
        rows = values.reshape(verify_length, -1).astype(np.float32, copy=False)
        accepted = 0
        for index, token in enumerate(draft):
            if int(np.argmax(rows[index])) != token:
                break
            accepted += 1
        next_token = int(np.argmax(rows[accepted]))
        return accepted, next_token

    def decode_text(self, state: DflashGenerationState, *, final: bool = False) -> str:
        text = self.tokenizer.decode(state.generated_ids, skip_special_tokens=True)
        delta = text[len(state.emitted_text) :]
        if final or (delta and _stable(delta[-1])):
            state.emitted_text = text
            return delta
        return ""
