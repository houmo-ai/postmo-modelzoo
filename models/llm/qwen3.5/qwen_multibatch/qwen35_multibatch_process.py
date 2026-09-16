# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_multibatch_process.py
# Description:
#   CPU-side processing for Qwen3.5 continuous-batching inference.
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

"""CPU-side tokenizer, embedding, and text processing for Qwen3.5."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import numpy as np

from postmo_engine.core import DecodeInputs, DecodeOutputs, PostMoProcessor, PrefillInputs, PrefillOutputs
from postmo_engine.sampling import SamplingContext, TokenSampler
from qwen35_multibatch_types import Qwen35PreparedRequest

_REFERENCE_MODEL_DIR = Path(__file__).resolve().parents[1]
if str(_REFERENCE_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(_REFERENCE_MODEL_DIR))


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _load_embedding(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    import torch
    value = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(value, dict):
        value = value["weight"]
    elif hasattr(value, "weight"):
        value = value.weight
    return _as_numpy(value)


class Qwen35MultiBatchProcess(PostMoProcessor):
    def __init__(
        self,
        tokenizer_path: str | Path,
        embedding_path: str | Path,
        embedding_size: int,
        *,
        sampler: TokenSampler | None = None,
    ) -> None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        weight = _load_embedding(embedding_path)
        if weight.ndim == 1:
            weight = weight.reshape(-1, embedding_size)
        if weight.ndim != 2 or weight.shape[1] != embedding_size:
            raise ValueError(f"embedding must have shape (vocab, {embedding_size})")
        self.tokenizer = tokenizer
        self.tokenizer_path = Path(tokenizer_path)
        self.embedding_weight = np.ascontiguousarray(weight)
        self.sampler = sampler or TokenSampler()
        eos = tokenizer.eos_token_id
        self.eos_token_ids = frozenset(int(x) for x in (eos if isinstance(eos, (list, tuple)) else (eos,)))
        self._vision_process = None

    def _get_vision_process(self):
        if self._vision_process is None:
            from qwen_process import Qwen35Process

            self._vision_process = Qwen35Process(
                tokenizer=self.tokenizer,
                embedding_weight=self.embedding_weight,
                tokenizer_path=self.tokenizer_path,
                vision_min_pixels=65536,
                vision_max_pixels=1536 * 32 * 32,
                patch_size=16,
            )
        return self._vision_process

    @staticmethod
    def text_positions(length: int) -> np.ndarray:
        return np.broadcast_to(np.arange(length, dtype=np.int32), (3, length)).copy()

    def preprocess(self, prompt: str, *, images=None, image_after: bool = False) -> Qwen35PreparedRequest:
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if images:
            prepared = self._get_vision_process().preprocess(
                prompt, images=images, image_after=image_after
            )
            return Qwen35PreparedRequest(
                prepared.input_ids,
                prepared.embeddings,
                prepared.positions,
                prepared.attention_mask,
                prepared.vision_values,
                prepared.image_grid_thw,
            )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        encoded = self.tokenizer(text, return_tensors="np", add_special_tokens=False)
        input_ids = _as_numpy(encoded["input_ids"]).astype(np.int64, copy=False)
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("tokenizer must return a non-empty batch-1 sequence")
        if int(input_ids.min()) < 0 or int(input_ids.max()) >= self.embedding_weight.shape[0]:
            raise ValueError("tokenizer returned an ID outside the embedding vocabulary")
        length = int(input_ids.shape[1])
        return Qwen35PreparedRequest(
            input_ids=np.array(input_ids, copy=True),
            embeddings=np.ascontiguousarray(self.embedding_weight[input_ids]),
            positions=self.text_positions(length),
            attention_mask=np.ones((1, length), dtype=np.float16),
        )

    def merge_vision(self, prepared: Qwen35PreparedRequest, vision_embeddings: Any) -> Qwen35PreparedRequest:
        if not prepared.uses_vision:
            return prepared
        merged = self._get_vision_process().merge_vision(prepared, vision_embeddings)
        return Qwen35PreparedRequest(
            merged.input_ids,
            merged.embeddings,
            merged.positions,
            merged.attention_mask,
            merged.vision_values,
            merged.image_grid_thw,
        )

    def build_vision_positions(self, prepared: Qwen35PreparedRequest):
        return self._get_vision_process().build_vision_positions(prepared)

    def build_prefill_inputs(self, prepared: Qwen35PreparedRequest) -> PrefillInputs:
        return PrefillInputs(prepared.embeddings, prepared.input_length, prepared.positions, prepared.attention_mask)

    def build_decode_inputs(self, token_ids: list[int] | tuple[int, ...]) -> DecodeInputs:
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError("token_ids must be a non-empty one-dimensional sequence")
        if int(ids.min()) < 0 or int(ids.max()) >= self.embedding_weight.shape[0]:
            raise ValueError("token_ids contain an ID outside the embedding vocabulary")
        return DecodeInputs(np.ascontiguousarray(self.embedding_weight[ids, None, :]))

    def sample_prefill_outputs(
        self,
        outputs: PrefillOutputs,
        context: SamplingContext,
    ):
        return self.sampler.sample(np.asarray(outputs.logits), context)

    def sample_decode_outputs(
        self,
        outputs: DecodeOutputs,
        contexts: tuple[SamplingContext, ...],
    ):
        values = np.asarray(outputs.logits)
        if values.ndim == 3:
            values = values[:, -1, :]
        elif values.ndim != 2:
            raise ValueError(f"unexpected decode logits shape: {values.shape}")
        if values.shape[0] != len(contexts):
            raise ValueError("decode logits batch does not match sampling contexts")
        return tuple(
            self.sampler.sample(row, context)
            for row, context in zip(values, contexts)
        )

    def decode_text(self, token_ids: tuple[int, ...], emitted_text: str, *, final: bool = False) -> str:
        text = self.tokenizer.decode(
            list(token_ids), skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if not text.startswith(emitted_text):
            raise ValueError("emitted_text is not a decoded-text prefix")
        delta = text[len(emitted_text):]
        # Byte-level tokens may temporarily decode to a replacement character.
        if not final and "\ufffd" in delta:
            return ""
        if final or (delta and (delta[-1].isalnum() or ord(delta[-1]) >= 0x3400)):
            return delta
        return ""
