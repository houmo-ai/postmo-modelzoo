# Copyright (c) 2026 HOUMO AI
#
# File: textside.py
# Description:
#   Host-side text utilities: tokenizer, embedding table, chat template,
#   stop-token sets, and incremental detokenization.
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
"""Host-side text utilities: tokenizer, embedding table, chat template,
stop-token sets, and incremental detokenization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def load_tokenizer(path: str | Path) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)


def load_embedding(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    import torch

    value = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(value, dict):
        value = value["weight"]
    elif hasattr(value, "weight"):
        value = value.weight
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def _is_stable_char(character: str) -> bool:
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x0041 <= codepoint <= 0x005A
        or 0x0061 <= codepoint <= 0x007A
    )


@dataclass
class Prepared:
    input_ids: np.ndarray  # (1, T) int64
    embeddings: np.ndarray  # (1, T, D)
    positions: np.ndarray  # (3, T)
    attention_mask: np.ndarray  # (1, T) float16
    rendered_prompt: str = ""
    uses_vision: bool = False
    vision_values: Any = None
    image_grid_thw: Any = None

    @property
    def input_length(self) -> int:
        return int(self.input_ids.shape[1])


def text_positions(length: int) -> np.ndarray:
    positions = np.arange(length, dtype=np.int32)
    return np.broadcast_to(positions, (3, length)).copy()


class TextSide:
    """Tokenizer + embedding table + stop-token sets.

    Exposes both ``eos_token_ids`` and ``stop_token_ids`` so the local
    backend's ignore-eos masking works uniformly across variants.
    """

    def __init__(
        self,
        tokenizer_path: str | Path,
        embedding_path: str | Path,
        *,
        embedding_size: int | None = None,
        system_prompt: str | None = None,
        extra_stop_tokens: tuple[str, ...] = (),
        vision_min_pixels: int = 65536,
        vision_max_pixels: int = 1536 * 32 * 32,
        patch_size: int = 16,
    ) -> None:
        self.tokenizer = load_tokenizer(tokenizer_path)
        self.tokenizer_path = str(tokenizer_path)
        weight = np.asarray(load_embedding(embedding_path))
        if weight.ndim == 1:
            if not embedding_size or weight.size % embedding_size:
                raise ValueError("flat embedding weight requires embedding_size")
            weight = weight.reshape(-1, embedding_size)
        if weight.ndim != 2 or not np.issubdtype(weight.dtype, np.floating):
            raise ValueError("embedding weights must be a floating 2-D matrix")
        self.embedding_weight = np.ascontiguousarray(weight)
        self.system_prompt = system_prompt
        self.vision_min_pixels = int(vision_min_pixels)
        self.vision_max_pixels = int(vision_max_pixels)
        self.patch_size = int(patch_size)
        self._vision_processor: Any = None
        eos = self.tokenizer.eos_token_id
        eos_values = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        stop = {int(t) for t in eos_values if t is not None}
        for token in extra_stop_tokens:
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and int(token_id) >= 0:
                stop.add(int(token_id))
        self.eos_token_ids = frozenset(stop)
        # mtp/dflash variants historically used stop_token_ids; keep aliases
        # so local_backend's ignore-eos masking covers every variant.
        self.stop_token_ids = set(stop)

    @property
    def embedding_size(self) -> int:
        return int(self.embedding_weight.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.embedding_weight.shape[0])

    @property
    def image_token_id(self) -> int:
        processor = self._vision_processor
        token_id = getattr(processor, "image_token_id", None)
        if token_id is None:
            token_id = self.tokenizer.convert_tokens_to_ids("<" "|image_pad|" ">")
        return int(token_id)

    def _vision_user_content(self, prompt: str, images: list[Any], image_after: bool):
        image_items = [
            {
                "type": "image",
                "image": image,
                "min_pixels": self.vision_min_pixels,
                "max_pixels": self.vision_max_pixels,
            }
            for image in images
        ]
        text_item = {"type": "text", "text": prompt}
        if image_after:
            return [text_item, *image_items]
        return [*image_items, text_item]

    def prepare(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
        images: Any = None,
        image_after: bool = False,
    ) -> Prepared:
        """Chat-template the prompt, tokenize, look up embeddings."""
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        selected = self.system_prompt if system_prompt is None else system_prompt
        messages = []
        if selected:
            messages.append({"role": "system", "content": selected})
        images = [] if images is None else ([images] if isinstance(images, (str, Path)) else list(images))
        vision_values = None
        image_grid_thw = None
        if images:
            from postmo_bench.engine import vision as _vision

            if self._vision_processor is None:
                self._vision_processor = _vision.load_vision_processor(
                    self.tokenizer_path,
                    min_pixels=self.vision_min_pixels,
                    max_pixels=self.vision_max_pixels,
                    patch_size=self.patch_size,
                )
            messages.append(
                {
                    "role": "user",
                    "content": self._vision_user_content(prompt, images, image_after),
                }
            )
            text = self._vision_processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            image_inputs, video_inputs = _vision.process_vision_info(messages)
            model_inputs = self._vision_processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                min_pixels=self.vision_min_pixels,
                max_pixels=self.vision_max_pixels,
                patch_size=self.patch_size,
                merge_size=2,
                padding=True,
                return_tensors="pt",
            )
            input_ids = np.asarray(model_inputs["input_ids"]).astype(np.int64, copy=False)
            vision_values = model_inputs["pixel_values"]
            image_grid_thw = model_inputs["image_grid_thw"]
            attention_mask = np.asarray(model_inputs["attention_mask"]).astype(
                np.float16, copy=False
            )
        else:
            messages.append({"role": "user", "content": prompt})
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            encoded = self.tokenizer(text, return_tensors="np", add_special_tokens=False)
            input_ids = np.asarray(encoded["input_ids"]).astype(np.int64, copy=False)
            attention_mask = np.ones((1, input_ids.shape[-1]), dtype=np.float16)
        if input_ids.ndim == 1:
            input_ids = input_ids.reshape(1, -1)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("tokenizer must return non-empty batch-1 input_ids")
        if int(input_ids.min()) < 0 or int(input_ids.max()) >= self.vocab_size:
            raise ValueError("tokenizer returned an ID outside the embedding vocabulary")
        length = int(input_ids.shape[1])
        return Prepared(
            input_ids=np.array(input_ids, copy=True),
            embeddings=np.ascontiguousarray(self.embedding_weight[input_ids]),
            positions=text_positions(length),
            attention_mask=np.ascontiguousarray(attention_mask),
            rendered_prompt=text,
            uses_vision=bool(images),
            vision_values=vision_values,
            image_grid_thw=image_grid_thw,
        )

    def embed_token(self, token_id: int) -> np.ndarray:
        if not 0 <= int(token_id) < self.vocab_size:
            raise ValueError("token_id is outside the embedding vocabulary")
        return np.ascontiguousarray(self.embedding_weight[int(token_id)].reshape(1, 1, -1))

    def embed_tokens(self, token_ids: Any) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids.reshape(1, -1)
        if int(ids.min()) < 0 or int(ids.max()) >= self.vocab_size:
            raise ValueError("token_ids contain an ID outside the vocabulary")
        return np.ascontiguousarray(self.embedding_weight[ids])

    def decode_text(
        self,
        token_ids: tuple[int, ...],
        emitted_text: str,
        *,
        final: bool = False,
    ) -> str:
        """Incremental detokenize; emit only up to a stable character."""
        text = self.tokenizer.decode(list(token_ids), skip_special_tokens=True)
        if not text.startswith(emitted_text):
            raise ValueError("emitted_text is not a prefix of decoded text")
        delta = text[len(emitted_text) :]
        if final or (delta and _is_stable_char(delta[-1])):
            return delta
        return ""
