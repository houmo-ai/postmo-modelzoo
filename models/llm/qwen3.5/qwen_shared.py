# Copyright (c) 2026 HOUMO AI
#
# File: qwen_shared.py
# Description:
#   Shared Qwen3.5 request, processing, and vision input helpers.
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

"""Shared Qwen3.5 request, processing, and vision input helpers."""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
import math

import numpy as np
import torch

from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    PostMoProcessor,
    PrefillInputs,
    PrefillOutputs,
)
from postmo_engine.sampling import SamplingContext, TokenSampler


@dataclass(frozen=True)
class HmQwen35Request:
    request_id: str
    prompt: str
    max_new_tokens: int | None
    images: tuple[Any, ...] = ()
    keep_history: bool = False
    system_prompt: str | None = None
    user_content: tuple[Any, ...] | None = None
    enable_thinking: bool = False
    image_after: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.prompt, str) or not self.prompt:
            raise ValueError("prompt must be a non-empty string")
        if self.max_new_tokens is not None:
            if isinstance(self.max_new_tokens, bool) or self.max_new_tokens <= 0:
                raise ValueError("max_new_tokens must be greater than zero")
        if isinstance(self.keep_history, bool) is False:
            raise TypeError("keep_history must be a boolean")
        if self.user_content is not None and not isinstance(self.user_content, tuple):
            raise TypeError("user_content must be a tuple or None")
        if not isinstance(self.enable_thinking, bool):
            raise TypeError("enable_thinking must be a boolean")
        if not isinstance(self.image_after, bool):
            raise TypeError("image_after must be a boolean")


@dataclass(frozen=True)
class HmQwen35PreparedRequest:
    """Complete logical text request before Runtime-specific chunking."""

    input_ids: np.ndarray
    embeddings: np.ndarray
    positions: np.ndarray
    attention_mask: np.ndarray
    vision_values: Any | None = None
    image_grid_thw: Any | None = None
    vision_token_id: int | None = None
    rendered_prompt: str = ""
    messages: tuple[dict[str, Any], ...] = ()

    @property
    def input_length(self) -> int:
        return int(self.input_ids.shape[1])

    @property
    def uses_vision(self) -> bool:
        return self.vision_values is not None


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _load_tokenizer(path: str | Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "transformers is required when tokenizer is not injected"
        ) from error
    return AutoTokenizer.from_pretrained(path, trust_remote_code=True)


def _load_embedding(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    try:
        import torch
    except ImportError as error:
        raise ImportError(
            "torch is required to load non-NPY embedding weights"
        ) from error
    value = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(value, dict):
        value = value["weight"]
    elif hasattr(value, "weight"):
        value = value.weight
    return _as_numpy(value)


def _is_stable_char(character: str) -> bool:
    codepoint = ord(character)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x0041 <= codepoint <= 0x005A
        or 0x0061 <= codepoint <= 0x007A
    )


class HmQwen35Process(PostMoProcessor):
    """Prepare Qwen3.5 text inputs without owning Module cache state."""

    def __init__(
        self,
        tokenizer_path: str | Path | None = None,
        embedding_path: str | Path | None = None,
        embedding_size: int | None = None,
        *,
        tokenizer: Any | None = None,
        embedding_weight: Any | None = None,
        system_prompt: str | None = None,
        vision_min_pixels: int = 65536,
        vision_max_pixels: int = 1536 * 32 * 32,
        patch_size: int = 16,
        sampler: TokenSampler | None = None,
    ) -> None:
        if tokenizer is None:
            if tokenizer_path is None:
                raise ValueError("tokenizer or tokenizer_path is required")
            tokenizer = _load_tokenizer(tokenizer_path)
        if embedding_weight is None:
            if embedding_path is None:
                raise ValueError("embedding_weight or embedding_path is required")
            embedding_weight = _load_embedding(embedding_path)
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None")

        weight = _as_numpy(embedding_weight)
        if weight.ndim == 1:
            if embedding_size is None or embedding_size <= 0:
                raise ValueError("embedding_size is required for flat embedding weights")
            if weight.size % embedding_size:
                raise ValueError("embedding weight size is not divisible by embedding_size")
            weight = weight.reshape(-1, embedding_size)
        if weight.ndim != 2:
            raise ValueError("embedding weights must be a two-dimensional matrix")
        if embedding_size is not None and weight.shape[1] != embedding_size:
            raise ValueError(
                f"embedding weights expect width {embedding_size}, got {weight.shape[1]}"
            )

        self.tokenizer = tokenizer
        self.tokenizer_path = tokenizer_path or getattr(tokenizer, "name_or_path", None)
        if not np.issubdtype(weight.dtype, np.floating):
            raise TypeError("embedding weights must use a floating dtype")
        self.embedding_weight = np.ascontiguousarray(weight)
        self.system_prompt = system_prompt
        self.vision_min_pixels = int(vision_min_pixels)
        self.vision_max_pixels = int(vision_max_pixels)
        self.patch_size = int(patch_size)
        self.sampler = sampler or TokenSampler()
        self._vision_processor = None
        eos = tokenizer.eos_token_id
        eos_values = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        self.eos_token_ids = frozenset(int(token) for token in eos_values)

    @property
    def embedding_size(self) -> int:
        return int(self.embedding_weight.shape[1])

    @staticmethod
    def text_positions(length: int) -> np.ndarray:
        if isinstance(length, bool) or length <= 0:
            raise ValueError("length must be greater than zero")
        positions = np.arange(length, dtype=np.int32)
        return np.broadcast_to(positions, (3, length)).copy()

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

    def preprocess(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        images: Any | None = None,
        user_content: Any | None = None,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        image_after: bool = False,
    ) -> HmQwen35PreparedRequest:
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        selected_system_prompt = self.system_prompt if system_prompt is None else system_prompt
        if selected_system_prompt is not None and not isinstance(selected_system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        if not isinstance(image_after, bool):
            raise TypeError("image_after must be a boolean")
        messages = []
        images = [] if images is None else ([images] if isinstance(images, (str, Path)) else list(images))
        if selected_system_prompt:
            messages.append({"role": "system", "content": selected_system_prompt})
        if images:
            try:
                from qwen35_vision import build_vision_processor, process_vision_info
            except ImportError as error:
                raise ImportError("Vision input requires the Qwen3.5 vision dependencies") from error
            content = (
                list(user_content)
                if user_content is not None
                else self._vision_user_content(prompt, images, image_after)
            )
            messages.append({"role": "user", "content": content})
            if self._vision_processor is None:
                if self.tokenizer_path is None:
                    raise ValueError("Vision input requires tokenizer_path")
                self._vision_processor = build_vision_processor(
                    self.tokenizer_path,
                    min_pixels=self.vision_min_pixels,
                    max_pixels=self.vision_max_pixels,
                    patch_size=self.patch_size,
                )
            template_kwargs = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
            }
            if reasoning_effort:
                template_kwargs["reasoning_effort"] = reasoning_effort
            video_items = [item for item in content if item.get("type") == "video"]
            video_kwargs = {}
            if video_items:
                from qwen35_video import load_video
                from qwen35_vision import ensure_video_processor
                from transformers.processing_utils import ProcessorMixin

                if any(item.get("type") == "image" for item in content):
                    raise ValueError("Mixed images and videos in one request are not supported")
                ensure_video_processor(self._vision_processor, self.tokenizer_path, self.patch_size)
                text = ProcessorMixin.apply_chat_template(
                    self._vision_processor, messages, **template_kwargs
                )
                image_inputs = None
                decoded = [load_video(self._vision_processor, item["video"]) for item in video_items]
                video_inputs = [frames for frames, _ in decoded]
                video_kwargs = {
                    "video_metadata": [metadata for _, metadata in decoded],
                    "do_sample_frames": False,
                }
            else:
                text = self._vision_processor.apply_chat_template(messages, **template_kwargs)
                image_inputs, video_inputs = process_vision_info(messages)
            model_inputs = self._vision_processor(
                text=[text], images=image_inputs, videos=video_inputs,
                padding=True, return_tensors="pt",
                **({} if video_items else {
                    "min_pixels": self.vision_min_pixels,
                    "max_pixels": self.vision_max_pixels,
                    "patch_size": self.patch_size,
                    "merge_size": 2,
                }),
                **video_kwargs,
            )
            input_ids = _as_numpy(model_inputs["input_ids"]).astype(np.int64, copy=False)
            if video_items:
                vision_values = model_inputs["pixel_values_videos"]
                grids = torch.as_tensor(model_inputs["video_grid_thw"])
                # Native video attention handles each temporal group independently.
                image_grid_thw = torch.repeat_interleave(grids, grids[:, 0], dim=0).clone()
                image_grid_thw[:, 0] = 1
            else:
                vision_values = model_inputs["pixel_values"]
                image_grid_thw = model_inputs["image_grid_thw"]
            logical_attention_mask = _as_numpy(model_inputs["attention_mask"]).astype(
                np.float16, copy=False
            )
        else:
            messages.append({"role": "user", "content": user_content if user_content is not None else prompt})
            template_kwargs = {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": enable_thinking,
            }
            if reasoning_effort:
                template_kwargs["reasoning_effort"] = reasoning_effort
            text = self.tokenizer.apply_chat_template(messages, **template_kwargs)
            encoded = self.tokenizer(text, return_tensors="np", add_special_tokens=False)
            input_ids = _as_numpy(encoded["input_ids"]).astype(np.int64, copy=False)
            vision_values = None
            image_grid_thw = None
            logical_attention_mask = np.ones((1, input_ids.shape[-1]), dtype=np.float16)
        if input_ids.ndim == 1:
            input_ids = input_ids.reshape(1, -1)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
            raise ValueError("tokenizer must return non-empty batch-1 input_ids")
        minimum = int(input_ids.min())
        maximum = int(input_ids.max())
        if minimum < 0 or maximum >= self.embedding_weight.shape[0]:
            raise ValueError("tokenizer returned an ID outside the embedding vocabulary")
        embeddings = self.embedding_weight[input_ids]
        length = int(input_ids.shape[1])
        return HmQwen35PreparedRequest(
            input_ids=np.array(input_ids, copy=True),
            embeddings=np.ascontiguousarray(embeddings),
            positions=self.text_positions(length),
            attention_mask=np.ascontiguousarray(logical_attention_mask),
            vision_values=vision_values,
            image_grid_thw=image_grid_thw,
            vision_token_id=(int(self._vision_processor.video_token_id)
                             if images and video_items else None),
            rendered_prompt=text,
            messages=tuple(messages),
        )

    def merge_vision(self, prepared: HmQwen35PreparedRequest, vision_embeddings: Any) -> HmQwen35PreparedRequest:
        if not prepared.uses_vision:
            return prepared
        import torch
        image_token_id = getattr(self._vision_processor, "image_token_id", None)
        if image_token_id is None:
            image_token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        image_token_id = prepared.vision_token_id if prepared.vision_token_id is not None else image_token_id
        token_mask = torch.as_tensor(prepared.input_ids) == int(image_token_id)
        token_embeds = torch.as_tensor(prepared.embeddings)
        features = torch.as_tensor(vision_embeddings)
        if int(token_mask.sum()) != int(features.shape[0]):
            raise ValueError("image token and vision feature counts differ")
        token_mask = token_mask.unsqueeze(-1).expand_as(token_embeds)
        merged = token_embeds.masked_scatter(token_mask, features.to(token_embeds.dtype))
        return replace(prepared, embeddings=np.ascontiguousarray(merged.numpy()))

    def build_vision_positions(self, prepared: HmQwen35PreparedRequest):
        import torch

        if not prepared.uses_vision:
            raise ValueError("prepared request does not contain vision inputs")
        positions = torch.zeros(
            3, prepared.input_ids.shape[0], prepared.input_ids.shape[1], dtype=torch.long
        )
        image_token_id = int(prepared.vision_token_id if prepared.vision_token_id is not None else self._vision_processor.image_token_id)
        ids = prepared.input_ids[0].tolist()
        grids = torch.as_tensor(prepared.image_grid_thw).reshape(-1, 3)
        attention = torch.as_tensor(prepared.attention_mask)
        parts = []
        image_index = 0
        start = 0
        while image_token_id in ids[start:]:
            end = ids.index(image_token_id, start)
            grid_t, grid_h, grid_w = (int(value) for value in grids[image_index].tolist())
            image_index += 1
            grid_h //= 2
            grid_w //= 2
            offset = int(parts[-1].max().item() + 1) if parts else 0
            parts.append(torch.arange(end - start).view(1, -1).expand(3, -1) + offset)
            time_ids = torch.arange(grid_t).view(-1, 1).expand(-1, grid_h * grid_w).flatten()
            height_ids = torch.arange(grid_h).view(1, -1, 1).expand(grid_t, -1, grid_w).flatten()
            width_ids = torch.arange(grid_w).view(1, 1, -1).expand(grid_t, grid_h, -1).flatten()
            parts.append(torch.stack((time_ids, height_ids, width_ids)) + end - start + offset)
            start = end + grid_t * grid_h * grid_w
        if start < len(ids):
            offset = int(parts[-1].max().item() + 1) if parts else 0
            parts.append(torch.arange(len(ids) - start).view(1, -1).expand(3, -1) + offset)
        value = torch.cat(parts, dim=1)
        positions[:, 0, attention[0] == 1] = value
        delta = value.max() + 1 - len(ids)
        return positions[:, 0, :].numpy(), int(delta)

    def build_prefill_inputs(self, prepared: HmQwen35PreparedRequest) -> PrefillInputs:
        if not isinstance(prepared, HmQwen35PreparedRequest):
            raise TypeError("prepared must be a HmQwen35PreparedRequest")
        return PrefillInputs(
            embeddings=prepared.embeddings,
            input_length=prepared.input_length,
            positions=prepared.positions,
            attention_mask=prepared.attention_mask,
        )

    def build_prefill_inputs_from_token_ids(self, token_ids: Any) -> PrefillInputs:
        """Build logical Prefill inputs for a caller-owned token sequence."""
        ids = _as_numpy(token_ids).astype(np.int64, copy=False)
        if ids.ndim == 1:
            ids = ids.reshape(1, -1)
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("token_ids must be a non-empty batch-1 sequence")
        if int(ids.min()) < 0 or int(ids.max()) >= self.embedding_weight.shape[0]:
            raise ValueError("token_ids contain an ID outside the embedding vocabulary")
        input_length = int(ids.shape[1])
        return PrefillInputs(
            embeddings=np.ascontiguousarray(self.embedding_weight[ids]),
            input_length=input_length,
            positions=self.text_positions(input_length),
            attention_mask=np.ones((1, input_length), dtype=np.float16),
        )

    def build_decode_inputs(
        self,
        token_id: int,
        *,
        position: int | None = None,
    ) -> DecodeInputs:
        if isinstance(token_id, bool) or not isinstance(token_id, (int, np.integer)):
            raise TypeError("token_id must be an integer")
        token_id = int(token_id)
        if not 0 <= token_id < self.embedding_weight.shape[0]:
            raise ValueError("token_id is outside the embedding vocabulary")
        embedding = self.embedding_weight[token_id].reshape(1, 1, -1)
        return DecodeInputs(
            embedding=np.ascontiguousarray(embedding),
            position=position,
        )

    def sample_prefill_outputs(
        self,
        outputs: PrefillOutputs,
        context: SamplingContext,
    ):
        if not isinstance(outputs, PrefillOutputs):
            raise TypeError("outputs must be PrefillOutputs")
        return self.sampler.sample(np.asarray(outputs.logits), context)

    def sample_decode_outputs(
        self,
        outputs: DecodeOutputs,
        context: SamplingContext,
    ):
        if not isinstance(outputs, DecodeOutputs):
            raise TypeError("outputs must be DecodeOutputs")
        if outputs.metadata:
            return self.sampler.argmax(outputs.logits, context, outputs.metadata)
        return self.sampler.sample(outputs.logits, context)

    def decode_text(
        self,
        token_ids: tuple[int, ...],
        emitted_text: str,
        *,
        final: bool = False,
    ) -> str:
        if not isinstance(token_ids, tuple):
            raise TypeError("token_ids must be a tuple")
        if not isinstance(emitted_text, str):
            raise TypeError("emitted_text must be a string")
        text = self.tokenizer.decode(list(token_ids), skip_special_tokens=True)
        if not text.startswith(emitted_text):
            raise ValueError("emitted_text is not a prefix of decoded text")
        delta = text[len(emitted_text) :]
        if final or (delta and _is_stable_char(delta[-1])):
            return delta
        return ""


def _merge_major(tensor: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    leading_shape = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading_shape, t, h, w)
    tensor = tensor.reshape(*leading_shape, t, h // 2, 2, w // 2, 2)
    base = len(leading_shape)
    return tensor.permute(
        *range(base), base, base + 1, base + 3, base + 2, base + 4
    ).flatten(len(leading_shape))


def _build_vision_inputs(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    capacity: int,
    dtype: np.dtype,
    num_position_embeddings: int,
    rotary_cache_length: int,
) -> tuple[dict[str, np.ndarray], int]:
    t, h, w = (int(value) for value in grid_thw.reshape(-1).tolist())
    if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
        raise ValueError(f"dynamic visual grid must be (1, h, w), got {(t, h, w)}")
    valid_patches = t * h * w
    if valid_patches > capacity:
        raise ValueError(f"image grid needs {valid_patches} patches, capacity is {capacity}")
    pixels = np.asarray(pixel_values)
    if pixels.ndim == 2:
        pixels = pixels[None, ...]
    if pixels.shape != (1, valid_patches, pixels.shape[-1]):
        raise ValueError("pixel_values and image_grid_thw are inconsistent")
    padded = np.zeros((1, capacity, pixels.shape[-1]), dtype=pixels.dtype)
    padded[:, :valid_patches] = pixels
    side = math.isqrt(num_position_embeddings)
    if side * side != num_position_embeddings:
        raise ValueError("num_position_embeddings must be a square")
    h_coords = torch.linspace(0, side - 1, h)
    w_coords = torch.linspace(0, side - 1, w)
    h_floor, w_floor = h_coords.to(torch.int64), w_coords.to(torch.int64)
    h_ceil = (h_floor + 1).clamp(max=side - 1)
    w_ceil = (w_floor + 1).clamp(max=side - 1)
    dh, dw = h_coords - h_floor, w_coords - w_floor
    ids = torch.stack(
        (
            h_floor[:, None] * side + w_floor[None, :],
            h_floor[:, None] * side + w_ceil[None, :],
            h_ceil[:, None] * side + w_floor[None, :],
            h_ceil[:, None] * side + w_ceil[None, :],
        )
    )
    weights = torch.stack(
        (
            (1 - dh)[:, None] * (1 - dw)[None, :],
            (1 - dh)[:, None] * dw[None, :],
            dh[:, None] * (1 - dw)[None, :],
            dh[:, None] * dw[None, :],
        )
    )
    ids = _merge_major(ids, t, h, w).reshape(4, -1)
    weights = _merge_major(weights, t, h, w).reshape(4, -1)
    position_ids = torch.zeros((4, capacity), dtype=torch.int64)
    position_weights = torch.zeros((4, capacity), dtype=torch.float32)
    position_ids[:, :valid_patches] = ids
    position_weights[:, :valid_patches] = weights
    rows = _merge_major(torch.arange(h).view(h, 1).expand(h, w), t, h, w).reshape(-1)
    cols = _merge_major(torch.arange(w).view(1, w).expand(h, w), t, h, w).reshape(-1)
    rotary = torch.zeros((2, capacity), dtype=torch.int64)
    rotary[0, :valid_patches] = rows
    rotary[1, :valid_patches] = cols
    if max(h, w) - 1 >= rotary_cache_length:
        raise ValueError("visual position exceeds rotary cache length")
    mask = torch.zeros((1, 1, 1, capacity), dtype=_dtype_from_numpy(dtype))
    mask[..., valid_patches:] = -torch.finfo(mask.dtype).max
    return {
        "pixel_values": padded,
        "position_ids": position_ids.numpy(),
        "position_weights": position_weights.numpy().astype(dtype, copy=False),
        "rotary_position_ids": rotary.numpy(),
        "attention_mask": mask.numpy().astype(dtype, copy=False),
    }, valid_patches // 4


def _dtype_from_numpy(dtype: np.dtype) -> torch.dtype:
    if np.dtype(dtype) == np.dtype(np.float16):
        return torch.float16
    if np.dtype(dtype) == np.dtype(np.float32):
        return torch.float32
    raise TypeError(f"Vision mask dtype must be float16 or float32, got {dtype!r}")


def _local_dump_images(images: tuple[object, ...]) -> tuple[Path, ...]:
    paths = []
    for image in images:
        if not isinstance(image, (str, Path)):
            raise TypeError(
                "Qwen3.5 Prefill dump only supports local image paths; "
                f"got {type(image).__name__}"
            )
        value = str(image)
        if value.startswith("file://"):
            value = value[7:]
        elif "://" in value:
            raise ValueError(
                "Qwen3.5 Prefill dump only supports local image paths; "
                f"got URI {value!r}"
            )
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"dump image does not exist: {path}")
        paths.append(path)
    return tuple(paths)


__all__ = [
    "HmQwen35PreparedRequest",
    "HmQwen35Process",
    "HmQwen35Request",
]
