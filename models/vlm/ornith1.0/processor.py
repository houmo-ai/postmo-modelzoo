# Copyright (c) 2026 HOUMO AI
#
# File: processor.py
# Description:
#   Provide local tokenizer and dynamic image processing for Ornith.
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

import math
from pathlib import Path
from urllib.parse import unquote, urlparse

import torch
from PIL import Image

IMAGE_TOKEN = "<|image_pad|>"
DEFAULT_MERGE_SIZE = 2
DEFAULT_TEMPORAL_PATCH_SIZE = 2
_PLACEHOLDER = "<|ornith_image_placeholder|>"


def _load_image(value):
    """Load one supported local image and return an owned RGB image."""
    if isinstance(value, Image.Image):
        return value.copy().convert("RGB")
    if not isinstance(value, (str, Path)):
        raise ValueError(f"Unsupported image input: {type(value).__name__}")

    source = str(value)
    parsed = urlparse(source)
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path))
    elif parsed.scheme:
        raise ValueError(f"Unsupported image source: {source}")
    else:
        path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Image path is not a file: {path}")

    with Image.open(path) as image:
        return image.convert("RGB").copy()


def process_visual_info(messages):
    """Load local images and leave resizing to the image processor."""
    images = []
    for message in messages:
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for element in content:
            if not isinstance(element, dict):
                continue
            if element.get("type") == "video":
                raise ValueError("Ornith processor does not support video inputs")
            if element.get("type") == "image":
                images.append(_load_image(element.get("image")))
    return images, []


def _token_id(tokenizer, token):
    token_id = getattr(tokenizer, "image_token_id", None)
    if token_id is None:
        token_id = tokenizer.convert_tokens_to_ids(token)
    if token_id is None or token_id < 0:
        raise ValueError(f"Tokenizer does not define image token {token!r}")
    return int(token_id)


class OrnithProcessor:
    """Build the text and image inputs consumed by the Ornith demo."""

    def __init__(
        self,
        tokenizer,
        image_processor,
        patch_size,
        merge_size=DEFAULT_MERGE_SIZE,
        temporal_patch_size=DEFAULT_TEMPORAL_PATCH_SIZE,
        chat_template=None,
    ):
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.temporal_patch_size = int(temporal_patch_size)
        self.image_token = getattr(tokenizer, "image_token", IMAGE_TOKEN)
        self.image_token_id = _token_id(tokenizer, self.image_token)
        self.chat_template = chat_template or getattr(tokenizer, "chat_template", None)

    def apply_chat_template(self, messages, **kwargs):
        if self.chat_template is None:
            raise ValueError("Tokenizer has no chat template")
        if getattr(self.tokenizer, "chat_template", None) is None:
            self.tokenizer.chat_template = self.chat_template
        return self.tokenizer.apply_chat_template(messages, **kwargs)

    def _prepare_images(self, images):
        image_inputs = self.image_processor(
            images=images,
            return_tensors="pt",
        )
        data = dict(image_inputs)
        if "image_grid_thw" not in data:
            raise ValueError("image processor did not return image_grid_thw")
        image_grid_thw = torch.as_tensor(data["image_grid_thw"], dtype=torch.long)
        if image_grid_thw.shape[0] != len(images):
            raise ValueError(
                f"image grid count {image_grid_thw.shape[0]} does not match "
                f"image count {len(images)}"
            )
        data["image_grid_thw"] = image_grid_thw
        pixel_values = torch.as_tensor(data.pop("pixel_values"))
        split_sizes = [int(grid.prod().item()) for grid in image_grid_thw]
        if int(pixel_values.shape[0]) != sum(split_sizes):
            raise ValueError(
                f"pixel_values has {pixel_values.shape[0]} patches, "
                f"but image grids declare {sum(split_sizes)}"
            )
        data["hm_pixel_values"] = list(torch.split(pixel_values, split_sizes))
        return data

    def __call__(
        self,
        text,
        images=None,
        padding=True,
        return_tensors="pt",
    ):
        if return_tensors != "pt":
            raise ValueError("Ornith processor only supports return_tensors='pt'")
        if not isinstance(text, list) or len(text) != 1:
            raise ValueError("Ornith processor supports one text input")

        images = list(images or [])
        placeholder_count = text[0].count(self.image_token)
        if placeholder_count != len(images):
            raise ValueError(
                f"image placeholder count {placeholder_count} does not match "
                f"image count {len(images)}"
            )

        image_inputs = self._prepare_images(images) if images else {}
        expanded = text[0]
        image_grid_thw = image_inputs.get("image_grid_thw")
        if image_grid_thw is not None:
            merge_length = self.merge_size**2
            for grid in image_grid_thw:
                grid_size = int(grid.prod().item())
                if grid_size % merge_length:
                    raise ValueError(
                        f"image grid size {grid_size} is not divisible by {merge_length}"
                    )
                count = grid_size // merge_length
                expanded = expanded.replace(
                    self.image_token,
                    _PLACEHOLDER * count,
                    1,
                )
            expanded = expanded.replace(_PLACEHOLDER, self.image_token)

        text_inputs = self.tokenizer(
            [expanded],
            padding=padding,
            return_tensors=return_tensors,
        )
        return {**dict(text_inputs), **image_inputs}


def create_processor(
    tokenizer_dir,
    max_image_tokens,
    patch_size,
    merge_size=DEFAULT_MERGE_SIZE,
    temporal_patch_size=DEFAULT_TEMPORAL_PATCH_SIZE,
):
    """Load the tokenizer and create the local Ornith processor."""
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
        Qwen2VLImageProcessor,
    )

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    chat_template = getattr(tokenizer, "chat_template", None)
    template_path = Path(tokenizer_dir) / "chat_template.jinja"
    if chat_template is None:
        if not template_path.exists():
            raise ValueError(f"Tokenizer has no chat template: {template_path}")
        chat_template = template_path.read_text(encoding="utf-8")

    image_processor = Qwen2VLImageProcessor(
        do_resize=True,
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
        min_pixels=65536,
        max_pixels=max_image_tokens * merge_size**2 * patch_size**2,
    )
    return OrnithProcessor(
        tokenizer=tokenizer,
        image_processor=image_processor,
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
        chat_template=chat_template,
    )


def _merge_major(tensor, t, h, w, merge_size):
    leading_shape = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading_shape, t, h, w)
    tensor = tensor.reshape(
        *leading_shape,
        t,
        h // merge_size,
        merge_size,
        w // merge_size,
        merge_size,
    )
    leading_dims = list(range(len(leading_shape)))
    base = len(leading_shape)
    tensor = tensor.permute(*leading_dims, base, base + 1, base + 3, base + 2, base + 4)
    return tensor.flatten(len(leading_shape))


def build_visual_inputs(
    pixel_values,
    grid_thw,
    image_token_capacity,
    num_position_embeddings,
):
    """Pad one image and build the static visual-gear inputs."""
    t, h, w = (int(value) for value in grid_thw.reshape(-1).tolist())
    if t != 1 or h <= 0 or w <= 0:
        raise ValueError(f"unsupported visual grid: {(t, h, w)}")
    if h % DEFAULT_MERGE_SIZE or w % DEFAULT_MERGE_SIZE:
        raise ValueError(
            f"visual grid {(t, h, w)} must be divisible by {DEFAULT_MERGE_SIZE}"
        )

    valid_patches = t * h * w
    patch_capacity = int(image_token_capacity) * DEFAULT_MERGE_SIZE**2
    pixels = torch.as_tensor(pixel_values, dtype=torch.float16).reshape(
        1, valid_patches, -1
    )
    if valid_patches > patch_capacity:
        raise ValueError(
            f"image needs {valid_patches} patches, but selected visual gear "
            f"holds {patch_capacity}"
        )
    if valid_patches < patch_capacity:
        padding = pixels.new_zeros(
            (1, patch_capacity - valid_patches, pixels.shape[-1])
        )
        pixels = torch.cat((pixels, padding), dim=1)

    grid_side = math.isqrt(int(num_position_embeddings))
    if grid_side * grid_side != int(num_position_embeddings):
        raise ValueError("vision num_position_embeddings must be a perfect square")
    h_coords = torch.linspace(0, grid_side - 1, h)
    w_coords = torch.linspace(0, grid_side - 1, w)
    h_floor = h_coords.to(torch.int64)
    w_floor = w_coords.to(torch.int64)
    h_ceil = (h_floor + 1).clamp(max=grid_side - 1)
    w_ceil = (w_floor + 1).clamp(max=grid_side - 1)
    dh = h_coords - h_floor
    dw = w_coords - w_floor
    position_ids = torch.stack(
        (
            h_floor[:, None] * grid_side + w_floor[None, :],
            h_floor[:, None] * grid_side + w_ceil[None, :],
            h_ceil[:, None] * grid_side + w_floor[None, :],
            h_ceil[:, None] * grid_side + w_ceil[None, :],
        )
    )
    position_weights = torch.stack(
        (
            (1 - dh)[:, None] * (1 - dw)[None, :],
            (1 - dh)[:, None] * dw[None, :],
            dh[:, None] * (1 - dw)[None, :],
            dh[:, None] * dw[None, :],
        )
    )
    position_ids = _merge_major(position_ids, t, h, w, DEFAULT_MERGE_SIZE).reshape(
        4, -1
    )
    position_weights = _merge_major(
        position_weights, t, h, w, DEFAULT_MERGE_SIZE
    ).reshape(4, -1)

    rows = torch.arange(h).view(h, 1).expand(h, w)
    cols = torch.arange(w).view(1, w).expand(h, w)
    rows = _merge_major(rows, t, h, w, DEFAULT_MERGE_SIZE).reshape(-1)
    cols = _merge_major(cols, t, h, w, DEFAULT_MERGE_SIZE).reshape(-1)

    padded_ids = torch.zeros((4, patch_capacity), dtype=torch.int64)
    padded_weights = torch.zeros((4, patch_capacity), dtype=torch.float16)
    rotary_ids = torch.zeros((2, patch_capacity), dtype=torch.int64)
    padded_ids[:, :valid_patches] = position_ids
    padded_weights[:, :valid_patches] = position_weights.to(torch.float16)
    rotary_ids[0, :valid_patches] = rows
    rotary_ids[1, :valid_patches] = cols
    attention_mask = torch.zeros((1, 1, 1, patch_capacity), dtype=torch.float16)
    attention_mask[..., valid_patches:] = -torch.finfo(torch.float16).max
    return {
        "pixel_values": pixels,
        "position_ids": padded_ids,
        "position_weights": padded_weights,
        "rotary_position_ids": rotary_ids,
        "attention_mask": attention_mask,
    }
