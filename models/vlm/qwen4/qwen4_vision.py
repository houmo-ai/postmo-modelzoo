# Copyright (c) 2026 HOUMO AI
#
# File: qwen4_vision.py
# Description:
#   Qwen4 image preprocessing and dynamic Vision HMM inputs.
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

"""Image patches and Vision geometry following the Qwen3.5 HMM path."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import torch

VISION_GEARS = (96, 196, 384, 704, 1536)


def image_positions(input_ids, grids, image_token_id):
    """Build batch-one image MRoPE positions without loading model weights."""
    ids = np.asarray(input_ids).reshape(-1)
    parts = []
    start = 0
    position = 0
    for t, h, w in np.asarray(grids).reshape(-1, 3):
        if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
            raise ValueError("Image grid must be [1, even H, even W]")
        matches = np.flatnonzero(ids[start:] == image_token_id)
        if not matches.size:
            raise ValueError("Image grid has no corresponding placeholder span")
        end = start + int(matches[0])
        text_length = end - start
        parts.append(np.broadcast_to(np.arange(text_length) + position, (3, text_length)))
        position += text_length
        h, w = int(h // 2), int(w // 2)
        count = h * w
        if not np.all(ids[end:end + count] == image_token_id) or end + count > len(ids):
            raise ValueError("Image placeholder span does not match its grid")
        parts.append(np.stack((np.zeros(count, np.int64), np.repeat(np.arange(h), w), np.tile(np.arange(w), h))) + position)
        position += max(h, w)
        start = end + count
    if np.any(ids[start:] == image_token_id):
        raise ValueError("Unexpected extra image placeholders")
    text_length = len(ids) - start
    parts.append(np.broadcast_to(np.arange(text_length) + position, (3, text_length)))
    return np.ascontiguousarray(np.concatenate(parts, axis=1), dtype=np.int64)


def _vision_path_sort_key(path):
    """Prefer numeric gear order; accept arbitrary explicitly supplied names."""
    match = re.search(r"_m(\d+)$", Path(path).stem)
    return (0, int(match.group(1)), str(path)) if match else (1, 0, str(path))


class Qwen4Vision:
    """Load static visual gears and encode real image patches in input order."""

    def __init__(self, backend, paths, device_id, vision_config):
        self.backend = backend
        self.config = vision_config
        self.models = {}
        # All gears represent the same ViT weights. Keep exactly one manager
        # on one device so Runtime can reuse identical weight allocations.
        self.weight_manager = backend.create_weight_manager(device_id)
        for path in sorted(paths, key=_vision_path_sort_key):
            model = backend.load_model(path, model_category="vlm", model_role="vision", weight_manager=self.weight_manager)
            inputs = {name.removesuffix('.hmcc.format'): name for name in backend.input_names(model)}
            required = {'pixel_values', 'position_ids', 'position_weights', 'rotary_position_ids', 'attention_mask'}
            if set(inputs) != required:
                raise ValueError(f"Unsupported Vision HMM inputs: {path}: {tuple(inputs)}")
            pixels = backend.input_info(model, inputs['pixel_values'])
            capacity = int(pixels.shape[1])
            expected_width = 3 * 2 * int(vision_config['patch_size']) ** 2
            if tuple(pixels.shape) != (1, capacity, expected_width) or capacity % 4:
                raise ValueError(f"Unexpected Vision patch layout: {pixels.shape}")
            gear = capacity // 4
            if gear in self.models:
                raise ValueError(f"Duplicate Vision gear {gear}")
            outputs = backend.output_names(model)
            if len(outputs) != 1:
                raise ValueError(f"Vision HMM must expose one image embedding output: {path}")
            self.models[gear] = (model, inputs, outputs[0])
        if not self.models:
            raise ValueError("Image inference requires at least one Vision HMM")

    def encode(self, pixels, grids):
        pixels = np.asarray(pixels)
        grids = np.asarray(grids).reshape(-1, 3)
        if pixels.ndim != 2 or len(pixels) != sum(int(grid.prod()) for grid in grids):
            raise ValueError("Image patches and grids do not match")
        outputs = []
        offset = 0
        for grid in grids:
            patches = int(grid.prod())
            tokens = patches // 4
            gear = next((g for g in sorted(self.models) if tokens <= g), None)
            if gear is None:
                raise ValueError(f"Image needs {tokens} tokens, loaded gears: {sorted(self.models)}")
            model, ports, output = self.models[gear]
            dtype = np.dtype(self.backend.input_info(model, ports['position_weights']).dtype)
            values, valid = _build_vision_inputs(
                pixels[offset:offset + patches], torch.as_tensor(grid), gear * 4, dtype,
                int(self.config['num_position_embeddings']), max(3072, max(self.models) * 2),
            )
            feed = {ports[name]: np.ascontiguousarray(value, dtype=self.backend.input_info(model, ports[name]).dtype)
                    for name, value in values.items()}
            self.backend.set_host_inputs(model, feed)
            self.backend.run(model)
            result = np.asarray(self.backend.get_output(model, output))
            width = int(self.config['out_hidden_size'])
            if result.shape not in ((1, gear, width), (gear, width)):
                raise ValueError(f"Unexpected Vision output shape: {result.shape}")
            outputs.append(result.reshape(gear, width)[:valid].copy())
            offset += patches
        return np.concatenate(outputs, axis=0)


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
