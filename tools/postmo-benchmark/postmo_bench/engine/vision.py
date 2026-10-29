# Copyright (c) 2026 HOUMO AI
#
# File: vision.py
# Description:
#   Vision input path for the standalone Qwen3.5 engines. Ports the
#   gear-graph vision flow: pixel/position/rotary/mask input construction
#   (``build_vision_inputs``), per-image gear selection and graph execution,
#   embedding splice at image-pad positions, and M-RoPE position ids for the
#   text side. Mirrors the vendored reference
#   (``qwen_shared._build_vision_inputs`` / ``merge_vision`` /
#   ``build_vision_positions``) so token-level results stay identical.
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
"""Vision input path for the standalone Qwen3.5 engines.

Ports the gear-graph vision flow: pixel/position/rotary/mask input
construction (``build_vision_inputs``), per-image gear selection and graph
execution, embedding splice at image-pad positions, and M-RoPE position
ids for the text side. Mirrors the vendored reference
(``qwen_shared._build_vision_inputs`` / ``merge_vision`` /
``build_vision_positions``) so token-level results stay identical.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

_VENDOR_QWEN35 = (
    Path(__file__).resolve().parents[1] / "vendor" / "imodelzoo" / "qwen35"
)


def _ensure_vendor_path() -> None:
    path = str(_VENDOR_QWEN35)
    if path not in sys.path:
        sys.path.insert(0, path)


def load_vision_processor(
    tokenizer_path: str | Path,
    *,
    min_pixels: int,
    max_pixels: int,
    patch_size: int,
) -> Any:
    """Build the vendored Qwen3.5 HF processor lazily (imports torch)."""
    _ensure_vendor_path()
    from qwen35_vision import build_vision_processor

    return build_vision_processor(
        str(tokenizer_path),
        min_pixels=int(min_pixels),
        max_pixels=int(max_pixels),
        patch_size=int(patch_size),
    )


def process_vision_info(messages: list[dict[str, Any]]) -> tuple[Any, Any]:
    _ensure_vendor_path()
    from qwen35_vision import process_vision_info as _process

    return _process(messages)


def _merge_major(tensor: Any, t: int, h: int, w: int) -> Any:
    import torch

    leading_shape = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading_shape, t, h, w)
    tensor = tensor.reshape(*leading_shape, t, h // 2, 2, w // 2, 2)
    base = len(leading_shape)
    return tensor.permute(
        *range(base), base, base + 1, base + 3, base + 2, base + 4
    ).flatten(len(leading_shape))


def _mask_torch_dtype(dtype: np.dtype) -> Any:
    import torch

    if np.dtype(dtype) == np.dtype(np.float16):
        return torch.float16
    if np.dtype(dtype) == np.dtype(np.float32):
        return torch.float32
    raise TypeError(f"vision mask dtype must be float16 or float32, got {dtype!r}")


def build_vision_inputs(
    pixel_values: Any,
    grid_thw: Any,
    capacity: int,
    dtype: np.dtype,
    num_position_embeddings: int,
    rotary_cache_length: int,
) -> tuple[dict[str, np.ndarray], int]:
    """Pad one image to a gear's patch capacity; returns graph inputs and
    the number of valid output tokens (valid_patches // 4)."""
    import torch

    t, h, w = (int(value) for value in grid_thw.reshape(-1).tolist())
    if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
        raise ValueError(f"dynamic visual grid must be (1, h, w), got {(t, h, w)}")
    valid_patches = t * h * w
    if valid_patches > capacity:
        raise ValueError(
            f"image grid needs {valid_patches} patches, capacity is {capacity}"
        )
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
    mask = torch.zeros((1, 1, 1, capacity), dtype=_mask_torch_dtype(dtype))
    mask[..., valid_patches:] = -torch.finfo(mask.dtype).max
    return {
        "pixel_values": padded,
        "position_ids": position_ids.numpy(),
        "position_weights": position_weights.numpy().astype(dtype, copy=False),
        "rotary_position_ids": rotary.numpy(),
        "attention_mask": mask.numpy().astype(dtype, copy=False),
    }, valid_patches // 4


def merge_vision_embeddings(
    input_ids: np.ndarray,
    embeddings: np.ndarray,
    vision_embeddings: Any,
    image_token_id: int,
) -> np.ndarray:
    """Splice vision features into the token embeddings at image-pad
    positions; returns a new embeddings array."""
    import torch

    token_mask = torch.as_tensor(input_ids) == int(image_token_id)
    token_embeds = torch.as_tensor(embeddings)
    features = torch.as_tensor(vision_embeddings)
    if int(token_mask.sum()) != int(features.shape[0]):
        raise ValueError("image token and vision feature counts differ")
    token_mask = token_mask.unsqueeze(-1).expand_as(token_embeds)
    merged = token_embeds.masked_scatter(token_mask, features.to(token_embeds.dtype))
    return np.ascontiguousarray(merged.numpy())


def build_vision_positions(
    input_ids: np.ndarray,
    image_grid_thw: Any,
    attention_mask: np.ndarray,
    image_token_id: int,
) -> tuple[np.ndarray, int]:
    """M-RoPE positions (3, T) for a vision prompt plus the rope delta that
    decode positions must be offset by."""
    import torch

    positions = torch.zeros(
        3, input_ids.shape[0], input_ids.shape[1], dtype=torch.long
    )
    ids = input_ids[0].tolist()
    grids = torch.as_tensor(image_grid_thw).reshape(-1, 3)
    attention = torch.as_tensor(attention_mask)
    parts = []
    image_index = 0
    start = 0
    image_token = int(image_token_id)
    while image_token in ids[start:]:
        end = ids.index(image_token, start)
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


def resolve_vision_graphs(
    model_dir: str | Path,
    suffixes: tuple[str, ...],
) -> dict[int, str]:
    """Find ``*_visual_m{gear}{suffix}`` graphs under model_dir."""
    root = Path(model_dir)
    found: dict[int, str] = {}
    for path in sorted(root.rglob("*_visual_m*")):
        if not any(str(path).endswith(suffix) for suffix in suffixes):
            continue
        gear_text = path.stem.rsplit("_visual_m", 1)[-1]
        try:
            gear = int(gear_text)
        except ValueError:
            continue
        found[gear] = str(path)
    return found
