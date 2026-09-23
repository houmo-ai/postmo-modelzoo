# Copyright (c) 2026 HOUMO AI
#
# File: wemm_visual_preprocess.py
# Description:
#   WeMM-Embedding visual preprocessing utilities. Prepares static-gear
#   model inputs, selects visual gears, and caps video frames to context.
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

"""Visual preprocessing, dynamic gear selection, and video sizing for WeMM."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch

VISUAL_INPUT_NAMES = (
    "pixel_values",
    "position_ids",
    "position_weights",
    "rotary_position_ids",
    "attention_mask",
)


def configure_visual_processor(
    processor: Any, vision_config: Mapping[str, Any], max_patch_capacity: int
) -> None:
    patch_size = int(vision_config["patch_size"])
    target = getattr(processor, "config", None)
    if target is None:
        target = getattr(processor, "image_processor", None)
    if target is None:
        raise TypeError("Processor does not expose visual configuration")
    target.patch_size = patch_size
    target.visual_input_mode = "patches"
    target.max_pixels = int(max_patch_capacity) * patch_size**2


def select_gear(valid_image_tokens: int, gears: Sequence[int]) -> int:
    for gear in sorted(int(value) for value in gears):
        if valid_image_tokens <= gear:
            return gear
    raise ValueError(
        f"Image needs {valid_image_tokens} tokens, exceeding largest visual gear {max(gears)}"
    )


def split_visual_patches(
    pixel_values: torch.Tensor, grids: torch.Tensor
) -> list[torch.Tensor]:
    sizes = [int(grid.prod().item()) for grid in grids]
    return list(torch.split(pixel_values, sizes, dim=0))


def video_frame_grids(
    pixel_values: torch.Tensor, grid_thw: torch.Tensor, merge_size: int
) -> torch.Tensor:
    """Expand video grids into one static visual invocation per temporal patch."""

    if pixel_values.ndim != 2 or grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError("Video inputs require flattened patches and [video, 3] grids")
    if grid_thw.numel() == 0 or bool((grid_thw <= 0).any()):
        raise ValueError(
            "Video grids must have positive temporal and spatial dimensions"
        )
    if bool((grid_thw[:, 1:] % int(merge_size)).any()):
        raise ValueError(f"Video grids must be divisible by merge size {merge_size}")
    expected = int(grid_thw.prod(dim=1).sum().item())
    if pixel_values.shape[0] != expected:
        raise ValueError(
            f"Video patches and grids do not match: {pixel_values.shape[0]} != {expected}"
        )
    grids = torch.repeat_interleave(grid_thw, grid_thw[:, 0], dim=0).clone()
    grids[:, 0] = 1
    return grids


def capped_video_nframes(
    model_inputs: Mapping[str, torch.Tensor],
    *,
    context_length: int,
    video_token_id: int,
    temporal_patch_size: int,
) -> int | None:
    """Return a smaller aligned frame count when video tokens exceed context."""

    input_ids = model_inputs["input_ids"]
    attention_mask = model_inputs.get("attention_mask")
    input_length = (
        int(attention_mask.sum().item())
        if attention_mask is not None
        else int(input_ids.shape[-1])
    )
    if input_length <= int(context_length):
        return None
    grid_thw = model_inputs.get("video_grid_thw")
    if grid_thw is None or grid_thw.numel() == 0:
        raise ValueError(
            f"Processed input length {input_length} exceeds context {context_length}"
        )
    temporal_patches = int(grid_thw[:, 0].sum().item())
    video_tokens = int((input_ids == int(video_token_id)).sum().item())
    if temporal_patches <= 0 or video_tokens <= 0 or video_tokens % temporal_patches:
        raise ValueError(
            "Cannot derive an aligned video frame limit from processor output"
        )
    non_video_tokens = input_length - video_tokens
    available_video_tokens = int(context_length) - non_video_tokens
    tokens_per_temporal_patch = video_tokens // temporal_patches
    max_temporal_patches = available_video_tokens // tokens_per_temporal_patch
    proposed = max_temporal_patches * int(temporal_patch_size)
    current_frames = temporal_patches * int(temporal_patch_size)
    proposed = min(proposed, current_frames - int(temporal_patch_size))
    proposed -= proposed % int(temporal_patch_size)
    if proposed < int(temporal_patch_size):
        raise ValueError(
            f"Even {temporal_patch_size} video frames cannot fit context {context_length}"
        )
    return proposed


def _merge_major(
    tensor: torch.Tensor, t: int, h: int, w: int, merge: int
) -> torch.Tensor:
    leading = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading, t, h, w)
    tensor = tensor.reshape(*leading, t, h // merge, merge, w // merge, merge)
    base = len(leading)
    tensor = tensor.permute(*range(base), base, base + 1, base + 3, base + 2, base + 4)
    return tensor.flatten(base)


def prepare_visual_inputs(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    *,
    gear: int,
    spatial_merge_size: int,
    num_position_embeddings: int,
    float_dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], int]:
    t, h, w = (int(value) for value in grid_thw.reshape(-1).tolist())
    merge = int(spatial_merge_size)
    if t != 1 or h <= 0 or w <= 0 or h % merge or w % merge:
        raise ValueError(f"Unsupported visual grid {(t, h, w)} for merge size {merge}")
    valid_patches = t * h * w
    capacity = int(gear) * merge * merge
    if valid_patches > capacity:
        raise ValueError(
            f"Visual grid needs {valid_patches} patches, gear m{gear} holds {capacity}"
        )

    pixels = pixel_values.reshape(1, valid_patches, -1)
    if valid_patches < capacity:
        pixels = torch.cat(
            (pixels, pixels.new_zeros(1, capacity - valid_patches, pixels.shape[-1])),
            dim=1,
        )

    side = math.isqrt(int(num_position_embeddings))
    if side * side != int(num_position_embeddings):
        raise ValueError("num_position_embeddings must be a perfect square")
    h_coords = torch.linspace(0, side - 1, h)
    w_coords = torch.linspace(0, side - 1, w)
    h0, w0 = h_coords.long(), w_coords.long()
    h1, w1 = (h0 + 1).clamp(max=side - 1), (w0 + 1).clamp(max=side - 1)
    dh, dw = h_coords - h0, w_coords - w0
    ids = torch.stack(
        (
            h0[:, None] * side + w0,
            h0[:, None] * side + w1,
            h1[:, None] * side + w0,
            h1[:, None] * side + w1,
        )
    )
    weights = torch.stack(
        (
            (1 - dh)[:, None] * (1 - dw),
            (1 - dh)[:, None] * dw,
            dh[:, None] * (1 - dw),
            dh[:, None] * dw,
        )
    )
    ids = _merge_major(ids, t, h, w, merge).reshape(4, -1)
    weights = _merge_major(weights, t, h, w, merge).reshape(4, -1).to(float_dtype)
    position_ids = torch.zeros((4, capacity), dtype=torch.int64)
    position_weights = torch.zeros((4, capacity), dtype=float_dtype)
    position_ids[:, :valid_patches] = ids
    position_weights[:, :valid_patches] = weights

    rows = _merge_major(
        torch.arange(h).view(h, 1).expand(h, w), t, h, w, merge
    ).reshape(-1)
    cols = _merge_major(
        torch.arange(w).view(1, w).expand(h, w), t, h, w, merge
    ).reshape(-1)
    rotary_ids = torch.zeros((2, capacity), dtype=torch.int64)
    rotary_ids[0, :valid_patches] = rows
    rotary_ids[1, :valid_patches] = cols
    attention_mask = torch.zeros((1, 1, 1, capacity), dtype=float_dtype)
    attention_mask[..., valid_patches:] = -torch.finfo(float_dtype).max
    return {
        "pixel_values": pixels,
        "position_ids": position_ids,
        "position_weights": position_weights,
        "rotary_position_ids": rotary_ids,
        "attention_mask": attention_mask,
    }, valid_patches // (merge * merge)
