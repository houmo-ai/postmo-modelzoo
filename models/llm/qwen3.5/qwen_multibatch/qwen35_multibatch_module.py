# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_multibatch_module.py
# Description:
#   Runtime module for independent Qwen3.5 continuous-batching slots.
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

"""Runtime-owning module for four independent Qwen3.5 decode slots."""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

import numpy as np
import torch

from postmo_engine.backend import PostMoBackend
from postmo_engine.core import DecodeInputs, DecodeOutputs, ModuleSessionState, PostMoModule, PrefillInputs, PrefillOutputs, SessionStatus
from postmo_engine.perf import PerfTracker
from qwen35_multibatch_signature import parse_signature


def _merge_major(tensor: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    leading_shape = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading_shape, t, h, w)
    tensor = tensor.reshape(*leading_shape, t, h // 2, 2, w // 2, 2)
    base = len(leading_shape)
    return tensor.permute(*range(base), base, base + 1, base + 3, base + 2, base + 4).flatten(base)


def _vision_mask_dtype(dtype: np.dtype) -> torch.dtype:
    if np.dtype(dtype) == np.dtype(np.float16):
        return torch.float16
    if np.dtype(dtype) == np.dtype(np.float32):
        return torch.float32
    raise TypeError(f"Vision mask dtype must be float16 or float32, got {dtype!r}")


def _build_vision_inputs(
    pixel_values: Any,
    grid_thw: Any,
    capacity: int,
    dtype: np.dtype,
    num_position_embeddings: int,
    rotary_cache_length: int,
) -> tuple[dict[str, np.ndarray], int]:
    t, h, w = (int(value) for value in torch.as_tensor(grid_thw).reshape(-1).tolist())
    if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
        raise ValueError(f"dynamic visual grid must be (1, h, w), got {(t, h, w)}")
    valid_patches = t * h * w
    if valid_patches > capacity:
        raise ValueError(f"image grid needs {valid_patches} patches, capacity is {capacity}")
    pixels = np.asarray(pixel_values)
    if pixels.ndim == 2:
        pixels = pixels[None, ...]
    if pixels.ndim != 3 or pixels.shape[0] != 1 or pixels.shape[1] != valid_patches:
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
    ids = torch.stack((
        h_floor[:, None] * side + w_floor[None, :],
        h_floor[:, None] * side + w_ceil[None, :],
        h_ceil[:, None] * side + w_floor[None, :],
        h_ceil[:, None] * side + w_ceil[None, :],
    ))
    weights = torch.stack((
        (1 - dh)[:, None] * (1 - dw)[None, :],
        (1 - dh)[:, None] * dw[None, :],
        dh[:, None] * (1 - dw)[None, :],
        dh[:, None] * dw[None, :],
    ))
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
    mask = torch.zeros((1, 1, 1, capacity), dtype=_vision_mask_dtype(dtype))
    mask[..., valid_patches:] = -torch.finfo(mask.dtype).max
    return {
        "pixel_values": padded,
        "position_ids": position_ids.numpy(),
        "position_weights": position_weights.numpy().astype(dtype, copy=False),
        "rotary_position_ids": rotary.numpy(),
        "attention_mask": mask.numpy().astype(dtype, copy=False),
    }, valid_patches // 4


def _suffix(slot: int) -> str:
    return "" if slot == 0 else f"_batch{slot}"


def _slot_name(names: dict[int, Any], slot: int) -> str:
    if slot not in names:
        raise ValueError(f"graph is missing batch slot {slot} input")
    return names[slot].name


class Qwen35MultiBatchModule(PostMoModule):
    def __init__(self, backend: PostMoBackend, prefill_path: str | Path, decode_path: str | Path, *, batch: int = 4, ndevice: int = 1, device: int = 0, perf: PerfTracker | None = None, vision_paths: dict[int, str] | None = None, num_position_embeddings: int = 2304, visual_rope_cache_length: int = 3072) -> None:
        if ndevice != 1:
            raise ValueError("Qwen3.5 multi-batch example currently supports one device")
        if isinstance(device, bool) or not isinstance(device, int) or device < 0:
            raise ValueError("device must be a non-negative integer")
        self.backend = backend
        self.device = device
        self.perf = perf if perf is not None else backend.perf
        self.session_state = ModuleSessionState()
        self.vision_models = {}
        self.vision_gears = ()
        self.vision_patch_capacities = {}
        self.num_position_embeddings = int(num_position_embeddings)
        self.visual_rope_cache_length = int(visual_rope_cache_length)
        self.prefill_signature = parse_signature(backend.model_info(prefill_path))
        self.decode_signature = parse_signature(backend.model_info(decode_path))
        self.batch_size = self.decode_signature.embeddings.shape[0]
        if self.prefill_signature.embeddings.shape[0] != 1:
            raise ValueError("Prefill graph must have batch 1")
        if batch <= 0 or batch > self.batch_size:
            raise ValueError(f"requested batch must be between 1 and graph batch {self.batch_size}")
        self._validate_signatures()
        manager = backend.create_weight_manager(device)
        backend.prepare_model_group(
            manager,
            model_paths=(prefill_path, decode_path),
        )
        self.prefill_model = backend.load_model(prefill_path, model_category="llm", model_role="prefill", weight_manager=manager)
        self.decode_model = backend.load_model(
            decode_path,
            model_category="llm",
            model_role="decode",
            weight_manager=manager,
        )
        self._decode_cache_names = self._bind_decode_caches()
        self._slot_context = [0] * self.batch_size
        self._slot_rope_delta = [0] * self.batch_size
        self._load_vision_models(vision_paths)
        self.clear_session()

    def _load_vision_models(self, vision_paths: dict[int, str] | None) -> None:
        if not vision_paths:
            return
        self.vision_gears = tuple(sorted(int(gear) for gear in vision_paths))
        manager = self.backend.create_weight_manager(self.device)
        for gear in self.vision_gears:
            model = self.backend.load_model(
                vision_paths[gear],
                model_category="llm",
                model_role=f"vision_m{gear}",
                weight_manager=manager,
            )
            self.vision_models[gear] = model
            self.vision_patch_capacities[gear] = int(self.backend.input_info(model, "pixel_values").shape[1])

    def run_vision(self, pixel_values: Any, image_grid_thw: Any) -> np.ndarray:
        if not self.vision_models:
            raise ValueError("no Vision models are loaded")
        pixels = torch.as_tensor(pixel_values)
        grids = torch.as_tensor(image_grid_thw).reshape(-1, 3)
        if pixels.ndim == 3 and pixels.shape[0] == 1:
            pixels = pixels.squeeze(0)
        if pixels.ndim != 2 or int(pixels.shape[0]) != sum(int(torch.prod(grid).item()) for grid in grids):
            raise ValueError("pixel_values and image_grid_thw are inconsistent")
        outputs = []
        offset = 0
        for grid in grids:
            valid_patches = int(torch.prod(grid).item())
            valid_tokens = valid_patches // 4
            gear = next((item for item in self.vision_gears if valid_tokens <= item), None)
            if gear is None:
                raise ValueError(f"image needs {valid_tokens} tokens, loaded gears are {self.vision_gears}")
            model = self.vision_models[gear]
            image = pixels[offset : offset + valid_patches]
            offset += valid_patches
            info = self.backend.input_info(model, "position_weights")
            values, _ = _build_vision_inputs(
                image,
                grid,
                self.vision_patch_capacities[gear],
                np.dtype(info.dtype),
                self.num_position_embeddings,
                self.visual_rope_cache_length,
            )
            self.backend.set_host_inputs(model, values)
            self.backend.run(model)
            output = np.asarray(self.backend.get_output(model, self.backend.output_names(model)[0]))
            outputs.append(output.reshape(-1, output.shape[-1])[:valid_tokens])
        return np.concatenate(outputs, axis=0)

    def set_sequence_rope_delta(self, slot: int, rope_delta: int) -> None:
        self._slot_rope_delta[slot] = int(rope_delta)

    def _validate_signatures(self) -> None:
        if self.prefill_signature.context_max_length != self.decode_signature.context_max_length:
            raise ValueError("Prefill and Decode context lengths differ")
        if self.decode_signature.embeddings.shape[1] != 1:
            raise ValueError("Decode graph sequence length must be 1")
        for names in (
            self.decode_signature.time_positions,
            self.decode_signature.height_positions,
            self.decode_signature.width_positions,
            self.decode_signature.valid_lengths,
            self.decode_signature.current_lengths,
            self.decode_signature.attention_masks,
        ):
            if set(names) != set(range(self.batch_size)):
                raise ValueError("Decode graph must expose one auxiliary input for every batch slot")

    def _bind_decode_caches(self) -> dict[int, dict[str, Any]]:
        result: dict[int, dict[str, Any]] = {slot: {} for slot in range(self.batch_size)}
        for base in self.prefill_signature.kv_inputs + self.prefill_signature.conv_inputs + self.prefill_signature.recurrent_inputs:
            for slot in range(self.batch_size):
                name = base + _suffix(slot)
                if name not in self.decode_signature.inputs:
                    raise ValueError(f"Decode graph is missing cache input {name!r}")
                tensor = self.backend.get_device_input(self.decode_model, name)
                result[slot][base] = tensor
                output_base = base.replace("past_conv_cache_", "conv_cache_out_").replace("past_recurrent_state_", "recurrent_state_out_")
                output_name = output_base + _suffix(slot)
                if output_name in self.decode_signature.outputs:
                    self.backend.bind_device_output(self.decode_model, output_name, tensor)
        return result

    def _bind_prefill_slot(self, slot: int) -> None:
        for base in self.prefill_signature.kv_inputs + self.prefill_signature.conv_inputs + self.prefill_signature.recurrent_inputs:
            tensor = self._decode_cache_names[slot][base]
            self.backend.bind_device_input(self.prefill_model, base, tensor)
            output_base = base.replace("past_conv_cache_", "conv_cache_out_").replace("past_recurrent_state_", "recurrent_state_out_")
            if output_base in self.prefill_signature.outputs:
                self.backend.bind_device_output(self.prefill_model, output_base, tensor)

    @property
    def context_length(self) -> int:
        return max(self._slot_context, default=0)

    @property
    def context_max_length(self) -> int:
        return self.decode_signature.context_max_length

    @property
    def prefill_length(self) -> int:
        return self.prefill_signature.prefill_length

    def sequence_context_length(self, slot: int) -> int:
        return self._slot_context[slot]

    def clear_session(self) -> None:
        self.session_state.status = SessionStatus.EXECUTING
        try:
            for slot in range(self.batch_size):
                for tensor in self._decode_cache_names[slot].values() if hasattr(self, "_decode_cache_names") else ():
                    self.backend.zero_tensor(tensor)
        except Exception:
            self._mark_invalid()
            raise
        self._slot_context = [0] * self.batch_size
        self._slot_rope_delta = [0] * self.batch_size
        self.session_state = ModuleSessionState()

    def reset_sequence(self, slot: int) -> None:
        """Clear one completed slot before assigning it to a new request."""
        if not 0 <= slot < self.batch_size:
            raise ValueError("invalid sequence slot")
        self._require_valid_session()
        try:
            for tensor in self._decode_cache_names[slot].values():
                self.backend.zero_tensor(tensor)
        except Exception:
            self._mark_invalid()
            raise
        self._slot_context[slot] = 0
        self._slot_rope_delta[slot] = 0

    def _prefill_values(self, inputs: PrefillInputs, start: int, length: int) -> dict[str, Any]:
        signature = self.prefill_signature
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        values = np.zeros(signature.embeddings.shape, dtype=signature.embeddings.dtype)
        values[:, :length] = embeddings[:, start:start + length]
        positions = np.asarray(inputs.positions) if inputs.positions is not None else np.broadcast_to(np.arange(start, start + length, dtype=np.int32), (3, length))
        padded_pos = np.zeros((3, signature.prefill_length), dtype=signature.time_positions[0].dtype)
        current_positions = positions[:, start:start + length] if positions.ndim == 2 else np.broadcast_to(positions[start:start + length], (3, length))
        current_positions = current_positions + self._prefill_base_context
        padded_pos[:, :length] = current_positions
        if length < signature.prefill_length:
            increments = np.arange(1, signature.prefill_length - length + 1, dtype=padded_pos.dtype)
            padded_pos[:, length:] = current_positions[:, -1:] + increments
        mask = np.zeros((1, signature.prefill_length), dtype=signature.attention_masks[0].dtype)
        mask[:, :length] = np.asarray(inputs.attention_mask)[:, start:start + length] if inputs.attention_mask is not None else 1
        return {
            signature.embeddings.name: values,
            signature.time_positions[0].name: padded_pos[0],
            signature.height_positions[0].name: padded_pos[1],
            signature.width_positions[0].name: padded_pos[2],
            signature.valid_lengths[0].name: np.array([self._active_prefill_context], dtype=signature.valid_lengths[0].dtype),
            signature.current_lengths[0].name: np.array([length], dtype=signature.current_lengths[0].dtype),
            signature.attention_masks[0].name: mask,
        }

    def prefill(self, slot: int, inputs: PrefillInputs) -> PrefillOutputs:
        if not 0 <= slot < self.batch_size:
            raise ValueError("invalid sequence slot")
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.ndim != 3 or embeddings.shape[0] != 1 or embeddings.shape[1] != inputs.input_length or embeddings.shape[2] != self.prefill_signature.embeddings.shape[-1]:
            raise ValueError("Prefill embeddings do not match the graph")
        if self._slot_context[slot] + inputs.input_length > self.context_max_length:
            raise ValueError("input exceeds model context length")
        self._require_valid_session()
        self._begin_execution()
        self._bind_prefill_slot(slot)
        self._active_prefill_context = self._slot_context[slot]
        self._prefill_base_context = self._active_prefill_context
        logits = None
        try:
            for start in range(0, inputs.input_length, self.prefill_length):
                length = min(self.prefill_length, inputs.input_length - start)
                self.backend.set_host_inputs(self.prefill_model, self._prefill_values(inputs, start, length))
                self.backend.run(self.prefill_model)
                logits = self.backend.get_output(self.prefill_model, self.prefill_signature.logits.name)
                self._active_prefill_context += length
            self._slot_context[slot] = self._active_prefill_context
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        return PrefillOutputs(logits=logits)

    def decode(self, slots: tuple[int, ...], inputs: DecodeInputs) -> DecodeOutputs:
        if not slots or len(slots) > self.batch_size or len(set(slots)) != len(slots):
            raise ValueError("slots must contain one or more unique batch slots")
        embedding = np.asarray(inputs.embedding)
        if embedding.shape != (len(slots), 1, self.decode_signature.embeddings.shape[-1]):
            raise ValueError("Decode embedding batch does not match active slots")
        self._require_valid_session()
        self._begin_execution()
        signature = self.decode_signature
        if any(self._slot_context[slot] >= self.context_max_length for slot in slots):
            raise ValueError("one or more active sequences reached model context capacity")
        values = np.zeros(signature.embeddings.shape, dtype=signature.embeddings.dtype)
        for index, slot in enumerate(slots):
            values[slot] = embedding[index]
        host: dict[str, Any] = {signature.embeddings.name: values}
        for slot in range(self.batch_size):
            if slot in slots:
                context_length = self._slot_context[slot]
                position = context_length + self._slot_rope_delta[slot]
                host[_slot_name(signature.time_positions, slot)] = np.array([position], dtype=signature.time_positions[slot].dtype)
                host[_slot_name(signature.height_positions, slot)] = np.array([position], dtype=signature.height_positions[slot].dtype)
                host[_slot_name(signature.width_positions, slot)] = np.array([position], dtype=signature.width_positions[slot].dtype)
                host[_slot_name(signature.valid_lengths, slot)] = np.array([max(context_length, 1)], dtype=signature.valid_lengths[slot].dtype)
                host[_slot_name(signature.attention_masks, slot)] = np.ones((1, 1), dtype=signature.attention_masks[slot].dtype)
            else:
                # The Runtime contract uses current_length=0 to disable a slot.
                host[_slot_name(signature.current_lengths, slot)] = np.array([0], dtype=signature.current_lengths[slot].dtype)
                continue
            host[_slot_name(signature.current_lengths, slot)] = np.array([1], dtype=signature.current_lengths[slot].dtype)
        try:
            self.backend.set_host_inputs(self.decode_model, host)
            self.backend.run(self.decode_model)
            logits = self.backend.get_output(self.decode_model, signature.logits.name)
            for slot in slots:
                self._slot_context[slot] += 1
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        logits = np.asarray(logits)
        if logits.ndim >= 1 and logits.shape[0] == self.batch_size:
            logits = logits[list(slots)]
        return DecodeOutputs(logits=logits)
