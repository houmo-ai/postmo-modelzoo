# Copyright (c) 2026 HOUMO AI
#
# File: qwen_module.py
# Description:
#   Qwen3.5 Module for Vision, chunked Prefill, Decode, cache, and session state.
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

"""Qwen3.5 Module: Vision, chunked Prefill, Decode, and session state."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import numpy as np
import torch

from postmo_engine.backend import PostMoBackend
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    ModuleSessionState,
    PostMoModule,
    PrefillInputs,
    PrefillOutputs,
    SessionStatus,
)
from postmo_engine.perf import PerfTracker

from qwen_signature import Qwen35GraphSignature, parse_qwen35_signature


def _as_array(value: Any, *, dtype: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(value), dtype=dtype)


def _pad_positions(value: np.ndarray, length: int, dtype: str) -> np.ndarray:
    array = _as_array(value, dtype=dtype)
    if array.shape[-1] == length:
        return array
    if array.shape[-1] > length:
        raise ValueError("chunk exceeds the graph sequence length")
    missing = length - array.shape[-1]
    if array.shape[-1] == 0:
        raise ValueError("position input must not be empty")
    increments = np.arange(1, missing + 1, dtype=array.dtype)
    extension = array[..., -1:] + increments
    return np.concatenate((array, extension), axis=-1)


def _merge_major(tensor: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    leading_shape = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading_shape, t, h, w)
    tensor = tensor.reshape(*leading_shape, t, h // 2, 2, w // 2, 2)
    base = len(leading_shape)
    return tensor.permute(*range(base), base, base + 1, base + 3, base + 2, base + 4).flatten(len(leading_shape))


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
    mask = torch.zeros((1, 1, 1, capacity), dtype=dtype_from_numpy(dtype))
    mask[..., valid_patches:] = -torch.finfo(mask.dtype).max
    return {
        "pixel_values": padded,
        "position_ids": position_ids.numpy(),
        "position_weights": position_weights.numpy().astype(dtype, copy=False),
        "rotary_position_ids": rotary.numpy(),
        "attention_mask": mask.numpy().astype(dtype, copy=False),
    }, valid_patches // 4


def dtype_from_numpy(dtype: np.dtype) -> torch.dtype:
    """Return the Torch dtype corresponding to a Runtime NumPy dtype."""
    if np.dtype(dtype) == np.dtype(np.float16):
        return torch.float16
    if np.dtype(dtype) == np.dtype(np.float32):
        return torch.float32
    raise TypeError(f"Vision mask dtype must be float16 or float32, got {dtype!r}")


class Qwen35Module(PostMoModule):
    """Own Qwen3.5 Prefill/Decode execution and context_length."""

    def __init__(
        self,
        backend: PostMoBackend,
        prefill_path: str | Path,
        decode_path: str | Path,
        *,
        weight_manager: Any | None = None,
        perf: PerfTracker | None = None,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        lora_path: str | Path | None = None,
        ndevice: int = 1,
        token_argmax_single: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.perf = perf if perf is not None else backend.perf
        self.session_state = ModuleSessionState()
        self.vision_models = {}
        self.vision_gears = ()
        self.vision_patch_capacities = {}
        self.vision_patch_dim = 0
        self.vision_min_pixels = int(vision_min_pixels)
        self.num_position_embeddings = int(num_position_embeddings)
        self.visual_rope_cache_length = int(visual_rope_cache_length)
        self.patch_size = int(patch_size)
        self.lora_input_names = ()
        self.lora_path = None if lora_path is None else Path(lora_path).expanduser().resolve()
        if weight_manager is not None:
            manager = weight_manager
        elif ndevice == 1:
            manager = backend.create_weight_manager(0)
        else:
            manager = backend.create_weight_manager(device_ids=tuple(range(ndevice)))
        self.prefill_signature = parse_qwen35_signature(backend.model_info(prefill_path))
        self.decode_signature = parse_qwen35_signature(backend.model_info(decode_path))
        self._validate_signatures()
        backend.prepare_model_group(
            manager,
            model_paths=(prefill_path, decode_path),
        )
        dummy_inputs = self.prefill_signature.kv_inputs
        self.prefill_model = backend.load_model(
            prefill_path,
            model_category="llm",
            model_role="prefill",
            weight_manager=manager,
        )
        self.decode_model = backend.load_model(
            decode_path,
            model_category="llm",
            model_role="decode",
            weight_manager=manager,
            dummy_inputs=dummy_inputs,
        )
        self._decode_inv_block, self._decode_inv_offset = self._find_decode_inv_outputs()
        self._bind_caches()
        self._load_vision_models(vision_paths, ndevice)
        self._load_lora(lora_path)
        self._argmax_single = self._load_standalone_argmax(
            token_argmax_single,
            seq_len=1,
            role="sample",
        )
        if self._argmax_single is not None:
            self._argmax_vocab_size = self._argmax_single.vocab_size
            self._argmax_block_size = self._argmax_single.block_size
        else:
            self._argmax_vocab_size = self.decode_signature.vocab_size or self.prefill_signature.vocab_size
            self._argmax_block_size = self.decode_signature.argmax_block_size
            if self._argmax_block_size is None:
                from postmo_engine.argmax import layout_from_model_info

                token_dir = Path(decode_path).parent / "token_argmax"
                if not token_dir.is_dir():
                    token_dir = Path(decode_path).parent.parent / "token_argmax"
                for hmm in sorted(token_dir.glob("*_token_argmax_s*.hmm")) if token_dir.is_dir() else []:
                    _, block = layout_from_model_info(self.backend.model_info(hmm))
                    if block:
                        self._argmax_block_size = int(block)
                        break
        self.clear_session()

    def _load_standalone_argmax(
        self,
        path: str | Path | None,
        *,
        seq_len: int | None,
        role: str,
    ) -> Any | None:
        if path is None:
            return None
        from postmo_engine.argmax.hmm import StandaloneArgmaxHmm

        manager = self.backend.create_weight_manager(0)
        return StandaloneArgmaxHmm(
            self.backend,
            path,
            weight_manager=manager,
            seq_len=seq_len,
            model_category="llm",
            model_role=role,
        )

    def _load_vision_models(self, vision_paths, ndevice: int) -> None:
        if not vision_paths:
            return
        self.vision_gears = tuple(sorted(int(gear) for gear in vision_paths))
        vision_manager = self.backend.create_weight_manager(device_ids=(0,))
        for gear in self.vision_gears:
            model = self.backend.load_model(
                vision_paths[gear],
                model_category="llm",
                model_role=f"vision_m{gear}",
                weight_manager=vision_manager,
            )
            self.vision_models[gear] = model
            pixel_info = self.backend.input_info(model, "pixel_values")
            self.vision_patch_capacities[gear] = int(pixel_info.shape[1])
            self.vision_patch_dim = int(pixel_info.shape[2])

    @staticmethod
    def _is_lora_input(name: str) -> bool:
        return "lora_bundle_piplined_te" in name or "lora_bundle_pipelined_te" in name

    def _load_lora(self, lora_path) -> None:
        self.lora_input_names = tuple(
            name for name in self.backend.input_names(self.prefill_model) if self._is_lora_input(name)
        )
        decode_inputs = set(self.backend.input_names(self.decode_model))
        for name in self.lora_input_names:
            if name not in decode_inputs:
                raise RuntimeError(f"Decode model is missing LoRA input {name!r}")
            tensor = self.backend.get_device_input(self.prefill_model, name)
            self.backend.bind_device_input(self.decode_model, name, tensor)
        if self.lora_input_names:
            self.reset_lora(lora_path)

    def reset_lora(self, lora_path: str | Path | None) -> None:
        self.lora_path = None if lora_path is None else Path(lora_path).expanduser().resolve()
        for name in self.lora_input_names:
            info = self.backend.input_info(self.prefill_model, name)
            if self.lora_path is None:
                value = np.zeros(tuple(info.shape), dtype=info.dtype)
            else:
                value = np.load(self.lora_path / f"{name}.npy")
            self.backend.initialize_host_input(self.prefill_model, name, value)
        self.clear_session()

    def run_vision(self, pixel_values: Any, image_grid_thw: Any) -> Any:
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
            capacity = self.vision_patch_capacities[gear]
            image = pixels[offset : offset + valid_patches]
            offset += valid_patches
            if int(image.shape[0]) != valid_patches:
                raise ValueError("image grid exceeds pixel_values")
            info = self.backend.input_info(model, "position_weights")
            values, _ = _build_vision_inputs(
                image,
                grid,
                capacity,
                np.dtype(info.dtype),
                self.num_position_embeddings,
                self.visual_rope_cache_length,
            )
            self.backend.set_host_inputs(model, values)
            self.backend.run(model)
            output = self.backend.get_output(model, self.backend.output_names(model)[0])
            output = np.asarray(output)
            outputs.append(output.reshape(-1, output.shape[-1])[:valid_tokens])
        return np.concatenate(outputs, axis=0)

    @property
    def vision_patch_capacity(self) -> int:
        return max(self.vision_patch_capacities.values(), default=0)

    def _find_decode_inv_outputs(self):
        from postmo_engine.argmax import find_inv_outputs

        return find_inv_outputs(tuple(self.backend.output_names(self.decode_model)))

    def _pack_inv(self, inv_block, inv_offset, hmm=None):
        from postmo_engine.argmax import inv_metadata

        vocab = hmm.vocab_size if hmm is not None else self._argmax_vocab_size
        block = hmm.block_size if hmm is not None else self._argmax_block_size
        if vocab is None or block is None:
            raise ValueError(
                "fused token-argmax layout was not found on the graph: "
                f"vocab_size={vocab}, block_size={block}"
            )
        return inv_metadata(
            inv_block,
            inv_offset,
            vocab_size=int(vocab),
            block_size=int(block),
        )

    def _run_standalone_inv(self, hmm, device_logits):
        inv = hmm.run_device_inv(device_logits)
        if inv is None:
            return {}
        return self._pack_inv(inv[0], inv[1], hmm)

    def _validate_signatures(self) -> None:
        if self.prefill_signature.embedding_size != self.decode_signature.embedding_size:
            raise ValueError("Prefill and Decode embedding sizes differ")
        if self.prefill_signature.context_max_length != self.decode_signature.context_max_length:
            raise ValueError("Prefill and Decode context lengths differ")
        if self.decode_signature.embeddings.shape[1] != 1:
            raise ValueError("Decode embedding sequence length must be 1")

    @property
    def context_length(self) -> int:
        return self.session_state.context_length

    @property
    def context_max_length(self) -> int:
        return self.prefill_signature.context_max_length

    @property
    def prefill_length(self) -> int:
        return self.prefill_signature.prefill_length

    @property
    def embedding_size(self) -> int:
        return self.prefill_signature.embedding_size

    def _bind_caches(self) -> None:
        prefill_recurrent_outputs = set(self.prefill_signature.recurrent_outputs)
        for name in self.prefill_signature.kv_inputs:
            cache = self.backend.get_device_input(self.prefill_model, name)
            self.backend.bind_device_input(self.decode_model, name, cache)
        for name in self.prefill_signature.conv_inputs:
            output = name.replace("past_conv_cache_", "conv_cache_out_")
            cache = self.backend.get_device_input(self.prefill_model, name)
            self.backend.bind_device_output(self.prefill_model, output, cache)
            self.backend.bind_device_input(self.decode_model, name, cache)
            self.backend.bind_device_output(self.decode_model, output, cache)
        for name in self.prefill_signature.recurrent_inputs:
            output = name.replace("past_recurrent_state_", "recurrent_state_out_")
            cache = self.backend.get_device_input(self.prefill_model, name)
            if output in prefill_recurrent_outputs:
                self.backend.bind_device_output(self.prefill_model, output, cache)
            self.backend.bind_device_input(self.decode_model, name, cache)
            self.backend.bind_device_output(self.decode_model, output, cache)

    def clear_session(self) -> None:
        self.session_state.status = SessionStatus.EXECUTING
        try:
            cache_names = tuple(
                dict.fromkeys(
                    self.prefill_signature.kv_inputs
                    + self.prefill_signature.conv_inputs
                    + self.prefill_signature.recurrent_inputs
                )
            )
            for name in cache_names:
                cache = self.backend.get_device_input(self.prefill_model, name)
                self.backend.zero_tensor(cache)
        except Exception:
            self._mark_invalid()
            raise
        self.session_state = ModuleSessionState()

    def snapshot_prefix_state(self, context_length: int | None = None) -> dict[str, Any]:
        """Snapshot Prefix state after a successfully committed Prefill.

        ``model_layers`` inputs are the global-attention KV Cache. They are
        not cloned or restored for Prefix Cache; restoring ``context_length``
        is sufficient to roll back the logical global-attention position.
        Only local recurrent/conv state is copied here.
        """
        caches = {}
        names = self.prefill_signature.conv_inputs + self.prefill_signature.recurrent_inputs
        for name in names:
            caches[name] = self.backend.clone_tensor(self.backend.get_device_input(self.prefill_model, name))
        return {
            "context_length": self.context_length if context_length is None else context_length,
            "caches": caches,
        }

    def restore_prefix_state(self, snapshot: dict[str, Any]) -> None:
        """Restore local state and the logical global-attention position.

        Global-attention ``model_layers`` KV Cache is intentionally absent
        from the snapshot. Prefix restore rolls it back by restoring
        ``context_length`` instead of cloning device KV tensors.
        """
        caches = snapshot.get("caches")
        if not isinstance(caches, dict):
            raise ValueError("invalid prefix cache snapshot")
        for name, tensor in caches.items():
            destination = self.backend.get_device_input(self.prefill_model, name)
            self.backend.copy_tensor(tensor, destination)
        context_length = snapshot.get("context_length")
        if isinstance(context_length, bool) or not isinstance(context_length, int):
            raise ValueError("invalid prefix cache context length")
        if context_length < 0 or context_length > self.context_max_length:
            raise ValueError("prefix cache context length is outside model capacity")
        self.session_state.context_length = context_length
        self._mark_valid()

    def _set_named_inputs(self, model, values: dict[str, Any]) -> None:
        self.backend.set_host_inputs(model, values)

    def _chunk_values(
        self,
        signature: Qwen35GraphSignature,
        embeddings: np.ndarray,
        positions: np.ndarray,
        attention_mask: np.ndarray,
        valid_length: int,
        current_length: int,
    ) -> dict[str, Any]:
        sequence = signature.prefill_length
        padded_embeddings = np.zeros((1, sequence, signature.embedding_size), dtype=signature.embeddings.dtype)
        padded_embeddings[:, :current_length] = embeddings
        padded_positions = _pad_positions(positions, sequence, signature.time_positions.dtype)
        if padded_positions.ndim == 1:
            padded_positions = np.broadcast_to(padded_positions, (3, sequence)).copy()
        mask = np.zeros((1, sequence), dtype=signature.attention_mask.dtype)
        mask[:, :current_length] = attention_mask
        return {
            signature.embeddings.name: padded_embeddings,
            signature.time_positions.name: padded_positions[0],
            signature.height_positions.name: padded_positions[1],
            signature.width_positions.name: padded_positions[2],
            signature.valid_length.name: np.array([valid_length], dtype=signature.valid_length.dtype),
            signature.current_length.name: np.array([current_length], dtype=signature.current_length.dtype),
            signature.attention_mask.name: mask,
        }

    def prefill(
        self,
        inputs: PrefillInputs,
        *,
        progress_callback=None,
        snapshot_callback=None,
        dump_session=None,
    ) -> PrefillOutputs:
        if not isinstance(inputs, PrefillInputs):
            raise TypeError("inputs must be PrefillInputs")
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.ndim != 3 or embeddings.shape[0] != 1:
            raise ValueError("Prefill embeddings must have shape (1, T, D)")
        input_length = int(inputs.input_length)
        if embeddings.shape[1] != input_length:
            raise ValueError("input_length does not match embedding sequence")
        if embeddings.shape[2] != self.embedding_size:
            raise ValueError("Prefill embedding width does not match the graph")
        if inputs.positions is not None:
            positions = np.asarray(inputs.positions)
            if positions.ndim not in (1, 2) or positions.shape[-1] != input_length:
                raise ValueError("positions must have shape (T,) or (3, T)")
            if positions.ndim == 2 and positions.shape[0] != 3:
                raise ValueError("rank-2 positions must have shape (3, T)")
        attention_mask = np.ones((1, input_length), dtype=np.float16)
        if inputs.attention_mask is not None:
            attention_mask = np.asarray(inputs.attention_mask)
            if attention_mask.ndim == 1:
                attention_mask = attention_mask.reshape(1, -1)
            if attention_mask.shape != (1, input_length):
                raise ValueError("attention_mask must have shape (1, T)")
        if self.context_length + input_length > self.context_max_length:
            raise ValueError("input exceeds model context length")
        self._begin_execution()
        logits = None
        try:
            chunk_count = (input_length + self.prefill_length - 1) // self.prefill_length
            state_input_names = set(
                self.prefill_signature.kv_inputs
                + self.prefill_signature.conv_inputs
                + self.prefill_signature.recurrent_inputs
            )
            for chunk_index, start in enumerate(range(0, input_length, self.prefill_length)):
                is_final = chunk_index == chunk_count - 1
                current_length = min(self.prefill_length, input_length - start)
                chunk_embeddings = embeddings[:, start : start + current_length]
                if inputs.positions is None:
                    chunk_positions = np.arange(
                        self.context_length + start,
                        self.context_length + start + current_length,
                        dtype=self.prefill_signature.time_positions.dtype,
                    )
                else:
                    chunk_positions = positions[..., start : start + current_length] + self.context_length
                chunk_mask = attention_mask[:, start : start + current_length]
                values = self._chunk_values(
                    self.prefill_signature,
                    chunk_embeddings,
                    chunk_positions,
                    chunk_mask,
                    valid_length=self.context_length + start,
                    current_length=current_length,
                )
                self._set_named_inputs(self.prefill_model, values)
                if dump_session is not None:
                    input_names = self.backend.input_names(self.prefill_model)
                    if not is_final:
                        input_names = tuple(name for name in input_names if name not in state_input_names)
                    dump_session.write_prefill_inputs(
                        chunk_index,
                        {
                            name: self.backend.tensor_to_host(self.backend.get_device_input(self.prefill_model, name))
                            for name in input_names
                        },
                        is_final=is_final,
                    )
                self.backend.run(self.prefill_model)
                if is_final:
                    outputs = {
                        name: self.backend.get_output(self.prefill_model, name)
                        for name in self.backend.output_names(self.prefill_model)
                    }
                    logits = outputs[self.prefill_signature.logits.name]
                    if dump_session is not None:
                        dump_session.write_prefill_outputs(chunk_index, outputs)
                if snapshot_callback is not None:
                    committed_length = self.context_length + start + current_length
                    snapshot_callback(
                        committed_length,
                        self.snapshot_prefix_state(committed_length),
                    )
                if progress_callback is not None:
                    progress_callback(chunk_index + 1, chunk_count)
            self.session_state.context_length += input_length
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        return PrefillOutputs(logits=logits)

    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        if not isinstance(inputs, DecodeInputs):
            raise TypeError("inputs must be DecodeInputs")
        if self.remaining_context <= 0:
            raise ValueError("input exceeds model context length")
        embedding = np.asarray(inputs.embedding)
        if embedding.ndim == 1:
            embedding = embedding.reshape(1, 1, -1)
        elif embedding.ndim == 2:
            embedding = embedding.reshape(1, 1, -1)
        if embedding.shape != (1, 1, self.embedding_size):
            raise ValueError("Decode embedding must have shape (1, 1, D)")
        position = self.context_length if inputs.position is None else int(np.asarray(inputs.position).reshape(-1)[0])
        self._begin_execution()
        try:
            signature = self.decode_signature
            values = {
                signature.embeddings.name: embedding,
                signature.time_positions.name: np.array([position], dtype=signature.time_positions.dtype),
                signature.height_positions.name: np.array([position], dtype=signature.height_positions.dtype),
                signature.width_positions.name: np.array([position], dtype=signature.width_positions.dtype),
                signature.valid_length.name: np.array([self.context_length], dtype=signature.valid_length.dtype),
                signature.current_length.name: np.array([1], dtype=signature.current_length.dtype),
                signature.attention_mask.name: np.ones((1, 1), dtype=signature.attention_mask.dtype),
            }
            self._set_named_inputs(self.decode_model, values)
            self.backend.run(self.decode_model)
            logits = None
            metadata = {}
            if self._decode_inv_block is not None:
                metadata = self._pack_inv(
                    self.backend.get_output(self.decode_model, self._decode_inv_block),
                    self.backend.get_output(self.decode_model, self._decode_inv_offset),
                )
            else:
                logits_name = signature.logits.name
                if self._argmax_single is not None:
                    metadata = self._run_standalone_inv(
                        self._argmax_single,
                        self.backend.get_device_output(self.decode_model, logits_name),
                    )
                if not metadata:
                    logits = self.backend.get_output(self.decode_model, logits_name)
            self.session_state.context_length += 1
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        return DecodeOutputs(logits=logits, metadata=metadata)
