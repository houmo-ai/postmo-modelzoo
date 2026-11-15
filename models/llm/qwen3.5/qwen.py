# Copyright (c) 2026 HOUMO AI
#
# File: qwen.py
# Description:
#   Qwen3.5 graph signature, Runtime module, and request engine.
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

"""Qwen3.5 graph signature, Runtime module, and request engine."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.checkpoint import PrefillDumpWriter
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    EngineRequest,
    ModuleSessionState,
    OutputChunk,
    PostMoEngine,
    PostMoModule,
    PrefillInputs,
    PrefillOutputs,
    RequestResult,
    SessionStatus,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import (
    SamplingContext,
    SamplingParams,
    TokenSampler,
    is_pure_greedy,
)
from qwen_shared import (
    HmQwen35Process,
    HmQwen35Request,
    _build_vision_inputs,
    _local_dump_images,
)

_DTYPE_MAP = {
    "FLOAT16": "float16",
    "FLOAT32": "float32",
    "INT32": "int32",
    "INT16": "int16",
}


def _is_lora_input(name: str) -> bool:
    return (
        name.startswith("lora_input_")
        or "lora_bundle_piplined_te" in name
        or "lora_bundle_pipelined_te" in name
    )


@dataclass(frozen=True)
class HmQwen35TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class HmQwen35GraphSignature:
    embeddings: HmQwen35TensorSpec
    time_positions: HmQwen35TensorSpec
    height_positions: HmQwen35TensorSpec
    width_positions: HmQwen35TensorSpec
    valid_length: HmQwen35TensorSpec
    current_length: HmQwen35TensorSpec
    attention_mask: HmQwen35TensorSpec
    logits: HmQwen35TensorSpec
    kv_inputs: tuple[str, ...]
    conv_inputs: tuple[str, ...]
    recurrent_inputs: tuple[str, ...]
    conv_outputs: tuple[str, ...]
    recurrent_outputs: tuple[str, ...]
    prefill_length: int
    context_max_length: int
    embedding_size: int
    vocab_size: int | None = None
    argmax_block_size: int | None = None


def _tensor_item(item: dict[str, Any]) -> dict[str, Any]:
    info = item.get("info")
    if isinstance(info, dict) and "name" in info:
        return info
    return item


def _spec(item: dict[str, Any]) -> HmQwen35TensorSpec:
    item = _tensor_item(item)
    dtype = str(item["dtype"]).upper()
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"unsupported tensor dtype: {item['dtype']!r}")
    return HmQwen35TensorSpec(
        name=str(item["name"]),
        shape=tuple(int(value) for value in item["shape"]),
        dtype=_DTYPE_MAP[dtype],
    )


def _require(inputs: dict[str, dict[str, Any]], *names: str) -> dict[str, Any]:
    for name in names:
        if name in inputs:
            return inputs[name]
    raise ValueError(f"graph is missing required input {names[0]!r}")


def _find_output(outputs: dict[str, dict[str, Any]], keyword: str) -> dict[str, Any] | None:
    for name, item in outputs.items():
        if keyword in name:
            return item
    return None


def parse_qwen35_signature(model_info: str) -> HmQwen35GraphSignature:
    payload = json.loads(model_info)
    inputs = {_tensor_item(item)["name"]: _tensor_item(item) for item in payload["input"]}
    outputs = {_tensor_item(item)["name"]: _tensor_item(item) for item in payload["output"]}
    inv_block = _find_output(outputs, "token_inv_block")
    vocab_size = None
    if "logits" in outputs:
        logits = _spec(outputs["logits"])
        if logits.shape:
            vocab_size = int(logits.shape[-1])
    elif inv_block is not None:
        logits = _spec(inv_block)
    else:
        raise ValueError("graph is missing logits output")
    embeddings = _spec(_require(inputs, "input_1", "embeddings"))
    if len(embeddings.shape) != 3:
        raise ValueError(f"embedding input must be rank 3, got {embeddings.shape}")
    state_inputs = tuple(name for name in inputs if not _is_lora_input(name))
    kv_inputs = tuple(name for name in state_inputs if "model_layers" in name)
    conv_inputs = tuple(name for name in state_inputs if "conv_cache" in name)
    recurrent_inputs = tuple(name for name in state_inputs if "recurrent_state" in name)
    conv_outputs = tuple(name for name in outputs if name.startswith("conv_cache_out_"))
    recurrent_outputs = tuple(name for name in outputs if name.startswith("recurrent_state_out_"))
    custom = json.loads(payload.get("info", {}).get("custom_msg") or "{}")
    if vocab_size is None and custom.get("vocab_size"):
        vocab_size = int(custom["vocab_size"])
    argmax_block_size = int(custom["block_size"]) if custom.get("block_size") else None
    if argmax_block_size is None and vocab_size:
        for item in (*inputs.values(), *outputs.values()):
            shape = tuple(int(value) for value in item.get("shape") or ())
            if len(shape) == 4 and shape[-2] * shape[-1] == vocab_size:
                argmax_block_size = int(shape[-1])
                break
    prefill_length = int(embeddings.shape[1])
    context_max_length = int(custom.get("context_length") or 0)
    if context_max_length <= 0 and kv_inputs:
        context_max_length = int(tuple(inputs[kv_inputs[0]]["shape"])[2])
    if context_max_length <= 0:
        raise ValueError("unable to determine context_max_length")
    return HmQwen35GraphSignature(
        embeddings=embeddings,
        time_positions=_spec(_require(inputs, "time_position_ids")),
        height_positions=_spec(_require(inputs, "hight_position_ids", "height_position_ids")),
        width_positions=_spec(_require(inputs, "width_position_ids")),
        valid_length=_spec(_require(inputs, "valid_length")),
        current_length=_spec(_require(inputs, "current_length")),
        attention_mask=_spec(_require(inputs, "linear_attn_mask", "attention_mask")),
        logits=logits,
        kv_inputs=kv_inputs,
        conv_inputs=conv_inputs,
        recurrent_inputs=recurrent_inputs,
        conv_outputs=conv_outputs,
        recurrent_outputs=recurrent_outputs,
        prefill_length=prefill_length,
        context_max_length=context_max_length,
        embedding_size=int(embeddings.shape[-1]),
        vocab_size=vocab_size,
        argmax_block_size=argmax_block_size,
    )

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



class HmQwen35Module(PostMoModule):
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
        return _is_lora_input(name)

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
        if self.lora_input_names or lora_path is not None:
            self.reset_lora(lora_path)

    def reset_lora(self, lora_path: str | Path | None) -> None:
        resolved_path = None if lora_path is None else Path(lora_path).expanduser().resolve()
        if resolved_path is not None and not self.lora_input_names:
            raise ValueError("LoRA adapter was specified but the model exposes no recognized LoRA inputs")
        values = []
        for name in self.lora_input_names:
            info = self.backend.input_info(self.prefill_model, name)
            if resolved_path is None:
                value = np.zeros(tuple(info.shape), dtype=info.dtype)
            else:
                value = np.load(resolved_path / f"{name}.npy", allow_pickle=False)
                if value.shape != tuple(info.shape) or value.dtype != info.dtype:
                    raise RuntimeError(
                        f"LoRA input {name!r} expects {tuple(info.shape)} with dtype {info.dtype}, "
                        f"got {value.shape} with dtype {value.dtype}"
                    )
            values.append((name, value))
        # Validate the complete adapter before changing any device inputs.
        for name, value in values:
            self.backend.initialize_host_input(self.prefill_model, name, value)
        self.lora_path = resolved_path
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
        if int(pixels.shape[1]) != self.vision_patch_dim:
            raise ValueError(
                f"Processor patch width {pixels.shape[1]} does not match Vision HMM "
                f"patch width {self.vision_patch_dim}"
            )
        if any(int(grid[0]) != 1 or int(grid[1]) <= 0 or int(grid[2]) <= 0
               or int(grid[1]) % 2 or int(grid[2]) % 2 for grid in grids):
            raise ValueError("Vision HMM requires temporal groups shaped (1, even H, even W)")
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
        for name in self.prefill_signature.kv_inputs:
            cache = self.backend.get_device_input(self.prefill_model, name)
            self.backend.bind_device_input(self.decode_model, name, cache)

        prefill_outputs = set(self.backend.output_names(self.prefill_model))
        decode_outputs = set(self.backend.output_names(self.decode_model))
        self._local_state_buffers: dict[str, tuple[Any, Any]] = {}
        self._local_state_active: dict[str, int] = {}
        local_state_names = self.prefill_signature.conv_inputs + self.prefill_signature.recurrent_inputs
        for name in local_state_names:
            output = self._local_state_output_name(name)
            ping = self.backend.get_device_input(self.prefill_model, name)
            if output in prefill_outputs:
                pong = self.backend.get_device_output(self.prefill_model, output)
            elif output in decode_outputs:
                pong = self.backend.get_device_output(self.decode_model, output)
            else:
                raise ValueError(f"Local-state output {output!r} is missing")
            self._local_state_buffers[name] = (ping, pong)
            self._local_state_active[name] = 0
        self._rebind_local_states()

    @staticmethod
    def _local_state_output_name(name: str) -> str:
        return name.replace("past_conv_cache_", "conv_cache_out_").replace(
            "past_recurrent_state_", "recurrent_state_out_"
        )

    def _rebind_local_states(self) -> None:
        prefill_inputs = set(self.backend.input_names(self.prefill_model))
        prefill_outputs = set(self.backend.output_names(self.prefill_model))
        decode_inputs = set(self.backend.input_names(self.decode_model))
        decode_outputs = set(self.backend.output_names(self.decode_model))
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            current = buffers[active]
            next_buffer = buffers[1 - active]
            output = self._local_state_output_name(name)
            if name in prefill_inputs:
                self.backend.bind_device_input(self.prefill_model, name, current)
            if output in prefill_outputs:
                self.backend.bind_device_output(self.prefill_model, output, next_buffer)
            if name in decode_inputs:
                self.backend.bind_device_input(self.decode_model, name, current)
            if output in decode_outputs:
                self.backend.bind_device_output(self.decode_model, output, next_buffer)

    def _commit_local_states(self, output_names: tuple[str, ...]) -> None:
        produced = set(output_names)
        for name in self._local_state_buffers:
            if self._local_state_output_name(name) in produced:
                self._local_state_active[name] = 1 - self._local_state_active[name]
        self._rebind_local_states()

    def _current_local_state(self, name: str) -> Any:
        buffers = self._local_state_buffers[name]
        return buffers[self._local_state_active[name]]

    def clear_session(self) -> None:
        self.session_state.status = SessionStatus.EXECUTING
        try:
            for name in self.prefill_signature.kv_inputs:
                if self._is_lora_input(name):
                    continue
                cache = self.backend.get_device_input(self.prefill_model, name)
                self.backend.zero_tensor(cache)
            for buffers in self._local_state_buffers.values():
                for cache in buffers:
                    self.backend.zero_tensor(cache)
            for name in self._local_state_active:
                self._local_state_active[name] = 0
            self._rebind_local_states()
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
            caches[name] = self.backend.clone_tensor(self._current_local_state(name))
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
            if name not in self._local_state_buffers:
                raise ValueError(f"invalid prefix cache state name {name!r}")
            destination = self._current_local_state(name)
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
        signature: HmQwen35GraphSignature,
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
                self._commit_local_states(self.backend.output_names(self.prefill_model))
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
            self._commit_local_states(self.backend.output_names(self.decode_model))
            self.session_state.context_length += 1
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        return DecodeOutputs(logits=logits, metadata=metadata)

_LLM_E2E_SCOPE = "llm.e2e"
_LLM_TTFT_SCOPE = "llm.ttft"
_LLM_PREFILL_SCOPE = "llm.prefill"
_LLM_DECODE_SCOPE = "llm.decode"


def _device_argmax_loaded(module: HmQwen35Module) -> bool:
    return bool(module._decode_inv_block is not None or module._argmax_single is not None)



class HmQwen35Engine(PostMoEngine):
    """Orchestrate one Qwen3.5 text request without owning Runtime tensors."""

    def __init__(
        self,
        process: HmQwen35Process,
        module: HmQwen35Module,
        *,
        sampling_params: SamplingParams | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        lora_path: str | Path | None = None,
        ndevice: int = 1,
        perf: PerfTracker | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> None:
        self.process = process
        self.module = module
        self._vision_config = (
            vision_min_pixels,
            num_position_embeddings,
            visual_rope_cache_length,
            patch_size,
        )
        self._lora_path = lora_path
        self._ndevice = ndevice
        self.sampling_params = sampling_params or SamplingParams()
        if perf is not None:
            self.perf = perf
        elif getattr(module, "perf", None) is not None:
            self.perf = module.perf
        else:
            self.perf = PerfTracker.create(enabled=False)
        self.last_result: RequestResult | None = None
        self.checkpoint_writer = (
            None
            if checkpoint_dir is None
            else PrefillDumpWriter(checkpoint_dir)
        )

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        model_name: str | None = None,
        model_size: str | None = None,
        ndevice: int = 1,
        batch: int = 1,
        sampling_params: SamplingParams | None = None,
        sampler: TokenSampler | None = None,
        token_argmax_single: str | Path | None = None,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        lora_path: str | Path | None = None,
        prefill_path: str | Path | None = None,
        decode_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        embedding_path: str | Path | None = None,
        perf: bool | PerfTracker = False,
        aggregate_parents: bool = False,
        backend: PostMoBackend | None = None,
        checkpoint_dir: str | Path | None = None,
    ) -> "HmQwen35Engine":
        root = Path(model_dir)
        uses_model_dir = any(
            path is None
            for path in (
                prefill_path,
                decode_path,
                tokenizer_path,
                embedding_path,
            )
        )
        if uses_model_dir and not root.is_dir():
            raise FileNotFoundError(f"model directory does not exist: {root}")
        if backend is not None:
            tracker = backend.perf
            if isinstance(perf, PerfTracker) and perf is not tracker:
                raise ValueError("perf must be the injected backend's tracker")
        else:
            tracker = (
                perf
                if isinstance(perf, PerfTracker)
                else PerfTracker.create(
                    enabled=bool(perf),
                    aggregate_parents=aggregate_parents,
                )
            )
            backend = TcimBackend(perf=tracker)
        if isinstance(ndevice, bool) or not isinstance(ndevice, int) or ndevice <= 0:
            raise ValueError("ndevice must be a positive integer")
        if isinstance(batch, bool) or not isinstance(batch, int) or batch != 1:
            raise ValueError("HmQwen35Engine only supports batch=1")
        prefix = ""
        if model_name is not None or model_size is not None:
            if not model_name or not model_size:
                raise ValueError("model_name and model_size must be provided together")
            prefix = f"{model_name}-{model_size}_"
        suffixes = backend.model_suffixes
        if ndevice == 1:
            suffixes = tuple(suffix for suffix in suffixes if suffix != ".hmms")
        if prefill_path is None:
            prefill_models = tuple(
                path for suffix in suffixes for path in root.glob(f"{prefix}prefill{suffix}")
            )
            if len(prefill_models) != 1:
                raise ValueError("model directory must contain one Prefill HMM")
            prefill_path = prefill_models[0]
        if decode_path is None:
            decode_models = tuple(
                path for suffix in suffixes for path in root.glob(f"{prefix}decode{suffix}")
            )
            if len(decode_models) != 1:
                raise ValueError("model directory must contain one Decode HMM")
            decode_path = decode_models[0]
        tokenizer = Path(tokenizer_path) if tokenizer_path is not None else root / "hmquant" / "hf_config"
        embedding = Path(embedding_path) if embedding_path is not None else root / "hmquant" / "quant_embedding.pt"
        module = HmQwen35Module(
            backend,
            prefill_path,
            decode_path,
            perf=tracker,
            vision_paths=vision_paths,
            vision_min_pixels=vision_min_pixels,
            num_position_embeddings=num_position_embeddings,
            visual_rope_cache_length=visual_rope_cache_length,
            patch_size=patch_size,
            lora_path=lora_path,
            ndevice=ndevice,
            token_argmax_single=token_argmax_single,
        )
        effective_params = sampling_params or SamplingParams()
        if _device_argmax_loaded(module):
            if sampling_params is None:
                effective_params = SamplingParams(do_argmax=True, top_k=None, top_p=1.0)
            elif not is_pure_greedy(effective_params):
                raise ValueError(
                    "on-device argmax (Scheme A/B) requires pure greedy sampling "
                    "(do_argmax=True, top_k in (None, 1), top_p=1, temperature=1)"
                )
        process = HmQwen35Process(
            tokenizer,
            embedding,
            module.embedding_size,
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=module.vision_patch_capacity * patch_size**2 if module.vision_models else 1536 * 32 * 32,
            patch_size=patch_size,
            sampler=sampler,
        )
        return cls(
            process,
            module,
            sampling_params=effective_params,
            vision_min_pixels=vision_min_pixels,
            num_position_embeddings=num_position_embeddings,
            visual_rope_cache_length=visual_rope_cache_length,
            patch_size=patch_size,
            lora_path=lora_path,
            ndevice=ndevice,
            perf=tracker,
            checkpoint_dir=checkpoint_dir,
        )

    def clear_session(self) -> None:
        self.module.clear_session()

    def generate(self, request: EngineRequest | HmQwen35Request) -> Iterator[OutputChunk]:
        if isinstance(request, HmQwen35Request):
            request_id = request.request_id
            prompt = request.prompt
            max_new_tokens = request.max_new_tokens
            images = request.images
            keep_history = request.keep_history
            system_prompt = request.system_prompt
            user_content = request.user_content
            enable_thinking = request.enable_thinking
            image_after = request.image_after
        elif isinstance(request, EngineRequest):
            request_id = request.request_id
            prompt = request.prompt
            max_new_tokens = request.max_new_tokens
            images = ()
            keep_history = False
            system_prompt = None
            user_content = None
            enable_thinking = False
            image_after = False
        else:
            raise TypeError("request must be an EngineRequest or HmQwen35Request")
        if images and not self.module.vision_models:
            raise ValueError("no Qwen3.5 Vision graphs are loaded")
        if _device_argmax_loaded(self.module) and not is_pure_greedy(self.sampling_params):
            raise ValueError(
                "on-device argmax (Scheme A/B) requires pure greedy sampling "
                "(do_argmax=True, top_k in (None, 1), top_p=1, temperature=1)"
            )
        self.last_result = None
        sampled_tokens: list[int] = []
        visible_tokens: list[int] = []
        emitted_token_count = 0
        emitted_text = ""
        sequence_no = 0
        submitted_decode_tokens = 0
        stop_reason = StopReason.MAX_NEW_TOKENS
        self.perf.start(_LLM_E2E_SCOPE)
        self.perf.start(_LLM_TTFT_SCOPE)
        ttft_open = True
        e2e_open = True
        completed = False
        dump_session = None
        sampling = SamplingContext.create(self.sampling_params)

        try:
            if not keep_history:
                self.clear_session()
            if self.checkpoint_writer is not None:
                dump_session = self.checkpoint_writer.begin(request_id)
                dump_session.write_request(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    images=_local_dump_images(tuple(images)),
                    enable_thinking=enable_thinking,
                    image_after=image_after,
                )
            prepared = self.process.preprocess(
                prompt,
                images=images,
                system_prompt=system_prompt,
                user_content=user_content,
                enable_thinking=enable_thinking,
                image_after=image_after,
            )
            if dump_session is not None:
                dump_session.write_rendered_prompt(prepared.rendered_prompt)
                dump_session.write_input_ids(
                    prepared.input_ids,
                    tokenizer=None
                    if self.process.tokenizer_path is None
                    else str(self.process.tokenizer_path),
                )
            rope_delta = 0
            if prepared.uses_vision:
                vision_output = self.module.run_vision(
                    prepared.vision_values,
                    prepared.image_grid_thw,
                )
                prepared = self.process.merge_vision(prepared, vision_output)
                positions, rope_delta = self.process.build_vision_positions(prepared)
                prepared = prepared.__class__(
                    input_ids=prepared.input_ids,
                    embeddings=prepared.embeddings,
                    positions=positions,
                    attention_mask=prepared.attention_mask,
                    vision_values=prepared.vision_values,
                    image_grid_thw=prepared.image_grid_thw,
                    vision_token_id=prepared.vision_token_id,
                    rendered_prompt=prepared.rendered_prompt,
                    messages=prepared.messages,
                )
            prefill_inputs = self.process.build_prefill_inputs(prepared)
            with self.perf.scope(_LLM_PREFILL_SCOPE):
                if dump_session is None:
                    prefill_outputs = self.module.prefill(prefill_inputs)
                else:
                    prefill_outputs = self.module.prefill(
                        prefill_inputs,
                        dump_session=dump_session,
                    )
            if dump_session is not None:
                dump_session.complete()
                dump_session = None
            token = self.process.sample_prefill_outputs(
                prefill_outputs,
                sampling,
            ).token_id
            sampled_tokens.append(token)
            self.perf.end(_LLM_TTFT_SCOPE)
            ttft_open = False
            if token in self.process.eos_token_ids:
                stop_reason = StopReason.EOS
            else:
                visible_tokens.append(token)
                delta = self.process.decode_text(tuple(visible_tokens), emitted_text)
                if delta:
                    chunk_tokens = tuple(visible_tokens[emitted_token_count:])
                    emitted_token_count = len(visible_tokens)
                    emitted_text += delta
                    sequence_no += 1
                    self.perf.end(_LLM_E2E_SCOPE)
                    e2e_open = False
                    yield OutputChunk(
                        request_id=request_id,
                        sequence_no=sequence_no,
                        text_delta=delta,
                        token_ids=chunk_tokens,
                        is_final=False,
                    )
                    self.perf.start(_LLM_E2E_SCOPE)
                    e2e_open = True
                while stop_reason is not StopReason.EOS and (
                    max_new_tokens is None or len(sampled_tokens) < max_new_tokens
                ):
                    if self.module.remaining_context <= 0:
                        stop_reason = StopReason.CONTEXT_CAPACITY
                        break
                    with self.perf.scope(_LLM_DECODE_SCOPE):
                        decode_inputs = self.process.build_decode_inputs(
                            token,
                            position=self.module.context_length + rope_delta,
                        )
                        decode_outputs = self.module.decode(decode_inputs)
                        submitted_decode_tokens += 1
                        token = self.process.sample_decode_outputs(
                            decode_outputs,
                            sampling.with_previous_tokens(sampled_tokens),
                        ).token_id
                    sampled_tokens.append(token)
                    if token in self.process.eos_token_ids:
                        stop_reason = StopReason.EOS
                        break
                    visible_tokens.append(token)
                    delta = self.process.decode_text(tuple(visible_tokens), emitted_text)
                    if delta:
                        chunk_tokens = tuple(visible_tokens[emitted_token_count:])
                        emitted_token_count = len(visible_tokens)
                        emitted_text += delta
                        sequence_no += 1
                        self.perf.end(_LLM_E2E_SCOPE)
                        e2e_open = False
                        yield OutputChunk(
                            request_id=request_id,
                            sequence_no=sequence_no,
                            text_delta=delta,
                            token_ids=chunk_tokens,
                            is_final=False,
                        )
                        self.perf.start(_LLM_E2E_SCOPE)
                        e2e_open = True
            remainder = self.process.decode_text(
                tuple(visible_tokens),
                emitted_text,
                final=True,
            )
            if remainder:
                chunk_tokens = tuple(visible_tokens[emitted_token_count:])
                emitted_token_count = len(visible_tokens)
                sequence_no += 1
                self.perf.end(_LLM_E2E_SCOPE)
                e2e_open = False
                yield OutputChunk(
                    request_id=request_id,
                    sequence_no=sequence_no,
                    text_delta=remainder,
                    token_ids=chunk_tokens,
                    is_final=False,
                )
                self.perf.start(_LLM_E2E_SCOPE)
                e2e_open = True
            sequence_no += 1
            self.last_result = RequestResult(
                request_id=request_id,
                stop_reason=stop_reason,
                input_tokens=prefill_inputs.input_length,
                sampled_tokens=len(sampled_tokens),
                visible_tokens=len(visible_tokens),
                submitted_decode_tokens=submitted_decode_tokens,
                output_chunks=sequence_no,
            )
            self.perf.set_metrics(
                "llm",
                input_tokens=prefill_inputs.input_length,
                output_tokens=len(sampled_tokens),
                decode_tokens=submitted_decode_tokens,
            )
            completed = True
            self.perf.end(_LLM_E2E_SCOPE)
            e2e_open = False
            yield OutputChunk(
                request_id=request_id,
                sequence_no=sequence_no,
                text_delta="",
                token_ids=(),
                is_final=True,
                stop_reason=stop_reason,
            )
        finally:
            if dump_session is not None:
                dump_session.abort()
            if ttft_open:
                self.perf.end(_LLM_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
            if not completed:
                self.clear_session()


__all__ = [
    "HmQwen35Engine",
    "HmQwen35GraphSignature",
    "HmQwen35Module",
    "HmQwen35TensorSpec",
    "parse_qwen35_signature",
]
