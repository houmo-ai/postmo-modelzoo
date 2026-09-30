# Copyright (c) 2026 HOUMO AI
#
# File: qwen_multibatch.py
# Description:
#   Qwen3.5 MultiBatch signatures, types, processing, Runtime module, and engine.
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

"""Qwen3.5 continuous MultiBatch model-local PostMo implementation."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    EngineRequest,
    ModuleSessionState,
    OutputChunk,
    PostMoEngine,
    PostMoModule,
    PostMoProcessor,
    PrefillInputs,
    PrefillOutputs,
    RequestResult,
    SessionStatus,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams, TokenSampler


_DTYPES = {
    "FLOAT16": "float16",
    "FLOAT32": "float32",
    "INT32": "int32",
    "INT16": "int16",
    "INT8": "int8",
}
_BATCH_SUFFIX = re.compile(r"_batch([1-9][0-9]*)$")


@dataclass(frozen=True)
class HmQwen35MultiBatchTensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class HmQwen35MultiBatchSignature:
    inputs: dict[str, HmQwen35MultiBatchTensorSpec]
    outputs: dict[str, HmQwen35MultiBatchTensorSpec]
    embeddings: HmQwen35MultiBatchTensorSpec
    logits: HmQwen35MultiBatchTensorSpec
    time_positions: dict[int, HmQwen35MultiBatchTensorSpec]
    height_positions: dict[int, HmQwen35MultiBatchTensorSpec]
    width_positions: dict[int, HmQwen35MultiBatchTensorSpec]
    valid_lengths: dict[int, HmQwen35MultiBatchTensorSpec]
    current_lengths: dict[int, HmQwen35MultiBatchTensorSpec]
    attention_masks: dict[int, HmQwen35MultiBatchTensorSpec]
    kv_inputs: tuple[str, ...]
    conv_inputs: tuple[str, ...]
    recurrent_inputs: tuple[str, ...]
    kv_outputs: tuple[str, ...]
    conv_outputs: tuple[str, ...]
    recurrent_outputs: tuple[str, ...]
    prefill_length: int
    context_max_length: int
    batch_size: int


def _spec(item: dict[str, Any]) -> HmQwen35MultiBatchTensorSpec:
    dtype = str(item["dtype"]).upper()
    if dtype not in _DTYPES:
        raise ValueError(f"unsupported tensor dtype: {item['dtype']!r}")
    return HmQwen35MultiBatchTensorSpec(str(item["name"]), tuple(int(x) for x in item["shape"]), _DTYPES[dtype])


def _base_name(name: str) -> str:
    return _BATCH_SUFFIX.sub("", name)


def _slot(name: str) -> int:
    match = _BATCH_SUFFIX.search(name)
    return 0 if match is None else int(match.group(1))


def _collect(specs: dict[str, HmQwen35MultiBatchTensorSpec], prefix: str) -> dict[int, HmQwen35MultiBatchTensorSpec]:
    return {_slot(name): spec for name, spec in specs.items() if _base_name(name).startswith(prefix)}


def parse_signature(model_info: str) -> HmQwen35MultiBatchSignature:
    payload = json.loads(model_info)
    input_specs = {_spec(item).name: _spec(item) for item in payload["input"]}
    output_specs = {_spec(item).name: _spec(item) for item in payload["output"]}
    if "logits" not in output_specs:
        raise ValueError("graph is missing logits output")
    embeddings = input_specs.get("input_1") or input_specs.get("embeddings")
    if embeddings is None or len(embeddings.shape) != 3:
        raise ValueError("graph is missing a rank-3 input_1 embedding port")
    custom = json.loads(payload.get("info", {}).get("custom_msg") or "{}")
    context = int(custom.get("context_length") or 0)
    if context <= 0:
        for name, spec in input_specs.items():
            if "model_layers" in name and len(spec.shape) >= 3:
                context = int(spec.shape[-2])
                break
    if context <= 0:
        raise ValueError("unable to determine context length")
    def collect(names: tuple[str, ...]) -> dict[int, HmQwen35MultiBatchTensorSpec]:
        for prefix in names:
            found = _collect(input_specs, prefix)
            if found:
                return found
        return {}
    return HmQwen35MultiBatchSignature(
        inputs=input_specs,
        outputs=output_specs,
        embeddings=embeddings,
        logits=output_specs["logits"],
        time_positions=collect(("time_position_ids",)),
        height_positions=collect(("hight_position_ids", "height_position_ids")),
        width_positions=collect(("width_position_ids",)),
        valid_lengths=collect(("valid_length",)),
        current_lengths=collect(("current_length",)),
        attention_masks=collect(("linear_attn_mask", "attention_mask")),
        kv_inputs=tuple(name for name in input_specs if "model_layers" in name),
        conv_inputs=tuple(name for name in input_specs if "past_conv_cache" in name),
        recurrent_inputs=tuple(name for name in input_specs if "past_recurrent_state" in name),
        kv_outputs=tuple(name for name in output_specs if "model_layers" in name),
        conv_outputs=tuple(name for name in output_specs if name.startswith("conv_cache_out_")),
        recurrent_outputs=tuple(name for name in output_specs if name.startswith("recurrent_state_out_")),
        prefill_length=int(embeddings.shape[1]),
        context_max_length=context,
        batch_size=int(embeddings.shape[0]),
    )
@dataclass(frozen=True)
class HmQwen35MultiBatchPreparedRequest:
    input_ids: Any
    embeddings: Any
    positions: Any
    attention_mask: Any
    vision_values: Any | None = None
    image_grid_thw: Any | None = None

    @property
    def input_length(self) -> int:
        return int(self.input_ids.shape[-1])

    @property
    def uses_vision(self) -> bool:
        return self.vision_values is not None


@dataclass(frozen=True)
class HmQwen35MultiBatchRequest:
    request_id: str
    prompt: str
    max_new_tokens: int
    images: tuple[Any, ...] = ()
    image_after: bool = False


@dataclass
class HmQwen35MultiBatchSequenceState:
    request_id: str
    prepared: HmQwen35MultiBatchPreparedRequest
    max_new_tokens: int
    slot_id: int
    sampling: SamplingContext
    sampled_tokens: list[int] = field(default_factory=list)
    visible_tokens: list[int] = field(default_factory=list)
    emitted_text: str = ""
    emitted_token_count: int = 0
    sequence_no: int = 0
    finished: bool = False
    stop_reason: StopReason | None = None


@dataclass(frozen=True)
class HmQwen35MultiBatchDecodeResult:
    sequence_ids: tuple[str, ...]
    logits: Any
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


class HmQwen35MultiBatchProcess(PostMoProcessor):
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
            from qwen_shared import HmQwen35Process

            self._vision_process = HmQwen35Process(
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

    def preprocess(self, prompt: str, *, images=None, image_after: bool = False) -> HmQwen35MultiBatchPreparedRequest:
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if images:
            prepared = self._get_vision_process().preprocess(
                prompt, images=images, image_after=image_after
            )
            return HmQwen35MultiBatchPreparedRequest(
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
        return HmQwen35MultiBatchPreparedRequest(
            input_ids=np.array(input_ids, copy=True),
            embeddings=np.ascontiguousarray(self.embedding_weight[input_ids]),
            positions=self.text_positions(length),
            attention_mask=np.ones((1, length), dtype=np.float16),
        )

    def merge_vision(self, prepared: HmQwen35MultiBatchPreparedRequest, vision_embeddings: Any) -> HmQwen35MultiBatchPreparedRequest:
        if not prepared.uses_vision:
            return prepared
        merged = self._get_vision_process().merge_vision(prepared, vision_embeddings)
        return HmQwen35MultiBatchPreparedRequest(
            merged.input_ids,
            merged.embeddings,
            merged.positions,
            merged.attention_mask,
            merged.vision_values,
            merged.image_grid_thw,
        )

    def build_vision_positions(self, prepared: HmQwen35MultiBatchPreparedRequest):
        return self._get_vision_process().build_vision_positions(prepared)

    def build_prefill_inputs(self, prepared: HmQwen35MultiBatchPreparedRequest) -> PrefillInputs:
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


class HmQwen35MultiBatchModule(PostMoModule):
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
        self._local_state_buffers: dict[int, dict[str, tuple[Any, Any]]] = {
            slot: {} for slot in range(self.batch_size)
        }
        self._local_state_active: dict[int, dict[str, int]] = {
            slot: {} for slot in range(self.batch_size)
        }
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
                is_local = "conv_cache" in base or "recurrent_state" in base
                if is_local:
                    if output_name not in self.decode_signature.outputs:
                        raise ValueError(
                            f"Decode graph is missing local-state output {output_name!r}"
                        )
                    alternate = self.backend.get_device_output(
                        self.decode_model, output_name
                    )
                    self._local_state_buffers[slot][base] = (tensor, alternate)
                    self._local_state_active[slot][base] = 0
                    continue
                if output_name in self.decode_signature.outputs:
                    self.backend.bind_device_output(self.decode_model, output_name, tensor)
        self._rebind_decode_local_states(range(self.batch_size), result)
        return result

    def _rebind_decode_local_states(self, slots, cache_names=None) -> None:
        caches = self._decode_cache_names if cache_names is None else cache_names
        for slot in slots:
            for base, buffers in self._local_state_buffers[slot].items():
                active = self._local_state_active[slot][base]
                current = buffers[active]
                next_buffer = buffers[1 - active]
                name = base + _suffix(slot)
                output_base = base.replace(
                    "past_conv_cache_", "conv_cache_out_"
                ).replace("past_recurrent_state_", "recurrent_state_out_")
                output_name = output_base + _suffix(slot)
                caches[slot][base] = current
                self.backend.bind_device_input(self.decode_model, name, current)
                self.backend.bind_device_output(
                    self.decode_model, output_name, next_buffer
                )

    def _commit_local_states(self, slots, *, prefill: bool = False) -> None:
        for slot in slots:
            for base in self._local_state_active[slot]:
                output_base = base.replace(
                    "past_conv_cache_", "conv_cache_out_"
                ).replace("past_recurrent_state_", "recurrent_state_out_")
                if prefill and output_base not in self.prefill_signature.outputs:
                    continue
                self._local_state_active[slot][base] = (
                    1 - self._local_state_active[slot][base]
                )
        self._rebind_decode_local_states(slots)

    def _bind_prefill_slot(self, slot: int) -> None:
        for base in self.prefill_signature.kv_inputs + self.prefill_signature.conv_inputs + self.prefill_signature.recurrent_inputs:
            tensor = self._decode_cache_names[slot][base]
            self.backend.bind_device_input(self.prefill_model, base, tensor)
            output_base = base.replace("past_conv_cache_", "conv_cache_out_").replace("past_recurrent_state_", "recurrent_state_out_")
            if output_base in self.prefill_signature.outputs:
                if base in self._local_state_buffers[slot]:
                    active = self._local_state_active[slot][base]
                    tensor = self._local_state_buffers[slot][base][1 - active]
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
                for base, tensor in self._decode_cache_names[slot].items() if hasattr(self, "_decode_cache_names") else ():
                    if base in self._local_state_buffers[slot]:
                        continue
                    self.backend.zero_tensor(tensor)
                for buffers in self._local_state_buffers[slot].values():
                    for tensor in buffers:
                        self.backend.zero_tensor(tensor)
                for base in self._local_state_active[slot]:
                    self._local_state_active[slot][base] = 0
            self._rebind_decode_local_states(range(self.batch_size))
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
            for base, tensor in self._decode_cache_names[slot].items():
                if base in self._local_state_buffers[slot]:
                    continue
                self.backend.zero_tensor(tensor)
            for buffers in self._local_state_buffers[slot].values():
                for tensor in buffers:
                    self.backend.zero_tensor(tensor)
            for base in self._local_state_active[slot]:
                self._local_state_active[slot][base] = 0
            self._rebind_decode_local_states((slot,))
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
                self._commit_local_states((slot,), prefill=True)
                self._bind_prefill_slot(slot)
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
            self._commit_local_states(slots)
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
_LLM_E2E_SCOPE = "llm.e2e"
_LLM_TTFT_SCOPE = "llm.ttft"


class HmQwen35MultiBatchEngine(PostMoEngine):
    def __init__(self, process, module, *, sampling_params=None, perf=None):
        self.process = process
        self.module = module
        self.sampling_params = sampling_params or SamplingParams()
        self.perf = perf if perf is not None else module.perf
        self.last_results: dict[str, RequestResult] = {}
        self._sampling_stream = 0

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, *, batch: int = 4, ndevice: int = 1, device: int = 0, prefill_path=None, decode_path=None, tokenizer_path=None, embedding_path=None, vision_paths=None, perf=False, sampling_params=None):
        root = Path(model_dir)
        tracker = perf if isinstance(perf, PerfTracker) else PerfTracker.create(enabled=bool(perf), aggregate_parents=False)
        prefill_path = Path(prefill_path or next(root.glob("*prefill.hmm")))
        decode_path = Path(decode_path or next(root.glob("*decode.hmm")))
        tokenizer_path = Path(tokenizer_path or root / "hmquant" / "hf_config")
        embedding_path = Path(embedding_path or root / "hmquant" / "quant_embedding.pt")
        if vision_paths is None:
            vision_paths = {}
            for path in sorted(root.glob("**/*_visual_m*.hmm")):
                match = re.search(r"_visual_m(\d+)\.hmm$", path.name)
                if match:
                    vision_paths[int(match.group(1))] = str(path)
        backend = TcimBackend(perf=tracker)
        module = HmQwen35MultiBatchModule(backend, prefill_path, decode_path, batch=batch, ndevice=ndevice, device=device, perf=tracker, vision_paths=vision_paths)
        process = HmQwen35MultiBatchProcess(tokenizer_path, embedding_path, module.prefill_signature.embeddings.shape[-1])
        return cls(process, module, sampling_params=sampling_params, perf=tracker)

    def clear_session(self) -> None:
        self.module.clear_session()

    def _prepare_state(self, slot, request):
        prepared = self.process.preprocess(
            request.prompt,
            images=getattr(request, "images", ()),
            image_after=getattr(request, "image_after", False),
        )
        if prepared.uses_vision:
            vision_output = self.module.run_vision(
                prepared.vision_values,
                prepared.image_grid_thw,
            )
            prepared = self.process.merge_vision(prepared, vision_output)
            positions, rope_delta = self.process.build_vision_positions(prepared)
            prepared = prepared.__class__(
                prepared.input_ids,
                prepared.embeddings,
                positions,
                prepared.attention_mask,
                prepared.vision_values,
                prepared.image_grid_thw,
            )
            self.module.set_sequence_rope_delta(slot, rope_delta)
        with self.perf.scope("llm.prefill"):
            outputs = self.module.prefill(
                slot,
                self.process.build_prefill_inputs(prepared),
            )
        sampling = SamplingContext.create(
            self.sampling_params,
            stream_id=self._sampling_stream,
        )
        self._sampling_stream += 1
        state = HmQwen35MultiBatchSequenceState(
            request.request_id,
            prepared,
            request.max_new_tokens,
            slot,
            sampling,
        )
        state.sampled_tokens.append(
            self.process.sample_prefill_outputs(outputs, state.sampling).token_id
        )
        if state.sampled_tokens[0] in self.process.eos_token_ids:
            state.finished, state.stop_reason = True, StopReason.EOS
        else:
            state.visible_tokens.append(state.sampled_tokens[0])
            if len(state.sampled_tokens) >= state.max_new_tokens:
                state.finished, state.stop_reason = True, StopReason.MAX_NEW_TOKENS
        return state

    def _finish_state(self, state):
        chunks = []
        remainder = self.process.decode_text(
            tuple(state.visible_tokens), state.emitted_text, final=True
        )
        if remainder:
            chunk_tokens = tuple(state.visible_tokens[state.emitted_token_count:])
            state.emitted_token_count = len(state.visible_tokens)
            state.emitted_text += remainder
            state.sequence_no += 1
            chunks.append(OutputChunk(
                state.request_id,
                state.sequence_no,
                remainder,
                chunk_tokens,
                False,
            ))
        state.sequence_no += 1
        self.last_results[state.request_id] = RequestResult(
            state.request_id,
            state.stop_reason or StopReason.MAX_NEW_TOKENS,
            state.prepared.input_length,
            len(state.sampled_tokens),
            len(state.visible_tokens),
            max(0, len(state.sampled_tokens) - 1),
            state.sequence_no,
        )
        chunks.append(OutputChunk(
            state.request_id,
            state.sequence_no,
            "",
            (),
            True,
            state.stop_reason,
        ))
        return chunks

    def _stream_chunk(self, chunk):
        """Yield one chunk without charging consumer-side output time to E2E."""
        self.perf.end(_LLM_E2E_SCOPE)
        try:
            yield chunk
        finally:
            self.perf.start(_LLM_E2E_SCOPE)

    def _validate_requests(self, requests: Sequence[EngineRequest | HmQwen35MultiBatchRequest]) -> None:
        """Validate the request collection before changing engine state."""
        if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes)):
            raise TypeError("generate expects a sequence of EngineRequest")
        if not requests:
            raise ValueError("request count must be greater than zero")
        if any(not isinstance(request, (EngineRequest, HmQwen35MultiBatchRequest)) for request in requests):
            raise TypeError("all requests must be EngineRequest or HmQwen35MultiBatchRequest instances")
        if not self.module.vision_models and any(
            getattr(request, "images", ()) for request in requests
        ):
            raise ValueError("no Qwen3.5 dynamic Vision graphs are loaded")
        if len({request.request_id for request in requests}) != len(requests):
            raise ValueError("request_id values must be unique")

    def _prepare_initial_states(self, pending, states, active) -> None:
        """Prepare the first request for each available decode slot."""
        for slot in range(self.module.batch_size):
            try:
                request = next(pending)
            except StopIteration:
                break
            state = self._prepare_state(slot, request)
            states.append(state)
            active[slot] = state

    def _finish_completed_slots(self, active) -> Iterator[OutputChunk]:
        """Finish and remove slots that reached a request or context limit."""
        for slot, state in tuple(active.items()):
            if not (state.finished or self.module.sequence_context_length(slot) >= self.module.context_max_length):
                continue
            if not state.finished:
                state.finished = True
                state.stop_reason = StopReason.CONTEXT_CAPACITY
            for chunk in self._finish_state(state):
                yield chunk
            del active[slot]

    def _replenish_slots(self, active, pending, states) -> None:
        """Fill free slots with pending requests after completed requests leave."""
        for slot in range(self.module.batch_size):
            if slot in active:
                continue
            try:
                request = next(pending)
            except StopIteration:
                break
            self.module.reset_sequence(slot)
            state = self._prepare_state(slot, request)
            states.append(state)
            active[slot] = state

    def _decode_active_slots(self, active) -> Iterator[OutputChunk]:
        """Run one decode step for every active slot and collect output chunks."""
        slots = tuple(active)
        token_ids = tuple(active[slot].sampled_tokens[-1] for slot in slots)
        with self.perf.scope("llm.decode"):
            decode_outputs = self.module.decode(
                slots,
                self.process.build_decode_inputs(token_ids),
            )
            states = tuple(active[slot] for slot in slots)
            samples = self.process.sample_decode_outputs(
                decode_outputs,
                tuple(
                    state.sampling.with_previous_tokens(state.sampled_tokens)
                    for state in states
                ),
            )

        for state, sample in zip(states, samples):
            token = sample.token_id
            state.sampled_tokens.append(token)
            if token in self.process.eos_token_ids:
                state.finished, state.stop_reason = True, StopReason.EOS
            else:
                state.visible_tokens.append(token)
                if len(state.sampled_tokens) >= state.max_new_tokens:
                    state.finished, state.stop_reason = True, StopReason.MAX_NEW_TOKENS
            delta = self.process.decode_text(tuple(state.visible_tokens), state.emitted_text)
            if delta:
                chunk_tokens = tuple(state.visible_tokens[state.emitted_token_count:])
                state.emitted_token_count = len(state.visible_tokens)
                state.emitted_text += delta
                state.sequence_no += 1
                yield OutputChunk(
                    state.request_id,
                    state.sequence_no,
                    delta,
                    chunk_tokens,
                    False,
                )

    def generate(self, requests: Sequence[EngineRequest | HmQwen35MultiBatchRequest]) -> Iterator[OutputChunk]:
        self._validate_requests(requests)
        self.last_results = {}
        self._sampling_stream = 0
        states: list[HmQwen35MultiBatchSequenceState] = []
        active: dict[int, HmQwen35MultiBatchSequenceState] = {}
        pending = iter(requests)
        self.perf.start(_LLM_E2E_SCOPE)
        self.perf.start(_LLM_TTFT_SCOPE)
        ttft_open = True
        e2e_open = True
        completed = False
        try:
            self.clear_session()
            self._prepare_initial_states(pending, states, active)
            self.perf.end(_LLM_TTFT_SCOPE)
            ttft_open = False
            while active:
                for chunk in self._finish_completed_slots(active):
                    yield from self._stream_chunk(chunk)

                self._replenish_slots(active, pending, states)

                if not active:
                    break
                for chunk in self._decode_active_slots(active):
                    yield from self._stream_chunk(chunk)
            self.perf.set_metrics(
                "llm",
                batch_size=self.module.batch_size,
                request_count=len(states),
                input_tokens=sum(s.prepared.input_length for s in states),
                output_tokens=sum(len(s.sampled_tokens) for s in states),
                decode_tokens=sum(max(0, len(s.sampled_tokens) - 1) for s in states),
            )
            self.perf.end(_LLM_E2E_SCOPE)
            e2e_open = False
            completed = True
            # All chunks have been yielded at their production point.
        finally:
            if ttft_open:
                self.perf.end(_LLM_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
            if not completed:
                self.clear_session()

__all__ = [
    "HmQwen35MultiBatchDecodeResult",
    "HmQwen35MultiBatchEngine",
    "HmQwen35MultiBatchModule",
    "HmQwen35MultiBatchPreparedRequest",
    "HmQwen35MultiBatchProcess",
    "HmQwen35MultiBatchRequest",
    "HmQwen35MultiBatchSequenceState",
    "HmQwen35MultiBatchSignature",
    "HmQwen35MultiBatchTensorSpec",
    "parse_signature",
]
