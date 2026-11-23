# Copyright (c) 2026 HOUMO AI
#
# File: qwen4.py
# Description:
#   Qwen3.8-Flash-Next image/text preprocessing, Host PLE, Module, and Engine.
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

"""Qwen3.8-Flash-Next image/text inference on the HMM Runtime backend."""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from postmo_engine.backend import RuntimeBackend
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
    SampleResult,
    SessionStatus,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams, TokenSampler

from qwen4_ple import HostPLETable, compute_ngram_ids, qwen4_ple_specs


_DTYPES = {
    "FLOAT16": np.dtype(np.float16),
    "FLOAT": np.dtype(np.float32),
    "FLOAT32": np.dtype(np.float32),
    "INT32": np.dtype(np.int32),
    "INT64": np.dtype(np.int64),
    "UINT32": np.dtype(np.uint32),
    "INT16": np.dtype(np.int16),
    "INT8": np.dtype(np.int8),
    "UINT8": np.dtype(np.uint8),
}
_STATE_PREFIXES = (
    "delta_conv_state_",
    "delta_recurrent_state_",
    "ple_conv_state_",
    "ple_ngram_history_",
    "past_key_cache_",
    "past_value_cache_",
    "qsa_indexer_key_cache_",
    "qsa_indexer_key_tail_",
    "qsa_key_tail_",
    "qsa_value_tail_",
)
_FORMAT_SUFFIX = ".hmcc.format"


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype


def _item_info(item: dict[str, Any]) -> dict[str, Any]:
    nested = item.get("info")
    return nested if isinstance(nested, dict) and "name" in nested else item


def _parse_specs(payload: str, key: str) -> dict[str, TensorSpec]:
    """Normalize logical tensor names across exports with or without HMCC suffixes."""
    records = json.loads(payload)[key]
    specs = {}
    for record in records:
        item = _item_info(record)
        name = str(item["name"]).removesuffix(_FORMAT_SUFFIX)
        dtype_name = str(item["dtype"]).upper().removeprefix("TORCH.")
        dtype = _DTYPES.get(dtype_name)
        shape = tuple(int(dim) for dim in item["shape"])
        if dtype is None or not shape or any(dim <= 0 for dim in shape):
            raise ValueError(f"Unsupported static tensor signature for {name}: {item}")
        if name in specs:
            raise ValueError(f"Ambiguous tensor name after removing HMCC format suffix: {name}")
        specs[name] = TensorSpec(name, shape, dtype)
    return specs


def _state_input(name: str) -> bool:
    return name == "past_position_ids" or name.startswith(_STATE_PREFIXES)


def _inplace_state_input(name: str) -> bool:
    return name.startswith(("past_key_cache_", "past_value_cache_"))


def _shared_state_input(name: str) -> bool:
    return name.startswith((
        "delta_conv_state_", "delta_recurrent_state_", "qsa_indexer_key_cache_",
    )) or _inplace_state_input(name)


def _actual_name_map(names: tuple[str, ...]) -> dict[str, str]:
    """Map logical names to exact Runtime names, tolerating an optional suffix."""
    result = {}
    for actual in names:
        logical = actual.removesuffix(_FORMAT_SUFFIX)
        if logical in result:
            raise ValueError(f"Ambiguous Runtime tensor name {logical!r}")
        result[logical] = actual
    return result


def _array(value: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.ascontiguousarray(np.asarray(value, dtype=dtype))


class Qwen4Prepared:
    def __init__(self, input_ids: np.ndarray, rendered_prompt: str, *, pixel_values=None, image_grid_thw=None, positions=None, embeddings=None) -> None:
        self.input_ids = input_ids
        self.rendered_prompt = rendered_prompt
        self.pixel_values = pixel_values
        self.image_grid_thw = image_grid_thw
        self.positions = positions
        self.embeddings = embeddings


@dataclass(frozen=True)
class Qwen4PrefillInputs(PrefillInputs):
    token_ids: Any = None


@dataclass(frozen=True)
class Qwen4DecodeInputs(DecodeInputs):
    token_id: int | None = None


class Qwen4Process(PostMoProcessor):
    """Own chat-template/tokenizer processing and token embedding lookup."""

    def __init__(
        self,
        tokenizer_dir: str | Path,
        embedding_path: str | Path,
        *,
        embedding_size: int,
        eos_token_ids: tuple[int, ...] | None = None,
        sampler: TokenSampler | None = None,
        max_image_tokens: int = 1536,
    ) -> None:
        from transformers import PreTrainedTokenizerFast

        self.tokenizer_dir = Path(tokenizer_dir)
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            self.tokenizer_dir,
            local_files_only=True,
        )
        template_path = self.tokenizer_dir / "chat_template.jinja"
        if template_path.is_file():
            self.tokenizer.chat_template = template_path.read_text(encoding="utf-8")
        loaded = torch.load(embedding_path, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            loaded = loaded.get("weight", loaded.get("embedding", loaded))
        if isinstance(loaded, torch.nn.Embedding):
            loaded = loaded.weight
        if not torch.is_tensor(loaded):
            raise TypeError(f"Unsupported quantized embedding checkpoint: {type(loaded)!r}")
        embedding = loaded.detach().to(device="cpu", dtype=torch.float16).numpy()
        if embedding.ndim != 2 or embedding.shape[1] != int(embedding_size):
            raise ValueError(
                f"Embedding checkpoint must have shape [vocab,{embedding_size}], got {embedding.shape}"
            )
        self.embedding = np.ascontiguousarray(embedding)
        if eos_token_ids is None:
            generation_config = self.tokenizer_dir / "generation_config.json"
            if generation_config.is_file():
                try:
                    eos_token_ids = json.loads(generation_config.read_text(encoding="utf-8")).get(
                        "eos_token_id"
                    )
                except (OSError, json.JSONDecodeError):
                    eos_token_ids = None
            if eos_token_ids is None:
                eos_token_ids = self.tokenizer.eos_token_id
        values = eos_token_ids if isinstance(eos_token_ids, (tuple, list, set)) else (eos_token_ids,)
        self.eos_token_ids = frozenset(int(value) for value in values if value is not None)
        if not self.eos_token_ids:
            raise ValueError("Tokenizer/generation metadata does not define eos_token_id")
        self.sampler = sampler or TokenSampler()
        self.max_image_tokens = max_image_tokens
        self.image_processor = None

    def preprocess(self, prompt: str, *, enable_thinking: bool = False, images=()) -> Qwen4Prepared:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if images:
            return self._preprocess_images(prompt, images, enable_thinking)
        messages = [{"role": "user", "content": prompt}]
        token_ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=bool(enable_thinking),
        )
        if isinstance(token_ids, Mapping):
            if "input_ids" not in token_ids:
                raise ValueError(
                    "Tokenizer apply_chat_template returned a mapping without 'input_ids'; "
                    f"keys={tuple(token_ids.keys())}"
                )
            token_ids = token_ids["input_ids"]
        try:
            ids = _array(token_ids, np.dtype(np.int64)).reshape(1, -1)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Tokenizer apply_chat_template must return token IDs or a mapping containing input_ids"
            ) from error
        if ids.shape[1] == 0:
            raise ValueError("chat template produced no input tokens")
        try:
            rendered = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=bool(enable_thinking),
            )
        except (TypeError, ValueError):
            rendered = self.tokenizer.decode(ids[0], skip_special_tokens=False)
        if int(ids.max()) >= self.embedding.shape[0] or int(ids.min()) < 0:
            raise ValueError("Tokenizer returned an ID outside quant_embedding.pt")
        return Qwen4Prepared(ids, rendered)

    def _preprocess_images(self, prompt, images, enable_thinking):
        from PIL import Image
        from transformers import AutoImageProcessor
        from qwen4_vision import image_positions

        config = json.loads((self.tokenizer_dir / "config.json").read_text(encoding="utf-8"))
        visual = config["vision_config"]
        if (visual["patch_size"], visual["temporal_patch_size"], visual["spatial_merge_size"]) != (16, 2, 2):
            raise ValueError("Qwen4 image HMM preprocessing requires patch=16, temporal=2, merge=2")
        if self.image_processor is None:
            max_pixels = self.max_image_tokens * 32 * 32
            self.image_processor = AutoImageProcessor.from_pretrained(
                self.tokenizer_dir, local_files_only=True,
                size={"shortest_edge": min(65536, max_pixels), "longest_edge": max_pixels},
                patch_size=16, temporal_patch_size=2, merge_size=2,
            )
        frames = []
        paths = [Path(path).expanduser().resolve() for path in images]
        for path in paths:
            with Image.open(path) as image:
                frames.append(image.convert("RGB"))
        media = self.image_processor(images=frames, return_tensors="np")
        grids = np.asarray(media["image_grid_thw"])
        content = [{"type": "image", "image": str(path)} for path in paths]
        content.append({"type": "text", "text": prompt})
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=bool(enable_thinking),
        )
        image_id = int(config["image_token_id"])
        marker = self.tokenizer.convert_ids_to_tokens(image_id)
        if rendered.count(marker) != len(grids):
            raise ValueError("Chat template must emit one image placeholder per image")
        pieces = rendered.split(marker)
        rendered = pieces[0] + "".join(marker * (int(grid.prod()) // 4) + piece
                                         for grid, piece in zip(grids, pieces[1:]))
        ids = np.asarray(self.tokenizer(rendered, add_special_tokens=False, return_tensors="np")["input_ids"], dtype=np.int64)
        if ids.min() < 0 or ids.max() >= len(self.embedding):
            raise ValueError("Image prompt token IDs exceed the embedding vocabulary")
        return Qwen4Prepared(ids, rendered, pixel_values=np.asarray(media["pixel_values"]),
                             image_grid_thw=grids, positions=image_positions(ids, grids, image_id))

    def merge_vision(self, prepared, features):
        config = json.loads((self.tokenizer_dir / "config.json").read_text(encoding="utf-8"))
        mask = prepared.input_ids == int(config["image_token_id"])
        embeddings = self.embedding[prepared.input_ids].copy()
        features = np.asarray(features)
        if features.shape != (int(mask.sum()), embeddings.shape[-1]):
            raise ValueError(f"Image token/features mismatch: tokens={mask.sum()}, features={features.shape}")
        embeddings[mask] = features
        prepared.embeddings = embeddings
        return prepared

    def build_prefill_inputs(self, prepared: Qwen4Prepared) -> PrefillInputs:
        return Qwen4PrefillInputs(
            embeddings=prepared.embeddings if prepared.embeddings is not None else self.embedding[prepared.input_ids],
            input_length=int(prepared.input_ids.shape[1]),
            positions=prepared.positions,
            token_ids=prepared.input_ids,
        )

    def build_decode_inputs(self, token_id: int) -> DecodeInputs:
        if token_id < 0 or token_id >= self.embedding.shape[0]:
            raise ValueError(f"sampled token ID {token_id} is outside quant_embedding.pt")
        return Qwen4DecodeInputs(
            embedding=self.embedding[int(token_id)].reshape(1, 1, -1),
            token_id=int(token_id),
        )

    def sample_prefill_outputs(self, outputs: PrefillOutputs, context: SamplingContext) -> SampleResult:
        return self.sampler.sample(outputs.logits, context)

    def sample_decode_outputs(self, outputs: DecodeOutputs, context: SamplingContext) -> SampleResult:
        return self.sampler.sample(outputs.logits, context)

    def decode_text(
        self,
        token_ids: tuple[int, ...],
        emitted_text: str,
        *,
        final: bool = False,
    ) -> str:
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        if not text.startswith(emitted_text):
            # Previously emitted text cannot be retracted from a stream. Keep
            # the output monotonic and suppress an unstable tokenizer revision.
            return ""
        delta = text[len(emitted_text):]
        if final or not delta:
            return delta
        # A trailing ASCII/CJK letter is stable across subsequent BPE merges.
        # Hold punctuation, whitespace, and incomplete byte tails until the
        # next token or the final decode confirms them.
        codepoint = ord(delta[-1])
        stable = (
            0x3400 <= codepoint <= 0x4DBF
            or 0x4E00 <= codepoint <= 0x9FFF
            or 0xF900 <= codepoint <= 0xFAFF
            or 0x0041 <= codepoint <= 0x005A
            or 0x0061 <= codepoint <= 0x007A
        )
        return delta if stable else ""


class Qwen4Module(PostMoModule):
    """Own graph signatures, PLE inputs, Runtime state, and context length."""

    def load_vision(self, paths, device_id, vision_config):
        from qwen4_vision import Qwen4Vision
        self.vision = Qwen4Vision(self.backend, paths, device_id, vision_config)

    def run_vision(self, pixels, grids):
        return self.vision.encode(pixels, grids)

    def __init__(
        self,
        backend: RuntimeBackend,
        prefill_path: str | Path,
        decode_path: str | Path,
        model_dir: str | Path,
        *,
        device_ids: tuple[int, ...],
        perf: PerfTracker,
        pad_token_id: int | None = None,
        ple_path: str | Path | None = None,
        model_config_path: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.perf = perf
        self.session_state = ModuleSessionState()
        self.prefill_path = Path(prefill_path)
        self.decode_path = Path(decode_path)
        model_root = Path(model_dir)
        self.ple_path = (
            Path(ple_path).expanduser().resolve()
            if ple_path is not None
            else model_root / "qwen3.8-flash-next_text.ple1"
        )
        self.model_config_path = (
            Path(model_config_path).expanduser().resolve()
            if model_config_path is not None
            else (model_root / "hmquant" / "hf_config" / "config.json")
        )
        self.pad_token_id = None if pad_token_id is None else int(pad_token_id)
        print("[load] reading Prefill Runtime metadata ...", flush=True)
        self.prefill_signature = self._signature(self.prefill_path)
        print(
            f"[load] Prefill metadata ready: inputs={len(self.prefill_signature['inputs'])} "
            f"outputs={len(self.prefill_signature['outputs'])}",
            flush=True,
        )
        print("[load] reading Decode Runtime metadata ...", flush=True)
        self.decode_signature = self._signature(self.decode_path)
        print(
            f"[load] Decode metadata ready: inputs={len(self.decode_signature['inputs'])} "
            f"outputs={len(self.decode_signature['outputs'])}",
            flush=True,
        )
        self._validate_signatures()
        prefill_logits_shape = self.prefill_signature["outputs"]["logits"].shape
        self._prefill_logits_roi_shape = (
            (1, 1, prefill_logits_shape[2]) if prefill_logits_shape[1] > 1 else None
        )
        self.state_names = tuple(name for name in self.prefill_signature["inputs"] if _state_input(name))
        print(f"[load] graph signatures validated; state inputs={len(self.state_names)}", flush=True)
        started = time.perf_counter()
        print(f"[load] creating Runtime manager for devices={device_ids} ...", flush=True)
        manager = backend.create_weight_manager(device_ids=device_ids)
        print(f"[load] Runtime manager ready ({time.perf_counter() - started:.2f}s)", flush=True)
        started = time.perf_counter()
        print("[load] preparing Prefill/Decode model group ...", flush=True)
        backend.prepare_model_group(manager, model_paths=(str(self.prefill_path), str(self.decode_path)))
        print(f"[load] model group prepared ({time.perf_counter() - started:.2f}s)", flush=True)
        started = time.perf_counter()
        print(f"[load] loading Prefill HMM {self.prefill_path} ...", flush=True)
        self.prefill_model = backend.load_model(
            self.prefill_path,
            model_category="llm",
            model_role="prefill",
            weight_manager=manager,
        )
        print(f"[load] Prefill HMM loaded ({time.perf_counter() - started:.2f}s)", flush=True)
        started = time.perf_counter()
        print(f"[load] loading Decode HMM {self.decode_path} ...", flush=True)
        self.decode_model = backend.load_model(
            self.decode_path,
            model_category="llm",
            model_role="decode",
            weight_manager=manager,
            dummy_inputs=self.decode_signature["state_input_ports"],
        )
        print(f"[load] Decode HMM loaded ({time.perf_counter() - started:.2f}s)", flush=True)
        self.models = {"prefill": self.prefill_model, "decode": self.decode_model}
        self.signatures = {"prefill": self.prefill_signature, "decode": self.decode_signature}
        self._runtime_contract_validated: set[str] = set()
        print("[load] validating loaded HMM tensor contracts ...", flush=True)
        for phase in ("prefill", "decode"):
            self._actual_names(phase)
        print("[load] loaded HMM tensor contracts validated", flush=True)
        started = time.perf_counter()
        print("[load] opening Host PLE tables ...", flush=True)
        self.tables = self._load_ple_tables()
        print(f"[load] Host PLE tables ready ({time.perf_counter() - started:.2f}s)", flush=True)
        self.padding_embedding: np.ndarray | None = None
        self._copy_state_phase: str | None = None
        print("[load] initializing Prefill/Decode state buffers ...", flush=True)
        self._bind_shared_states()
        self.clear_session()
        print("[load] Runtime state initialized", flush=True)

    def _signature(self, path: Path) -> dict[str, Any]:
        started = time.perf_counter()
        payload = self.backend.model_info(path)
        print(f"[load] Runtime metadata read in {time.perf_counter() - started:.2f}s: {path}", flush=True)
        return {
            "inputs": _parse_specs(payload, "input"),
            "outputs": _parse_specs(payload, "output"),
            "state_input_ports": tuple(
                str(_item_info(record)["name"])
                for record in json.loads(payload)["input"]
                if _shared_state_input(str(_item_info(record)["name"]).removesuffix(_FORMAT_SUFFIX))
            ),
        }

    def _validate_signatures(self) -> None:
        pre, dec = self.prefill_signature, self.decode_signature
        for stage_name, signature in (("prefill", pre), ("decode", dec)):
            inputs = signature["inputs"]
            outputs = signature["outputs"]
            if "inputs_embeds" not in inputs or "logits" not in outputs:
                raise ValueError(f"{stage_name} graph does not expose inputs_embeds/logits")
            logits_shape = outputs["logits"].shape
            if (len(logits_shape) != 3 or logits_shape[0] != 1 or logits_shape[2] <= 0
                    or logits_shape[1] not in (1, inputs["inputs_embeds"].shape[1])):
                raise ValueError(f"{stage_name} logits must have shape [1,1,vocab] or [1,sequence,vocab]: {logits_shape}")
            if "past_position_ids" not in inputs:
                sequence_length = inputs["inputs_embeds"].shape[1]
                for axis in ("time", "height", "width"):
                    for name in (f"{axis}_position_ids", f"pool_{axis}_position_ids"):
                        if name not in inputs:
                            raise ValueError(f"{stage_name} graph is missing {name}")
                        expected_length = (sequence_length + 3) // 4 if name.startswith("pool_") else sequence_length
                        if inputs[name].shape != (1, expected_length):
                            raise ValueError(f"{stage_name} position input {name} has invalid shape {inputs[name].shape}")
            if "qsa_attention_mask" in inputs:
                required = ("qsa_pool_offset", "qsa_pool_new_count", "qsa_pool_write_start", "qsa_query_valid")
                if any(name not in inputs for name in required):
                    raise ValueError(f"{stage_name} graph has incomplete QSA host controls")
                width = inputs["qsa_attention_mask"].shape[-1]
                if width < 7 or (width - 3) % 4:
                    raise ValueError(f"{stage_name} QSA mask must contain C4 blocks and three tail slots")
        if pre["inputs"]["inputs_embeds"].shape[1] < 1:
            raise ValueError("Prefill sequence capacity must be positive")
        if dec["inputs"]["inputs_embeds"].shape[1] < 1:
            raise ValueError("Decode input sequence capacity must be positive")
        if pre["inputs"]["inputs_embeds"].shape[-1] != dec["inputs"]["inputs_embeds"].shape[-1]:
            raise ValueError("Prefill and Decode embedding widths differ")
        for field in ("past_seq_length", "current_input_length", "ple_input_ids"):
            if field not in pre["inputs"] or field not in dec["inputs"]:
                raise ValueError(f"Both graphs must expose {field}")
        if set(name for name in pre["inputs"] if _state_input(name)) != set(
            name for name in dec["inputs"] if _state_input(name)
        ):
            raise ValueError("Prefill and Decode state input names differ")
        for name in self._state_names_from_signature(pre):
            if pre["inputs"][name] != dec["inputs"][name]:
                raise ValueError(f"Prefill/Decode state signature differs for {name}")

    @staticmethod
    def _state_names_from_signature(signature: dict[str, Any]) -> tuple[str, ...]:
        return tuple(name for name in signature["inputs"] if _state_input(name))

    def _bind_state_tensor(self, phase: str, name: str, port: str, tensor: Any, *, output: bool, index: int) -> None:
        """Annotate Runtime binding failures without losing the original cause."""
        direction = "output" if output else "input"
        try:
            bind = self.backend.bind_device_output if output else self.backend.bind_device_input
            bind(self.models[phase], port, tensor)
        except Exception as error:
            raise RuntimeError(
                f"Qwen4 cache binding failed: phase={phase}, cache={name!r}, "
                f"direction={direction}, port={port!r}, buffer={index}: {error}"
            ) from error

    def _bind_shared_states(self) -> None:
        # Prefill owns the initial allocation. Decode state inputs are loaded
        # as dummy tensors and bound to these same buffers, avoiding a second
        # cache allocation and any copies at stage boundaries.
        self._state_buffers: dict[str, tuple[Any, ...]] = {}
        self._state_active: dict[str, int] = {}
        inputs, _ = self._actual_names("prefill")
        output_names = set().union(*(self._actual_names(phase)[1] for phase in self.models))
        for name in self.state_names:
            if not _shared_state_input(name):
                continue
            ping = self.backend.get_device_input(self.prefill_model, inputs[name])
            needs_pong = not _inplace_state_input(name) and (
                f"present_{name}" in output_names or f"verify_{name}" in output_names
            )
            self._state_buffers[name] = (ping, self.backend.clone_tensor(ping)) if needs_pong else (ping,)
            self._state_active[name] = 0
        for phase in self.models:
            self._rebind_shared_states(phase)

    def _rebind_shared_states(self, phase: str) -> None:
        inputs, outputs = self._actual_names(phase)
        for name, buffers in self._state_buffers.items():
            active = self._state_active[name]
            self._bind_state_tensor(phase, name, inputs[name], buffers[active], output=False, index=active)
            output_name = f"present_{name}"
            if output_name in outputs:
                # In-place KV ports share the input allocation across both
                # stages, including an explicit present_* port when exposed.
                other = 1 - active if len(buffers) == 2 else active
                self._bind_state_tensor(phase, name, outputs[output_name], buffers[other], output=True, index=other)

    def _commit_shared_states(self, phase: str, valid_length: int, capacity: int) -> None:
        model = self.models[phase]
        inputs, outputs = self._actual_names(phase)
        for name, buffers in self._state_buffers.items():
            if _inplace_state_input(name):
                continue
            active = self._state_active[name]
            other = 1 - active
            verify_name = f"verify_{name}"
            if verify_name in outputs and (capacity > valid_length or f"present_{name}" not in outputs):
                # Partial static blocks expose a leading per-token state axis.
                # Select the valid state; present_* can describe the padded tail.
                stacked = np.asarray(self.backend.get_output(model, outputs[verify_name]))
                selected = np.ascontiguousarray(stacked[valid_length - 1])
                self._bind_state_tensor(phase, name, inputs[name], buffers[other], output=False, index=other)
                self.backend.initialize_host_input(model, inputs[name], selected)
                self._state_active[name] = other
            elif f"present_{name}" in outputs:
                self._state_active[name] = other
        for target_phase in self.models:
            self._rebind_shared_states(target_phase)

    def _transfer_copied_states(self, source_phase: str, destination_phase: str) -> None:
        source_inputs, _ = self._actual_names(source_phase)
        destination_inputs, _ = self._actual_names(destination_phase)
        for name in self.state_names:
            if _shared_state_input(name):
                continue
            try:
                self.backend.copy_tensor(
                    self.backend.get_device_input(self.models[source_phase], source_inputs[name]),
                    self.backend.get_device_input(self.models[destination_phase], destination_inputs[name]),
                )
            except Exception as error:
                raise RuntimeError(
                    f"Qwen4 cache transfer failed: cache={name!r}, "
                    f"source={source_phase}, destination={destination_phase}: {error}"
                ) from error

    def _commit_copied_states(self, phase: str, valid_length: int, capacity: int) -> None:
        model = self.models[phase]
        inputs, outputs = self._actual_names(phase)
        for name in self.state_names:
            if _shared_state_input(name):
                continue
            present, verify = f"present_{name}", f"verify_{name}"
            try:
                if verify in outputs and (valid_length < capacity or present not in outputs):
                    stacked = np.asarray(self.backend.get_output(model, outputs[verify]))
                    self.backend.initialize_host_input(
                        model, inputs[name], np.ascontiguousarray(stacked[valid_length - 1])
                    )
                elif present in outputs:
                    self.backend.copy_tensor(
                        self.backend.get_device_output(model, outputs[present]),
                        self.backend.get_device_input(model, inputs[name]),
                    )
            except Exception as error:
                raise RuntimeError(
                    f"Qwen4 cache writeback failed: phase={phase}, cache={name!r}: {error}"
                ) from error

    def set_padding_embedding(self, embedding: np.ndarray) -> None:
        value = np.asarray(embedding, dtype=self.prefill_signature["inputs"]["inputs_embeds"].dtype)
        if value.shape != (self.embedding_size,):
            raise ValueError(
                f"Padding embedding must have shape ({self.embedding_size},), got {value.shape}"
            )
        self.padding_embedding = np.ascontiguousarray(value)

    def _load_ple_tables(self) -> dict[str, tuple[tuple[dict[str, Any], HostPLETable], ...]]:
        if not self.model_config_path.is_file():
            raise FileNotFoundError(f"Qwen4 model config is missing: {self.model_config_path}")
        print(f"[load] reading PLE hash settings from {self.model_config_path} ...", flush=True)
        specs = qwen4_ple_specs(self.model_config_path, self.prefill_signature["inputs"])
        ple_root = self.ple_path.parent
        prefill_tables_list = []
        for source_spec in specs:
            spec = json.loads(json.dumps(source_spec))
            for key, suffix in (("packed", "packed"), ("exponent", "exponent")):
                item = spec[key]
                resource = Path(f"{self.ple_path}.{suffix}.bin")
                if not resource.is_file():
                    raise FileNotFoundError(
                        f"HMM PLE {suffix} resource does not exist: {resource}"
                    )
                item["path"] = resource.name
            prefill_tables_list.append((spec, HostPLETable(ple_root, spec)))
        prefill_tables = tuple(prefill_tables_list)
        for phase in self.signatures:
            graph_inputs = set(self.signatures[phase]["inputs"])
            missing = {spec["input_name"] for spec, _ in prefill_tables} - graph_inputs
            if missing:
                raise ValueError(f"{phase} graph is missing Host PLE inputs: {sorted(missing)}")
            for spec, _ in prefill_tables:
                input_spec = self.signatures[phase]["inputs"][spec["input_name"]]
                expected_dtype = np.dtype(np.float16 if spec["output_dtype"] == "float16" else np.float32)
                expected_shape = tuple(int(value) for value in spec["input_shape"])
                shape_matches = (
                    len(input_spec.shape) == len(expected_shape)
                    and input_spec.shape[0] == expected_shape[0]
                    and input_spec.shape[2:] == expected_shape[2:]
                )
                expected_batch_and_features = (expected_shape[0], *expected_shape[2:])
                if input_spec.dtype != expected_dtype or not shape_matches:
                    raise ValueError(
                        f"{phase} PLE input contract mismatch for {spec['input_name']}: "
                        f"{input_spec.shape}/{input_spec.dtype}, expected batch/head dimensions "
                        f"{expected_batch_and_features}/{expected_dtype}"
                    )
        # The exported Prefill, Decode, and Decode-M2 sidecar tables are
        # byte-identical. Reuse the Prefill mmap table for both runtime stages.
        result = {phase: prefill_tables for phase in self.signatures}
        if self.pad_token_id is None:
            first = next((spec for spec, _ in prefill_tables), None)
            if first is None:
                raise ValueError("Cannot infer pad token ID without Host PLE configuration")
            self.pad_token_id = int(first["eos_token_id"])
        for spec, table in prefill_tables:
            print(
                f"[load] Host PLE layer={spec['layer_idx']} packed={table.packed_path} "
                f"exponent={table.exponent_path} (shared across loaded stages)"
            )
        return result

    def _actual_names(self, phase: str) -> tuple[dict[str, str], dict[str, str]]:
        model = self.models[phase]
        inputs = _actual_name_map(self.backend.input_names(model))
        outputs = _actual_name_map(self.backend.output_names(model))
        signature = self.signatures[phase]
        if set(inputs) != set(signature["inputs"]):
            raise ValueError(
                f"{phase} Runtime inputs differ from graph signature; "
                f"missing={sorted(set(signature['inputs']) - set(inputs))}, "
                f"extra={sorted(set(inputs) - set(signature['inputs']))}"
            )
        if set(outputs) != set(signature["outputs"]):
            raise ValueError(f"{phase} Runtime outputs differ from graph signature")
        if phase not in self._runtime_contract_validated:
            # Runtime metadata is authoritative for the compiled HMMS
            # executable contract.
            for logical_name, actual_name in inputs.items():
                info = self.backend.input_info(model, actual_name)
                expected = signature["inputs"][logical_name]
                if tuple(info.shape) != expected.shape or np.dtype(info.dtype) != expected.dtype:
                    raise ValueError(
                        f"{phase} HMM input contract mismatch for {logical_name}: "
                        f"Runtime has {tuple(info.shape)}/{np.dtype(info.dtype)}, "
                        f"metadata has {expected.shape}/{expected.dtype}"
                    )
            for logical_name, actual_name in outputs.items():
                info = self.backend.get_device_output(model, actual_name).info
                expected = signature["outputs"][logical_name]
                if tuple(info.shape) != expected.shape or np.dtype(info.dtype) != expected.dtype:
                    raise ValueError(
                        f"{phase} HMM output contract mismatch for {logical_name}: "
                        f"Runtime has {tuple(info.shape)}/{np.dtype(info.dtype)}, "
                        f"metadata has {expected.shape}/{expected.dtype}"
                    )
            self._runtime_contract_validated.add(phase)
        return inputs, outputs

    @property
    def context_length(self) -> int:
        return self.session_state.context_length

    @property
    def context_max_length(self) -> int:
        inputs = self.prefill_signature["inputs"]
        if "past_position_ids" in inputs:
            return int(inputs["past_position_ids"].shape[-1])
        capacities = [spec.shape[2] for name, spec in inputs.items() if name.startswith("past_key_cache_")]
        if not capacities:
            raise ValueError("Cannot determine context capacity from KV cache inputs")
        return min(capacities)

    @property
    def prefill_length(self) -> int:
        return int(self.prefill_signature["inputs"]["inputs_embeds"].shape[1])

    @property
    def embedding_size(self) -> int:
        return int(self.prefill_signature["inputs"]["inputs_embeds"].shape[-1])

    def _reset_stage(self, phase: str, *, reset_states: bool = True) -> None:
        model = self.models[phase]
        inputs = self.signatures[phase]["inputs"]
        actual_inputs = self._actual_names(phase)[0]
        for name in self.state_names:
            if _shared_state_input(name) and not reset_states:
                continue
            spec = inputs[name]
            value = np.zeros(spec.shape, dtype=spec.dtype)
            if name.startswith("ple_ngram_history_"):
                layer_idx = int(name.rsplit("_", 1)[1])
                layer_spec = next(
                    (
                        item
                        for item, _ in self.tables[phase]
                        if int(item["layer_idx"]) == layer_idx
                    ),
                    None,
                )
                value.fill(int(layer_spec["eos_token_id"]) if layer_spec is not None else self.pad_token_id)
                if phase == "prefill":
                    self._ple_history[name] = value.copy()
            if name in self._state_buffers:
                for index, buffer in enumerate(self._state_buffers[name]):
                    self._bind_state_tensor(phase, name, actual_inputs[name], buffer, output=False, index=index)
                    self.backend.initialize_host_input(model, actual_inputs[name], value)
                self._state_active[name] = 0
            else:
                self.backend.initialize_host_input(model, actual_inputs[name], value)
        self._rebind_shared_states(phase)
        self.backend.initialize_host_input(
            model,
            actual_inputs["past_seq_length"],
            np.zeros(inputs["past_seq_length"].shape, dtype=inputs["past_seq_length"].dtype),
        )
        self.backend.initialize_host_input(
            model,
            actual_inputs["current_input_length"],
            np.zeros(inputs["current_input_length"].shape, dtype=inputs["current_input_length"].dtype),
        )

    def clear_session(self) -> None:
        self.session_state.status = SessionStatus.EXECUTING
        try:
            self._ple_history: dict[str, np.ndarray] = {}
            self._reset_stage("prefill")
            self._reset_stage("decode", reset_states=False)
            self._copy_state_phase = None
            self._rope_delta = 0
            self._rope_group_start = np.zeros((3, 1), dtype=np.int64)
            self.session_state = ModuleSessionState()
        except Exception:
            self._mark_invalid()
            raise

    def _run_stage(self, phase: str, *, token_ids: np.ndarray, embeddings: np.ndarray, valid_length: int, positions=None, collect_logits: bool = True) -> np.ndarray | None:
        if self._copy_state_phase is not None and self._copy_state_phase != phase:
            self._transfer_copied_states(self._copy_state_phase, phase)
        model = self.models[phase]
        signature = self.signatures[phase]
        inputs = signature["inputs"]
        actual_inputs, actual_outputs = self._actual_names(phase)
        capacity = inputs["inputs_embeds"].shape[1]
        if not 0 < valid_length <= capacity:
            raise ValueError(f"{phase} valid length must be in [1, {capacity}], got {valid_length}")
        sequence = np.asarray(token_ids, dtype=inputs["ple_input_ids"].dtype)
        if sequence.shape != (1, capacity):
            raise ValueError(f"{phase} token IDs must have shape (1,{capacity}), got {sequence.shape}")
        if embeddings.shape != inputs["inputs_embeds"].shape:
            raise ValueError(
                f"{phase} embeddings must have shape {inputs['inputs_embeds'].shape}, got {embeddings.shape}"
            )
        values: dict[str, np.ndarray] = {
            "inputs_embeds": _array(embeddings, inputs["inputs_embeds"].dtype),
            "ple_input_ids": _array(sequence, inputs["ple_input_ids"].dtype),
            "past_seq_length": np.full(
                inputs["past_seq_length"].shape, self.context_length, dtype=inputs["past_seq_length"].dtype
            ),
            "current_input_length": np.full(
                inputs["current_input_length"].shape, valid_length, dtype=inputs["current_input_length"].dtype
            ),
        }
        if "past_position_ids" in inputs:
            if positions is not None:
                raise ValueError("Image MRoPE requires a graph with explicit three-axis position inputs")
            position_spec = inputs["past_position_ids"]
            positions = np.zeros(position_spec.shape, dtype=position_spec.dtype)
            positions[..., :self.context_length + valid_length] = np.arange(
                self.context_length + valid_length, dtype=position_spec.dtype
            )
            values["past_position_ids"] = positions
        else:
            current_positions = np.zeros((3, capacity), dtype=np.int64)
            if positions is None:
                current_positions[:] = np.arange(self.context_length + self._rope_delta,
                                                  self.context_length + self._rope_delta + capacity)
            else:
                positions = np.asarray(positions)
                if positions.shape != (3, valid_length):
                    raise ValueError(f"Expected image positions [3,{valid_length}], got {positions.shape}")
                current_positions[:, :valid_length] = positions
            group_count = (capacity + 3) // 4
            offsets = np.arange(group_count) * 4 - self.context_length % 4
            pooled_positions = current_positions[:, np.maximum(offsets, 0)].copy()
            if self.context_length % 4:
                pooled_positions[:, :1] = self._rope_group_start
            remaining = (self.context_length + valid_length) % 4
            next_group = (np.zeros((3, 1), np.int64) if remaining == 0 else
                          current_positions[:, valid_length - remaining:valid_length - remaining + 1].copy()
                          if remaining <= valid_length else self._rope_group_start.copy())
            for index, axis in enumerate(("time", "height", "width")):
                name = f"{axis}_position_ids"
                spec = inputs[name]
                values[name] = current_positions[index].astype(spec.dtype).reshape(spec.shape)
                name = f"pool_{axis}_position_ids"
                spec = inputs[name]
                values[name] = pooled_positions[index].astype(spec.dtype).reshape(spec.shape)
            if "qsa_pool_offset" in inputs:
                past = self.context_length
                controls = {
                    "qsa_pool_offset": 4 - past % 4,
                    "qsa_pool_new_count": (past % 4 + valid_length) // 4,
                    "qsa_pool_write_start": past // 4,
                }
                for name, value in controls.items():
                    values[name] = np.full(inputs[name].shape, value, dtype=inputs[name].dtype)
                real = np.arange(capacity) < valid_length
                values["qsa_query_valid"] = real.astype(inputs["qsa_query_valid"].dtype)[None]
                visible = past + np.arange(capacity) + 1
                width = inputs["qsa_attention_mask"].shape[-1]
                selected = (width - 3) // 4
                selected_valid = np.arange(selected * 4)[None] < (
                    np.minimum(np.where(real, visible // 4, 0), selected) * 4
                )[:, None]
                tail_valid = (np.arange(3)[None] >= (3 - visible % 4)[:, None]) & real[:, None]
                mask = np.concatenate((selected_valid, tail_valid), axis=-1)
                values["qsa_attention_mask"] = np.where(mask, 0, -65504).astype(
                    inputs["qsa_attention_mask"].dtype
                ).reshape(inputs["qsa_attention_mask"].shape)
        # Keep Host PLE work separate from Runtime execution in the report.
        # The scope is named as a child of the phase so it is indented beside
        # set_input/run/get_output in the standard PerfTracker table.
        with self.perf.scope(f"llm.{phase}.ple"):
            next_ple_history: dict[str, np.ndarray] = {}
            for spec, table in self.tables[phase]:
                history_name = f"ple_ngram_history_{int(spec['layer_idx'])}"
                # History is host-owned; use the last successfully committed
                # window across both Prefill chunks and Decode steps.
                history = self._ple_history[history_name]
                indices = compute_ngram_ids(sequence, history, spec, valid_length)
                values[str(spec["input_name"])] = table.lookup(indices)
                history = np.asarray(history, dtype=inputs[history_name].dtype)
                current_tokens = sequence[:, :valid_length].astype(history.dtype, copy=False)
                history_size = int(spec["ngram_size"]) - 1
                next_ple_history[history_name] = np.ascontiguousarray(
                    np.concatenate((history, current_tokens), axis=1)[:, -history_size:]
                )
        # Length, embeddings, token IDs, positions, and PLE vectors are the
        # complete non-state graph inputs. State tensors remain bound in Runtime.
        runtime_values = {actual_inputs[name]: value for name, value in values.items()}
        missing = set(inputs) - set(values) - set(self.state_names)
        if missing:
            raise ValueError(f"{phase} inputs have no value or state binding: {sorted(missing)}")
        self.backend.set_host_inputs(model, runtime_values)
        self.backend.run(model)
        result = None
        if collect_logits:
            if phase == "prefill" and self._prefill_logits_roi_shape is not None:
                logits = self.backend.get_output_roi(
                    model, actual_outputs["logits"],
                    start=(0, valid_length - 1, 0), shape=self._prefill_logits_roi_shape,
                )
            else:
                logits = self.backend.get_output(model, actual_outputs["logits"])
            logits = np.asarray(logits)
            if logits.ndim != 3 or logits.shape[0] != 1:
                raise ValueError(f"Unexpected {phase} logits shape: {logits.shape}")
            row = 0 if logits.shape[1] == 1 else valid_length - 1
            if not 0 <= row < logits.shape[1]:
                raise ValueError(f"{phase} valid length {valid_length} exceeds logits sequence {logits.shape[1]}")
            result = np.array(logits[:, row, :], copy=True)
        # Explicit outputs already reside in the inactive input-compatible
        # buffer. Advance only after successful execution and output validation.
        self._commit_shared_states(phase, valid_length, capacity)
        self._commit_copied_states(phase, valid_length, capacity)
        # Host PLE owns this token window: the HMM graph does not advance it.
        # Commit only valid tokens after a successful run so the next Prefill
        # chunk or Decode step hashes against the updated context.
        if next_ple_history:
            self.backend.set_host_inputs(
                model,
                {actual_inputs[name]: value for name, value in next_ple_history.items()},
            )
        self._ple_history.update(next_ple_history)
        self._copy_state_phase = phase
        if "past_position_ids" not in inputs:
            self._rope_group_start = next_group
        return result

    def prefill(self, inputs: PrefillInputs) -> PrefillOutputs:
        if inputs.embeddings is None:
            raise ValueError("Prefill embeddings are required")
        embeddings = _array(inputs.embeddings, self.prefill_signature["inputs"]["inputs_embeds"].dtype)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.shape != (1, inputs.input_length, self.embedding_size):
            raise ValueError(f"Unexpected logical Prefill embedding shape: {embeddings.shape}")
        if self.context_length + inputs.input_length > self.context_max_length:
            raise ValueError("Prompt exceeds the model context capacity")
        self._begin_execution()
        try:
            logits = None
            for start in range(0, inputs.input_length, self.prefill_length):
                length = min(self.prefill_length, inputs.input_length - start)
                ids = np.full((1, self.prefill_length), self.pad_token_id, dtype=np.int32)
                # IDs are carried independently of embeddings so Host PLE can
                # calculate its per-token hash before the graph runs.
                chunk = embeddings[:, start:start + length]
                if length < self.prefill_length and self.padding_embedding is None:
                    raise RuntimeError("Qwen4 Prefill padding embedding has not been initialized")
                padded_embeddings = np.empty(
                    (1, self.prefill_length, self.embedding_size),
                    dtype=self.prefill_signature["inputs"]["inputs_embeds"].dtype,
                )
                if length < self.prefill_length:
                    padded_embeddings[:, length:] = self.padding_embedding
                padded_embeddings[:, :length] = chunk
                # Token IDs are recovered from the quantized embedding matrix
                # by the Process and attached by this module through prefill_ids.
                token_chunk = inputs.token_ids if isinstance(inputs, Qwen4PrefillInputs) else None
                if token_chunk is None:
                    raise ValueError("Qwen4 PrefillInputs must carry token_ids for Host PLE")
                ids[:, :length] = np.asarray(token_chunk)[0, start:start + length]
                logits = self._run_stage(
                    "prefill", token_ids=ids, embeddings=padded_embeddings, valid_length=length,
                    collect_logits=start + length == inputs.input_length,
                    positions=None if inputs.positions is None else np.asarray(inputs.positions)[:, start:start + length],
                )
                self.session_state.context_length += length
            if inputs.positions is not None:
                self._rope_delta = int(np.max(inputs.positions)) + 1 - self.context_length
            self._mark_valid()
            return PrefillOutputs(logits=logits)
        except Exception:
            self._mark_invalid()
            raise

    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        if self.remaining_context <= 0:
            raise ValueError("No remaining context capacity")
        self._begin_execution()
        try:
            decode_spec = self.decode_signature["inputs"]["inputs_embeds"]
            embedding = _array(inputs.embedding, decode_spec.dtype).reshape(1, 1, self.embedding_size)
            token_id = inputs.token_id if isinstance(inputs, Qwen4DecodeInputs) else None
            if token_id is None:
                raise ValueError("Qwen4 DecodeInputs must carry token_id for Host PLE")
            capacity = decode_spec.shape[1]
            ids = np.full((1, capacity), self.pad_token_id, dtype=np.int32)
            ids[0, 0] = int(token_id)
            if capacity > 1:
                if self.padding_embedding is None:
                    raise RuntimeError("Qwen4 Decode padding embedding has not been initialized")
                padded = np.empty(decode_spec.shape, dtype=decode_spec.dtype)
                padded[:, :1] = embedding
                padded[:, 1:] = self.padding_embedding
                embedding = padded
            logits = self._run_stage("decode", token_ids=ids, embeddings=embedding, valid_length=1)
            self.session_state.context_length += 1
            self._mark_valid()
            return DecodeOutputs(logits=logits)
        except Exception:
            self._mark_invalid()
            raise


class Qwen4Engine(PostMoEngine):
    """Own token generation, request lifecycle, and streaming text output."""

    def __init__(
        self,
        process: Qwen4Process,
        module: Qwen4Module,
        *,
        sampling_params: SamplingParams,
        perf: PerfTracker,
    ) -> None:
        self.process = process
        self.module = module
        self.sampling_params = sampling_params
        self.perf = perf

    def clear_session(self) -> None:
        self.module.clear_session()

    def _yield_stream_chunk(self, span, chunk: OutputChunk) -> Iterator[OutputChunk]:
        self.perf.pause(span)
        try:
            yield chunk
        finally:
            self.perf.resume(span)

    def generate(self, request: EngineRequest, *, enable_thinking: bool = False, images=()) -> Iterator[OutputChunk]:
        if images and getattr(self.module, "vision", None) is None:
            raise ValueError("Image inference requires loaded Vision HMMs")
        e2e_span = self.perf.start_span("llm.e2e")
        ttft_span = self.perf.start_span("llm.ttft")
        ttft_open = True
        e2e_open = True
        emitted = ""
        visible_tokens: list[int] = []
        sampled_tokens: list[int] = []
        sequence_no = 0
        try:
            prepared = self.process.preprocess(request.prompt, enable_thinking=enable_thinking, images=images)
            prompt_length = int(prepared.input_ids.shape[1])
            if prompt_length >= self.module.context_max_length:
                raise ValueError(
                    f"Prompt has {prompt_length} tokens; model capacity is {self.module.context_max_length}"
                )
            self.clear_session()
            if prepared.pixel_values is not None:
                with self.perf.scope("vlm.vision"):
                    features = self.module.run_vision(prepared.pixel_values, prepared.image_grid_thw)
                prepared = self.process.merge_vision(prepared, features)
            sampling = SamplingContext.create(self.sampling_params)
            logical = self.process.build_prefill_inputs(prepared)
            with self.perf.scope("llm.prefill"):
                prefill_output = self.module.prefill(logical)
            token = self.process.sample_prefill_outputs(prefill_output, sampling).token_id
            sampled_tokens.append(token)
            self.perf.end(ttft_span)
            ttft_open = False
            reason = StopReason.MAX_NEW_TOKENS
            if token in self.process.eos_token_ids:
                reason = StopReason.EOS
            else:
                visible_tokens.append(token)
                delta = self.process.decode_text(tuple(visible_tokens), emitted)
                if delta:
                    emitted += delta
                    sequence_no += 1
                    yield from self._yield_stream_chunk(
                        e2e_span,
                        OutputChunk(request.request_id, sequence_no, delta, (token,), False),
                    )
            for _ in range(1, request.max_new_tokens):
                if reason is StopReason.EOS:
                    break
                if self.module.remaining_context <= 0:
                    reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope("llm.decode"):
                    decode_inputs = self.process.build_decode_inputs(token)
                    output = self.module.decode(decode_inputs)
                    token = self.process.sample_decode_outputs(
                        output, sampling.with_previous_tokens(sampled_tokens)
                    ).token_id
                sampled_tokens.append(token)
                if token in self.process.eos_token_ids:
                    reason = StopReason.EOS
                    break
                visible_tokens.append(token)
                delta = self.process.decode_text(tuple(visible_tokens), emitted)
                if delta:
                    emitted += delta
                    sequence_no += 1
                    yield from self._yield_stream_chunk(
                        e2e_span,
                        OutputChunk(request.request_id, sequence_no, delta, (token,), False),
                    )
            remainder = self.process.decode_text(tuple(visible_tokens), emitted, final=True)
            if remainder:
                emitted += remainder
                sequence_no += 1
                yield from self._yield_stream_chunk(
                    e2e_span,
                    OutputChunk(request.request_id, sequence_no, remainder, (), False),
                )
            self.perf.end(e2e_span)
            e2e_open = False
            self.perf.set_metrics(
                "llm",
                input_tokens=prompt_length,
                output_tokens=len(sampled_tokens),
                decode_tokens=max(0, len(sampled_tokens) - 1),
            )
            yield OutputChunk(
                request.request_id,
                sequence_no + 1,
                "",
                tuple(sampled_tokens),
                True,
                reason,
            )
        finally:
            if ttft_open:
                self.perf.end(ttft_span)
            if e2e_open:
                self.perf.end(e2e_span)


def create_qwen4_engine(
    *,
    prefill_path: str | Path,
    decode_path: str | Path,
    model_dir: str | Path,
    tokenizer_dir: str | Path | None = None,
    embedding_path: str | Path | None = None,
    ple_path: str | Path | None = None,
    device_ids: tuple[int, ...],
    perf_enabled: bool = False,
    sampling_params: SamplingParams | None = None,
    vision_paths: tuple[Path, ...] = (),
) -> Qwen4Engine:
    tracker = PerfTracker.create(enabled=perf_enabled, aggregate_parents=False)
    backend = RuntimeBackend(perf=tracker)
    model_root = Path(model_dir)
    artifacts = model_root / "hmquant" if (model_root / "hmquant").is_dir() else model_root
    tokenizer_dir = (
        Path(tokenizer_dir)
        if tokenizer_dir is not None
        else artifacts / "hf_config"
    )
    embedding_path = (
        Path(embedding_path)
        if embedding_path is not None
        else artifacts / "quant_embedding.pt"
    )
    for resource in (tokenizer_dir, embedding_path):
        if not resource.exists():
            raise FileNotFoundError(f"Required Qwen4 resource is missing: {resource}")
    module = Qwen4Module(
        backend,
        prefill_path,
        decode_path,
        model_root,
        device_ids=device_ids,
        perf=tracker,
        pad_token_id=None,
        ple_path=ple_path,
        model_config_path=tokenizer_dir / "config.json",
    )
    if vision_paths:
        config = json.loads((tokenizer_dir / "config.json").read_text(encoding="utf-8"))
        module.load_vision(vision_paths, device_ids[0], config["vision_config"])
    process = Qwen4Process(
        tokenizer_dir,
        embedding_path,
        embedding_size=module.embedding_size,
        max_image_tokens=max(module.vision.models) if vision_paths else 1536,
    )
    if module.pad_token_id is None or not 0 <= module.pad_token_id < process.embedding.shape[0]:
        raise ValueError(f"Qwen4 padding token ID is invalid for the embedding: {module.pad_token_id}")
    module.set_padding_embedding(process.embedding[module.pad_token_id])
    return Qwen4Engine(
        process,
        module,
        sampling_params=sampling_params if sampling_params is not None else SamplingParams(),
        perf=tracker,
    )
