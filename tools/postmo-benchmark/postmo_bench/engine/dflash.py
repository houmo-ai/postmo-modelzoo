# Copyright (c) 2026 HOUMO AI
#
# File: dflash.py
# Description:
#   Standalone Qwen3.5 DFlash2 speculative engine. Independent
#   reimplementation of the vendored ``qwen_dflash.py`` orchestration. Five
#   graphs cooperate per speculative round: - ``prefill`` — chunked target
#   prefill; also emits ``target_hidden`` that seeds the draft context KV -
#   ``decode`` — block verify head (block_size rows) -
#   ``dflash_draft_context`` — bulk feeder: target hidden -> draft KV -
#   ``dflash_draft_context_decode`` — incremental feeder for emitted tokens
#   - ``dflash_draft_decode`` — sliding-window drafter emitting candidate
#   ids + selector scores Token acceptance mirrors the reference DFlash2
#   runtime: deterministic greedy matching by default, or standard rejection
#   sampling against the full target distribution when ``draft_sample_method
#   == "probabilistic"``.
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
"""Standalone Qwen3.5 DFlash2 speculative engine.

Independent reimplementation of the vendored ``qwen_dflash.py`` orchestration.
Five graphs cooperate per speculative round:

- ``prefill``                     — chunked target prefill; also emits
                                    ``target_hidden`` that seeds the draft
                                    context KV
- ``decode``                      — block verify head (block_size rows)
- ``dflash_draft_context``        — bulk feeder: target hidden -> draft KV
- ``dflash_draft_context_decode`` — incremental feeder for emitted tokens
- ``dflash_draft_decode``         — sliding-window drafter emitting
                                    candidate ids + selector scores

Token acceptance mirrors the reference DFlash2 runtime: deterministic greedy
matching by default, or standard rejection sampling against the full target
distribution when ``draft_sample_method == "probabilistic"``.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from postmo_bench.engine import tcim
from postmo_bench.engine.dense import OutputChunk
from postmo_bench.engine.perf import Perf, timed
from postmo_bench.engine.textside import TextSide
from postmo_bench.engine import vision as _vision

_E2E_SCOPE = "llm_dflash.e2e"
_TTFT_SCOPE = "llm_dflash.ttft"
_PREFILL_SCOPE = "llm_dflash.prefill"
_DRAFT_SCOPE = "llm_dflash.draft"
_VERIFY_SCOPE = "llm_dflash.verify"
_DRAFT_CONTEXT_SCOPE = "llm_dflash.draft_context"


def _pick(names: tuple[str, ...], *keywords: str) -> str:
    for keyword in keywords:
        for name in names:
            if keyword in name:
                return name
    raise ValueError(f"missing runtime tensor matching {keywords!r}")


def _sort_state_outputs(prefix: str, outputs: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        sorted(
            outputs,
            key=lambda name: int(name.rsplit("_", maxsplit=1)[-1])
            if name != prefix
            else -1,
        )
    )


def _positions(
    names: tuple[str, ...], start: int, length: int, offset: int = 0
) -> dict[str, np.ndarray]:
    values = np.arange(start + offset, start + offset + length, dtype=np.int32)
    return {name: values.copy() for name in names}


class _Status(enum.Enum):
    VALID = enum.auto()
    EXECUTING = enum.auto()
    INVALID = enum.auto()


class InvalidSessionError(RuntimeError):
    pass


@dataclass
class _SessionState:
    status: _Status = _Status.VALID
    context_length: int = 0


@dataclass
class _DraftResult:
    candidate_ids: np.ndarray
    first_scores: np.ndarray
    transition_scores: np.ndarray


@dataclass
class _GenState:
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    input_tokens: int = 0
    dflash_rounds: int = 0
    proposed_tokens: int = 0
    accepted_tokens: int = 0
    accepted_draft_tokens: int = 0
    tail_rounds: int = 0
    tail_proposed_tokens: int = 0
    tail_accepted_draft_tokens: int = 0
    mid_rounds: int = 0
    mid_proposed_tokens: int = 0
    mid_accepted_draft_tokens: int = 0
    over_rounds: int = 0
    over_proposed_tokens: int = 0
    over_accepted_draft_tokens: int = 0


class QwenDflashEngine:
    """Batch-1 DFlash2 draft/verify engine."""

    def __init__(
        self,
        prefill_path: str | Path,
        decode_path: str | Path,
        draft_context_path: str | Path,
        draft_context_decode_path: str | Path,
        draft_decode_path: str | Path,
        embedding_path: str | Path,
        tokenizer_path: str | Path,
        *,
        ndevice: int = 1,
        num_draft_tokens: int = 7,
        verify_length: int = 8,
        noise_token_id: int = 248070,
        sliding_window: int = 2048,
        device_id: int = 0,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        perf: Perf | None = None,
        system_prompt: str | None = None,
    ) -> None:
        if ndevice not in (1, 2, 4):
            raise ValueError("DFlash2 only supports ndevice=1, 2, or 4")
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            raise ValueError("device_id must be a non-negative integer")
        self.perf = perf if perf is not None else Perf()
        self.num_draft_tokens = int(num_draft_tokens)
        self.verify_length = int(verify_length)
        if not 1 <= self.num_draft_tokens <= self.verify_length:
            raise ValueError(
                f"num_draft_tokens must be in [1, verify_length={self.verify_length}]"
            )
        self.noise_token_id = int(noise_token_id)
        self.sliding_window = int(sliding_window)
        self.ndevice = int(ndevice)
        self.device_id = int(device_id)
        self._rt = tcim.runtime()
        rt = self._rt
        device_ids = (self.device_id,) if self.ndevice == 1 else tuple(range(self.ndevice))
        manager = tcim.create_weight_manager(rt, self.ndevice, device_ids)
        tcim.prepare_model_group(
            rt,
            manager,
            tuple(
                str(p)
                for p in (
                    prefill_path,
                    decode_path,
                    draft_context_path,
                    draft_context_decode_path,
                    draft_decode_path,
                )
            ),
        )
        with timed(self.perf, "llm_dflash.load.prefill_model"):
            self.prefill_model = tcim.load_model(rt, prefill_path, manager)
        decode_dummy = tuple(
            name
            for name in tcim.input_names(self.prefill_model)
            if "model_layers" in name
        )
        with timed(self.perf, "llm_dflash.load.decode_model"):
            self.decode_model = tcim.load_model(
                rt, decode_path, manager, dummy_inputs=decode_dummy
            )
        with timed(self.perf, "llm_dflash.load.draft_context_model"):
            self.draft_context_model = tcim.load_model(rt, draft_context_path, manager)
        with timed(self.perf, "llm_dflash.load.draft_context_decode_model"):
            self.draft_context_decode_model = tcim.load_model(
                rt, draft_context_decode_path, manager
            )
        with timed(self.perf, "llm_dflash.load.draft_decode_model"):
            self.draft_decode_model = tcim.load_model(rt, draft_decode_path, manager)
        self._describe_graphs()
        self._bind_caches()
        self.draft_context_length = 0
        self.rope_delta = 0
        self.session_state = _SessionState()
        self.vision_min_pixels = int(vision_min_pixels)
        self.num_position_embeddings = int(num_position_embeddings)
        self.visual_rope_cache_length = int(visual_rope_cache_length)
        self.patch_size = int(patch_size)
        self._load_vision(vision_paths or {})
        self.process = TextSide(
            tokenizer_path,
            embedding_path,
            embedding_size=self.embedding_size,
            system_prompt=system_prompt,
            vision_min_pixels=self.vision_min_pixels,
            vision_max_pixels=self.vision_max_pixels,
            patch_size=self.patch_size,
        )
        self.process.embedding_weight = np.ascontiguousarray(
            self.process.embedding_weight, dtype=np.float16
        )
        self.clear_session()

    def _load_vision(self, vision_paths: dict[int, str]) -> None:
        # Gear models are loaded lazily in run_vision: eager-loading every
        # *_visual_m* graph at init exceeds a single device's memory on the
        # 1chip 27b package, while text-only runs never need them.
        self.vision_models: dict[int, Any] = {}
        self.vision_patch_capacities: dict[int, int] = {}
        self.vision_patch_dim = 0
        self._vision_paths = {int(g): p for g, p in (vision_paths or {}).items()}
        self._vision_manager = None
        self.vision_gears = tuple(sorted(self._vision_paths))
        cap = max(self.vision_gears, default=0)
        self.vision_max_pixels = cap * self.patch_size**2 if cap else 1536 * 32 * 32

    def _ensure_vision_gear(self, gear: int) -> None:
        gear = int(gear)
        if gear in self.vision_models:
            return
        if self._vision_manager is None:
            dev = self.device_id if self.ndevice == 1 else 0
            self._vision_manager = tcim.create_weight_manager(self._rt, 1, (dev,))
        with timed(self.perf, f"llm_dflash.vision_m{gear}.load_model"):
            model = tcim.load_model(self._rt, self._vision_paths[gear], self._vision_manager)
        self.vision_models[gear] = model
        info = tcim.input_info(model, "pixel_values")
        shape = tuple(int(d) for d in info.shape)
        self.vision_patch_capacities[gear] = int(shape[1])
        self.vision_patch_dim = int(shape[2])

    @property
    def vision_patch_capacity(self) -> int:
        return max(self.vision_patch_capacities.values(), default=0)

    def run_vision(self, pixel_values: Any, image_grid_thw: Any) -> np.ndarray:
        """Run each image on the smallest gear that fits; returns the
        concatenated per-image vision features (tokens, dim)."""
        import torch

        if not self.vision_gears:
            raise ValueError("no DFlash2 vision models are loaded")
        pixels = torch.as_tensor(pixel_values)
        grids = torch.as_tensor(image_grid_thw).reshape(-1, 3)
        if pixels.ndim == 3 and pixels.shape[0] == 1:
            pixels = pixels.squeeze(0)
        if pixels.ndim != 2 or int(pixels.shape[0]) != sum(
            int(torch.prod(grid).item()) for grid in grids
        ):
            raise ValueError("pixel_values and image_grid_thw are inconsistent")
        outputs = []
        offset = 0
        for grid in grids:
            valid_patches = int(torch.prod(grid).item())
            valid_tokens = valid_patches // 4
            gear = next(
                (item for item in self.vision_gears if valid_tokens <= item), None
            )
            if gear is None:
                raise ValueError(
                    f"image needs {valid_tokens} tokens, available gears are {self.vision_gears}"
                )
            self._ensure_vision_gear(gear)
            model = self.vision_models[gear]
            capacity = self.vision_patch_capacities[gear]
            image = pixels[offset : offset + valid_patches]
            offset += valid_patches
            if int(image.shape[0]) != valid_patches:
                raise ValueError("image grid exceeds pixel_values")
            info = tcim.input_info(model, "position_weights")
            values, _ = _vision.build_vision_inputs(
                image,
                grid,
                capacity,
                np.dtype(info.dtype),
                self.num_position_embeddings,
                self.visual_rope_cache_length,
            )
            with timed(self.perf, f"llm_dflash.vision_m{gear}.set_input"):
                tcim.set_host_inputs(model, values)
            with timed(self.perf, f"llm_dflash.vision_m{gear}.run"):
                tcim.run_model(model)
            with timed(self.perf, f"llm_dflash.vision_m{gear}.get_output"):
                output = tcim.get_output(model, tcim.output_names(model)[0])
            output = np.asarray(output)
            outputs.append(output.reshape(-1, output.shape[-1])[:valid_tokens])
        return np.concatenate(outputs, axis=0)

    @property
    def context_length(self) -> int:
        return self.session_state.context_length

    @property
    def context_max_length(self) -> int:
        return self._context_max_length

    def _describe_graphs(self) -> None:
        self.prefill_inputs = tcim.input_names(self.prefill_model)
        self.prefill_outputs = tcim.output_names(self.prefill_model)
        self.decode_inputs = tcim.input_names(self.decode_model)
        self.decode_outputs = tcim.output_names(self.decode_model)
        self.draft_ctx_inputs = tcim.input_names(self.draft_context_model)
        self.draft_ctx_decode_inputs = tcim.input_names(self.draft_context_decode_model)
        self.draft_decode_inputs = tcim.input_names(self.draft_decode_model)
        self.draft_decode_outputs = tcim.output_names(self.draft_decode_model)

        self.prefill_embedding = _pick(self.prefill_inputs, "input_1", "embedding")
        info = tcim.input_info(self.prefill_model, self.prefill_embedding)
        self.prefill_length = int(info.shape[1])
        self.embedding_size = int(info.shape[-1])
        self.decode_embedding = _pick(self.decode_inputs, "input_1", "embedding")
        self.block_size = int(
            tcim.input_info(self.decode_model, self.decode_embedding).shape[1]
        )

        self.prefill_positions = tuple(n for n in self.prefill_inputs if "position" in n)
        self.decode_positions = tuple(n for n in self.decode_inputs if "position" in n)
        self.prefill_mask = _pick(self.prefill_inputs, "linear_attn_mask", "attention_mask")
        self.decode_mask = _pick(self.decode_inputs, "linear_attn_mask", "attention_mask")
        self.prefill_valid = _pick(self.prefill_inputs, "valid_length", "past_seq")
        self.prefill_current = _pick(
            self.prefill_inputs, "current_length", "current_input"
        )
        self.decode_valid = _pick(self.decode_inputs, "valid_length", "past_seq")
        self.decode_current = _pick(
            self.decode_inputs, "current_length", "current_input"
        )

        self.prefill_logits = _pick(self.prefill_outputs, "logits")
        self.prefill_target_hidden = _pick(self.prefill_outputs, "target_hidden")
        self.decode_logits = _pick(self.decode_outputs, "logits")
        self.decode_target_hidden = _pick(self.decode_outputs, "target_hidden")

        self.draft_ctx_hidden = _pick(self.draft_ctx_inputs, "target_hidden")
        self.draft_ctx_past = _pick(
            self.draft_ctx_inputs, "past_seq_length", "past_seq", "valid_length"
        )
        self.draft_ctx_current = _pick(
            self.draft_ctx_inputs,
            "current_input_length",
            "current_length",
            "current_input",
        )
        self.draft_ctx_decode_hidden = _pick(self.draft_ctx_decode_inputs, "target_hidden")
        self.draft_ctx_decode_past = _pick(
            self.draft_ctx_decode_inputs,
            "past_seq_length",
            "past_seq",
            "valid_length",
        )
        self.draft_ctx_decode_current = _pick(
            self.draft_ctx_decode_inputs,
            "current_input_length",
            "current_length",
            "current_input",
        )

        self.draft_noise = _pick(self.draft_decode_inputs, "noise_embedding")
        self.draft_anchor = _pick(self.draft_decode_inputs, "anchor_token_id")
        self.draft_past = _pick(
            self.draft_decode_inputs, "past_seq_length", "past_seq", "valid_length"
        )
        self.draft_current = _pick(
            self.draft_decode_inputs,
            "current_input_length",
            "current_length",
            "current_input",
        )
        self.draft_cache_position = next(
            (n for n in self.draft_decode_inputs if "cache_position" in n), None
        )
        self.draft_attn_mask = _pick(
            self.draft_decode_inputs, "attn_mask", "query_kv_range_abs"
        )
        self.draft_cache_length = int(
            tcim.input_info(self.draft_decode_model, self.draft_attn_mask).shape[-1]
        )
        self.draft_candidate_ids = _pick(self.draft_decode_outputs, "candidate_ids")
        self.draft_first_scores = _pick(
            self.draft_decode_outputs, "selector_first_scores"
        )
        self.draft_transition_scores = _pick(
            self.draft_decode_outputs, "selector_transition_scores"
        )

        kv = tuple(n for n in self.prefill_inputs if "model_layers" in n)
        self._context_max_length = int(
            tcim.input_info(self.prefill_model, kv[0]).shape[2]
        )

        self.draft_key_inputs = tuple(
            n for n in self.draft_ctx_inputs if "past_key_cache" in n
        )
        self.draft_value_inputs = tuple(
            n for n in self.draft_ctx_inputs if "past_value_cache" in n
        )
        self.draft_key_outputs = tuple(
            n
            for n in tcim.output_names(self.draft_context_model)
            if "present_key_cache" in n
        )
        self.draft_value_outputs = tuple(
            n
            for n in tcim.output_names(self.draft_context_model)
            if "present_value_cache" in n
        )

        self.decode_step_conv: dict[str, tuple[str, ...]] = {}
        self.decode_step_recurrent: dict[str, tuple[str, ...]] = {}
        for name in self.decode_inputs:
            if "past_conv_cache_" in name:
                prefix = name.replace("past_conv_cache_", "conv_cache_out_")
                self.decode_step_conv[name] = _sort_state_outputs(
                    prefix,
                    tuple(
                        out
                        for out in self.decode_outputs
                        if out == prefix or out.startswith(f"{prefix}_")
                    ),
                )
            elif "past_recurrent_state_" in name:
                prefix = name.replace("past_recurrent_state_", "recurrent_state_out_")
                self.decode_step_recurrent[name] = _sort_state_outputs(
                    prefix,
                    tuple(
                        out
                        for out in self.decode_outputs
                        if out == prefix or out.startswith(f"{prefix}_")
                    ),
                )

    def _decode_state_candidates(self, input_name: str) -> tuple[str, ...]:
        if input_name in self.decode_step_conv:
            return self.decode_step_conv[input_name]
        return self.decode_step_recurrent.get(input_name, ())

    # ----------------------------------------------------------------- caches
    def _bind_caches(self) -> None:
        for name in tuple(n for n in self.prefill_inputs if "model_layers" in n):
            self.decode_model.set_dev_input(
                name, self.prefill_model.get_dev_input(name)
            )
        decode_inputs = set(self.decode_inputs)
        prefill_outputs = set(self.prefill_outputs)
        self._local_state_buffers: dict[str, tuple[Any, ...]] = {}
        self._local_state_active: dict[str, int] = {}
        self._prefill_local_state_next: dict[str, int] = {}
        self._decode_local_state_outputs: dict[str, dict[str, int]] = {}
        self._draft_cache_buffers: dict[str, tuple[Any, Any]] = {}
        self._draft_cache_active: dict[str, int] = {}
        self._draft_cache_alias: dict[str, bool] = {}
        for name in self.prefill_inputs:
            if "conv_cache" not in name and "recurrent_state" not in name:
                continue
            output = name.replace("past_conv_cache_", "conv_cache_out_").replace(
                "past_recurrent_state_", "recurrent_state_out_"
            )
            ping = self.prefill_model.get_dev_input(name)
            if output in prefill_outputs:
                pong = self.prefill_model.get_dev_output(output)
            else:
                pong = tcim.clone_tensor(ping)
            if name not in decode_inputs:
                raise ValueError(f"Decode model is missing local-state input {name!r}")
            candidates = self._decode_state_candidates(name)
            if not candidates:
                raise ValueError(
                    f"Decode model is missing local-state outputs for {name!r}"
                )
            decode_buffers = tuple(
                self.decode_model.get_dev_output(candidate) for candidate in candidates
            )
            self._local_state_buffers[name] = (ping, pong, *decode_buffers)
            self._local_state_active[name] = 0
        self._rebind_local_states()

        self._draft_kv_window_pairs: list[tuple[Any, Any]] = []
        for key_name, value_name in zip(self.draft_key_inputs, self.draft_value_inputs):
            key_out = key_name.replace("past_key_cache_", "present_key_cache_")
            value_out = value_name.replace("past_value_cache_", "present_value_cache_")
            self._share_draft_cache(
                key_name, key_out, self.draft_ctx_decode_inputs, self.draft_decode_inputs
            )
            self._share_draft_cache(
                value_name,
                value_out,
                self.draft_ctx_decode_inputs,
                self.draft_decode_inputs,
            )

    def _share_draft_cache(
        self, cache_name: str, out_name: str, *other_input_sets: tuple[str, ...]
    ) -> None:
        past = self.draft_context_model.get_dev_input(cache_name)
        present = self.draft_context_model.get_dev_output(out_name)
        alias = tcim.tensors_match(past, present)
        self._draft_cache_buffers[cache_name] = (past, present)
        self._draft_cache_active[cache_name] = 0
        self._draft_cache_alias[cache_name] = alias
        self._rebind_draft_cache(cache_name, out_name, *other_input_sets)

    def _rebind_draft_cache(
        self, cache_name: str, out_name: str, *other_input_sets: tuple[str, ...]
    ) -> None:
        buffers = self._draft_cache_buffers[cache_name]
        if self._draft_cache_alias[cache_name]:
            active = self._draft_cache_active[cache_name]
            current = buffers[active]
            next_buffer = buffers[1 - active]
        else:
            current = buffers[0]
            next_buffer = buffers[1]
        self.draft_context_model.set_dev_input(cache_name, current)
        if self._draft_cache_alias[cache_name]:
            self.draft_context_model.set_dev_output(out_name, next_buffer)
        decode_context_names = other_input_sets[0]
        if cache_name in decode_context_names:
            self.draft_context_decode_model.set_dev_input(cache_name, current)
        if self._draft_cache_alias[
            cache_name
        ] and out_name in tcim.output_names(self.draft_context_decode_model):
            self._bind_output_if_compatible(
                self.draft_context_decode_model, out_name, next_buffer
            )
        draft_names = other_input_sets[1]
        if self.draft_candidate_ids is not None and cache_name in draft_names:
            if not self._draft_kv_window_pairs or len(self._draft_kv_window_pairs) < (
                len(self.draft_key_inputs) + len(self.draft_value_inputs)
            ):
                scratch = self.draft_decode_model.get_dev_input(cache_name)
                if not any(pair[1] is scratch for pair in self._draft_kv_window_pairs):
                    self._draft_kv_window_pairs.append((current, scratch))
            return
        if cache_name in draft_names:
            self.draft_decode_model.set_dev_input(cache_name, current)
        if self._draft_cache_alias[cache_name] and out_name in tcim.output_names(
            self.draft_decode_model
        ):
            self._bind_output_if_compatible(
                self.draft_decode_model, out_name, next_buffer
            )

    def _bind_output_if_compatible(self, model: Any, out_name: str, tensor: Any) -> bool:
        output = model.get_dev_output(out_name)
        if not tcim.tensors_match(output, tensor):
            return False
        model.set_dev_output(out_name, tensor)
        return True

    def _rebind_all_draft_caches(self) -> None:
        for key_name, value_name in zip(self.draft_key_inputs, self.draft_value_inputs):
            self._rebind_draft_cache(
                key_name,
                key_name.replace("past_key_cache_", "present_key_cache_"),
                self.draft_ctx_decode_inputs,
                self.draft_decode_inputs,
            )
            self._rebind_draft_cache(
                value_name,
                value_name.replace("past_value_cache_", "present_value_cache_"),
                self.draft_ctx_decode_inputs,
                self.draft_decode_inputs,
            )

    def _commit_draft_caches(self) -> None:
        for name, alias in self._draft_cache_alias.items():
            if alias:
                self._draft_cache_active[name] = 1 - self._draft_cache_active[name]
        self._rebind_all_draft_caches()
        self._publish_unshared_draft_outputs()
        if self.draft_candidate_ids is not None:
            return
        for name, buffers in self._draft_cache_buffers.items():
            current = buffers[self._draft_cache_active[name]]
            for model_obj in (self.draft_context_decode_model, self.draft_decode_model):
                if name not in tcim.input_names(model_obj):
                    continue
                destination = model_obj.get_dev_input(name)
                if destination is current:
                    continue
                tcim.copy_tensor_via_host(current, destination)

    def _publish_unshared_draft_outputs(self) -> None:
        if self.draft_candidate_ids is not None:
            return
        for past_name, buffers in self._draft_cache_buffers.items():
            present_name = past_name.replace("past_", "present_")
            destination = (
                buffers[0]
                if not self._draft_cache_alias[past_name]
                else buffers[self._draft_cache_active[past_name]]
            )
            for model in (
                self.draft_context_model,
                self.draft_context_decode_model,
                self.draft_decode_model,
            ):
                if present_name not in tcim.output_names(model):
                    continue
                source = model.get_dev_output(present_name)
                if tcim.tensors_match(source, destination):
                    continue
                shape = tcim.tensor_shape(source)
                tcim.copy_tensor_roi(
                    source,
                    destination,
                    source_start=(0,) * len(shape),
                    destination_start=(0,) * len(tcim.tensor_shape(destination)),
                    shape=shape,
                )

    # ---------------------------------------------------------------- session
    def _require_valid_session(self) -> None:
        if self.session_state.status is _Status.INVALID:
            raise InvalidSessionError("module session is invalid; call clear_session()")

    def _begin_execution(self) -> None:
        self._require_valid_session()
        self.session_state.status = _Status.EXECUTING

    def _mark_valid(self) -> None:
        self.session_state.status = _Status.VALID

    def _mark_invalid(self) -> None:
        self.session_state.status = _Status.INVALID

    def clear_session(self) -> None:
        for model, names in (
            (self.prefill_model, self.prefill_inputs),
            (self.draft_context_model, self.draft_ctx_inputs),
        ):
            for name in names:
                if model is self.prefill_model and name in self._local_state_buffers:
                    continue
                if "cache" in name or "model_layers" in name or "recurrent_state" in name:
                    tcim.zero_tensor(model.get_dev_input(name))
        for buffers in self._local_state_buffers.values():
            for cache in buffers:
                tcim.zero_tensor(cache)
        for buffers in self._draft_cache_buffers.values():
            for cache in buffers:
                tcim.zero_tensor(cache)
        for _, scratch in self._draft_kv_window_pairs:
            tcim.zero_tensor(scratch)
        for name in self._local_state_active:
            self._local_state_active[name] = 0
        for name in self._draft_cache_active:
            self._draft_cache_active[name] = 0
        self._rebind_local_states()
        self._rebind_all_draft_caches()
        self.session_state = _SessionState()
        self.draft_context_length = 0
        self.rope_delta = 0

    # ---------------------------------------------------------------- helpers
    def _rebind_local_states(self) -> None:
        prefill_outputs = set(self.prefill_outputs)
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            current = buffers[active]
            free = [i for i in range(len(buffers)) if i != active]
            output = name.replace("past_conv_cache_", "conv_cache_out_").replace(
                "past_recurrent_state_", "recurrent_state_out_"
            )
            self.prefill_model.set_dev_input(name, current)
            if output in prefill_outputs:
                prefill_next = free[0]
                self._prefill_local_state_next[name] = prefill_next
                self.prefill_model.set_dev_output(output, buffers[prefill_next])
            self.decode_model.set_dev_input(name, current)
            candidate_bindings: dict[str, int] = {}
            for candidate, buffer_index in zip(
                self._decode_state_candidates(name), free
            ):
                self.decode_model.set_dev_output(candidate, buffers[buffer_index])
                candidate_bindings[candidate] = buffer_index
            self._decode_local_state_outputs[name] = candidate_bindings

    def _commit_prefill_local_states(self) -> None:
        for name in self._prefill_local_state_next:
            self._local_state_active[name] = self._prefill_local_state_next[name]
        self._rebind_local_states()

    def _set_run_get(
        self,
        model: Any,
        role: str,
        values: dict[str, Any],
        outputs: tuple[str, ...],
        business_scope: str | None = None,
    ) -> tuple[np.ndarray, ...]:
        if values:
            with timed(self.perf, f"llm_dflash.{role}.set_input"):
                tcim.set_host_inputs(model, values)
        with self.perf.scope(business_scope or f"llm_dflash.{role}"):
            with timed(self.perf, f"llm_dflash.{role}.run"):
                tcim.run_model(model)
        result = []
        with timed(self.perf, f"llm_dflash.{role}.get_output"):
            for name in outputs:
                result.append(tcim.get_output(model, name))
        return tuple(result)

    # ----------------------------------------------------------------- prefill
    def prefill(
        self, embeddings: np.ndarray, input_length: int, *, feed_draft_context: bool = True
    ) -> np.ndarray:
        embeddings = np.asarray(embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.ndim != 3 or embeddings.shape[1] != input_length:
            raise ValueError("Prefill input_length does not match the embedding sequence")
        if embeddings.shape[2] != self.embedding_size:
            raise ValueError("Prefill embedding width does not match the graph")
        if self.session_state.context_length + input_length > self.context_max_length:
            raise ValueError("input exceeds model context length")
        self._begin_execution()
        last_logits = None
        draft_past = 0
        try:
            for start in range(0, input_length, self.prefill_length):
                current = min(self.prefill_length, input_length - start)
                chunk = np.zeros(
                    (1, self.prefill_length, self.embedding_size), dtype=embeddings.dtype
                )
                chunk[:, :current] = embeddings[:, start : start + current]
                values = {
                    self.prefill_embedding: chunk,
                    self.prefill_valid: np.array(
                        [self.context_length + start], dtype=np.int32
                    ),
                    self.prefill_current: np.array([current], dtype=np.int32),
                    self.prefill_mask: np.concatenate(
                        (
                            np.ones((1, current), np.float16),
                            np.zeros((1, self.prefill_length - current), np.float16),
                        ),
                        axis=1,
                    ),
                    **_positions(
                        self.prefill_positions,
                        self.context_length + start,
                        self.prefill_length,
                        self.rope_delta,
                    ),
                }
                logits, target_hidden = self._set_run_get(
                    self.prefill_model,
                    "prefill",
                    values,
                    (self.prefill_logits, self.prefill_target_hidden),
                    _PREFILL_SCOPE,
                )
                self._commit_prefill_local_states()
                last_logits = logits
                if feed_draft_context:
                    self._append_draft_context(
                        self.draft_context_model,
                        self.draft_ctx_hidden,
                        self.draft_ctx_past,
                        self.draft_ctx_current,
                        np.asarray(target_hidden, dtype=np.float16),
                        draft_past,
                        current,
                    )
                    draft_past += current
            if last_logits is None:
                raise ValueError("empty prompt is not supported")
            self.session_state.context_length += input_length
            self.draft_context_length = draft_past
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        return np.asarray(last_logits)

    # --------------------------------------------------------------- draft ctx
    def _append_draft_context(
        self,
        model: Any,
        hidden_name: str,
        past_name: str,
        current_name: str,
        target_hidden: np.ndarray,
        past_seq_len: int,
        valid_len: int,
    ) -> None:
        hidden = np.asarray(target_hidden)
        if hidden.ndim == 2:
            hidden = hidden[None, ...]
        values = {
            hidden_name: np.ascontiguousarray(hidden, dtype=np.float16),
            past_name: np.array([past_seq_len], dtype=np.int32),
            current_name: np.array([valid_len], dtype=np.int32),
        }
        with timed(self.perf, "llm_dflash.draft_context.set_input"):
            tcim.set_host_inputs(model, values)
        with self.perf.scope(_DRAFT_CONTEXT_SCOPE):
            with timed(self.perf, "llm_dflash.draft_context.run"):
                tcim.run_model(model)
        self._commit_draft_caches()

    # ------------------------------------------------------------------- draft
    def _prepare_draft_kv_window(self, valid_kv_len: int) -> int:
        history_len = min(valid_kv_len, self.sliding_window)
        if history_len <= 0:
            return 0
        for source, scratch in self._draft_kv_window_pairs:
            source_shape = tcim.tensor_shape(source)
            scratch_shape = tcim.tensor_shape(scratch)
            stored_len = min(valid_kv_len, int(source_shape[2]))
            if stored_len < history_len:
                raise ValueError(
                    f"context KV holds {stored_len} tokens, need {history_len}"
                )
            if int(scratch_shape[2]) < history_len + self.block_size:
                raise ValueError(
                    f"draft scratch seq {scratch_shape[2]} cannot hold "
                    f"window {history_len} plus block {self.block_size}"
                )
            if self.ndevice == 1:
                shape = list(source_shape)
                shape[2] = history_len
                tcim.copy_tensor_roi(
                    source,
                    scratch,
                    source_start=(0, 0, stored_len - history_len, 0),
                    destination_start=(0, 0, 0, 0),
                    shape=tuple(shape),
                )
            else:
                tcim.copy_window_via_host(
                    source, scratch, stored_len - history_len, history_len
                )
        return history_len

    def draft_decode(
        self, anchor: int, past_seq_len: int, noise_embedding: np.ndarray
    ) -> _DraftResult:
        self._require_valid_session()
        history_len = past_seq_len
        if self.draft_candidate_ids is not None:
            history_len = self._prepare_draft_kv_window(past_seq_len)
        values = {
            self.draft_anchor: np.array([anchor], dtype=np.int32),
            self.draft_past: np.array([past_seq_len], dtype=np.int32),
            self.draft_current: np.array([self.block_size], dtype=np.int32),
            self.draft_noise: np.ascontiguousarray(noise_embedding, dtype=np.float16),
        }
        if self.draft_attn_mask in self.draft_decode_inputs:
            values[self.draft_attn_mask] = self._draft_attn_mask(history_len)
        if self.draft_cache_position is not None:
            values[self.draft_cache_position] = np.array([history_len], dtype=np.int32)
        with timed(self.perf, "llm_dflash.draft_decode.set_input"):
            tcim.set_host_inputs(self.draft_decode_model, values)
        with self.perf.scope(_DRAFT_SCOPE):
            with timed(self.perf, "llm_dflash.draft_decode.run"):
                tcim.run_model(self.draft_decode_model)
        with timed(self.perf, "llm_dflash.draft_decode.get_output"):
            candidate_ids = tcim.get_output(self.draft_decode_model, self.draft_candidate_ids)
            first_scores = tcim.get_output(self.draft_decode_model, self.draft_first_scores)
            transition_scores = tcim.get_output(
                self.draft_decode_model, self.draft_transition_scores
            )
        return _DraftResult(
            np.asarray(candidate_ids), np.asarray(first_scores), np.asarray(transition_scores)
        )

    def _draft_attn_mask(self, history_len: int) -> np.ndarray:
        cache_len = self.draft_cache_length
        fill = np.float16(-65504.0)
        mask = np.full((self.block_size, cache_len), fill, dtype=np.float16)
        visible = min(cache_len, history_len + self.block_size)
        mask[:, :visible] = np.float16(0.0)
        return mask[None, ...]

    # ------------------------------------------------------------------ verify
    def verify(
        self,
        anchor: int,
        draft: tuple[int, ...],
        past_seq_len: int,
        block_embeddings: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        current = len(draft) + 1
        block = np.ascontiguousarray(block_embeddings, dtype=np.float16)
        if block.ndim == 2:
            block = block[None, ...]
        values = {
            self.decode_embedding: block,
            self.decode_valid: np.array([past_seq_len], dtype=np.int32),
            self.decode_current: np.array([current], dtype=np.int32),
            self.decode_mask: np.concatenate(
                (
                    np.ones((1, current), np.float16),
                    np.zeros((1, self.block_size - current), np.float16),
                ),
                axis=1,
            ),
            **_positions(
                self.decode_positions, past_seq_len, self.block_size, self.rope_delta
            ),
        }
        self._begin_execution()
        try:
            logits, target_hidden = self._set_run_get(
                self.decode_model,
                "decode",
                values,
                (self.decode_logits, self.decode_target_hidden),
                _VERIFY_SCOPE,
            )
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        return np.asarray(logits), np.asarray(target_hidden)

    def rollback_linear_cache(self, accepted_steps: int) -> None:
        if accepted_steps <= 0:
            return
        step = max(accepted_steps - 1, 0)
        for input_name in self._local_state_buffers:
            candidates = self._decode_state_candidates(input_name)
            selected = candidates[min(step, len(candidates) - 1)]
            self._local_state_active[input_name] = self._decode_local_state_outputs[
                input_name
            ][selected]
        self._rebind_local_states()

    def commit_draft_context(
        self, target_hidden: np.ndarray, past_seq_len: int, emitted: int
    ) -> None:
        hidden = np.asarray(target_hidden)
        if hidden.ndim == 2:
            hidden = hidden[None, ...]
        flat = hidden.reshape(-1)
        hdim = int(hidden.shape[2])
        start = emitted * hdim
        if start < flat.size:
            flat[start:] = 0.0
        self._append_draft_context(
            self.draft_context_decode_model,
            self.draft_ctx_decode_hidden,
            self.draft_ctx_decode_past,
            self.draft_ctx_decode_current,
            hidden,
            past_seq_len,
            emitted,
        )
        self.draft_context_length += emitted

    def advance(self, accepted_steps: int) -> None:
        self._require_valid_session()
        self.session_state.context_length += accepted_steps

    # ------------------------------------------------------------- process side
    def build_noise_embedding(self, anchor: int) -> np.ndarray:
        ids = np.full((self.block_size,), self.noise_token_id, dtype=np.int64)
        ids[0] = anchor
        return self.process.embed_tokens(ids)

    def build_verify_block(self, anchor: int, draft: tuple[int, ...]) -> np.ndarray:
        ids = [int(anchor)] + [int(t) for t in draft]
        if len(ids) < self.block_size:
            ids += [self.noise_token_id] * (self.block_size - len(ids))
        return self.process.embed_tokens(np.asarray(ids[: self.block_size], dtype=np.int64))

    def sample_prefill_token(
        self, logits: np.ndarray, input_length: int, sampling: Any = None
    ) -> int:
        rows = np.asarray(logits).reshape(-1, logits.shape[-1])
        rows = rows.astype(np.float32, copy=False)
        row_index = (int(input_length) - 1) % int(self.prefill_length)
        if row_index >= rows.shape[0]:
            row_index = rows.shape[0] - 1
        row = rows[row_index]
        if sampling is None:
            return int(np.argmax(row))
        return int(sampling(row))

    @staticmethod
    def _candidate_distribution(
        scores: np.ndarray, temperature: float = 1.0
    ) -> np.ndarray:
        values = np.array(scores, dtype=np.float32, copy=True).reshape(-1)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.full(values.shape, 1.0 / values.size, dtype=np.float32)
        shift = float(finite.max())
        temp = max(float(temperature), 1e-6) if temperature <= 0.0 else float(temperature)
        probs = np.exp((values - shift) / temp)
        probs[~np.isfinite(values)] = 0.0
        total = float(probs.sum())
        if total <= 0.0:
            probs[:] = 1.0 / probs.size
        else:
            probs /= total
        return probs

    @staticmethod
    def _vocab_proposal(
        candidate_ids: np.ndarray, distribution: np.ndarray, vocab_size: int
    ) -> np.ndarray:
        proposal = np.zeros(int(vocab_size), dtype=np.float32)
        for token, prob in zip(candidate_ids, distribution):
            token_id = int(token)
            if 0 <= token_id < proposal.size:
                proposal[token_id] += float(prob)
        total = float(proposal.sum())
        if total > 0.0:
            proposal /= total
        return proposal

    @staticmethod
    def _target_distribution(
        logits: np.ndarray, temperature: float = 1.0
    ) -> np.ndarray:
        values = np.array(logits, dtype=np.float32, copy=True).reshape(-1)
        values = values / float(temperature)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.zeros(values.shape, dtype=np.float32)
        values -= float(finite.max())
        probs = np.exp(values)
        probs[~np.isfinite(values)] = 0.0
        total = float(probs.sum())
        if total > 0.0:
            probs /= total
        return probs

    def select_draft(
        self,
        result: _DraftResult,
        *,
        rng: np.random.Generator | None = None,
        draft_sample_method: str = "greedy",
        temperature: float = 1.0,
    ) -> tuple[tuple[int, ...], tuple[np.ndarray, ...] | None]:
        raw_candidates = np.asarray(result.candidate_ids).reshape(-1)
        first = np.asarray(result.first_scores).reshape(-1).astype(np.float32)
        transitions = np.asarray(result.transition_scores).reshape(-1).astype(np.float32)
        num_candidates = int(first.size)
        if num_candidates <= 0:
            raise ValueError("DFlash2 selector_first_scores is empty")
        num_transitions = int(transitions.size // (num_candidates * num_candidates))
        if draft_sample_method == "probabilistic":
            return self._sample_draft(
                raw_candidates,
                first,
                transitions,
                num_candidates,
                num_transitions,
                rng=rng,
                temperature=temperature,
            )
        return (
            self._greedy_draft(
                raw_candidates, first, transitions, num_candidates, num_transitions
            ),
            None,
        )

    def _greedy_draft(
        self,
        raw_candidates: np.ndarray,
        first: np.ndarray,
        transitions: np.ndarray,
        num_candidates: int,
        num_transitions: int,
    ) -> tuple[int, ...]:
        selected = int(np.argmax(first))
        tokens = [
            int(raw_candidates[selected]) if selected < raw_candidates.size else 0
        ]
        for step in range(num_transitions):
            if len(tokens) >= self.num_draft_tokens:
                break
            base = step * num_candidates * num_candidates + selected * num_candidates
            row = transitions[base : base + num_candidates]
            selected = int(np.argmax(row))
            idx = (step + 1) * num_candidates + selected
            tokens.append(int(raw_candidates[idx]) if idx < raw_candidates.size else 0)
        while len(tokens) < self.num_draft_tokens:
            tokens.append(0)
        return tuple(tokens[: self.num_draft_tokens])

    def _sample_draft(
        self,
        raw_candidates: np.ndarray,
        first: np.ndarray,
        transitions: np.ndarray,
        num_candidates: int,
        num_transitions: int,
        *,
        rng: np.random.Generator | None,
        temperature: float,
    ) -> tuple[tuple[int, ...], tuple[np.ndarray, ...]]:
        generator = rng if rng is not None else np.random.default_rng()
        candidates = raw_candidates.reshape(-1, num_candidates)
        vocab_size = int(self.process.embedding_weight.shape[0])
        first_distribution = self._candidate_distribution(first, temperature)
        selected = int(generator.choice(num_candidates, p=first_distribution))
        tokens = [int(candidates[0, selected])]
        distributions = [
            self._vocab_proposal(candidates[0], first_distribution, vocab_size)
        ]
        for step in range(num_transitions):
            if len(tokens) >= self.num_draft_tokens:
                break
            base = step * num_candidates * num_candidates + selected * num_candidates
            row = transitions[base : base + num_candidates]
            distribution = self._candidate_distribution(row, temperature)
            selected = int(generator.choice(num_candidates, p=distribution))
            step_candidates = candidates[min(step + 1, candidates.shape[0] - 1)]
            distributions.append(
                self._vocab_proposal(step_candidates, distribution, vocab_size)
            )
            tokens.append(int(step_candidates[selected]))
        return tuple(tokens[: self.num_draft_tokens]), tuple(
            distributions[: self.num_draft_tokens]
        )

    def verify_speculative(
        self,
        logits: np.ndarray,
        draft: tuple[int, ...],
        *,
        proposal: tuple[np.ndarray, ...] | None = None,
        rng: np.random.Generator | None = None,
        temperature: float = 1.0,
    ) -> tuple[int, int]:
        rows = np.asarray(logits).reshape(self.block_size, -1)
        rows = rows.astype(np.float32, copy=False)
        if not proposal:
            accepted = 0
            for index, token in enumerate(draft):
                if int(np.argmax(rows[index])) != token:
                    break
                accepted += 1
            return accepted, int(np.argmax(rows[accepted]))
        generator = rng if rng is not None else np.random.default_rng()
        accepted = 0
        for index, token in enumerate(draft):
            target = self._target_distribution(rows[index], temperature=temperature)
            proposed = proposal[index]
            if proposed.shape != target.shape:
                raise ValueError("draft proposal and target distribution shapes differ")
            proposed_prob = float(proposed[token]) if token < proposed.size else 0.0
            target_prob = float(target[token]) if token < target.size else 0.0
            if proposed_prob <= 0.0 or generator.random() > min(
                1.0, target_prob / proposed_prob
            ):
                residual = np.maximum(target - proposed, 0.0)
                total = float(residual.sum())
                if total <= 0.0:
                    residual = target
                    total = float(residual.sum())
                residual /= total
                return accepted, int(generator.choice(residual.size, p=residual))
            accepted += 1
        bonus = self._target_distribution(rows[accepted], temperature=temperature)
        return accepted, int(generator.choice(bonus.size, p=bonus))

    # --------------------------------------------------------------- generate
    def _speculate(
        self,
        current: int,
        past_seq_len: int,
        rng: np.random.Generator | None,
        draft_sample_method: str,
        temperature: float,
        state: _GenState,
    ) -> tuple[list[int], int, bool]:
        draft_result = self.draft_decode(
            current, past_seq_len, self.build_noise_embedding(current)
        )
        draft, proposal = self.select_draft(
            draft_result,
            rng=rng,
            draft_sample_method=draft_sample_method,
            temperature=temperature,
        )
        logits, target_hidden = self.verify(
            current, draft, past_seq_len, self.build_verify_block(current, draft)
        )
        accepted, next_token = self.verify_speculative(
            logits,
            draft,
            proposal=proposal,
            rng=rng,
            temperature=temperature,
        )
        accepted_tokens = list(draft[:accepted])
        accepted_eos = next(
            (
                index
                for index, token in enumerate(accepted_tokens)
                if token in self.process.stop_token_ids
            ),
            None,
        )
        emit_bonus = accepted_eos is None
        if not emit_bonus:
            accepted_tokens = accepted_tokens[: accepted_eos + 1]
        emitted = len(accepted_tokens) + int(emit_bonus)
        self.rollback_linear_cache(emitted)
        self.commit_draft_context(target_hidden, past_seq_len, emitted)
        self.advance(emitted)
        self._record_round(state, draft, accepted_tokens, emitted, past_seq_len)
        return accepted_tokens, next_token, emit_bonus

    @staticmethod
    def _record_round(
        state: _GenState,
        draft: tuple[int, ...],
        accepted_tokens: list[int],
        emitted: int,
        past_seq_len: int,
    ) -> None:
        state.dflash_rounds += 1
        state.proposed_tokens += len(draft)
        state.accepted_tokens += emitted
        state.accepted_draft_tokens += len(accepted_tokens)
        if past_seq_len < 2000:
            return
        state.tail_rounds += 1
        state.tail_proposed_tokens += len(draft)
        state.tail_accepted_draft_tokens += len(accepted_tokens)
        if past_seq_len < 2320:
            state.mid_rounds += 1
            state.mid_proposed_tokens += len(draft)
            state.mid_accepted_draft_tokens += len(accepted_tokens)
            return
        state.over_rounds += 1
        state.over_proposed_tokens += len(draft)
        state.over_accepted_draft_tokens += len(accepted_tokens)

    def _emit_text(
        self, state: _GenState, *, final: bool = False
    ) -> Iterator[OutputChunk]:
        delta = self.process.decode_text(
            tuple(state.generated_ids), state.emitted_text, final=final
        )
        if not delta:
            return
        self.perf.end(_E2E_SCOPE)
        state.emitted_text += delta
        yield OutputChunk(
            text_delta=delta, token_ids=tuple(state.generated_ids[-1:])
        )
        self.perf.start(_E2E_SCOPE)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int | None = 256,
        images: Any = None,
    ) -> Iterator[OutputChunk]:
        if images and not self.vision_gears:
            raise ValueError("no DFlash2 vision models are loaded")
        self.perf.reset(preserve_prefixes=("llm_dflash.load",))
        self.clear_session()
        self.perf.start(_E2E_SCOPE)
        self.perf.start(_TTFT_SCOPE)
        ttft_open = True
        completed = False
        state = _GenState()
        try:
            prepared = self.process.prepare(
                prompt, system_prompt=system_prompt, images=images
            )
            token_ids = prepared.input_ids.reshape(-1)
            embeddings = prepared.embeddings
            if prepared.uses_vision:
                num_images = (
                    len(images)
                    if not isinstance(images, (str, bytes, Path))
                    else 1
                )
                self.perf.set_metrics("llm_dflash", num_images=num_images)
                vision_embeddings = self.run_vision(
                    prepared.vision_values, prepared.image_grid_thw
                )
                embeddings = _vision.merge_vision_embeddings(
                    prepared.input_ids,
                    prepared.embeddings,
                    vision_embeddings,
                    self.process.image_token_id,
                )
                _, rope_delta = _vision.build_vision_positions(
                    prepared.input_ids,
                    prepared.image_grid_thw,
                    prepared.attention_mask,
                    self.process.image_token_id,
                )
                self.rope_delta = rope_delta
            logits = self.prefill(
                embeddings, int(token_ids.size), feed_draft_context=True
            )
            current = self.sample_prefill_token(logits, int(token_ids.size))
            self.perf.end(_TTFT_SCOPE)
            ttft_open = False

            state.input_tokens = int(token_ids.size)
            state.generated_ids.append(current)
            for chunk in self._emit_text(state):
                yield chunk
            if current in self.process.stop_token_ids:
                for chunk in self._finalize(state):
                    yield chunk
                completed = True
                return

            past_seq_len = self.context_length
            if max_new_tokens is None:
                max_new_tokens = max(
                    0, self.context_max_length - self.context_length
                )
            rng = getattr(self, "sampling_rng", None)
            draft_sample_method = str(
                getattr(self, "draft_sample_method", "greedy") or "greedy"
            )
            temperature = float(getattr(self, "sampling_temperature", 1.0))

            while True:
                if self.context_length >= self.context_max_length:
                    break
                if len(state.generated_ids) >= max_new_tokens:
                    break
                remaining_context = self.context_max_length - self.context_length
                remaining_tokens = max_new_tokens - len(state.generated_ids)
                if min(remaining_context, remaining_tokens) < self.block_size:
                    break
                accepted_tokens, next_token, emit_bonus = self._speculate(
                    current, past_seq_len, rng, draft_sample_method, temperature, state
                )
                for draft_token in accepted_tokens:
                    state.generated_ids.append(draft_token)
                    for chunk in self._emit_text(state):
                        yield chunk
                    if draft_token in self.process.stop_token_ids:
                        for chunk in self._finalize(state):
                            yield chunk
                        completed = True
                        return
                if emit_bonus:
                    state.generated_ids.append(next_token)
                    for chunk in self._emit_text(state):
                        yield chunk
                    if next_token in self.process.stop_token_ids:
                        for chunk in self._finalize(state):
                            yield chunk
                        completed = True
                        return
                    current = next_token
                past_seq_len = self.context_length
                if len(state.generated_ids) >= max_new_tokens:
                    break
            for chunk in self._finalize(state):
                yield chunk
            completed = True
        finally:
            if ttft_open:
                self.perf.end(_TTFT_SCOPE)
            self.perf.end(_E2E_SCOPE)
            if not completed:
                self._mark_invalid()

    def _finalize(self, state: _GenState) -> Iterator[OutputChunk]:
        for chunk in self._emit_text(state, final=True):
            yield chunk
        self.perf.set_metrics(
            "llm_dflash",
            input_tokens=int(state.input_tokens),
            output_tokens=len(state.generated_ids),
            decode_tokens=max(0, len(state.generated_ids) - 1),
            draft_tokens=state.proposed_tokens,
            accepted_draft_tokens=state.accepted_draft_tokens,
            speculative_rounds=state.dflash_rounds,
            verify_tokens=state.dflash_rounds * self.verify_length,
        )
        self._last_state = state

    def stats(self) -> dict[str, float | int]:
        state = getattr(self, "_last_state", None)
        if state is None or state.dflash_rounds == 0:
            return {
                "rounds": 0,
                "proposed_tokens": 0,
                "accepted_draft_tokens": 0,
                "acceptance_rate": 0.0,
                "accepted_per_round": 0.0,
                "emitted_per_round": 0.0,
            }
        return {
            "rounds": state.dflash_rounds,
            "proposed_tokens": state.proposed_tokens,
            "accepted_draft_tokens": state.accepted_draft_tokens,
            "acceptance_rate": (
                100.0 * state.accepted_draft_tokens / state.proposed_tokens
                if state.proposed_tokens > 0
                else 0.0
            ),
            "accepted_per_round": state.accepted_draft_tokens / state.dflash_rounds,
            "emitted_per_round": state.accepted_tokens / state.dflash_rounds,
        }


def from_model_dir(
    model_dir: str | Path,
    *,
    model_name: str | None = None,
    model_size: str | None = None,
    ndevice: int | None = None,
    num_draft_tokens: int = 7,
    verify_length: int = 8,
    noise_token_id: int = 248070,
    sliding_window: int = 2048,
    device_id: int = 0,
    prefill_path: str | Path | None = None,
    decode_path: str | Path | None = None,
    draft_context_path: str | Path | None = None,
    draft_context_decode_path: str | Path | None = None,
    draft_decode_path: str | Path | None = None,
    embedding_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    perf: Perf | None = None,
    **_: Any,
) -> QwenDflashEngine:
    """Resolve a model artifact dir into a QwenDflashEngine."""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"model dir not found: {root}")
    prefix = f"{model_name}-{model_size}" if model_name and model_size else ""

    def _resolve(role: str) -> Path:
        candidates = sorted(
            p for p in root.rglob(f"{prefix}_{role}.hm*") if p.is_file()
        )
        if not candidates:
            candidates = sorted(p for p in root.rglob(f"*_{role}.hm*") if p.is_file())
        if len(candidates) != 1:
            raise ValueError(
                f"cannot resolve DFlash2 role {role!r} under {root}: {candidates}"
            )
        return candidates[0]

    def _resolve_or(value: str | Path | None, role: str) -> Path:
        return Path(value) if value else _resolve(role)

    if ndevice is None:
        ndevice = 1
        for role in (
            "prefill",
            "decode",
            "dflash_draft_context",
            "dflash_draft_context_decode",
            "dflash_draft_decode",
        ):
            if (root / f"{prefix}_{role}.hmms").is_file() or any(
                root.rglob(f"*_{role}.hmms")
            ):
                ndevice = 2
                break

    return QwenDflashEngine(
        _resolve_or(prefill_path, "prefill"),
        _resolve_or(decode_path, "decode"),
        _resolve_or(draft_context_path, "dflash_draft_context"),
        _resolve_or(draft_context_decode_path, "dflash_draft_context_decode"),
        _resolve_or(draft_decode_path, "dflash_draft_decode"),
        embedding_path or root / "hmquant" / "quant_embedding.pt",
        tokenizer_path or root / "hmquant" / "hf_config",
        ndevice=ndevice,
        num_draft_tokens=num_draft_tokens,
        verify_length=verify_length,
        noise_token_id=noise_token_id,
        sliding_window=sliding_window,
        device_id=device_id,
        vision_paths=_vision.resolve_vision_graphs(
            root, (".hmm", ".hmms") if ndevice and ndevice > 1 else (".hmm",)
        ),
        perf=perf,
    )


__all__ = ["QwenDflashEngine", "from_model_dir", "InvalidSessionError"]
