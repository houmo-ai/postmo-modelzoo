# Copyright (c) 2026 HOUMO AI
#
# File: qwen_dflash_module.py
# Description:
#   Qwen3.8-27B DFlash2 Runtime graphs, caches, and execution.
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

"""Qwen3.8-27B DFlash2 Runtime Module using the PostMo Backend contract."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from postmo_engine.backend import PostMoBackend
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    ModuleSessionState,
    PostMoModule,
    PrefillInputs,
    UnsupportedFeatureError,
)
from postmo_engine.perf import PerfTracker

from qwen_dflash_types import DflashDraftResult, DflashPrefillResult, DflashVerifyResult
from qwen_module import _build_vision_inputs

_PREFILL_SCOPE = "llm_dflash.prefill"


def _pick(names: tuple[str, ...], *keywords: str) -> str:
    for name in names:
        if any(keyword in name for keyword in keywords):
            return name
    raise ValueError(f"missing Runtime tensor matching {keywords!r}")


class QwenDflashModule(PostMoModule):
    """Own DFlash2 target + draft graphs, caches, and committed context."""

    def __init__(
        self,
        backend: PostMoBackend,
        prefill_path,
        decode_path,
        draft_context_path,
        draft_context_decode_path,
        draft_decode_path,
        *,
        ndevice: int = 1,
        num_draft_tokens: int = 7,
        verify_length: int = 8,
        noise_token_id: int = 248070,
        sliding_window: int = 2048,
        perf: PerfTracker | None = None,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
    ) -> None:
        self.backend = backend
        self.perf = perf if perf is not None else backend.perf
        if ndevice != 1:
            raise ValueError("DFlash2 only supports ndevice=1")
        self.num_draft_tokens = int(num_draft_tokens)
        self.verify_length = int(verify_length)
        if self.num_draft_tokens < 1 or self.num_draft_tokens > self.verify_length:
            raise ValueError(
                f"num_draft_tokens must be in [1, verify_length={self.verify_length}], got {self.num_draft_tokens}"
            )
        self.noise_token_id = int(noise_token_id)
        self.sliding_window = int(sliding_window)
        self.vision_models: dict[int, Any] = {}
        self.vision_gears: tuple[int, ...] = ()
        self.vision_patch_capacities: dict[int, int] = {}
        self.vision_patch_dim = 0
        self.vision_min_pixels = int(vision_min_pixels)
        self.num_position_embeddings = int(num_position_embeddings)
        self.visual_rope_cache_length = int(visual_rope_cache_length)
        self.patch_size = int(patch_size)
        manager = backend.create_weight_manager(0)
        backend.prepare_model_group(
            manager,
            model_paths=(
                prefill_path,
                decode_path,
                draft_context_path,
                draft_context_decode_path,
                draft_decode_path,
            ),
        )

        self.prefill_model = backend.load_model(
            prefill_path, model_category="llm_dflash", model_role="prefill",
            weight_manager=manager,
        )
        self.decode_model = backend.load_model(
            decode_path, model_category="llm_dflash", model_role="decode",
            weight_manager=manager,
            dummy_inputs=tuple(
                name for name in backend.input_names(self.prefill_model)
                if "model_layers" in name
            ),
        )
        self.draft_context_model = backend.load_model(
            draft_context_path, model_category="llm_dflash", model_role="draft_context",
            weight_manager=manager,
        )
        self.draft_context_decode_model = backend.load_model(
            draft_context_decode_path, model_category="llm_dflash",
            model_role="draft_context_decode", weight_manager=manager,
        )
        self.draft_decode_model = backend.load_model(
            draft_decode_path, model_category="llm_dflash", model_role="draft_decode",
            weight_manager=manager,
        )
        self._describe_graphs()
        self._bind_caches()
        self._load_vision_models(vision_paths, ndevice)
        # Do NOT reset _context_max_length here: _describe_graphs() already
        # derived the capacity (prefill KV cache seq length). Resetting it to 0
        # would break the prefill context-bound check. The per-session *length*
        # state is cleared by clear_session() below via session_state.
        self.draft_context_length = 0
        self.rope_delta = 0
        self.session_state = ModuleSessionState()
        self.clear_session()

    @property
    def context_length(self) -> int:
        """Return the number of successfully committed logical tokens."""
        return self.session_state.context_length

    @property
    def context_max_length(self) -> int:
        """Return the model context capacity."""
        return self._context_max_length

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

    def run_vision(self, pixel_values: Any, image_grid_thw: Any) -> np.ndarray:
        if not self.vision_models:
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
            gear = next((item for item in self.vision_gears if valid_tokens <= item), None)
            if gear is None:
                raise ValueError(
                    f"image needs {valid_tokens} tokens, loaded gears are {self.vision_gears}"
                )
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
            with self.perf.scope("llm_dflash.vision"):
                self.backend.run(model)
            output = self.backend.get_output(model, self.backend.output_names(model)[0])
            output = np.asarray(output)
            outputs.append(output.reshape(-1, output.shape[-1])[:valid_tokens])
        return np.concatenate(outputs, axis=0)

    def _describe_graphs(self) -> None:
        b = self.backend
        self.prefill_inputs = b.input_names(self.prefill_model)
        self.prefill_outputs = b.output_names(self.prefill_model)
        self.decode_inputs = b.input_names(self.decode_model)
        self.decode_outputs = b.output_names(self.decode_model)
        self.draft_ctx_inputs = b.input_names(self.draft_context_model)
        self.draft_ctx_decode_inputs = b.input_names(self.draft_context_decode_model)
        self.draft_decode_inputs = b.input_names(self.draft_decode_model)
        self.draft_decode_outputs = b.output_names(self.draft_decode_model)

        self.prefill_embedding = _pick(self.prefill_inputs, "input_1", "embedding")
        self.prefill_length = int(b.input_info(self.prefill_model, self.prefill_embedding).shape[1])
        self.embedding_size = int(b.input_info(self.prefill_model, self.prefill_embedding).shape[-1])
        self.decode_embedding = _pick(self.decode_inputs, "input_1", "embedding")
        self.block_size = int(b.input_info(self.decode_model, self.decode_embedding).shape[1])

        self.prefill_positions = tuple(n for n in self.prefill_inputs if "position" in n)
        self.decode_positions = tuple(n for n in self.decode_inputs if "position" in n)
        self.prefill_mask = _pick(self.prefill_inputs, "linear_attn_mask", "attention_mask")
        self.decode_mask = _pick(self.decode_inputs, "linear_attn_mask", "attention_mask")
        self.prefill_valid = _pick(self.prefill_inputs, "valid_length", "past_seq")
        self.prefill_current = _pick(self.prefill_inputs, "current_length", "current_input")
        self.decode_valid = _pick(self.decode_inputs, "valid_length", "past_seq")
        self.decode_current = _pick(self.decode_inputs, "current_length", "current_input")

        self.prefill_logits = _pick(self.prefill_outputs, "logits")
        self.prefill_target_hidden = _pick(self.prefill_outputs, "target_hidden")
        self.decode_logits = _pick(self.decode_outputs, "logits")
        self.decode_target_hidden = _pick(self.decode_outputs, "target_hidden")

        self.draft_ctx_hidden = _pick(self.draft_ctx_inputs, "target_hidden")
        self.draft_ctx_past = _pick(self.draft_ctx_inputs, "past_seq_length", "past_seq", "valid_length")
        self.draft_ctx_current = _pick(self.draft_ctx_inputs, "current_input_length", "current_length", "current_input")
        self.draft_ctx_decode_hidden = _pick(self.draft_ctx_decode_inputs, "target_hidden")
        self.draft_ctx_decode_past = _pick(self.draft_ctx_decode_inputs, "past_seq_length", "past_seq", "valid_length")
        self.draft_ctx_decode_current = _pick(self.draft_ctx_decode_inputs, "current_input_length", "current_length", "current_input")

        self.draft_noise = _pick(self.draft_decode_inputs, "noise_embedding")
        self.draft_anchor = _pick(self.draft_decode_inputs, "anchor_token_id")
        self.draft_past = _pick(self.draft_decode_inputs, "past_seq_length", "past_seq", "valid_length")
        self.draft_current = _pick(self.draft_decode_inputs, "current_input_length", "current_length", "current_input")
        self.draft_attn_mask = _pick(self.draft_decode_inputs, "attn_mask", "query_kv_range_abs")
        self.draft_candidate_ids = _pick(self.draft_decode_outputs, "candidate_ids")
        self.draft_first_scores = _pick(self.draft_decode_outputs, "selector_first_scores")
        self.draft_transition_scores = _pick(self.draft_decode_outputs, "selector_transition_scores")

        kv = tuple(name for name in self.prefill_inputs if "model_layers" in name)
        self._context_max_length = int(b.input_info(self.prefill_model, kv[0]).shape[2])

        self.draft_key_inputs = tuple(name for name in self.draft_ctx_inputs if "past_key_cache" in name)
        self.draft_value_inputs = tuple(name for name in self.draft_ctx_inputs if "past_value_cache" in name)
        self.draft_key_outputs = tuple(
            name for name in b.output_names(self.draft_context_model) if "present_key_cache" in name
        )
        self.draft_value_outputs = tuple(
            name for name in b.output_names(self.draft_context_model) if "present_value_cache" in name
        )

        # Per-step local-state snapshots exposed by the target decode graph.
        self.decode_step_conv = {}
        self.decode_step_recurrent = {}
        for name in self.decode_inputs:
            if "past_conv_cache_" in name:
                prefix = name.replace("past_conv_cache_", "conv_cache_out_")
                self.decode_step_conv[name] = tuple(
                    out for out in self.decode_outputs
                    if out == prefix or out.startswith(f"{prefix}_")
                )
            elif "past_recurrent_state_" in name:
                prefix = name.replace("past_recurrent_state_", "recurrent_state_out_")
                self.decode_step_recurrent[name] = tuple(
                    out for out in self.decode_outputs
                    if out == prefix or out.startswith(f"{prefix}_")
                )

    def _bind_caches(self) -> None:
        # Target Prefill/Decode share the full KV/conv/recurrent caches.
        for name in tuple(name for name in self.prefill_inputs if "model_layers" in name):
            self.backend.bind_device_input(
                self.decode_model, name, self.backend.get_device_input(self.prefill_model, name)
            )
        decode_inputs = set(self.decode_inputs)
        prefill_outputs = set(self.prefill_outputs)
        for name in self.prefill_inputs:
            if "conv_cache" not in name and "recurrent_state" not in name:
                continue
            output = name.replace("past_conv_cache_", "conv_cache_out_").replace(
                "past_recurrent_state_", "recurrent_state_out_"
            )
            tensor = self.backend.get_device_input(self.prefill_model, name)
            if output in prefill_outputs:
                self.backend.bind_device_output(self.prefill_model, output, tensor)
            if name in decode_inputs:
                self.backend.bind_device_input(self.decode_model, name, tensor)

        # Draft private KV cache shared by all three draft graphs.
        for key_name, value_name in zip(self.draft_key_inputs, self.draft_value_inputs):
            key_out = key_name.replace("past_key_cache_", "present_key_cache_")
            value_out = value_name.replace("past_value_cache_", "present_value_cache_")
            self._share_draft_cache(key_name, key_out, self.draft_ctx_decode_inputs, self.draft_decode_inputs)
            self._share_draft_cache(value_name, value_out, self.draft_ctx_decode_inputs, self.draft_decode_inputs)

    def _share_draft_cache(self, cache_name: str, out_name: str, *other_input_sets: tuple[str, ...]) -> None:
        model = self.draft_context_model
        cache = self.backend.get_device_input(model, cache_name)
        self.backend.bind_device_output(model, out_name, cache)
        for model_obj, names in (
            (self.draft_context_decode_model, other_input_sets[0]),
            (self.draft_decode_model, other_input_sets[1]),
        ):
            if cache_name in names:
                self.backend.bind_device_input(model_obj, cache_name, cache)
            if out_name in self.backend.output_names(model_obj):
                self.backend.bind_device_output(model_obj, out_name, cache)

    @staticmethod
    def _positions(names: tuple[str, ...], start: int, length: int,
                   offset: int = 0) -> dict[str, np.ndarray]:
        values = np.arange(start + offset, start + offset + length, dtype=np.int32)
        return {name: values.copy() for name in names}

    def clear_session(self) -> None:
        for model, names in (
            (self.prefill_model, self.prefill_inputs),
            (self.draft_context_model, self.draft_ctx_inputs),
        ):
            for name in names:
                if "cache" in name or "model_layers" in name or "recurrent_state" in name:
                    self.backend.zero_tensor(self.backend.get_device_input(model, name))
        self.session_state = ModuleSessionState()
        self.draft_context_length = 0
        self.rope_delta = 0

    def _run(self, model, values: dict[str, Any], scope: str, outputs: tuple[str, ...]):
        if values:
            self.backend.set_host_inputs(model, values)
        with self.perf.scope(scope):
            self.backend.run(model)
        return tuple(self.backend.get_output(model, name) for name in outputs)

    # ------------------------------------------------------------------ prefill
    def prefill(self, inputs: PrefillInputs, *, feed_draft_context: bool = True) -> DflashPrefillResult:
        if not isinstance(inputs, PrefillInputs):
            raise TypeError("inputs must be PrefillInputs")
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        input_length = int(inputs.input_length)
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
                chunk = np.zeros((1, self.prefill_length, self.embedding_size), dtype=embeddings.dtype)
                chunk[:, :current] = embeddings[:, start : start + current]
                values = {
                    self.prefill_embedding: chunk,
                    self.prefill_valid: np.array([self.context_length + start], dtype=np.int32),
                    self.prefill_current: np.array([current], dtype=np.int32),
                    self.prefill_mask: np.concatenate(
                        (np.ones((1, current), np.float16), np.zeros((1, self.prefill_length - current), np.float16)),
                        axis=1,
                    ),
                    **self._positions(self.prefill_positions, self.context_length + start, self.prefill_length, self.rope_delta),
                }
                logits, target_hidden = self._run(
                    self.prefill_model, values, _PREFILL_SCOPE,
                    (self.prefill_logits, self.prefill_target_hidden),
                )
                last_logits = logits
                if feed_draft_context:
                    self._append_draft_context(
                        self.draft_context_model, self.draft_ctx_hidden,
                        self.draft_ctx_past, self.draft_ctx_current,
                        np.asarray(target_hidden, dtype=np.float16), draft_past, current,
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
        return DflashPrefillResult(np.asarray(last_logits))

    # ------------------------------------------------------------------- decode
    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        """DFlash2 drives decoding through its block draft/verify loop; a
        single-step ``decode`` is not a supported entry point."""
        raise UnsupportedFeatureError(
            "DFlash2 uses block draft/verify; call draft_decode()/verify() instead of decode()"
        )

    # ------------------------------------------------------------ draft context
    def _append_draft_context(self, model, hidden_name, past_name, current_name,
                              target_hidden: np.ndarray, past_seq_len: int, valid_len: int) -> None:
        hidden = np.asarray(target_hidden)
        if hidden.ndim == 2:
            hidden = hidden[None, ...]
        values = {
            hidden_name: np.ascontiguousarray(hidden, dtype=np.float16),
            past_name: np.array([past_seq_len], dtype=np.int32),
            current_name: np.array([valid_len], dtype=np.int32),
        }
        self.backend.set_host_inputs(model, values)
        with self.perf.scope("llm_dflash.draft_context"):
            self.backend.run(model)

    # ------------------------------------------------------------------- draft
    def draft_decode(self, anchor: int, past_seq_len: int, noise_embedding: np.ndarray) -> DflashDraftResult:
        """Run the draft graph and return the raw candidate/score outputs. Token
        selection from these outputs is done by the Process (select_draft)."""
        self._require_valid_session()
        values = {
            self.draft_anchor: np.array([anchor], dtype=np.int32),
            self.draft_past: np.array([past_seq_len], dtype=np.int32),
            self.draft_current: np.array([self.block_size], dtype=np.int32),
            self.draft_noise: np.ascontiguousarray(noise_embedding, dtype=np.float16),
        }
        if self.draft_attn_mask in self.draft_decode_inputs:
            values[self.draft_attn_mask] = self._draft_attn_mask(past_seq_len)
        self.backend.set_host_inputs(self.draft_decode_model, values)
        with self.perf.scope("llm_dflash.draft"):
            self.backend.run(self.draft_decode_model)
        candidate_ids = self.backend.get_output(self.draft_decode_model, self.draft_candidate_ids)
        first_scores = self.backend.get_output(self.draft_decode_model, self.draft_first_scores)
        transition_scores = self.backend.get_output(self.draft_decode_model, self.draft_transition_scores)
        return DflashDraftResult(
            np.asarray(candidate_ids), np.asarray(first_scores), np.asarray(transition_scores)
        )

    def _draft_attn_mask(self, past_seq_len: int) -> np.ndarray:
        window = self.sliding_window
        cache_len = self.context_max_length
        fill = np.float16(-65504.0)
        mask = np.full((self.block_size, cache_len), fill, dtype=np.float16)
        valid_length = min(cache_len, past_seq_len + self.block_size)
        for q in range(self.block_size):
            query_pos = past_seq_len + self.rope_delta + q
            for k in range(cache_len):
                visible = k < valid_length and query_pos - k < window and k - query_pos < window
                if visible:
                    mask[q, k] = np.float16(0.0)
        return mask[None, ...]

    # ------------------------------------------------------------------- verify
    def verify(self, anchor: int, draft: tuple[int, ...], past_seq_len: int,
               block_embeddings: np.ndarray):
        current = len(draft) + 1
        block = np.ascontiguousarray(block_embeddings, dtype=np.float16)
        if block.ndim == 2:
            block = block[None, ...]
        values = {
            self.decode_embedding: block,
            self.decode_valid: np.array([past_seq_len], dtype=np.int32),
            self.decode_current: np.array([current], dtype=np.int32),
            self.decode_mask: np.concatenate(
                (np.ones((1, current), np.float16), np.zeros((1, self.block_size - current), np.float16)),
                axis=1,
            ),
            **self._positions(self.decode_positions, past_seq_len, self.block_size, self.rope_delta),
        }
        self._begin_execution()
        try:
            logits, target_hidden = self._run(
                self.decode_model, values, "llm_dflash.verify",
                (self.decode_logits, self.decode_target_hidden),
            )
            self._mark_valid()
        except Exception:
            self._mark_invalid()
            raise
        # Return the raw verify logits; token selection and acceptance-length
        # computation are done by the Process (verify_speculative).
        return DflashVerifyResult(np.asarray(logits)), np.asarray(target_hidden)

    def rollback_linear_cache(self, accepted_steps: int) -> None:
        if accepted_steps <= 0:
            return
        step = max(accepted_steps - 1, 0)
        b = self.backend
        for input_name, candidates in self.decode_step_conv.items():
            selected = candidates[min(step, len(candidates) - 1)]
            b.copy_tensor(
                b.get_device_output(self.decode_model, selected),
                b.get_device_input(self.decode_model, input_name),
            )
        for input_name, candidates in self.decode_step_recurrent.items():
            selected = candidates[min(step, len(candidates) - 1)]
            b.copy_tensor(
                b.get_device_output(self.decode_model, selected),
                b.get_device_input(self.decode_model, input_name),
            )

    def commit_draft_context(self, target_hidden: np.ndarray, past_seq_len: int, emitted: int) -> None:
        hidden = np.asarray(target_hidden)
        if hidden.ndim == 2:
            hidden = hidden[None, ...]
        flat = hidden.reshape(-1)
        block_rows = self.num_draft_tokens + 1
        hdim = int(hidden.shape[2])
        start = emitted * hdim
        if start < flat.size:
            flat[start:] = 0.0
        self._append_draft_context(
            self.draft_context_decode_model, self.draft_ctx_decode_hidden,
            self.draft_ctx_decode_past, self.draft_ctx_decode_current,
            hidden, past_seq_len, emitted,
        )
        self.draft_context_length += emitted

    def advance(self, accepted_steps: int) -> None:
        self._require_valid_session()
        self.session_state.context_length += accepted_steps