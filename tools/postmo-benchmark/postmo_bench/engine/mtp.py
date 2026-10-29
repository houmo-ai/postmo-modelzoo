# Copyright (c) 2026 HOUMO AI
#
# File: mtp.py
# Description:
#   Standalone Qwen3.5 MTP speculative engine. Independent reimplementation
#   of the vendored ``qwen_mtp.py`` orchestration: main-model prefill feeds
#   shifted hidden/embedding pairs into an MTP-prefill graph; the draft
#   graph speculatively extends ``verify_length - 1`` tokens; the verify
#   graph scores ``[pending] + drafts`` in one pass and accepted prefixes
#   commit local-state buffers per accepted step. Graph roles
#   (``{prefix}_{role}{.hmm|.hmms}``): - ``prefill`` — main chunked prefill;
#   emits logits + anchor hidden - ``prefill_mtp`` — seeds the MTP-side
#   caches from (hidden, embedding) pairs - ``decode_mtp`` — single-step
#   draft head - ``decode`` — verify head processing ``verify_length``
#   embeddings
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
"""Standalone Qwen3.5 MTP speculative engine.

Independent reimplementation of the vendored ``qwen_mtp.py`` orchestration:
main-model prefill feeds shifted hidden/embedding pairs into an MTP-prefill
graph; the draft graph speculatively extends ``verify_length - 1`` tokens; the
verify graph scores ``[pending] + drafts`` in one pass and accepted prefixes
commit local-state buffers per accepted step.

Graph roles (``{prefix}_{role}{.hmm|.hmms}``):

- ``prefill``      — main chunked prefill; emits logits + anchor hidden
- ``prefill_mtp``  — seeds the MTP-side caches from (hidden, embedding) pairs
- ``decode_mtp``   — single-step draft head
- ``decode``       — verify head processing ``verify_length`` embeddings
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from postmo_bench.engine import argmax as _argmax
from postmo_bench.engine import tcim
from postmo_bench.engine.dense import OutputChunk, resolve_graph, suffixes_for
from postmo_bench.engine.perf import Perf, timed
from postmo_bench.engine.textside import TextSide

_E2E_SCOPE = "llm_mtp.e2e"
_TTFT_SCOPE = "llm_mtp.ttft"
_MTP_PREFILL_SCOPE = "llm_mtp.mtp_prefill"


def _pick(names: tuple[str, ...], *keywords: str) -> str:
    for keyword in keywords:
        for name in names:
            if keyword in name:
                return name
    raise ValueError(f"missing runtime tensor matching {keywords!r}")


def _find(names: tuple[str, ...], keyword: str) -> str | None:
    for name in names:
        if keyword in name:
            return name
    return None


def _scalar_input(model: Any, names: tuple[str, ...], *keywords: str) -> str:
    matches = []
    for name in names:
        info = tcim.input_info(model, name)
        if int(np.prod(tuple(info.shape))) == 1 and any(k in name for k in keywords):
            matches.append(name)
    if len(matches) != 1:
        raise ValueError(
            f"expected one scalar tensor matching {keywords!r}, got {matches!r}"
        )
    return matches[0]


def _is_lora_input(name: str) -> bool:
    return "lora_bundle_piplined_te" in name or "lora_bundle_pipelined_te" in name


def _state_out_name(name: str) -> str:
    return name.replace("past_conv_cache_", "conv_cache_out_").replace(
        "past_recurrent_state_", "recurrent_state_out_"
    )


def _positions(names: tuple[str, ...], start: int, length: int) -> dict[str, np.ndarray]:
    values = np.arange(start, start + length, dtype=np.int32)
    return {name: values.copy() for name in names}


@dataclass
class _StepResult:
    logits: np.ndarray | None
    hidden: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _VerifyResult:
    draft_tokens: tuple[int, ...]
    accepted_count: int
    next_token: int
    next_hidden: np.ndarray


@dataclass
class _GenState:
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    pending_token: int | None = None
    draft_anchor_hidden: np.ndarray | None = None
    finish_reason: str | None = None


class QwenMtpEngine:
    """Batch-1 MTP speculative engine; owns graphs, caches and the decode loop."""

    def __init__(
        self,
        prefill_path: str | Path,
        prefill_mtp_path: str | Path,
        decode_mtp_path: str | Path,
        decode_verify_path: str | Path,
        embedding_path: str | Path,
        tokenizer_path: str | Path,
        *,
        lora_path: str | Path | None = None,
        token_argmax_single: str | Path | None = None,
        token_argmax_sequence: str | Path | None = None,
        ndevice: int = 1,
        device_id: int = 0,
        perf: Perf | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.perf = perf if perf is not None else Perf()
        self._rt = tcim.runtime()
        rt = self._rt
        self.device_id = int(device_id)
        manager = tcim.create_weight_manager(
            rt,
            ndevice,
            (self.device_id,) if ndevice == 1 else tuple(range(ndevice)),
        )
        with timed(self.perf, "llm_mtp.load.prefill_model"):
            self.prefill_model = tcim.load_model(rt, prefill_path, manager)
        with timed(self.perf, "llm_mtp.load.mtp_prefill_model"):
            self.mtp_prefill_model = tcim.load_model(rt, prefill_mtp_path, manager)
        verify_dummy = tuple(
            name
            for name in tcim.input_names(self.prefill_model)
            if "model_layers" in name and not _is_lora_input(name)
        )
        with timed(self.perf, "llm_mtp.load.verify_model"):
            self.verify_model = tcim.load_model(
                rt, decode_verify_path, manager, dummy_inputs=verify_dummy
            )
        with timed(self.perf, "llm_mtp.load.draft_model"):
            self.draft_model = tcim.load_model(rt, decode_mtp_path, manager)
        self._describe_graphs()
        self._bind_caches()
        self._load_lora(lora_path)
        self._argmax_single = self._load_standalone_argmax(token_argmax_single)
        self._argmax_sequence = self._load_standalone_argmax(token_argmax_sequence)
        hmm = self._argmax_single or self._argmax_sequence
        if hmm is not None:
            self._argmax_vocab_size = hmm.vocab_size
            self._argmax_block_size = hmm.block_size
        else:
            self._argmax_vocab_size = int(
                tcim.tensor_shape(
                    self.prefill_model.get_dev_output(self.prefill_logits)
                )[-1]
            )
            self._argmax_block_size = (
                self._block_size_from_model(self.draft_model, self._argmax_vocab_size)
                or self._block_size_from_model(self.verify_model, self._argmax_vocab_size)
                or self._block_size_from_sibling_hmm(decode_mtp_path)
                or self._block_size_from_sibling_hmm(decode_verify_path)
            )
        extra = ("<" "|im_end|" ">", "<" "|endoftext|" ">")
        self.process = TextSide(
            tokenizer_path,
            embedding_path,
            embedding_size=self.embedding_size,
            system_prompt=system_prompt,
            extra_stop_tokens=extra,
        )
        self.process.embedding_weight = np.ascontiguousarray(
            self.process.embedding_weight, dtype=np.float16
        )
        self.state = _GenState()
        self.clear_session()

    def _describe_graphs(self) -> None:
        self.prefill_inputs = tcim.input_names(self.prefill_model)
        self.prefill_outputs = tcim.output_names(self.prefill_model)
        self.mtp_inputs = tcim.input_names(self.mtp_prefill_model)
        self.mtp_outputs = tcim.output_names(self.mtp_prefill_model)
        self.verify_inputs = tcim.input_names(self.verify_model)
        self.verify_outputs = tcim.output_names(self.verify_model)
        self.draft_inputs = tcim.input_names(self.draft_model)
        self.draft_outputs = tcim.output_names(self.draft_model)
        self.prefill_embedding = _pick(self.prefill_inputs, "input_1", "embedding")
        info = tcim.input_info(self.prefill_model, self.prefill_embedding)
        self.prefill_length = int(info.shape[1])
        self.embedding_size = int(info.shape[-1])
        self.mtp_hidden = _pick(
            self.mtp_inputs, "hidden_states", "post_norm_hidden", "pre_norm_hidden"
        )
        self.mtp_embedding = _pick(
            self.mtp_inputs, "input_embedding", "next_token_embedding"
        )
        self.mtp_prefill_length = int(
            tcim.input_info(self.mtp_prefill_model, self.mtp_hidden).shape[1]
        )
        self.verify_embedding = _pick(self.verify_inputs, "input_1", "embedding")
        self.verify_length = int(
            tcim.input_info(self.verify_model, self.verify_embedding).shape[1]
        )
        self.draft_hidden = _pick(
            self.draft_inputs, "hidden_states", "post_norm_hidden", "pre_norm_hidden"
        )
        self.draft_embedding = _pick(
            self.draft_inputs, "input_embedding", "next_token_embedding"
        )
        self.draft_block_size = self.verify_length - 1
        self.prefill_valid = _pick(self.prefill_inputs, "valid_length", "past_seq")
        self.prefill_current = _pick(
            self.prefill_inputs, "current_length", "current_input"
        )
        self.verify_valid = _pick(self.verify_inputs, "valid_length", "past_seq")
        self.verify_current = _pick(
            self.verify_inputs, "current_length", "current_input"
        )
        self.mtp_valid = _scalar_input(
            self.mtp_prefill_model, self.mtp_inputs, "past_seq", "valid_length"
        )
        self.mtp_current = _scalar_input(
            self.mtp_prefill_model, self.mtp_inputs, "current_"
        )
        self.draft_valid = _scalar_input(
            self.draft_model, self.draft_inputs, "past_seq", "valid_length"
        )
        self.draft_current = _scalar_input(
            self.draft_model, self.draft_inputs, "current_"
        )
        self.prefill_positions = tuple(
            n for n in self.prefill_inputs if "position" in n
        )
        self.mtp_positions = tuple(n for n in self.mtp_inputs if "position" in n)
        self.verify_positions = tuple(n for n in self.verify_inputs if "position" in n)
        self.draft_positions = tuple(n for n in self.draft_inputs if "position" in n)
        kv = tuple(
            n
            for n in self.prefill_inputs
            if "model_layers" in n and not _is_lora_input(n)
        )
        self.context_max_length = int(
            tcim.input_info(self.prefill_model, kv[0]).shape[2]
        )
        self.prefill_logits = _pick(self.prefill_outputs, "logits")
        self.prefill_hidden_out = _pick(
            self.prefill_outputs,
            "post_norm_hidden",
            "pre_norm_hidden",
            "hidden_states",
            "post_norm_out",
            "mtp_hidden_states",
        )
        self.verify_inv_block, self.verify_inv_offset = _argmax.find_inv_outputs(
            self.verify_outputs
        )
        if self.verify_inv_block is None:
            self.verify_logits = _pick(self.verify_outputs, "logits")
        else:
            self.verify_logits = _find(self.verify_outputs, "logits")
        self.verify_hidden_out = _pick(
            self.verify_outputs,
            "post_norm_hidden",
            "pre_norm_hidden",
            "hidden_states",
            "post_norm_out",
            "mtp_hidden_states",
        )
        self.draft_inv_block, self.draft_inv_offset = _argmax.find_inv_outputs(
            self.draft_outputs
        )
        if self.draft_inv_block is None:
            self.draft_logits = _pick(self.draft_outputs, "logits")
        else:
            self.draft_logits = _find(self.draft_outputs, "logits")
        self.draft_hidden_out = _pick(
            self.draft_outputs,
            "mtp_hidden_states",
            "post_norm_out",
            "hidden_states",
            "post_norm_hidden",
            "pre_norm_hidden",
        )
        self.mtp_key = _pick(self.mtp_inputs, "past_key_cache")
        self.mtp_value = _pick(self.mtp_inputs, "past_value_cache")
        self.draft_key = _pick(self.draft_inputs, "past_key_cache")
        self.draft_value = _pick(self.draft_inputs, "past_value_cache")

    def _bind_caches(self) -> None:
        for name in tuple(
            n
            for n in self.prefill_inputs
            if "model_layers" in n and not _is_lora_input(n)
        ):
            verify_name = (
                name if name in self.verify_inputs else _pick(self.verify_inputs, name)
            )
            self.verify_model.set_dev_input(
                verify_name, self.prefill_model.get_dev_input(name)
            )
        self.draft_model.set_dev_input(
            self.draft_key, self.mtp_prefill_model.get_dev_input(self.mtp_key)
        )
        self.draft_model.set_dev_input(
            self.draft_value, self.mtp_prefill_model.get_dev_input(self.mtp_value)
        )
        prefill_outputs = set(self.prefill_outputs)
        verify_inputs = set(self.verify_inputs)
        self._local_state_buffers: dict[str, tuple[Any, ...]] = {}
        self._local_state_active: dict[str, int] = {}
        self._prefill_local_state_next: dict[str, int] = {}
        self._verify_local_state_candidates: dict[str, tuple[str, ...]] = {}
        self._verify_local_state_outputs: dict[str, dict[str, int]] = {}
        for name in self.prefill_inputs:
            if "conv_cache" not in name and "recurrent_state" not in name:
                continue
            output = _state_out_name(name)
            ping = self.prefill_model.get_dev_input(name)
            if output in prefill_outputs:
                pong = self.prefill_model.get_dev_output(output)
            else:
                pong = self._clone_tensor(ping)
            candidates = self._verify_state_candidates(name)
            if not candidates:
                raise ValueError(
                    f"Verify model is missing local-state outputs for {name!r}"
                )
            verify_buffers = tuple(
                self.verify_model.get_dev_output(candidate) for candidate in candidates
            )
            self._local_state_buffers[name] = (ping, pong, *verify_buffers)
            self._local_state_active[name] = 0
            self._verify_local_state_candidates[name] = candidates
            if name not in verify_inputs:
                raise ValueError(
                    f"Verify model is missing local-state input {name!r}"
                )
        self._rebind_local_states()

    @staticmethod
    def _clone_tensor(tensor: Any) -> Any:
        clone = getattr(tensor, "clone", None)
        if callable(clone):
            return clone()
        return np.array(tcim.to_host(tensor), copy=True)

    def _verify_state_candidates(self, input_name: str) -> tuple[str, ...]:
        prefix = _state_out_name(input_name)
        candidates = [
            name
            for name in self.verify_outputs
            if name == prefix or name.startswith(f"{prefix}_")
        ]
        candidates.sort(
            key=lambda name: int(name.rsplit("_", maxsplit=1)[-1])
            if name != prefix
            else -1
        )
        return tuple(candidates)

    def _rebind_local_states(self) -> None:
        prefill_outputs = set(self.prefill_outputs)
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            current = buffers[active]
            free = [i for i in range(len(buffers)) if i != active]
            output = _state_out_name(name)
            self.prefill_model.set_dev_input(name, current)
            if output in prefill_outputs:
                prefill_next = free[0]
                self._prefill_local_state_next[name] = prefill_next
                self.prefill_model.set_dev_output(output, buffers[prefill_next])
            self.verify_model.set_dev_input(name, current)
            candidate_bindings: dict[str, int] = {}
            for candidate, buffer_index in zip(
                self._verify_local_state_candidates[name], free
            ):
                self.verify_model.set_dev_output(candidate, buffers[buffer_index])
                candidate_bindings[candidate] = buffer_index
            self._verify_local_state_outputs[name] = candidate_bindings

    def _commit_prefill_local_states(self) -> None:
        prefill_outputs = set(self.prefill_outputs)
        for name in self._local_state_buffers:
            if _state_out_name(name) in prefill_outputs:
                self._local_state_active[name] = self._prefill_local_state_next[name]
        self._rebind_local_states()

    def commit_verify_cache(self, accepted_steps: int) -> None:
        if accepted_steps <= 0 or accepted_steps > self.verify_length:
            raise ValueError("accepted_steps is outside verify block")
        accepted_position = accepted_steps - 1
        for input_name in self._local_state_buffers:
            candidates = self._verify_local_state_candidates[input_name]
            selected = candidates[min(accepted_position, len(candidates) - 1)]
            self._local_state_active[input_name] = self._verify_local_state_outputs[
                input_name
            ][selected]
        self._rebind_local_states()
        self.context_length += accepted_steps
        self.mtp_context_length += accepted_steps
        self._draft_context_length = self.mtp_context_length

    def clear_session(self) -> None:
        for model, names in (
            (self.prefill_model, self.prefill_inputs),
            (self.mtp_prefill_model, self.mtp_inputs),
        ):
            for name in names:
                if _is_lora_input(name):
                    continue
                if model is self.prefill_model and name in self._local_state_buffers:
                    continue
                if "cache" in name or "model_layers" in name or "recurrent_state" in name:
                    tcim.zero_tensor(model.get_dev_input(name))
        for buffers in self._local_state_buffers.values():
            for cache in buffers:
                tcim.zero_tensor(cache)
        for name in self._local_state_active:
            self._local_state_active[name] = 0
        self._rebind_local_states()
        self.context_length = 0
        self.mtp_context_length = 0
        self._draft_context_length = 0
        self.state = _GenState()

    def _load_lora(self, lora_path: str | Path | None) -> None:
        self.lora_input_names = tuple(
            name for name in self.prefill_inputs if _is_lora_input(name)
        )
        verify_inputs = set(self.verify_inputs)
        for name in self.lora_input_names:
            if name not in verify_inputs:
                raise RuntimeError(f"Verify model is missing LoRA input {name!r}")
        self.reset_lora(lora_path)

    def reset_lora(self, lora_path: str | Path | None) -> None:
        self.lora_path = None if lora_path is None else Path(lora_path).resolve()
        for name in self.lora_input_names:
            info = tcim.input_info(self.prefill_model, name)
            if self.lora_path is None:
                value = np.zeros(tuple(info.shape), dtype=np.dtype(info.dtype))
            else:
                value = np.load(self.lora_path / f"{name}.npy")
                if value.shape != tuple(info.shape) or value.dtype != info.dtype:
                    raise RuntimeError(
                        f"LoRA input {name!r} expects {tuple(info.shape)} with dtype "
                        f"{info.dtype}, got {value.shape} with dtype {value.dtype}"
                    )
            self.prefill_model.set_input(name, np.ascontiguousarray(value))
            self.verify_model.set_input(name, np.ascontiguousarray(value))
        self.clear_session()

    def _load_standalone_argmax(self, path: str | Path | None) -> Any | None:
        if path is None:
            return None
        manager = tcim.create_weight_manager(self._rt, 1, (self.device_id,))
        with timed(self.perf, "llm_mtp.load.sample_model"):
            return _argmax.StandaloneArgmax(self._rt, path, manager)

    def _block_size_from_model(self, model: Any, vocab_size: int) -> int | None:
        for name in tcim.input_names(model):
            shape = tuple(int(d) for d in tcim.input_info(model, name).shape)
            if len(shape) == 4 and shape[-2] * shape[-1] == vocab_size:
                return int(shape[-1])
        return None

    def _block_size_from_sibling_hmm(self, fused_path: str | Path) -> int | None:
        fused = Path(fused_path)
        token_dir = fused.parent.parent / "token_argmax"
        if not token_dir.is_dir():
            return None
        for hmm in sorted(token_dir.glob("*_token_argmax_s*.hmm")):
            _, block = _argmax.layout_from_model_info(tcim.model_info(self._rt, hmm))
            if block:
                return int(block)
        return None

    def _pack_inv(self, inv_block: Any, inv_offset: Any) -> dict[str, Any]:
        if self._argmax_block_size is None:
            raise ValueError(
                "fused token-argmax layout was not found on the graph: "
                f"vocab_size={self._argmax_vocab_size}, "
                f"block_size={self._argmax_block_size}"
            )
        return {
            _argmax.INV_BLOCK_KEYWORD: np.asarray(inv_block),
            _argmax.INV_OFFSET_KEYWORD: np.asarray(inv_offset),
            "vocab_size": int(self._argmax_vocab_size),
            "block_size": int(self._argmax_block_size),
        }

    @staticmethod
    def _metadata_tokens(metadata: dict[str, Any]) -> np.ndarray | None:
        tokens = metadata.get("tokens")
        if tokens is not None:
            return np.asarray(tokens, dtype=np.int32).reshape(-1)
        if _argmax.INV_BLOCK_KEYWORD in metadata:
            return _argmax.rebuild_tokens(
                metadata[_argmax.INV_BLOCK_KEYWORD],
                metadata[_argmax.INV_OFFSET_KEYWORD],
                vocab_size=int(metadata["vocab_size"]),
                block_size=int(metadata["block_size"]),
            )
        return None

    def _set_run_get(
        self,
        model: Any,
        role: str,
        values: dict[str, Any],
        outputs: tuple[str, ...],
    ) -> tuple[np.ndarray, ...]:
        with timed(self.perf, f"llm_mtp.{role}.set_input"):
            tcim.set_host_inputs(model, values)
        with timed(self.perf, f"llm_mtp.{role}.run"):
            tcim.run_model(model)
        result = []
        with timed(self.perf, f"llm_mtp.{role}.get_output"):
            for name in outputs:
                result.append(tcim.get_output(model, name))
        return tuple(result)

    def prefill(
        self, token_ids: np.ndarray, embeddings: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        embeddings = np.asarray(embeddings)
        if self.context_length + ids.size > self.context_max_length:
            raise ValueError("input exceeds model context length")
        last_logits = last_hidden = None
        pending_hidden = None
        for start in range(0, ids.size, self.prefill_length):
            current = min(self.prefill_length, ids.size - start)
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
                **_positions(
                    self.prefill_positions,
                    self.context_length + start,
                    self.prefill_length,
                ),
            }
            mask = _pick(self.prefill_inputs, "linear_attn_mask", "attention_mask")
            values[mask] = np.concatenate(
                (
                    np.ones((1, current), np.float16),
                    np.zeros((1, self.prefill_length - current), np.float16),
                ),
                axis=1,
            )
            logits, hidden = self._set_run_get(
                self.prefill_model,
                "prefill",
                values,
                (self.prefill_logits, self.prefill_hidden_out),
            )
            self._commit_prefill_local_states()
            last_hidden = np.asarray(hidden)[:, current - 1 : current, :].copy()
            hidden_parts = [] if pending_hidden is None else [pending_hidden]
            embedding_parts = (
                [] if pending_hidden is None else [embeddings[:, start : start + 1]]
            )
            if current > 1:
                hidden_parts.append(np.asarray(hidden)[:, : current - 1, :])
                embedding_parts.append(embeddings[:, start + 1 : start + current, :])
            if hidden_parts:
                merged_hidden = np.concatenate(hidden_parts, axis=1)
                merged_embeddings = np.concatenate(embedding_parts, axis=1)
                merged_length = int(merged_embeddings.shape[1])
                if merged_length > self.mtp_prefill_length:
                    raise ValueError("MTP prefill input exceeds graph capacity")
                mtp_values = {
                    self.mtp_hidden: np.pad(
                        merged_hidden,
                        ((0, 0), (0, self.mtp_prefill_length - merged_length), (0, 0)),
                    ),
                    self.mtp_embedding: np.pad(
                        merged_embeddings,
                        ((0, 0), (0, self.mtp_prefill_length - merged_length), (0, 0)),
                    ),
                    self.mtp_valid: np.array([self.mtp_context_length], np.int32),
                    self.mtp_current: np.array([merged_length], np.int32),
                    **_positions(
                        self.mtp_positions,
                        self.mtp_context_length,
                        self.mtp_prefill_length,
                    ),
                }
                with self.perf.scope(_MTP_PREFILL_SCOPE):
                    self._set_run_get(
                        self.mtp_prefill_model, "mtp_prefill", mtp_values, ()
                    )
                self.mtp_context_length += merged_length
            pending_hidden = last_hidden
            last_logits = logits
        if last_logits is None or last_hidden is None:
            raise ValueError("empty prompt is not supported")
        self.context_length += int(ids.size)
        self._draft_context_length = self.mtp_context_length
        return np.asarray(last_logits), last_hidden

    def mtp_prefill(self, hidden_states: np.ndarray, token_ids: np.ndarray) -> None:
        hidden = np.asarray(hidden_states)
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        current = ids.size
        padded_hidden = np.zeros(
            (1, self.mtp_prefill_length, self.embedding_size), np.float16
        )
        padded_hidden[:, :current] = hidden
        token_embeddings = self.process.embed_tokens(ids)
        padded_embedding = np.zeros(
            (1, self.mtp_prefill_length, self.embedding_size), np.float16
        )
        padded_embedding[:, :current] = token_embeddings
        values = {
            self.mtp_hidden: padded_hidden,
            self.mtp_embedding: padded_embedding,
            self.mtp_valid: np.array([self.mtp_context_length], np.int32),
            self.mtp_current: np.array([current], np.int32),
            **_positions(
                self.mtp_positions, self.mtp_context_length, self.mtp_prefill_length
            ),
        }
        with self.perf.scope(_MTP_PREFILL_SCOPE):
            self._set_run_get(self.mtp_prefill_model, "mtp_prefill", values, ())
        self.mtp_context_length += current
        self._draft_context_length = self.mtp_context_length

    def draft_step(self, hidden_state: np.ndarray, token_id: int) -> _StepResult:
        hidden = np.ascontiguousarray(hidden_state, dtype=np.float16)
        token_embedding = self.process.embed_token(token_id)
        position = self._draft_context_length
        values = {
            self.draft_hidden: hidden,
            self.draft_embedding: token_embedding,
            self.draft_valid: np.array([position], np.int32),
            self.draft_current: np.array([1], np.int32),
            **_positions(self.draft_positions, position, 1),
        }
        with timed(self.perf, "llm_mtp.draft.set_input"):
            tcim.set_host_inputs(self.draft_model, values)
        with timed(self.perf, "llm_mtp.draft.run"):
            tcim.run_model(self.draft_model)
        logits = None
        metadata: dict[str, Any] = {}
        with timed(self.perf, "llm_mtp.draft.get_output"):
            if self.draft_inv_block is not None:
                metadata = self._pack_inv(
                    tcim.get_output(self.draft_model, self.draft_inv_block),
                    tcim.get_output(self.draft_model, self.draft_inv_offset),
                )
            elif self._argmax_single is not None:
                tokens = self._argmax_single.run(
                    self.draft_model.get_dev_output(self.draft_logits)
                )
                if tokens is not None:
                    metadata = {"tokens": tokens}
            if not metadata:
                logits = tcim.get_output(self.draft_model, self.draft_logits)
            hidden_out = tcim.get_output(self.draft_model, self.draft_hidden_out)
        self._draft_context_length += 1
        return _StepResult(logits, hidden_out[:, -1:, :].copy(), metadata)

    def verify_step(self, token_ids: list[int]) -> _StepResult:
        embeddings = self.process.embed_tokens(np.asarray(token_ids, dtype=np.int64))
        position = self.context_length
        values = {
            self.verify_embedding: embeddings,
            self.verify_valid: np.array([position], np.int32),
            self.verify_current: np.array([self.verify_length], np.int32),
            **_positions(self.verify_positions, position, self.verify_length),
        }
        mask = _pick(self.verify_inputs, "linear_attn_mask", "attention_mask")
        values[mask] = np.ones((1, self.verify_length), np.float16)
        with timed(self.perf, "llm_mtp.verify.set_input"):
            tcim.set_host_inputs(self.verify_model, values)
        with timed(self.perf, "llm_mtp.verify.run"):
            tcim.run_model(self.verify_model)
        logits = None
        metadata: dict[str, Any] = {}
        with timed(self.perf, "llm_mtp.verify.get_output"):
            if self.verify_inv_block is not None:
                metadata = self._pack_inv(
                    tcim.get_output(self.verify_model, self.verify_inv_block),
                    tcim.get_output(self.verify_model, self.verify_inv_offset),
                )
            elif self._argmax_sequence is not None:
                tokens = self._argmax_sequence.run(
                    self.verify_model.get_dev_output(self.verify_logits)
                )
                if tokens is not None:
                    metadata = {"tokens": tokens}
            if not metadata:
                logits = tcim.get_output(self.verify_model, self.verify_logits)
            hidden = tcim.get_output(self.verify_model, self.verify_hidden_out)
        return _StepResult(logits, hidden, metadata)

    @staticmethod
    def _argmax_last(logits: np.ndarray) -> int:
        values = np.asarray(logits)
        last = values.reshape(-1, values.shape[-1])[-1].astype(np.float32, copy=False)
        return int(np.argmax(last))

    @staticmethod
    def _argmax_prefill(
        logits: np.ndarray, prefill_length: int, input_length: int
    ) -> int:
        if prefill_length <= 0 or input_length <= 0:
            raise ValueError("prefill_length and input_length must be greater than zero")
        rows = np.asarray(logits).reshape(-1, logits.shape[-1])
        rows = rows.astype(np.float32, copy=False)
        row_index = min((input_length - 1) % prefill_length, rows.shape[0] - 1)
        return int(np.argmax(rows[row_index]))

    def _draft(self) -> tuple[int, ...]:
        drafts: list[int] = []
        token = self.state.pending_token
        hidden = self.state.draft_anchor_hidden
        if token is None or hidden is None:
            raise RuntimeError("draft requires a pending token and anchor hidden state")
        with self.perf.scope("llm_mtp.draft"):
            for _ in range(self.draft_block_size):
                result = self.draft_step(hidden, int(token))
                predicted = self._metadata_tokens(result.metadata)
                if predicted is not None:
                    token = int(predicted.reshape(-1)[-1])
                else:
                    token = self._argmax_last(result.logits)
                drafts.append(token)
                hidden = result.hidden
        return tuple(drafts)

    def _verify(self, draft_tokens: tuple[int, ...]) -> _VerifyResult:
        with self.perf.scope("llm_mtp.verify"):
            tokens = [self.state.pending_token, *draft_tokens]
            result = self.verify_step(tokens)
        predicted = self._metadata_tokens(result.metadata)
        if predicted is None:
            rows = np.asarray(result.logits).reshape(-1, result.logits.shape[-1])
            rows = rows.astype(np.float32, copy=False)
            if rows.shape[0] < len(draft_tokens) + 1:
                raise ValueError("Verify logits do not cover Draft tokens and next token")
            predicted = np.array(
                [int(np.argmax(rows[index])) for index in range(rows.shape[0])],
                dtype=np.int32,
            )
        if predicted.shape[0] < len(draft_tokens) + 1:
            raise ValueError("Verify logits do not cover Draft tokens and next token")
        accepted = 0
        for index, token in enumerate(draft_tokens):
            if int(predicted[index]) != token:
                break
            accepted += 1
        next_token = int(predicted[accepted])
        next_hidden = np.asarray(result.hidden)[:, accepted : accepted + 1, :].copy()
        return _VerifyResult(draft_tokens, accepted, next_token, next_hidden)

    def _emit(self, tokens: tuple[int, ...]) -> Iterator[OutputChunk]:
        state = self.state
        for token in tokens:
            state.generated_ids.append(token)
            delta = self.process.decode_text(
                tuple(state.generated_ids), state.emitted_text
            )
            if not delta:
                continue
            self.perf.end(_E2E_SCOPE)
            state.emitted_text += delta
            yield OutputChunk(text_delta=delta, token_ids=(token,))
            self.perf.start(_E2E_SCOPE)

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        keep_history: bool = False,
        system_prompt: str | None = None,
    ) -> Iterator[OutputChunk]:
        if keep_history:
            raise NotImplementedError("Qwen3.5 MTP history is not supported")
        limit = max_new_tokens or self.context_max_length
        if limit <= 0:
            raise ValueError("max_new_tokens must be greater than zero")
        self.perf.reset(preserve_prefixes=("llm_mtp.load",))
        self.clear_session()
        self.perf.start(_E2E_SCOPE)
        self.perf.start(_TTFT_SCOPE)
        ttft_open = e2e_open = True
        rounds = draft_total = accepted_total = 0
        try:
            prepared = self.process.prepare(
                prompt,
                system_prompt=system_prompt
                if system_prompt is not None
                else "You are a helpful assistant.",
            )
            input_length = int(prepared.input_ids.shape[-1])
            with self.perf.scope("llm_mtp.prefill"):
                logits, anchor = self.prefill(
                    prepared.input_ids.reshape(-1), prepared.embeddings
                )
            self.state.pending_token = self._argmax_prefill(
                logits, self.prefill_length, input_length
            )
            self.state.draft_anchor_hidden = anchor
            initial_mtp_prefill_tokens = self.mtp_context_length
            self.perf.end(_TTFT_SCOPE)
            ttft_open = False
            if self.state.pending_token in self.process.stop_token_ids:
                self.state.finish_reason = "stop"
                self.state.pending_token = None
            else:
                for chunk in self._emit((self.state.pending_token,)):
                    yield chunk
            while (
                self.state.pending_token is not None
                and len(self.state.generated_ids) < limit
            ):
                if self.context_length + self.verify_length > self.context_max_length:
                    self.state.finish_reason = "context_capacity"
                    break
                rounds += 1
                draft_tokens = self._draft()
                draft_total += len(draft_tokens)
                result = self._verify(draft_tokens)
                accepted_total += result.accepted_count
                candidates = [
                    *result.draft_tokens[: result.accepted_count],
                    result.next_token,
                ]
                candidates = candidates[
                    : max(0, limit - len(self.state.generated_ids))
                ]
                eos_index = next(
                    (
                        index
                        for index, token in enumerate(candidates)
                        if token in self.process.stop_token_ids
                    ),
                    None,
                )
                visible = candidates if eos_index is None else candidates[:eos_index]
                accepted_steps = 1 + min(result.accepted_count, len(visible))
                self.commit_verify_cache(accepted_steps)
                continues = (
                    eos_index is None
                    and candidates
                    and candidates[-1] == result.next_token
                    and len(self.state.generated_ids) + len(visible) < limit
                )
                self.state.pending_token = result.next_token if continues else None
                self.state.draft_anchor_hidden = result.next_hidden if continues else None
                for chunk in self._emit(tuple(visible)):
                    yield chunk
                if eos_index is not None:
                    self.state.finish_reason = "stop"
            remainder = self.process.decode_text(
                tuple(self.state.generated_ids), self.state.emitted_text, final=True
            )
            if remainder:
                if e2e_open:
                    self.perf.end(_E2E_SCOPE)
                    e2e_open = False
                self.state.emitted_text += remainder
                yield OutputChunk(
                    text_delta=remainder,
                    token_ids=tuple(self.state.generated_ids[-1:]),
                )
            self.perf.set_metrics(
                "llm_mtp",
                input_tokens=input_length,
                output_tokens=len(self.state.generated_ids),
                decode_tokens=max(0, len(self.state.generated_ids) - 1),
                mtp_prefill_tokens=initial_mtp_prefill_tokens,
                verify_tokens=rounds * self.verify_length,
                speculative_rounds=rounds,
                draft_tokens=draft_total,
                accepted_draft_tokens=accepted_total,
            )
            self.perf.end(_E2E_SCOPE)
            e2e_open = False
        finally:
            if ttft_open:
                self.perf.end(_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_E2E_SCOPE)


def from_model_dir(
    model_dir: str | Path,
    *,
    model_name: str | None = None,
    model_size: str | None = None,
    ndevice: int = 1,
    device_id: int = 0,
    prefill_path: str | Path | None = None,
    prefill_mtp_path: str | Path | None = None,
    decode_mtp_path: str | Path | None = None,
    decode_verify_path: str | Path | None = None,
    embedding_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    perf: Perf | None = None,
    **_: Any,
) -> QwenMtpEngine:
    """Resolve a model artifact dir into a QwenMtpEngine (demo parity)."""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"model dir not found: {root}")
    prefix = f"{model_name}-{model_size}" if model_name and model_size else None
    rt = tcim.runtime()
    suffixes = suffixes_for(rt, ndevice)

    def _default(role: str) -> Path:
        return resolve_graph(root, prefix or "*", role, suffixes)

    return QwenMtpEngine(
        prefill_path or _default("prefill"),
        prefill_mtp_path or _default("prefill_mtp"),
        decode_mtp_path or _default("decode_mtp"),
        decode_verify_path or _default("decode"),
        embedding_path or root / "hmquant" / "quant_embedding.pt",
        tokenizer_path or root / "hmquant" / "hf_config",
        ndevice=ndevice,
        device_id=device_id,
        perf=perf,
    )


__all__ = ["QwenMtpEngine", "from_model_dir"]


