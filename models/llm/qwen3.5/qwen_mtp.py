# Copyright (c) 2026 HOUMO AI
#
# File: qwen_mtp.py
# Description:
#   Qwen3.5 MTP model-local types, CPU processing, Runtime module, and engine.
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

"""Qwen3.5 MTP model-local PostMo implementation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from postmo_engine.argmax import (
    find_inv_outputs,
    inv_metadata,
    layout_from_model_info,
    rebuild_from_metadata,
)
from postmo_engine.backend import PostMoBackend
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams, TokenSampler


@dataclass(frozen=True)
class HmQwen35MtpPreparedRequest:
    input_ids: np.ndarray


@dataclass(frozen=True)
class HmQwen35MtpPrefillInputs:
    token_ids: np.ndarray
    embeddings: np.ndarray


@dataclass
class HmQwen35MtpGenerationState:
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    pending_token: int | None = None
    draft_anchor_hidden: np.ndarray | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class HmQwen35MtpPrefillResult:
    logits: np.ndarray
    anchor_hidden: np.ndarray


@dataclass(frozen=True)
class HmQwen35MtpStepResult:
    logits: Any
    hidden: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HmQwen35MtpDraftResult:
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class HmQwen35MtpVerifyResult:
    draft_tokens: tuple[int, ...]
    accepted_count: int
    next_token: int
    next_hidden: np.ndarray

_ARGMAX_CONTEXT = SamplingContext.create(SamplingParams(do_argmax=True))


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _argmax_last_logits(logits) -> int:
    values = np.asarray(logits)
    last = values.reshape(-1, values.shape[-1])[-1].astype(
        np.float32, copy=False
    )
    return int(np.argmax(last))


def _argmax_prefill_logits(
    logits,
    prefill_length: int,
    input_length: int,
) -> int:
    if prefill_length <= 0:
        raise ValueError("prefill_length must be greater than zero")
    if input_length <= 0:
        raise ValueError("input_length must be greater than zero")
    values = np.asarray(logits)
    rows = values.reshape(-1, values.shape[-1]).astype(np.float32, copy=False)
    row_index = (input_length - 1) % prefill_length
    if row_index >= rows.shape[0]:
        row_index = rows.shape[0] - 1
    return int(np.argmax(rows[row_index]))


def _token_ids_from_outputs(metadata) -> np.ndarray | None:
    token_ids = rebuild_from_metadata(metadata)
    if token_ids is None:
        return None
    return np.asarray(token_ids, dtype=np.int32).reshape(-1)


def _stable(character: str) -> bool:
    value = ord(character)
    return (
        0x3400 <= value <= 0x4DBF
        or 0x4E00 <= value <= 0x9FFF
        or 0xF900 <= value <= 0xFAFF
        or 0x0041 <= value <= 0x005A
        or 0x0061 <= value <= 0x007A
    )


class HmQwen35MtpProcess:
    def __init__(
        self,
        tokenizer_path,
        embedding_path,
        embedding_size: int,
        *,
        perf,
    ):
        from transformers import AutoTokenizer
        import torch

        self.perf = perf
        self.embedding_size = int(embedding_size)
        self.sampler = TokenSampler()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        value = torch.load(Path(embedding_path), map_location="cpu", weights_only=False)
        if isinstance(value, dict):
            value = value["weight"]
        elif hasattr(value, "weight"):
            value = value.weight
        self.embedding_weight = np.ascontiguousarray(
            _as_numpy(value).reshape(-1, self.embedding_size), dtype=np.float16
        )
        eos = self.tokenizer.eos_token_id
        values = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        self.stop_token_ids = {int(token) for token in values if token is not None}
        for token in ("<|im_end|>", "<|endoftext|>"):
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and int(token_id) >= 0:
                self.stop_token_ids.add(int(token_id))

    def preprocess(self, prompt: str, system_prompt: str | None) -> HmQwen35MtpPreparedRequest:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        values = self.tokenizer(text, return_tensors="np", add_special_tokens=False)
        ids = np.asarray(values["input_ids"], dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ValueError("tokenizer produced an empty prompt")
        return HmQwen35MtpPreparedRequest(np.ascontiguousarray(ids))

    def embed(self, token_ids) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= self.embedding_weight.shape[0]):
            raise ValueError("token ID is outside the embedding vocabulary")
        return np.ascontiguousarray(self.embedding_weight[ids][None, ...])

    def build_prefill_inputs(self, request: HmQwen35MtpPreparedRequest) -> HmQwen35MtpPrefillInputs:
        return HmQwen35MtpPrefillInputs(
            token_ids=request.input_ids.copy(),
            embeddings=self.embed(request.input_ids),
        )

    def build_mtp_prefill_inputs(self, hidden_states, token_ids) -> dict:
        ids = np.ascontiguousarray(np.asarray(token_ids, dtype=np.int64).reshape(-1))
        return {
            "hidden_states": np.ascontiguousarray(_as_numpy(hidden_states), dtype=np.float16),
            "token_ids": ids,
            "embeddings": self.embed(ids),
        }

    def build_draft_inputs(self, hidden_state, token_id: int) -> dict:
        return {
            "hidden_state": np.ascontiguousarray(_as_numpy(hidden_state), dtype=np.float16),
            "token_embedding": self.embed([token_id]),
        }

    def build_verify_inputs(self, token_ids) -> dict:
        return {
            "embeddings": self.embed(token_ids),
        }

    def argmax_prefill_outputs(
        self,
        outputs: HmQwen35MtpPrefillResult,
        prefill_length: int,
        input_length: int,
    ) -> int:
        return _argmax_prefill_logits(
            outputs.logits,
            prefill_length,
            input_length,
        )

    def argmax_draft_outputs(self, outputs: HmQwen35MtpStepResult) -> int:
        if outputs.metadata:
            return self.sampler.argmax(outputs.logits, _ARGMAX_CONTEXT, outputs.metadata).token_id
        return _argmax_last_logits(outputs.logits)

    def verify_speculative(
        self,
        outputs: HmQwen35MtpStepResult,
        draft: HmQwen35MtpDraftResult,
    ) -> HmQwen35MtpVerifyResult:
        predicted = _token_ids_from_outputs(outputs.metadata)
        if predicted is None:
            values = np.asarray(outputs.logits)
            rows = values.reshape(-1, values.shape[-1]).astype(
                np.float32, copy=False
            )
            if rows.shape[0] < len(draft.tokens) + 1:
                raise ValueError("Verify logits do not cover Draft tokens and next token")
            predicted = np.array(
                [int(np.argmax(rows[index])) for index in range(rows.shape[0])]
            )
        if predicted.shape[0] < len(draft.tokens) + 1:
            raise ValueError("Verify logits do not cover Draft tokens and next token")
        accepted = 0
        for index, token in enumerate(draft.tokens):
            if int(predicted[index]) != token:
                break
            accepted += 1
        next_token = int(predicted[accepted])
        return HmQwen35MtpVerifyResult(
            draft.tokens,
            accepted,
            next_token,
            self.select_verify_hidden(outputs, accepted),
        )

    @staticmethod
    def select_verify_hidden(outputs: HmQwen35MtpStepResult, index: int) -> np.ndarray:
        return np.asarray(outputs.hidden)[:, index : index + 1, :].copy()

    def decode_text(self, state: HmQwen35MtpGenerationState, *, final: bool = False) -> str:
        text = self.tokenizer.decode(state.generated_ids, skip_special_tokens=True)
        delta = text[len(state.emitted_text) :]
        if final or (delta and _stable(delta[-1])):
            state.emitted_text = text
            return delta
        return ""

_MTP_PREFILL_SCOPE = "llm_mtp.mtp_prefill"


def _pick(names: tuple[str, ...], *keywords: str) -> str:
    for keyword in keywords:
        for name in names:
            if keyword in name:
                return name
    raise ValueError(f"missing Runtime tensor matching {keywords!r}")


def _pick_output(names: tuple[str, ...], *keywords: str) -> str:
    """Pick an output using the aliases used by the Qwen MTP graphs."""
    return _pick(names, *keywords)


def _find(names: tuple[str, ...], keyword: str) -> str | None:
    for name in names:
        if keyword in name:
            return name
    return None


def _scalar(names: tuple[str, ...], backend: PostMoBackend, model, *keywords: str) -> str:
    matches = []
    for name in names:
        info = backend.input_info(model, name)
        if int(np.prod(tuple(info.shape))) == 1 and any(keyword in name for keyword in keywords):
            matches.append(name)
    if len(matches) != 1:
        raise ValueError(f"expected one scalar tensor matching {keywords!r}, got {matches!r}")
    return matches[0]


class HmQwen35MtpModule:
    """Own MTP graphs, device caches, and committed context lengths."""

    def __init__(
        self,
        backend: PostMoBackend,
        prefill_path,
        prefill_mtp_path,
        decode_mtp_path,
        decode_verify_path,
        *,
        lora_path: str | Path | None = None,
        ndevice: int = 1,
        perf: PerfTracker | None = None,
        debug: bool = False,
        token_argmax_single: str | Path | None = None,
        token_argmax_sequence: str | Path | None = None,
    ) -> None:
        self.backend = backend
        self.perf = perf if perf is not None else backend.perf
        self.debug = debug
        self.context_length = 0
        self.mtp_context_length = 0
        self._draft_context_length = 0
        manager = backend.create_weight_manager(
            0 if ndevice == 1 else 0,
            device_ids=None if ndevice == 1 else tuple(range(ndevice)),
        )
        self.prefill_model = backend.load_model(prefill_path, model_category="llm_mtp", model_role="prefill", weight_manager=manager)
        self.mtp_prefill_model = backend.load_model(prefill_mtp_path, model_category="llm_mtp", model_role="mtp_prefill", weight_manager=manager)
        verify_dummy = tuple(
            name for name in backend.input_names(self.prefill_model)
            if "model_layers" in name and not self._is_lora_input(name)
        )
        self.verify_model = backend.load_model(decode_verify_path, model_category="llm_mtp", model_role="verify", weight_manager=manager, dummy_inputs=verify_dummy)
        self.draft_model = backend.load_model(decode_mtp_path, model_category="llm_mtp", model_role="draft", weight_manager=manager)
        self._describe_graphs()
        self._bind_caches()
        self._load_lora(lora_path)
        self._argmax_single = self._load_standalone_argmax(
            token_argmax_single,
            seq_len=1,
            role="sample",
        )
        self._argmax_sequence = self._load_standalone_argmax(
            token_argmax_sequence,
            seq_len=None,
            role="sample_sequence",
        )
        hmm = self._argmax_single or self._argmax_sequence
        if hmm is not None:
            self._argmax_vocab_size = hmm.vocab_size
            self._argmax_block_size = hmm.block_size
        else:
            self._argmax_vocab_size = int(
                self.backend.get_device_output(self.prefill_model, self.prefill_logits).info.shape[-1]
            )
            self._argmax_block_size = (
                self._block_size_from_model(self.draft_model, self._argmax_vocab_size)
                or self._block_size_from_model(self.verify_model, self._argmax_vocab_size)
                or self._block_size_from_sibling_hmm(decode_mtp_path)
                or self._block_size_from_sibling_hmm(decode_verify_path)
            )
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
            model_category="llm_mtp",
            model_role=role,
        )

    def _block_size_from_model(self, model, vocab_size: int) -> int | None:
        for name in self.backend.input_names(model):
            shape = tuple(int(dimension) for dimension in self.backend.input_info(model, name).shape)
            if len(shape) == 4 and shape[-2] * shape[-1] == vocab_size:
                return int(shape[-1])
        return None

    def _block_size_from_sibling_hmm(self, fused_path) -> int | None:
        fused = Path(fused_path)
        token_dir = fused.parent.parent / "token_argmax"
        if not token_dir.is_dir():
            return None
        for hmm in sorted(token_dir.glob("*_token_argmax_s*.hmm")):
            _, block = layout_from_model_info(self.backend.model_info(hmm))
            if block:
                return int(block)
        return None

    @staticmethod
    def _is_lora_input(name: str) -> bool:
        return (
            name.startswith("lora_input_")
            or "lora_bundle_piplined_te" in name
            or "lora_bundle_pipelined_te" in name
        )

    def _load_lora(self, lora_path: str | Path | None) -> None:
        self.lora_input_names = tuple(
            name for name in self.prefill_inputs if self._is_lora_input(name)
        )
        verify_inputs = set(self.verify_inputs)
        for name in self.lora_input_names:
            if name not in verify_inputs:
                raise RuntimeError(f"Verify model is missing LoRA input {name!r}")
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
            verify_info = self.backend.input_info(self.verify_model, name)
            if value.shape != tuple(verify_info.shape) or value.dtype != verify_info.dtype:
                raise RuntimeError(
                    f"Verify LoRA input {name!r} expects {tuple(verify_info.shape)} with dtype {verify_info.dtype}, "
                    f"got {value.shape} with dtype {value.dtype}"
                )
            values.append((name, value))
        # A missing or invalid later file must not partially switch adapters.
        for name, value in values:
            self.backend.initialize_host_input(self.prefill_model, name, value)
            self.backend.initialize_host_input(self.verify_model, name, value)
        self.lora_path = resolved_path
        self.clear_session()

    def _describe_graphs(self) -> None:
        b = self.backend
        self.prefill_inputs = b.input_names(self.prefill_model)
        self.prefill_outputs = b.output_names(self.prefill_model)
        self.mtp_inputs = b.input_names(self.mtp_prefill_model)
        self.mtp_outputs = b.output_names(self.mtp_prefill_model)
        self.verify_inputs = b.input_names(self.verify_model)
        self.verify_outputs = b.output_names(self.verify_model)
        self.draft_inputs = b.input_names(self.draft_model)
        self.draft_outputs = b.output_names(self.draft_model)
        self.prefill_embedding = _pick(self.prefill_inputs, "input_1", "embedding")
        self.prefill_length = int(b.input_info(self.prefill_model, self.prefill_embedding).shape[1])
        self.embedding_size = int(b.input_info(self.prefill_model, self.prefill_embedding).shape[-1])
        self.mtp_hidden = _pick(
            self.mtp_inputs,
            "hidden_states",
            "post_norm_hidden",
            "pre_norm_hidden",
        )
        self.mtp_embedding = _pick(self.mtp_inputs, "input_embedding", "next_token_embedding")
        self.mtp_prefill_length = int(b.input_info(self.mtp_prefill_model, self.mtp_hidden).shape[1])
        self.verify_embedding = _pick(self.verify_inputs, "input_1", "embedding")
        self.verify_length = int(b.input_info(self.verify_model, self.verify_embedding).shape[1])
        self.draft_hidden = _pick(
            self.draft_inputs,
            "hidden_states",
            "post_norm_hidden",
            "pre_norm_hidden",
        )
        self.draft_embedding = _pick(self.draft_inputs, "input_embedding", "next_token_embedding")
        self.draft_block_size = self.verify_length - 1
        self.prefill_valid = _pick(self.prefill_inputs, "valid_length", "past_seq")
        self.prefill_current = _pick(self.prefill_inputs, "current_length", "current_input")
        self.verify_valid = _pick(self.verify_inputs, "valid_length", "past_seq")
        self.verify_current = _pick(self.verify_inputs, "current_length", "current_input")
        self.mtp_valid = _scalar(self.mtp_inputs, b, self.mtp_prefill_model, "past_seq", "valid_length")
        self.mtp_current = _scalar(self.mtp_inputs, b, self.mtp_prefill_model, "current_")
        self.draft_valid = _scalar(self.draft_inputs, b, self.draft_model, "past_seq", "valid_length")
        self.draft_current = _scalar(self.draft_inputs, b, self.draft_model, "current_")
        self.prefill_positions = tuple(name for name in self.prefill_inputs if "position" in name)
        self.mtp_positions = tuple(name for name in self.mtp_inputs if "position" in name)
        self.verify_positions = tuple(name for name in self.verify_inputs if "position" in name)
        self.draft_positions = tuple(name for name in self.draft_inputs if "position" in name)
        kv = tuple(name for name in self.prefill_inputs if "model_layers" in name and not self._is_lora_input(name))
        self.context_max_length = int(b.input_info(self.prefill_model, kv[0]).shape[2])
        self.prefill_logits = _pick_output(self.prefill_outputs, "logits")
        self.prefill_hidden_out = _pick_output(
            self.prefill_outputs,
            "post_norm_hidden",
            "pre_norm_hidden",
            "hidden_states",
            "post_norm_out",
            "mtp_hidden_states",
        )
        self.verify_inv_block, self.verify_inv_offset = find_inv_outputs(self.verify_outputs)
        if self.verify_inv_block is None:
            self.verify_logits = _pick_output(self.verify_outputs, "logits")
        else:
            self.verify_logits = _find(self.verify_outputs, "logits")
        self.verify_hidden_out = _pick_output(
            self.verify_outputs,
            "post_norm_hidden",
            "pre_norm_hidden",
            "hidden_states",
            "post_norm_out",
            "mtp_hidden_states",
        )
        self.draft_inv_block, self.draft_inv_offset = find_inv_outputs(self.draft_outputs)
        if self.draft_inv_block is None:
            self.draft_logits = _pick_output(self.draft_outputs, "logits")
        else:
            self.draft_logits = _find(self.draft_outputs, "logits")
        self.draft_hidden_out = _pick_output(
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
        for name in tuple(name for name in self.prefill_inputs if "model_layers" in name and not self._is_lora_input(name)):
            verify_name = name if name in self.verify_inputs else _pick(self.verify_inputs, name)
            self.backend.bind_device_input(self.verify_model, verify_name, self.backend.get_device_input(self.prefill_model, name))
        self.backend.bind_device_input(self.draft_model, self.draft_key, self.backend.get_device_input(self.mtp_prefill_model, self.mtp_key))
        self.backend.bind_device_input(self.draft_model, self.draft_value, self.backend.get_device_input(self.mtp_prefill_model, self.mtp_value))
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
            output = self._local_state_output_name(name)
            ping = self.backend.get_device_input(self.prefill_model, name)
            if output in prefill_outputs:
                pong = self.backend.get_device_output(self.prefill_model, output)
            else:
                pong = self.backend.clone_tensor(ping)
            candidates = self._verify_state_candidates(name)
            if not candidates:
                raise ValueError(f"Verify model is missing local-state outputs for {name!r}")
            verify_buffers = tuple(
                self.backend.get_device_output(self.verify_model, candidate)
                for candidate in candidates
            )
            self._local_state_buffers[name] = (ping, pong, *verify_buffers)
            self._local_state_active[name] = 0
            self._verify_local_state_candidates[name] = candidates
            if name not in verify_inputs:
                raise ValueError(f"Verify model is missing local-state input {name!r}")
        self._rebind_local_states()

    @staticmethod
    def _local_state_output_name(name: str) -> str:
        return name.replace("past_conv_cache_", "conv_cache_out_").replace(
            "past_recurrent_state_", "recurrent_state_out_"
        )

    def _verify_state_candidates(self, input_name: str) -> tuple[str, ...]:
        prefix = self._local_state_output_name(input_name)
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
            free = [index for index in range(len(buffers)) if index != active]
            output = self._local_state_output_name(name)
            self.backend.bind_device_input(self.prefill_model, name, current)
            if output in prefill_outputs:
                prefill_next = free[0]
                self._prefill_local_state_next[name] = prefill_next
                self.backend.bind_device_output(
                    self.prefill_model, output, buffers[prefill_next]
                )
            self.backend.bind_device_input(self.verify_model, name, current)
            candidate_bindings = {}
            for candidate, buffer_index in zip(
                self._verify_local_state_candidates[name], free
            ):
                self.backend.bind_device_output(
                    self.verify_model, candidate, buffers[buffer_index]
                )
                candidate_bindings[candidate] = buffer_index
            self._verify_local_state_outputs[name] = candidate_bindings

    def _commit_prefill_local_states(self) -> None:
        prefill_outputs = set(self.prefill_outputs)
        for name in self._local_state_buffers:
            if self._local_state_output_name(name) in prefill_outputs:
                self._local_state_active[name] = self._prefill_local_state_next[name]
        self._rebind_local_states()

    def _restore_verify_cache_bindings(self) -> None:
        """Point verify local-state inputs back to the current Prefill caches."""
        self._rebind_local_states()

    @staticmethod
    def _positions(names, start: int, length: int) -> dict[str, np.ndarray]:
        values = np.arange(start, start + length, dtype=np.int32)
        return {name: values.copy() for name in names}

    def clear_session(self) -> None:
        for model, names in (
            (self.prefill_model, self.prefill_inputs),
            (self.mtp_prefill_model, self.mtp_inputs),
        ):
            for name in names:
                if self._is_lora_input(name):
                    continue
                if model is self.prefill_model and name in self._local_state_buffers:
                    continue
                if "cache" in name or "model_layers" in name or "recurrent_state" in name:
                    self.backend.zero_tensor(self.backend.get_device_input(model, name))
        for buffers in self._local_state_buffers.values():
            for cache in buffers:
                self.backend.zero_tensor(cache)
        for name in self._local_state_active:
            self._local_state_active[name] = 0
        self._restore_verify_cache_bindings()
        self.context_length = 0
        self.mtp_context_length = 0
        self._draft_context_length = 0

    def _run(self, model, values: dict[str, Any], path: str, outputs: tuple[str, ...]):
        del path
        if values:
            self.backend.set_host_inputs(model, values)
        self.backend.run(model)
        return tuple(self.backend.get_output(model, name) for name in outputs)

    def prefill(self, inputs: HmQwen35MtpPrefillInputs) -> HmQwen35MtpPrefillResult:
        ids = np.asarray(inputs.token_ids, dtype=np.int64).reshape(-1)
        embeddings = np.asarray(inputs.embeddings)
        if self.context_length + ids.size > self.context_max_length:
            raise ValueError("input exceeds model context length")
        last_logits = last_hidden = None
        pending_hidden = None
        for start in range(0, ids.size, self.prefill_length):
            current = min(self.prefill_length, ids.size - start)
            chunk = np.zeros((1, self.prefill_length, self.embedding_size), dtype=embeddings.dtype)
            chunk[:, :current] = embeddings[:, start : start + current]
            values = {
                self.prefill_embedding: chunk,
                self.prefill_valid: np.array([self.context_length + start], dtype=np.int32),
                self.prefill_current: np.array([current], dtype=np.int32),
                **self._positions(self.prefill_positions, self.context_length + start, self.prefill_length),
            }
            mask = _pick(self.prefill_inputs, "linear_attn_mask", "attention_mask")
            values[mask] = np.concatenate((np.ones((1, current), np.float16), np.zeros((1, self.prefill_length - current), np.float16)), axis=1)
            outputs = self._run(self.prefill_model, values, "llm_mtp.prefill", (self.prefill_logits, self.prefill_hidden_out))
            last_logits, hidden = outputs
            self._commit_prefill_local_states()
            last_hidden = np.asarray(hidden)[:, current - 1 : current, :].copy()
            hidden_parts = [] if pending_hidden is None else [pending_hidden]
            embedding_parts = [] if pending_hidden is None else [embeddings[:, start : start + 1]]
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
                    **self._positions(self.mtp_positions, self.mtp_context_length, self.mtp_prefill_length),
                }
                with self.perf.scope(_MTP_PREFILL_SCOPE):
                    self._run(
                        self.mtp_prefill_model,
                        mtp_values,
                        _MTP_PREFILL_SCOPE,
                        (),
                    )
                self.mtp_context_length += merged_length
            pending_hidden = last_hidden
        if last_logits is None or last_hidden is None:
            raise ValueError("empty prompt is not supported")
        self.context_length += int(ids.size)
        self._draft_context_length = self.mtp_context_length
        return HmQwen35MtpPrefillResult(np.asarray(last_logits), last_hidden)

    def mtp_prefill(self, inputs: dict[str, Any]) -> None:
        hidden = np.asarray(inputs["hidden_states"])
        ids = np.asarray(inputs["token_ids"], dtype=np.int64).reshape(-1)
        current = ids.size
        padded_hidden = np.zeros((1, self.mtp_prefill_length, self.embedding_size), np.float16)
        padded_hidden[:, :current] = hidden
        token_embeddings = np.asarray(inputs["embeddings"])
        padded_embedding = np.zeros((1, self.mtp_prefill_length, self.embedding_size), np.float16)
        padded_embedding[:, :current] = token_embeddings
        values = {
            self.mtp_hidden: padded_hidden,
            self.mtp_embedding: padded_embedding,
            self.mtp_valid: np.array([self.mtp_context_length], np.int32),
            self.mtp_current: np.array([current], np.int32),
            **self._positions(self.mtp_positions, self.mtp_context_length, self.mtp_prefill_length),
        }
        with self.perf.scope(_MTP_PREFILL_SCOPE):
            self._run(
                self.mtp_prefill_model,
                values,
                _MTP_PREFILL_SCOPE,
                (),
            )
        self.mtp_context_length += current
        self._draft_context_length = self.mtp_context_length

    def _pack_inv(self, inv_block, inv_offset, hmm=None):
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

    def draft(self, inputs: dict[str, Any]) -> HmQwen35MtpStepResult:
        hidden = np.asarray(inputs["hidden_state"])
        token_embedding = np.asarray(inputs["token_embedding"])
        position = self._draft_context_length
        values = {
            self.draft_hidden: hidden,
            self.draft_embedding: token_embedding,
            self.draft_valid: np.array([position], np.int32),
            self.draft_current: np.array([1], np.int32),
            **self._positions(self.draft_positions, position, 1),
        }
        self.backend.set_host_inputs(self.draft_model, values)
        self.backend.run(self.draft_model)
        logits = None
        metadata = {}
        if self.draft_inv_block is not None:
            metadata = self._pack_inv(
                self.backend.get_output(self.draft_model, self.draft_inv_block),
                self.backend.get_output(self.draft_model, self.draft_inv_offset),
            )
        elif self._argmax_single is not None:
            metadata = self._run_standalone_inv(
                self._argmax_single,
                self.backend.get_device_output(self.draft_model, self.draft_logits),
            )
        if not metadata:
            logits = np.asarray(self.backend.get_output(self.draft_model, self.draft_logits))
        hidden_out = np.asarray(self.backend.get_output(self.draft_model, self.draft_hidden_out))
        self._draft_context_length += 1
        return HmQwen35MtpStepResult(logits, hidden_out[:, -1:, :].copy(), metadata)

    def verify(self, inputs: dict[str, Any]) -> HmQwen35MtpStepResult:
        embeddings = np.asarray(inputs["embeddings"])
        position = self.context_length
        values = {
            self.verify_embedding: embeddings,
            self.verify_valid: np.array([position], np.int32),
            self.verify_current: np.array([self.verify_length], np.int32),
            **self._positions(self.verify_positions, position, self.verify_length),
        }
        mask = _pick(self.verify_inputs, "linear_attn_mask", "attention_mask")
        values[mask] = np.ones((1, self.verify_length), np.float16)
        self.backend.set_host_inputs(self.verify_model, values)
        self.backend.run(self.verify_model)
        logits = None
        metadata = {}
        if self.verify_inv_block is not None:
            metadata = self._pack_inv(
                self.backend.get_output(self.verify_model, self.verify_inv_block),
                self.backend.get_output(self.verify_model, self.verify_inv_offset),
            )
        elif self._argmax_sequence is not None:
            metadata = self._run_standalone_inv(
                self._argmax_sequence,
                self.backend.get_device_output(self.verify_model, self.verify_logits),
            )
        if not metadata:
            logits = np.asarray(self.backend.get_output(self.verify_model, self.verify_logits))
        hidden = np.asarray(self.backend.get_output(self.verify_model, self.verify_hidden_out))
        return HmQwen35MtpStepResult(logits, hidden, metadata)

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

_E2E_SCOPE = "llm_mtp.e2e"
_TTFT_SCOPE = "llm_mtp.ttft"


class HmQwen35MtpEngine:
    """Own speculative scheduling; the Module owns Runtime state and caches."""

    def __init__(
        self,
        prefill_path,
        prefill_mtp_path,
        decode_mtp_path,
        decode_verify_path,
        embedding_path,
        tokenizer_path,
        *,
        lora_path=None,
        token_argmax_single=None,
        token_argmax_sequence=None,
        ndevice: int = 1,
        batch: int = 1,
        perf: bool | PerfTracker = False,
        debug: bool = False,
    ) -> None:
        if batch != 1:
            raise ValueError("HmQwen35MtpEngine only supports batch=1")
        self.perf = perf if isinstance(perf, PerfTracker) else PerfTracker.create(bool(perf))
        from postmo_engine.backend import TcimBackend

        backend = TcimBackend(perf=self.perf)
        self.module = HmQwen35MtpModule(
            backend,
            prefill_path,
            prefill_mtp_path,
            decode_mtp_path,
            decode_verify_path,
            ndevice=ndevice,
            perf=self.perf,
            debug=debug,
            lora_path=lora_path,
            token_argmax_single=token_argmax_single,
            token_argmax_sequence=token_argmax_sequence,
        )
        self.process = HmQwen35MtpProcess(
            tokenizer_path,
            embedding_path,
            self.module.embedding_size,
            perf=self.perf,
        )
        self.state = HmQwen35MtpGenerationState()

    @property
    def context_length(self) -> int:
        return self.module.context_length

    def clear_session(self) -> None:
        self.module.clear_session()
        self.state = HmQwen35MtpGenerationState()

    def _draft(self) -> HmQwen35MtpDraftResult:
        drafts = []
        token = self.state.pending_token
        hidden = self.state.draft_anchor_hidden
        if token is None or hidden is None:
            raise RuntimeError("draft requires a pending token and anchor hidden state")
        with self.perf.scope("llm_mtp.draft"):
            for _ in range(self.module.draft_block_size):
                result = self.module.draft(
                    self.process.build_draft_inputs(
                        hidden,
                        token,
                    )
                )
                token = self.process.argmax_draft_outputs(result)
                drafts.append(token)
                hidden = result.hidden
        return HmQwen35MtpDraftResult(tuple(drafts))

    def _verify(self, draft: HmQwen35MtpDraftResult) -> HmQwen35MtpVerifyResult:
        with self.perf.scope("llm_mtp.verify"):
            tokens = [self.state.pending_token, *draft.tokens]
            result = self.module.verify(
                self.process.build_verify_inputs(tokens)
            )
            return self.process.verify_speculative(result, draft)

    def generate(self, prompt: str, *, max_new_tokens: int | None = None, keep_history: bool = False, system_prompt: str | None = None) -> Iterator[str]:
        if keep_history:
            raise NotImplementedError("Qwen3.5 MTP history is not supported")
        limit = max_new_tokens or self.module.context_max_length
        if limit <= 0:
            raise ValueError("max_new_tokens must be greater than zero")
        self.perf.reset(preserve_prefixes=("llm_mtp.load",))
        self.clear_session()
        self.perf.start(_E2E_SCOPE)
        self.perf.start(_TTFT_SCOPE)
        ttft_open = e2e_open = True
        rounds = draft_total = accepted_total = 0
        try:
            request = self.process.preprocess(prompt, system_prompt or "You are a helpful assistant.")
            with self.perf.scope("llm_mtp.prefill"):
                prefill = self.module.prefill(
                    self.process.build_prefill_inputs(request)
                )
            self.state.pending_token = self.process.argmax_prefill_outputs(
                prefill,
                self.module.prefill_length,
                int(request.input_ids.size),
            )
            self.state.draft_anchor_hidden = prefill.anchor_hidden
            initial_mtp_prefill_tokens = self.module.mtp_context_length
            self.perf.end(_TTFT_SCOPE)
            ttft_open = False
            if self.state.pending_token in self.process.stop_token_ids:
                self.state.finish_reason = "stop"
                self.state.pending_token = None
            else:
                self.state.generated_ids.append(self.state.pending_token)
                text = self.process.decode_text(self.state)
                if text:
                    self.perf.end(_E2E_SCOPE)
                    e2e_open = False
                    yield text
                    self.perf.start(_E2E_SCOPE)
                    e2e_open = True
            while self.state.pending_token is not None and len(self.state.generated_ids) < limit:
                if (
                    self.module.context_length + self.module.verify_length
                    > self.module.context_max_length
                ):
                    self.state.finish_reason = "context_capacity"
                    break
                rounds += 1
                draft = self._draft()
                draft_total += len(draft.tokens)
                result = self._verify(draft)
                accepted_total += result.accepted_count
                candidates = [*result.draft_tokens[: result.accepted_count], result.next_token]
                candidates = candidates[: max(0, limit - len(self.state.generated_ids))]
                eos_index = next(
                    (index for index, token in enumerate(candidates) if token in self.process.stop_token_ids),
                    None,
                )
                visible = candidates if eos_index is None else candidates[:eos_index]
                accepted_steps = 1 + min(result.accepted_count, len(visible))
                self.module.commit_verify_cache(accepted_steps)
                continues = (
                    eos_index is None
                    and candidates
                    and candidates[-1] == result.next_token
                    and len(self.state.generated_ids) + len(visible) < limit
                )
                self.state.pending_token = result.next_token if continues else None
                self.state.draft_anchor_hidden = result.next_hidden if continues else None
                for token in visible:
                    self.state.generated_ids.append(token)
                    text = self.process.decode_text(self.state)
                    if text:
                        self.perf.end(_E2E_SCOPE)
                        e2e_open = False
                        yield text
                        self.perf.start(_E2E_SCOPE)
                        e2e_open = True
                if eos_index is not None:
                    self.state.finish_reason = "stop"
            remainder = self.process.decode_text(self.state, final=True)
            if remainder:
                self.perf.end(_E2E_SCOPE)
                e2e_open = False
                yield remainder
                self.perf.start(_E2E_SCOPE)
                e2e_open = True
            self.perf.set_metrics(
                "llm_mtp",
                input_tokens=int(request.input_ids.size),
                output_tokens=len(self.state.generated_ids),
                decode_tokens=max(0, len(self.state.generated_ids) - 1),
                mtp_prefill_tokens=initial_mtp_prefill_tokens,
                verify_tokens=rounds * self.module.verify_length,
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


__all__ = [
    "HmQwen35MtpDraftResult",
    "HmQwen35MtpEngine",
    "HmQwen35MtpGenerationState",
    "HmQwen35MtpModule",
    "HmQwen35MtpPrefillInputs",
    "HmQwen35MtpPrefillResult",
    "HmQwen35MtpPreparedRequest",
    "HmQwen35MtpProcess",
    "HmQwen35MtpStepResult",
    "HmQwen35MtpVerifyResult",
]

