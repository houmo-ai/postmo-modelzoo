# Copyright (c) 2026 HOUMO AI
#
# File: dense.py
# Description:
#   From-scratch Qwen3.5 dense engine (standard + MoE packages). Drives
#   prefill/decode HMM graphs directly via tcim_lite — chunked prefill,
#   single-step decode, device KV-cache binding, conv/recurrent ping-pong
#   buffers, on-device argmax (fused inv outputs or standalone HMM), and
#   host-side sampling. Same public surface the adapter layer needs:
#   ``generate()``, ``.perf``, ``.last_result``, ``.process``.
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
"""From-scratch Qwen3.5 dense engine (standard + MoE packages).

Drives prefill/decode HMM graphs directly via tcim_lite — chunked prefill,
single-step decode, device KV-cache binding, conv/recurrent ping-pong
buffers, on-device argmax (fused inv outputs or standalone HMM), and
host-side sampling. Same public surface the adapter layer needs:
``generate()``, ``.perf``, ``.last_result``, ``.process``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from postmo_bench.engine import argmax as _argmax
from postmo_bench.engine import graphs, sampler, tcim
from postmo_bench.engine import vision as _vision
from postmo_bench.engine.perf import Perf, timed
from postmo_bench.engine.textside import TextSide


class StopReason(str, Enum):
    EOS = "eos"
    MAX_NEW_TOKENS = "max_new_tokens"
    CONTEXT_CAPACITY = "context_capacity"


@dataclass
class OutputChunk:
    text_delta: str = ""
    token_ids: tuple[int, ...] = ()
    is_final: bool = False
    stop_reason: StopReason | None = None


@dataclass
class RequestResult:
    stop_reason: StopReason
    input_tokens: int
    sampled_tokens: int
    visible_tokens: int


def _state_out_name(name: str) -> str:
    return name.replace("past_conv_cache_", "conv_cache_out_").replace(
        "past_recurrent_state_", "recurrent_state_out_"
    )


def _pad_positions(value: np.ndarray, length: int, dtype: Any) -> np.ndarray:
    array = np.ascontiguousarray(np.asarray(value), dtype=dtype)
    if array.shape[-1] == length:
        return array
    if array.ndim == 1:
        return np.pad(array, (0, length - array.shape[-1]))
    pad_width = [(0, 0)] * array.ndim
    pad_width[-1] = (0, length - array.shape[-1])
    return np.pad(array, pad_width)


class QwenDenseEngine:
    """Self-contained dense engine: tokenizer + embedding + prefill/decode."""

    def __init__(
        self,
        prefill_path: str | Path,
        decode_path: str | Path,
        *,
        tokenizer_path: str | Path,
        embedding_path: str | Path,
        ndevice: int = 1,
        device_id: int = 0,
        sampling_params: sampler.SamplingParams | None = None,
        token_argmax_single: str | Path | None = None,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        lora_path: str | Path | None = None,
        perf: Perf | None = None,
    ) -> None:
        self.perf = perf or Perf(enabled=True)
        rt = tcim.runtime()
        self._rt = rt
        self.device_id = int(device_id)
        self.ndevice = int(ndevice)
        manager = tcim.create_weight_manager(
            rt,
            ndevice,
            (self.device_id,) if ndevice == 1 else tuple(range(ndevice)),
        )
        self._manager = manager
        self.prefill_signature = graphs.parse_signature(tcim.model_info(rt, prefill_path))
        self.decode_signature = graphs.parse_signature(tcim.model_info(rt, decode_path))
        if self.prefill_signature.embedding_size != self.decode_signature.embedding_size:
            raise ValueError("Prefill and Decode embedding sizes differ")
        if self.prefill_signature.context_max_length != self.decode_signature.context_max_length:
            raise ValueError("Prefill and Decode context lengths differ")
        if self.decode_signature.embeddings.shape[1] != 1:
            raise ValueError("Decode embedding sequence length must be 1")

        tcim.prepare_model_group(
            rt, manager, (str(prefill_path), str(decode_path))
        )
        with timed(self.perf, "llm.prefill.load_model"):
            self.prefill_model = tcim.load_model(rt, prefill_path, manager)
        with timed(self.perf, "llm.decode.load_model"):
            self.decode_model = tcim.load_model(
                rt,
                decode_path,
                manager,
                dummy_inputs=self.prefill_signature.kv_inputs,
            )
        self._decode_inv_block, self._decode_inv_offset = _argmax.find_inv_outputs(
            tcim.output_names(self.decode_model)
        )
        self._bind_caches()
        self.vision_min_pixels = int(vision_min_pixels)
        self.num_position_embeddings = int(num_position_embeddings)
        self.visual_rope_cache_length = int(visual_rope_cache_length)
        self.patch_size = int(patch_size)
        self._load_vision(vision_paths or {})
        self._load_lora(lora_path)
        self._argmax_single = None
        if token_argmax_single is not None:
            with timed(self.perf, "llm.sample.load_model"):
                self._argmax_single = _argmax.StandaloneArgmax(
                    rt,
                    token_argmax_single,
                    tcim.create_weight_manager(rt, 1, (self.device_id,)),
                )
        if self._argmax_single is not None:
            self._argmax_vocab_size = self._argmax_single.vocab_size
            self._argmax_block_size = self._argmax_single.block_size
        else:
            self._argmax_vocab_size = (
                self.decode_signature.vocab_size or self.prefill_signature.vocab_size
            )
            self._argmax_block_size = self.decode_signature.argmax_block_size
            if self._argmax_block_size is None:
                self._argmax_block_size = self._probe_argmax_block(decode_path)

        self.process = TextSide(
            tokenizer_path,
            embedding_path,
            embedding_size=self.prefill_signature.embedding_size,
            vision_min_pixels=self.vision_min_pixels,
            vision_max_pixels=self.vision_max_pixels,
            patch_size=self.patch_size,
        )
        self.sampling_params = sampling_params or sampler.SamplingParams()
        if self._device_argmax_loaded() and not sampler.is_pure_greedy(
            self.sampling_params
        ):
            raise ValueError(
                "on-device argmax (Scheme A/B) requires pure greedy sampling "
                "(do_argmax=True, top_k in (None, 1), top_p=1, temperature=1)"
            )
        self.last_result: RequestResult | None = None
        self.context_length = 0
        self.clear_session()

    # ------------------------------------------------------------------
    # loading helpers
    # ------------------------------------------------------------------

    def _probe_argmax_block(self, decode_path: str | Path) -> int | None:
        token_dir = Path(decode_path).parent / "token_argmax"
        if not token_dir.is_dir():
            token_dir = Path(decode_path).parent.parent / "token_argmax"
        if not token_dir.is_dir():
            return None
        for hmm in sorted(token_dir.glob("*_token_argmax_s*.hmm")):
            _, block = _argmax.layout_from_model_info(tcim.model_info(self._rt, hmm))
            if block:
                return int(block)
        return None

    def _load_vision(self, vision_paths: dict[int, str]) -> None:
        # Gear models are loaded lazily in run_vision: eager-loading every
        # *_visual_m* graph at init can exceed a single device's memory on
        # large packages (e.g. the 27b 1chip dflash2 artifact), while
        # text-only runs never need them.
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
        with timed(self.perf, f"llm.vision_m{gear}.load_model"):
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
            raise ValueError("no Vision models are loaded")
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
            with timed(self.perf, f"llm.vision_m{gear}.set_input"):
                tcim.set_host_inputs(model, values)
            with timed(self.perf, f"llm.vision_m{gear}.run"):
                tcim.run_model(model)
            with timed(self.perf, f"llm.vision_m{gear}.get_output"):
                output = tcim.get_output(model, tcim.output_names(model)[0])
            output = np.asarray(output)
            outputs.append(output.reshape(-1, output.shape[-1])[:valid_tokens])
        return np.concatenate(outputs, axis=0)

    @staticmethod
    def _is_lora_input(name: str) -> bool:
        return "lora_bundle_piplined_te" in name or "lora_bundle_pipelined_te" in name

    def _load_lora(self, lora_path: str | Path | None) -> None:
        self.lora_input_names = tuple(
            name
            for name in tcim.input_names(self.prefill_model)
            if self._is_lora_input(name)
        )
        decode_inputs = set(tcim.input_names(self.decode_model))
        for name in self.lora_input_names:
            if name not in decode_inputs:
                raise RuntimeError(f"Decode model is missing LoRA input {name!r}")
            tensor = self.prefill_model.get_dev_input(name)
            self.decode_model.set_dev_input(name, tensor)
        self.lora_path = None
        if self.lora_input_names:
            self.reset_lora(lora_path)

    def reset_lora(self, lora_path: str | Path | None) -> None:
        self.lora_path = None if lora_path is None else Path(lora_path).resolve()
        for name in self.lora_input_names:
            info = tcim.input_info(self.prefill_model, name)
            if self.lora_path is None:
                value = np.zeros(tuple(int(d) for d in info.shape), dtype=np.dtype(info.dtype))
            else:
                value = np.load(self.lora_path / f"{name}.npy")
            self.prefill_model.set_input(name, np.ascontiguousarray(value))
        self.clear_session()

    def _bind_caches(self) -> None:
        for name in self.prefill_signature.kv_inputs:
            cache = self.prefill_model.get_dev_input(name)
            self.decode_model.set_dev_input(name, cache)

        prefill_outputs = set(tcim.output_names(self.prefill_model))
        decode_outputs = set(tcim.output_names(self.decode_model))
        self._local_state_buffers: dict[str, tuple[Any, Any]] = {}
        self._local_state_active: dict[str, int] = {}
        local_names = (
            self.prefill_signature.conv_inputs + self.prefill_signature.recurrent_inputs
        )
        for name in local_names:
            output = _state_out_name(name)
            ping = self.prefill_model.get_dev_input(name)
            if output in prefill_outputs:
                pong = self.prefill_model.get_dev_output(output)
            elif output in decode_outputs:
                pong = self.decode_model.get_dev_output(output)
            else:
                raise ValueError(f"Local-state output {output!r} is missing")
            self._local_state_buffers[name] = (ping, pong)
            self._local_state_active[name] = 0
        self._rebind_local_states()

    def _rebind_local_states(self) -> None:
        prefill_inputs = set(tcim.input_names(self.prefill_model))
        prefill_outputs = set(tcim.output_names(self.prefill_model))
        decode_inputs = set(tcim.input_names(self.decode_model))
        decode_outputs = set(tcim.output_names(self.decode_model))
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            current = buffers[active]
            next_buffer = buffers[1 - active]
            output = _state_out_name(name)
            if name in prefill_inputs:
                self.prefill_model.set_dev_input(name, current)
            if output in prefill_outputs:
                self.prefill_model.set_dev_output(output, next_buffer)
            if name in decode_inputs:
                self.decode_model.set_dev_input(name, current)
            if output in decode_outputs:
                self.decode_model.set_dev_output(output, next_buffer)

    def _commit_local_states(self, produced: tuple[str, ...]) -> None:
        produced_set = set(produced)
        for name in self._local_state_buffers:
            if _state_out_name(name) in produced_set:
                self._local_state_active[name] = 1 - self._local_state_active[name]
        self._rebind_local_states()

    def clear_session(self) -> None:
        for name in self.prefill_signature.kv_inputs:
            tcim.zero_tensor(self.prefill_model.get_dev_input(name))
        for buffers in self._local_state_buffers.values():
            for cache in buffers:
                tcim.zero_tensor(cache)
        for name in self._local_state_active:
            self._local_state_active[name] = 0
        self._rebind_local_states()
        self.context_length = 0

    # ------------------------------------------------------------------
    # graph io
    # ------------------------------------------------------------------

    @property
    def context_max_length(self) -> int:
        return self.prefill_signature.context_max_length

    @property
    def remaining_context(self) -> int:
        return self.context_max_length - self.context_length

    @property
    def embedding_size(self) -> int:
        return self.prefill_signature.embedding_size

    @property
    def prefill_length(self) -> int:
        return self.prefill_signature.prefill_length

    def _device_argmax_loaded(self) -> bool:
        return bool(self._decode_inv_block or self._argmax_single)

    def _chunk_values(
        self,
        embeddings: np.ndarray,
        positions: np.ndarray,
        attention_mask: np.ndarray,
        valid_length: int,
        current_length: int,
    ) -> dict[str, Any]:
        sig = self.prefill_signature
        sequence = sig.prefill_length
        padded_embeddings = np.zeros(
            (1, sequence, sig.embedding_size), dtype=sig.embeddings.dtype
        )
        padded_embeddings[:, :current_length] = embeddings
        padded_positions = _pad_positions(positions, sequence, sig.time_positions.dtype)
        if padded_positions.ndim == 1:
            padded_positions = np.broadcast_to(padded_positions, (3, sequence)).copy()
        mask = np.zeros((1, sequence), dtype=sig.attention_mask.dtype)
        mask[:, :current_length] = attention_mask
        return {
            sig.embeddings.name: padded_embeddings,
            sig.time_positions.name: padded_positions[0],
            sig.height_positions.name: padded_positions[1],
            sig.width_positions.name: padded_positions[2],
            sig.valid_length.name: np.array([valid_length], dtype=sig.valid_length.dtype),
            sig.current_length.name: np.array([current_length], dtype=sig.current_length.dtype),
            sig.attention_mask.name: mask,
        }

    def _prefill(
        self,
        embeddings: np.ndarray,
        positions: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        """Chunked prefill; returns last-chunk logits (host array)."""
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        input_length = int(embeddings.shape[1])
        if self.context_length + input_length > self.context_max_length:
            raise ValueError("input exceeds model context length")
        sig = self.prefill_signature
        logits = None
        chunk_count = (input_length + self.prefill_length - 1) // self.prefill_length
        for chunk_index, start in enumerate(range(0, input_length, self.prefill_length)):
            is_final = chunk_index == chunk_count - 1
            current = min(self.prefill_length, input_length - start)
            chunk_embeddings = embeddings[:, start : start + current]
            if positions is None:
                chunk_positions = np.arange(
                    self.context_length + start,
                    self.context_length + start + current,
                    dtype=sig.time_positions.dtype,
                )
            else:
                chunk_positions = positions[..., start : start + current] + self.context_length
            chunk_mask = attention_mask[:, start : start + current]
            values = self._chunk_values(
                chunk_embeddings,
                chunk_positions,
                chunk_mask,
                valid_length=self.context_length + start,
                current_length=current,
            )
            with timed(self.perf, "llm.prefill.set_input"):
                tcim.set_host_inputs(self.prefill_model, values)
            with timed(self.perf, "llm.prefill.run"):
                tcim.run_model(self.prefill_model)
            if is_final:
                with timed(self.perf, "llm.prefill.get_output"):
                    logits = tcim.get_output(self.prefill_model, sig.logits.name)
            self._commit_local_states(tcim.output_names(self.prefill_model))
        self.context_length += input_length
        return logits

    def _decode(self, embedding: np.ndarray, position: int) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Single decode step; returns (host_logits_or_None, inv_metadata)."""
        if self.remaining_context <= 0:
            raise ValueError("input exceeds model context length")
        sig = self.decode_signature
        values = {
            sig.embeddings.name: embedding.astype(sig.embeddings.dtype, copy=False),
            sig.time_positions.name: np.array([position], dtype=sig.time_positions.dtype),
            sig.height_positions.name: np.array([position], dtype=sig.height_positions.dtype),
            sig.width_positions.name: np.array([position], dtype=sig.width_positions.dtype),
            sig.valid_length.name: np.array([self.context_length], dtype=sig.valid_length.dtype),
            sig.current_length.name: np.array([1], dtype=sig.current_length.dtype),
            sig.attention_mask.name: np.ones((1, 1), dtype=sig.attention_mask.dtype),
        }
        with timed(self.perf, "llm.decode.set_input"):
            tcim.set_host_inputs(self.decode_model, values)
        with timed(self.perf, "llm.decode.run"):
            tcim.run_model(self.decode_model)
        logits = None
        metadata: dict[str, Any] = {}
        with timed(self.perf, "llm.decode.get_output"):
            if self._decode_inv_block is not None:
                inv_block = tcim.get_output(self.decode_model, self._decode_inv_block)
                inv_offset = tcim.get_output(self.decode_model, self._decode_inv_offset)
                metadata = {
                    _argmax.INV_BLOCK_KEYWORD: inv_block,
                    _argmax.INV_OFFSET_KEYWORD: inv_offset,
                    "vocab_size": int(self._argmax_vocab_size),
                    "block_size": int(self._argmax_block_size),
                }
            elif self._argmax_single is not None:
                device_logits = self.decode_model.get_dev_output(sig.logits.name)
                tokens = self._argmax_single.run(device_logits)
                if tokens is not None:
                    metadata = {"tokens": tokens}
            if not metadata:
                logits = tcim.get_output(self.decode_model, sig.logits.name)
        self._commit_local_states(tcim.output_names(self.decode_model))
        self.context_length += 1
        return logits, metadata

    def _sample_decode(
        self,
        logits: np.ndarray | None,
        metadata: dict[str, Any],
        previous: tuple[int, ...],
        rng: np.random.Generator,
    ) -> int:
        if metadata:
            if "tokens" in metadata:
                return int(np.asarray(metadata["tokens"]).reshape(-1)[-1])
            rebuilt = _argmax.rebuild_tokens(
                metadata[_argmax.INV_BLOCK_KEYWORD],
                metadata[_argmax.INV_OFFSET_KEYWORD],
                vocab_size=metadata["vocab_size"],
                block_size=metadata["block_size"],
            )
            return int(rebuilt.reshape(-1)[-1])
        return sampler.sample(logits, self.sampling_params, previous, rng)

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        system_prompt: str | None = None,
        images: Any = None,
        keep_history: bool = False,
    ) -> Iterator[OutputChunk]:
        if keep_history:
            raise NotImplementedError("history is not supported")
        if images and not self.vision_gears:
            raise ValueError("no Vision models are loaded")
        params = self.sampling_params
        rng = sampler.make_rng(params)
        self.last_result = None
        sampled: list[int] = []
        visible: list[int] = []
        emitted_text = ""
        emitted_count = 0
        stop_reason = StopReason.MAX_NEW_TOKENS
        self.perf.start("llm.e2e")
        self.perf.start("llm.ttft")
        ttft_open = e2e_open = True
        completed = False
        try:
            if not keep_history:
                self.clear_session()
            prepared = self.process.prepare(
                prompt, system_prompt=system_prompt, images=images
            )
            rope_delta = 0
            if prepared.uses_vision:
                prepared, rope_delta = self._vision_merge(prepared)
            with self.perf.scope("llm.prefill"):
                logits = self._prefill(
                    prepared.embeddings,
                    prepared.positions,
                    prepared.attention_mask,
                )
            token = self._sample_prefill(logits, rng)
            sampled.append(token)
            self.perf.end("llm.ttft")
            ttft_open = False
            if token in self.process.eos_token_ids:
                stop_reason = StopReason.EOS
            else:
                visible.append(token)
                emitted_text, emitted_count = yield from self._emit_and_mark(
                    visible, emitted_text, emitted_count, e2e_open
                )
            while stop_reason is not StopReason.EOS and (
                max_new_tokens is None or len(sampled) < max_new_tokens
            ):
                if self.remaining_context <= 0:
                    stop_reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope("llm.decode"):
                    embedding = self.process.embed_token(token)
                    position = self.context_length + rope_delta
                    logits, metadata = self._decode(embedding, position)
                token = self._sample_decode(logits, metadata, tuple(sampled), rng)
                sampled.append(token)
                if token in self.process.eos_token_ids:
                    stop_reason = StopReason.EOS
                    break
                visible.append(token)
                emitted_text, emitted_count = yield from self._emit_and_mark(
                    visible, emitted_text, emitted_count, e2e_open
                )
            remainder = self.process.decode_text(
                tuple(visible), emitted_text, final=True
            )
            if remainder:
                chunk = OutputChunk(
                    text_delta=remainder,
                    token_ids=tuple(visible[emitted_count:]),
                )
                emitted_text += remainder
                emitted_count = len(visible)
                if e2e_open:
                    self.perf.end("llm.e2e")
                e2e_open = False
                yield chunk
                self.perf.start("llm.e2e")
                e2e_open = True
            self.last_result = RequestResult(
                stop_reason=stop_reason,
                input_tokens=prepared.input_length,
                sampled_tokens=len(sampled),
                visible_tokens=len(visible),
            )
            self.perf.set_metrics(
                "llm",
                input_tokens=prepared.input_length,
                output_tokens=len(sampled),
                decode_tokens=len(sampled) - 1,
            )
            completed = True
            if e2e_open:
                self.perf.end("llm.e2e")
            e2e_open = False
            yield OutputChunk(is_final=True, stop_reason=stop_reason)
        finally:
            if ttft_open:
                self.perf.end("llm.ttft")
            if e2e_open:
                self.perf.end("llm.e2e")
            if not completed:
                self.clear_session()

    def _sample_prefill(self, logits: np.ndarray, rng: np.random.Generator) -> int:
        return sampler.sample(logits, self.sampling_params, (), rng)

    def _emit_and_mark(
        self,
        visible: list[int],
        emitted_text: str,
        emitted_count: int,
        e2e_open: bool,
    ) -> Iterator[tuple[str, int]]:
        """Emit the next text chunk if the delta ends at a stable char.

        Mirrors the vendored engine: the e2e scope is closed while the
        chunk is yielded to the caller and reopened after resumption.
        """
        delta = self.process.decode_text(tuple(visible), emitted_text)
        if not delta:
            return emitted_text, emitted_count
        chunk = OutputChunk(
            text_delta=delta,
            token_ids=tuple(visible[emitted_count:]),
        )
        if e2e_open:
            self.perf.end("llm.e2e")
        yield chunk
        self.perf.start("llm.e2e")
        return emitted_text + delta, len(visible)

    def _vision_merge(self, prepared: Any) -> tuple[Any, int]:
        """Run vision gears, splice features into the token embeddings,
        and rebuild M-RoPE positions. Returns (prepared, rope_delta)."""
        vision_output = self.run_vision(
            prepared.vision_values,
            prepared.image_grid_thw,
        )
        image_token_id = self.process.image_token_id
        merged = _vision.merge_vision_embeddings(
            prepared.input_ids,
            prepared.embeddings,
            vision_output,
            image_token_id,
        )
        positions, rope_delta = _vision.build_vision_positions(
            prepared.input_ids,
            prepared.image_grid_thw,
            prepared.attention_mask,
            image_token_id,
        )
        prepared = replace(
            prepared,
            embeddings=merged,
            positions=np.asarray(positions, dtype=prepared.positions.dtype),
        )
        return prepared, rope_delta


def resolve_graph(
    model_dir: str | Path,
    prefix: str,
    role: str,
    suffixes: tuple[str, ...],
) -> Path:
    """Find exactly one ``{prefix}_{role}{suffix}`` graph under model_dir."""
    root = Path(model_dir)
    candidates = [
        p for suffix in suffixes for p in root.rglob(f"{prefix}_{role}{suffix}")
    ]
    if len(candidates) != 1:
        candidates = [
            p for suffix in suffixes for p in root.rglob(f"*_{role}{suffix}")
        ]
    if len(candidates) != 1:
        raise ValueError(
            f"cannot resolve graph role {role!r} under {root}: {candidates}"
        )
    return candidates[0]


def suffixes_for(rt: Any, ndevice: int) -> tuple[str, ...]:
    suffixes = graphs.model_suffixes(rt)
    if ndevice == 1:
        return tuple(s for s in suffixes if s != ".hmms")
    return suffixes


def from_model_dir(
    model_dir: str | Path,
    *,
    model_name: str | None = None,
    model_size: str | None = None,
    ndevice: int = 1,
    device_id: int = 0,
    sampling_params: sampler.SamplingParams | None = None,
    prefill_path: str | Path | None = None,
    decode_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    embedding_path: str | Path | None = None,
    perf: Perf | None = None,
    **_: Any,
) -> QwenDenseEngine:
    """Resolve a model artifact dir into a QwenDenseEngine (demo parity)."""
    root = Path(model_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {root}")
    prefix = f"{model_name}-{model_size}" if model_name and model_size else ""
    rt = tcim.runtime()
    suffixes = suffixes_for(rt, ndevice)
    prefill = Path(prefill_path) if prefill_path else resolve_graph(root, prefix, "prefill", suffixes)
    decode = Path(decode_path) if decode_path else resolve_graph(root, prefix, "decode", suffixes)
    tokenizer = tokenizer_path or (root / "hmquant" / "hf_config")
    embedding = embedding_path or (root / "hmquant" / "quant_embedding.pt")
    vision_paths = _vision.resolve_vision_graphs(root, suffixes)
    return QwenDenseEngine(
        prefill,
        decode,
        tokenizer_path=tokenizer,
        embedding_path=embedding,
        ndevice=ndevice,
        device_id=device_id,
        sampling_params=sampling_params,
        vision_paths=vision_paths,
        perf=perf or Perf(enabled=True),
    )
