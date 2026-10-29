# Copyright (c) 2026 HOUMO AI
#
# File: qwen_dflash.py
# Description:
#   Qwen3.5-family DFlash2 types, processing, Runtime module, and engine.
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

"""Qwen3.5-family DFlash2 types, processing, Runtime module, and engine."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from postmo_engine.backend import PostMoBackend
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    ModuleSessionState,
    PostMoEngine,
    PostMoModule,
    PostMoProcessor,
    PrefillInputs,
    UnsupportedFeatureError,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams
from qwen_shared import _build_vision_inputs


@dataclass(frozen=True)
class HmQwen35DflashPrefillResult:
    logits: np.ndarray


@dataclass(frozen=True)
class HmQwen35DflashDraftResult:
    candidate_ids: np.ndarray
    first_scores: np.ndarray
    transition_scores: np.ndarray


@dataclass(frozen=True)
class HmQwen35DflashVerifyResult:
    logits: np.ndarray


@dataclass
class HmQwen35DflashGenerationState:
    generated_ids: list[int] = field(default_factory=list)
    emitted_text: str = ""
    sampling: SamplingContext = field(
        default_factory=lambda: SamplingContext.create(SamplingParams())
    )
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


@dataclass
class HmQwen35DflashMultimodalPrepared:
    """Tokenized multimodal input plus the raw vision payload for merging."""

    input_ids: np.ndarray
    pixel_values: Any | None = None
    image_grid_thw: Any | None = None
    prepared: Any | None = None


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _stable(character: str) -> bool:
    value = ord(character)
    return (
        0x3400 <= value <= 0x4DBF
        or 0x4E00 <= value <= 0x9FFF
        or 0xF900 <= value <= 0xFAFF
        or 0x0041 <= value <= 0x005A
        or 0x0061 <= value <= 0x007A
    )


class HmQwen35DflashProcess(PostMoProcessor):
    def __init__(
        self,
        tokenizer_path,
        embedding_path,
        embedding_size: int,
        *,
        noise_token_id: int = 248070,
        block_size: int = 8,
        vision_min_pixels: int = 65536,
        vision_max_pixels: int = 1536 * 32 * 32,
        patch_size: int = 16,
    ):
        from transformers import AutoTokenizer
        import torch

        self.embedding_size = int(embedding_size)
        self.noise_token_id = int(noise_token_id)
        self.block_size = int(block_size)
        self.tokenizer_path = tokenizer_path
        self.vision_min_pixels = int(vision_min_pixels)
        self.vision_max_pixels = int(vision_max_pixels)
        self.patch_size = int(patch_size)
        self._q35_process = None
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

    def preprocess(
        self,
        prompt: str,
        system_prompt: str | None,
        *,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
    ) -> np.ndarray:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": enable_thinking,
        }
        if reasoning_effort:
            template_kwargs["reasoning_effort"] = reasoning_effort
        text = self.tokenizer.apply_chat_template(messages, **template_kwargs)
        values = self.tokenizer(text, return_tensors="np", add_special_tokens=False)
        ids = np.asarray(values["input_ids"], dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ValueError("tokenizer produced an empty prompt")
        return np.ascontiguousarray(ids)

    def preprocess_multimodal(
        self,
        prompt: str,
        images,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
    ) -> "HmQwen35DflashMultimodalPrepared":
        """Tokenize text + images and return the raw vision payload for later
        embedding merge. Reuses HmQwen35Process so image preprocessing stays
        identical to the non-DFlash path."""
        if self._q35_process is None:
            from qwen_shared import HmQwen35Process

            self._q35_process = HmQwen35Process(
                self.tokenizer_path,
                embedding_path=None,
                embedding_size=self.embedding_size,
                tokenizer=self.tokenizer,
                embedding_weight=self.embedding_weight,
                system_prompt="",
                vision_min_pixels=self.vision_min_pixels,
                vision_max_pixels=self.vision_max_pixels,
                patch_size=self.patch_size,
            )
        prepared = self._q35_process.preprocess(
            prompt,
            system_prompt=system_prompt or "",
            images=images,
            image_after=False,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        return HmQwen35DflashMultimodalPrepared(
            input_ids=np.asarray(prepared.input_ids, dtype=np.int64).reshape(-1),
            pixel_values=prepared.vision_values,
            image_grid_thw=prepared.image_grid_thw,
            prepared=prepared,
        )

    def build_multimodal_prefill(self, prepared: "HmQwen35DflashMultimodalPrepared",
                                 vision_embeddings) -> np.ndarray:
        """Merge vision embeddings into the token embeddings and return the
        final (1, seq, dim) embedding buffer used by module.prefill()."""
        merged = self._q35_process.merge_vision(prepared.prepared, vision_embeddings)
        return np.ascontiguousarray(merged.embeddings)

    def vision_positions(self, prepared: "HmQwen35DflashMultimodalPrepared"):
        _, rope_delta = self._q35_process.build_vision_positions(prepared.prepared)
        return int(rope_delta)

    def embed(self, token_ids) -> np.ndarray:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if np.any(ids < 0) or np.any(ids >= self.embedding_weight.shape[0]):
            raise ValueError("token ID is outside the embedding vocabulary")
        return np.ascontiguousarray(self.embedding_weight[ids][None, ...])

    def build_prefill_inputs(self, token_ids) -> np.ndarray:
        return self.embed(token_ids)

    def build_decode_inputs(self, token_id):
        """DFlash2 decodes via block draft/verify; there is no single-step
        decode input."""
        raise UnsupportedFeatureError(
            "DFlash2 uses block draft/verify; there is no single-step decode input"
        )

    def sample_prefill_outputs(self, outputs, context) -> int:
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        prefill_length = getattr(context, "prefill_length", self.block_size)
        input_length = getattr(context, "input_length", prefill_length)
        return self.sample_prefill_token(logits, prefill_length, input_length)

    def sample_decode_outputs(self, outputs, context):
        """DFlash2 selects tokens via the engine's draft/verify acceptance."""
        raise UnsupportedFeatureError(
            "DFlash2 token selection is driven by the engine's draft/verify loop"
        )

    def build_noise_embedding(self, anchor: int) -> np.ndarray:
        ids = np.full((self.block_size,), self.noise_token_id, dtype=np.int64)
        ids[0] = anchor
        return self.embed(ids)

    def build_verify_block(self, anchor: int, draft: tuple[int, ...]) -> np.ndarray:
        ids = [int(anchor)] + [int(t) for t in draft]
        # The verify graph is compiled for a fixed block_size rows; pad with the
        # noise token so num_draft_tokens (< block_size - 1) still feeds a full
        # block. Padded rows are masked out by the decode_mask in verify().
        if len(ids) < self.block_size:
            ids += [self.noise_token_id] * (self.block_size - len(ids))
        return self.embed(np.asarray(ids[: self.block_size], dtype=np.int64))

    def sample_prefill_token(
        self,
        logits,
        prefill_length: int,
        input_length: int,
        sampling=None,
    ) -> int:
        values = np.asarray(logits)
        rows = values.reshape(-1, values.shape[-1]).astype(np.float32, copy=False)
        # The last prefill chunk may be shorter than the graph length; the real
        # last token's logits live at (input_length - 1) % prefill_length.
        row_index = (int(input_length) - 1) % int(prefill_length)
        if row_index >= rows.shape[0]:
            row_index = rows.shape[0] - 1
        row = rows[row_index]
        if sampling is None or sampling.params.do_argmax:
            return int(np.argmax(row))
        from postmo_engine.sampling.greedy import TokenSampler

        return int(TokenSampler().sample(row, sampling).token_id)

    def select_draft(
        self,
        result: HmQwen35DflashDraftResult,
        num_draft_tokens: int,
        *,
        rng: np.random.Generator | None = None,
        draft_sample_method: str = "greedy",
        temperature: float = 1.0,
        vocab_size: int,
    ) -> tuple[tuple[int, ...], tuple[np.ndarray, ...] | None]:
        """Select a draft path and its per-step proposal distributions.

        Two modes mirror the reference DFlash2 selector:

        * ``greedy`` (default): follow ``argmax(first_scores)`` and then the
          ``argmax`` of the corresponding transition row at each step. This is
          deterministic and matches the reference's 60%+ acceptance.
        * ``probabilistic``: sample each step from the temperature-scaled
          softmax of the selector scores over the candidates, and materialize
          the sparse full-vocab proposal used by standard rejection sampling.
          The temperature is the request's sampling temperature (no extra
          sharpening), matching the reference runtime.
        """
        raw_candidates = np.asarray(result.candidate_ids).reshape(-1)
        first = np.asarray(result.first_scores).reshape(-1).astype(np.float32, copy=False)
        transitions = np.asarray(result.transition_scores).reshape(-1).astype(
            np.float32, copy=False
        )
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
                num_draft_tokens,
                rng=rng,
                temperature=temperature,
                vocab_size=vocab_size,
            )
        return self._greedy_draft(
            raw_candidates,
            first,
            transitions,
            num_candidates,
            num_transitions,
            num_draft_tokens,
        ), None

    @staticmethod
    def _greedy_draft(
        raw_candidates: np.ndarray,
        first: np.ndarray,
        transitions: np.ndarray,
        num_candidates: int,
        num_transitions: int,
        num_draft_tokens: int,
    ) -> tuple[int, ...]:
        """Deterministic argmax walk, matching the reference greedy selector."""
        selected = int(np.argmax(first))
        tokens = [int(raw_candidates[selected]) if selected < raw_candidates.size else 0]
        for step in range(num_transitions):
            if len(tokens) >= num_draft_tokens:
                break
            base = step * num_candidates * num_candidates + selected * num_candidates
            row = transitions[base : base + num_candidates]
            selected = int(np.argmax(row))
            idx = (step + 1) * num_candidates + selected
            tokens.append(int(raw_candidates[idx]) if idx < raw_candidates.size else 0)
        while len(tokens) < num_draft_tokens:
            tokens.append(0)
        return tuple(tokens[:num_draft_tokens])

    def _sample_draft(
        self,
        raw_candidates: np.ndarray,
        first: np.ndarray,
        transitions: np.ndarray,
        num_candidates: int,
        num_transitions: int,
        num_draft_tokens: int,
        rng: np.random.Generator | None,
        temperature: float,
        vocab_size: int,
    ) -> tuple[tuple[int, ...], tuple[np.ndarray, ...]]:
        """Probabilistic selector walk with sparse full-vocab proposals."""
        generator = rng if rng is not None else np.random.default_rng()
        # candidate_ids rows: first row is step 0, following rows are steps 1..K
        candidates = raw_candidates.reshape(-1, num_candidates)

        first_distribution = self._candidate_distribution(first, temperature)
        selected = int(generator.choice(num_candidates, p=first_distribution))
        tokens = [int(candidates[0, selected])]
        distributions = [
            self._vocab_proposal(candidates[0], first_distribution, vocab_size)
        ]
        for step in range(num_transitions):
            if len(tokens) >= num_draft_tokens:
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
        return tuple(tokens[:num_draft_tokens]), tuple(distributions[:num_draft_tokens])

    @staticmethod
    def _candidate_distribution(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Softmax of the selector logits over the candidate set.

        ``temperature`` is the request's sampling temperature. Values below the
        identity default sharpen the draft but are only used by the
        probabilistic path; greedy selection never uses probabilities.
        """
        values = np.array(scores, dtype=np.float32, copy=True).reshape(-1)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.full(values.shape, 1.0 / values.size, dtype=np.float32)
        shift = float(finite.max())
        temp = float(temperature)
        if temp <= 0.0:
            temp = 1.0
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
        candidate_ids: np.ndarray,
        distribution: np.ndarray,
        vocab_size: int,
    ) -> np.ndarray:
        width = int(vocab_size)
        if width <= 0:
            raise ValueError("vocabulary size must be positive")
        proposal = np.zeros(width, dtype=np.float32)
        for token, prob in zip(candidate_ids, distribution):
            token_id = int(token)
            if 0 <= token_id < proposal.size:
                proposal[token_id] += float(prob)
        total = float(proposal.sum())
        if total > 0.0:
            proposal /= total
        return proposal

    @staticmethod
    def _target_distribution(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Full-softmax target over the whole vocabulary.

        Rejection sampling compares the target's token probability with the
        draft proposal; truncating the target to a top-k set would zero out the
        draft token and force a rejection, so we keep the un-truncated softmax.
        """
        values = np.array(logits, dtype=np.float32, copy=True).reshape(-1)
        values = values / temperature
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.zeros(values.shape, dtype=np.float32)
        values -= float(finite.max())
        probs = np.exp(values)
        probs[~np.isfinite(values)] = 0.0
        total = float(probs.sum())
        if total <= 0.0:
            probs[:] = 1.0 / probs.size
        else:
            probs /= total
        return probs

    def verify_speculative(
        self,
        result: HmQwen35DflashVerifyResult,
        draft: tuple[int, ...],
        *,
        verify_length: int,
        proposal: tuple[np.ndarray, ...] | None = None,
        rng: np.random.Generator | None = None,
        temperature: float = 1.0,
    ) -> tuple[int, int]:
        """Accept draft tokens with standard rejection sampling.

        The target distribution at position ``index`` is the full softmax of the
        verify logits at that row; ``proposal[index]`` is the draft's proposal.
        We accept the draft token with probability ``min(1, q_target / p_draft)``
        and otherwise sample a token from the residual. Without a ``proposal`` we
        fall back to deterministic argmax matching.
        """
        values = np.asarray(result.logits)
        rows = values.reshape(verify_length, -1).astype(np.float32, copy=False)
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
            # Standard rejection sampling against the full target distribution:
            # accept the draft token with min(1, q(t) / p(t)) and otherwise
            # sample from the residual (target minus proposal).
            proposed_prob = float(proposed[token]) if token < proposed.size else 0.0
            target_prob = float(target[token]) if token < target.size else 0.0
            if proposed_prob <= 0.0 or generator.random() > min(1.0, target_prob / proposed_prob):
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

    def decode_text(self, state: HmQwen35DflashGenerationState, *, final: bool = False) -> str:
        text = self.tokenizer.decode(state.generated_ids, skip_special_tokens=True)
        delta = text[len(state.emitted_text) :]
        if final or (delta and _stable(delta[-1])):
            state.emitted_text = text
            return delta
        return ""


_PREFILL_SCOPE = "llm_dflash.prefill"


def _pick(names: tuple[str, ...], *keywords: str) -> str:
    for name in names:
        if any(keyword in name for keyword in keywords):
            return name
    raise ValueError(f"missing Runtime tensor matching {keywords!r}")


class HmQwen35DflashModule(PostMoModule):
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
        device_id: int = 0,
    ) -> None:
        self.backend = backend
        self.perf = perf if perf is not None else backend.perf
        if ndevice not in (1, 2, 4):
            raise ValueError("DFlash2 only supports ndevice=1, 2, or 4")
        if isinstance(device_id, bool) or not isinstance(device_id, int) or device_id < 0:
            raise ValueError("device_id must be a non-negative integer")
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
        self.ndevice = int(ndevice)
        if self.ndevice == 1:
            device_ids = (int(device_id),)
        else:
            from hmatc.python.get_hm_devices import get_hm_devices

            device_ids = tuple(get_hm_devices(self.ndevice))
        manager = backend.create_weight_manager(device_ids=device_ids)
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
        self.draft_cache_position = next(
            (name for name in self.draft_decode_inputs if "cache_position" in name), None
        )
        self.draft_attn_mask = _pick(self.draft_decode_inputs, "attn_mask", "query_kv_range_abs")
        self.draft_cache_length = int(b.input_info(self.draft_decode_model, self.draft_attn_mask).shape[-1])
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
                self.decode_step_conv[name] = self._sort_state_outputs(
                    prefix, self.decode_step_conv[name]
                )
            elif "past_recurrent_state_" in name:
                prefix = name.replace("past_recurrent_state_", "recurrent_state_out_")
                self.decode_step_recurrent[name] = tuple(
                    out for out in self.decode_outputs
                    if out == prefix or out.startswith(f"{prefix}_")
                )
                self.decode_step_recurrent[name] = self._sort_state_outputs(
                    prefix, self.decode_step_recurrent[name]
                )

    @staticmethod
    def _sort_state_outputs(prefix: str, outputs: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(
            outputs,
            key=lambda name: int(name.rsplit("_", maxsplit=1)[-1])
            if name != prefix
            else -1,
        ))

    def _bind_caches(self) -> None:
        # Target Prefill/Decode share the full KV/conv/recurrent caches.
        for name in tuple(name for name in self.prefill_inputs if "model_layers" in name):
            self.backend.bind_device_input(
                self.decode_model, name, self.backend.get_device_input(self.prefill_model, name)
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
            ping = self.backend.get_device_input(self.prefill_model, name)
            if output in prefill_outputs:
                pong = self.backend.get_device_output(self.prefill_model, output)
            else:
                pong = self.backend.clone_tensor(ping)
            if name not in decode_inputs:
                raise ValueError(f"Decode model is missing local-state input {name!r}")
            candidates = self._decode_state_candidates(name)
            if not candidates:
                raise ValueError(f"Decode model is missing local-state outputs for {name!r}")
            decode_buffers = tuple(
                self.backend.get_device_output(self.decode_model, candidate)
                for candidate in candidates
            )
            self._local_state_buffers[name] = (ping, pong, *decode_buffers)
            self._local_state_active[name] = 0

        self._rebind_local_states()

        # Context graphs share the capacity past-KV. The draft graph keeps a
        # private scratch and receives only the newest sliding window.
        self._draft_kv_window_pairs: list[tuple[Any, Any]] = []
        for key_name, value_name in zip(self.draft_key_inputs, self.draft_value_inputs):
            key_out = key_name.replace("past_key_cache_", "present_key_cache_")
            value_out = value_name.replace("past_value_cache_", "present_value_cache_")
            self._share_draft_cache(key_name, key_out, self.draft_ctx_decode_inputs, self.draft_decode_inputs)
            self._share_draft_cache(value_name, value_out, self.draft_ctx_decode_inputs, self.draft_decode_inputs)

    def _decode_state_candidates(self, input_name: str) -> tuple[str, ...]:
        if input_name in self.decode_step_conv:
            return self.decode_step_conv[input_name]
        return self.decode_step_recurrent.get(input_name, ())

    def _rebind_local_states(self) -> None:
        prefill_outputs = set(self.prefill_outputs)
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            current = buffers[active]
            free = [index for index in range(len(buffers)) if index != active]
            output = name.replace("past_conv_cache_", "conv_cache_out_").replace(
                "past_recurrent_state_", "recurrent_state_out_"
            )
            self.backend.bind_device_input(self.prefill_model, name, current)
            if output in prefill_outputs:
                prefill_next = free[0]
                self._prefill_local_state_next[name] = prefill_next
                self.backend.bind_device_output(
                    self.prefill_model, output, buffers[prefill_next]
                )
            self.backend.bind_device_input(self.decode_model, name, current)
            candidate_bindings = {}
            for candidate, buffer_index in zip(
                self._decode_state_candidates(name), free
            ):
                self.backend.bind_device_output(
                    self.decode_model, candidate, buffers[buffer_index]
                )
                candidate_bindings[candidate] = buffer_index
            self._decode_local_state_outputs[name] = candidate_bindings

    def _commit_prefill_local_states(self) -> None:
        for name in self._prefill_local_state_next:
            self._local_state_active[name] = self._prefill_local_state_next[name]
        self._rebind_local_states()

    def _share_draft_cache(self, cache_name: str, out_name: str, *other_input_sets: tuple[str, ...]) -> None:
        past = self.backend.get_device_input(self.draft_context_model, cache_name)
        present = self.backend.get_device_output(self.draft_context_model, out_name)
        alias = self.backend.tensor_info(past).matches(self.backend.tensor_info(present))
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
            # past is longer than present (2320 vs 2304/2064). Keep the past
            # buffer as the shared input and copy the shorter present into it.
            current = buffers[0]
            next_buffer = buffers[1]
        self.backend.bind_device_input(
            self.draft_context_model, cache_name, current
        )
        if self._draft_cache_alias[cache_name]:
            self.backend.bind_device_output(self.draft_context_model, out_name, next_buffer)
        decode_context_names = other_input_sets[0]
        if cache_name in decode_context_names:
            self.backend.bind_device_input(self.draft_context_decode_model, cache_name, current)
        if (
            self._draft_cache_alias[cache_name]
            and out_name in self.backend.output_names(self.draft_context_decode_model)
        ):
            self._bind_output_if_compatible(self.draft_context_decode_model, out_name, next_buffer)
        draft_names = other_input_sets[1]
        if self.draft_candidate_ids is not None and cache_name in draft_names:
            if not self._draft_kv_window_pairs or len(self._draft_kv_window_pairs) < (
                len(self.draft_key_inputs) + len(self.draft_value_inputs)
            ):
                scratch = self.backend.get_device_input(self.draft_decode_model, cache_name)
                if not any(pair[1] is scratch for pair in self._draft_kv_window_pairs):
                    self._draft_kv_window_pairs.append((current, scratch))
            return
        if cache_name in draft_names:
            self.backend.bind_device_input(self.draft_decode_model, cache_name, current)
        if (
            self._draft_cache_alias[cache_name]
            and out_name in self.backend.output_names(self.draft_decode_model)
        ):
            self._bind_output_if_compatible(self.draft_decode_model, out_name, next_buffer)

    def _copy_tensor_via_host(self, source, destination) -> None:
        host = np.ascontiguousarray(self.backend.tensor_to_host(source))
        raw = self.backend._unwrap_tensor(destination)
        copied = raw.to_host(True)
        copied.numpy()[...] = host.reshape(copied.numpy().shape)
        copied.copy_to(raw)

    def _copy_window_via_host(self, source, destination, source_seq: int, length: int) -> None:
        host = np.ascontiguousarray(self.backend.tensor_to_host(source))
        raw = self.backend._unwrap_tensor(destination)
        copied = raw.to_host(True)
        view = copied.numpy()
        window = host.reshape(view.shape)[:, :, source_seq : source_seq + length, :]
        view[:, :, :length, :] = window
        copied.copy_to(raw)

    def _bind_output_if_compatible(self, model, out_name: str, tensor) -> bool:
        output = self.backend.get_device_output(model, out_name)
        if not self.backend.tensor_info(output).matches(self.backend.tensor_info(tensor)):
            return False
        self.backend.bind_device_output(model, out_name, tensor)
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
                if name not in self.backend.input_names(model_obj):
                    continue
                destination = self.backend.get_device_input(model_obj, name)
                if destination is current:
                    continue
                # Multi-device KV tensors are CompND shards with different
                # sub-tensor offsets, so a device copy_to is rejected.
                self._copy_tensor_via_host(current, destination)

    def _publish_unshared_draft_outputs(self) -> None:
        """Copy a present cache whose shape cannot alias the shared buffer.

        dflash2 the sliding kernel already stores the cumulative cache into the
        capacity past-KV input in-place; present_* is only the active window packed
        at offset 0, so copying it back would clobber that in-place store and
        misalign draft vs target. Skip the writeback for dflash2 on every device
        count. Legacy multi-chip KV tensors are CompND shards that still need the
        present writeback / host-copy sync.
        """
        if self.draft_candidate_ids is not None:
            return
        for past_name, buffers in self._draft_cache_buffers.items():
            present_name = past_name.replace("past_", "present_")
            destination = buffers[0] if not self._draft_cache_alias[past_name] else buffers[self._draft_cache_active[past_name]]
            destination_info = self.backend.tensor_info(destination)
            for model in (
                self.draft_context_model,
                self.draft_context_decode_model,
                self.draft_decode_model,
            ):
                if present_name not in self.backend.output_names(model):
                    continue
                source = self.backend.get_device_output(model, present_name)
                source_info = self.backend.tensor_info(source)
                if source_info.matches(destination_info):
                    continue
                self.backend.copy_tensor_roi(
                    source,
                    destination,
                    source_start=(0,) * len(source_info.shape),
                    destination_start=(0,) * len(destination_info.shape),
                    shape=source_info.shape,
                )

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
                if model is self.prefill_model and name in self._local_state_buffers:
                    continue
                if "cache" in name or "model_layers" in name or "recurrent_state" in name:
                    self.backend.zero_tensor(self.backend.get_device_input(model, name))
        for buffers in self._local_state_buffers.values():
            for cache in buffers:
                self.backend.zero_tensor(cache)
        for buffers in self._draft_cache_buffers.values():
            for cache in buffers:
                self.backend.zero_tensor(cache)
        for _, scratch in self._draft_kv_window_pairs:
            self.backend.zero_tensor(scratch)
        for name in self._local_state_active:
            self._local_state_active[name] = 0
        for name in self._draft_cache_active:
            self._draft_cache_active[name] = 0
        self._rebind_local_states()
        self._rebind_all_draft_caches()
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
    def prefill(self, inputs: PrefillInputs, *, feed_draft_context: bool = True) -> HmQwen35DflashPrefillResult:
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
                self._commit_prefill_local_states()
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
        return HmQwen35DflashPrefillResult(np.asarray(last_logits))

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
        self._commit_draft_caches()

    # ------------------------------------------------------------------- draft
    def _prepare_draft_kv_window(self, valid_kv_len: int) -> int:
        history_len = min(valid_kv_len, self.sliding_window)
        if history_len <= 0:
            return 0
        for source, scratch in self._draft_kv_window_pairs:
            source_info = self.backend.tensor_info(source)
            scratch_info = self.backend.tensor_info(scratch)
            stored_len = min(valid_kv_len, int(source_info.shape[2]))
            if stored_len < history_len:
                raise ValueError(
                    f"context KV holds {stored_len} tokens, need {history_len}"
                )
            if int(scratch_info.shape[2]) < history_len + self.block_size:
                raise ValueError(
                    f"draft scratch seq {scratch_info.shape[2]} cannot hold "
                    f"window {history_len} plus block {self.block_size}"
                )
            if self.ndevice == 1:
                shape = list(source_info.shape)
                shape[2] = history_len
                self.backend.copy_tensor_roi(
                    source,
                    scratch,
                    source_start=(0, 0, stored_len - history_len, 0),
                    destination_start=(0, 0, 0, 0),
                    shape=shape,
                )
            else:
                # CompND shards reject a device ROI copy across different offsets.
                self._copy_window_via_host(source, scratch, stored_len - history_len, history_len)
        return history_len

    def draft_decode(self, anchor: int, past_seq_len: int, noise_embedding: np.ndarray) -> HmQwen35DflashDraftResult:
        """Run the draft graph and return the raw candidate/score outputs. Token
        selection from these outputs is done by the Process (select_draft)."""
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
            # past_seq_length is the absolute RoPE position. cache_position is the
            # physical cursor after the newest window is packed at offset 0.
            values[self.draft_cache_position] = np.array([history_len], dtype=np.int32)
        self.backend.set_host_inputs(self.draft_decode_model, values)
        with self.perf.scope("llm_dflash.draft"):
            self.backend.run(self.draft_decode_model)
        candidate_ids = self.backend.get_output(self.draft_decode_model, self.draft_candidate_ids)
        first_scores = self.backend.get_output(self.draft_decode_model, self.draft_first_scores)
        transition_scores = self.backend.get_output(self.draft_decode_model, self.draft_transition_scores)
        return HmQwen35DflashDraftResult(
            np.asarray(candidate_ids), np.asarray(first_scores), np.asarray(transition_scores)
        )

    def _draft_attn_mask(self, history_len: int) -> np.ndarray:
        """草稿注意力掩码，形状 ``(1, block_size, cache_len)``，float16。

        可见性填 0，其余填 -65504。scratch 里最新窗口从 offset 0 打包，
        只打开 ``history + block`` 这段前缀。
        """
        cache_len = self.draft_cache_length
        fill = np.float16(-65504.0)
        mask = np.full((self.block_size, cache_len), fill, dtype=np.float16)
        visible = min(cache_len, history_len + self.block_size)
        mask[:, :visible] = np.float16(0.0)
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
        return HmQwen35DflashVerifyResult(np.asarray(logits)), np.asarray(target_hidden)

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


_E2E_SCOPE = "llm_dflash.e2e"
_TTFT_SCOPE = "llm_dflash.ttft"


class HmQwen35DflashEngine(PostMoEngine):
    """Own the DFlash2 draft/verify scheduling; Module owns Runtime state."""

    def __init__(
        self,
        prefill_path,
        decode_path,
        draft_context_path,
        draft_context_decode_path,
        draft_decode_path,
        embedding_path,
        tokenizer_path,
        *,
        ndevice: int = 1,
        num_draft_tokens: int = 7,
        verify_length: int = 8,
        noise_token_id: int = 248070,
        sliding_window: int = 2048,
        perf: bool | PerfTracker = False,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        vision_max_pixels: int = 1536 * 32 * 32,
        patch_size: int = 16,
        device_id: int = 0,
    ) -> None:
        if ndevice not in (1, 2, 4):
            raise ValueError("HmQwen35DflashEngine only supports ndevice=1, 2, or 4")
        self.perf = perf if isinstance(perf, PerfTracker) else PerfTracker.create(bool(perf))
        from postmo_engine.backend import TcimBackend

        self.module = HmQwen35DflashModule(
            TcimBackend(perf=self.perf),
            prefill_path,
            decode_path,
            draft_context_path,
            draft_context_decode_path,
            draft_decode_path,
            ndevice=ndevice,
            device_id=device_id,
            num_draft_tokens=num_draft_tokens,
            verify_length=verify_length,
            noise_token_id=noise_token_id,
            sliding_window=sliding_window,
            perf=self.perf,
            vision_paths=dict(vision_paths) if vision_paths else None,
            vision_min_pixels=vision_min_pixels,
            patch_size=patch_size,
        )
        self.process = HmQwen35DflashProcess(
            tokenizer_path,
            embedding_path,
            self.module.embedding_size,
            noise_token_id=noise_token_id,
            block_size=self.module.block_size,
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=vision_max_pixels,
            patch_size=patch_size,
        )

    @staticmethod
    def _require_untruncated_sampling(sampling) -> None:
        """Rejection sampling needs the full target distribution.

        top-k / top-p would zero the draft token and force a rejection, so the
        probabilistic path refuses them instead of ignoring the CLI values.
        """
        if sampling is None:
            return
        params = sampling.params
        if params.top_k is not None or params.top_p < 1.0:
            raise ValueError(
                "probabilistic DFlash2 rejection sampling cannot apply top-k/top-p; "
                "omit --topk/--topp or use --draft-sample-method greedy"
            )

    def clear_session(self) -> None:
        self.module.clear_session()

    def _prepare_prompt(self, prompt: str, system_prompt: str | None, images: Any):
        thinking = bool(getattr(self, "enable_thinking", False))
        effort = getattr(self, "reasoning_effort", None)
        if images:
            num_images = len(images) if not isinstance(images, (str, bytes, os.PathLike)) else 1
            self.perf.set_metrics("llm_dflash", num_images=num_images)
            prepared = self.process.preprocess_multimodal(
                prompt,
                images,
                system_prompt=system_prompt,
                enable_thinking=thinking,
                reasoning_effort=effort,
            )
            vision_embeddings = self.module.run_vision(
                prepared.pixel_values, prepared.image_grid_thw
            )
            embeddings = self.process.build_multimodal_prefill(prepared, vision_embeddings)
            self.module.rope_delta = self.process.vision_positions(prepared)
            return prepared.input_ids, embeddings
        token_ids = self.process.preprocess(
            prompt,
            system_prompt,
            enable_thinking=thinking,
            reasoning_effort=effort,
        )
        return token_ids, self.process.build_prefill_inputs(token_ids)

    def _sample_prefill(self, logits, input_length: int, sampling, draft_sample_method: str) -> int:
        if draft_sample_method != "probabilistic":
            return self.process.sample_prefill_token(
                logits, self.module.prefill_length, input_length
            )
        self._require_untruncated_sampling(sampling)
        return self.process.sample_prefill_token(
            logits, self.module.prefill_length, input_length, sampling
        )

    def _speculate(self, current: int, past_seq_len: int, sampling, draft_sample_method: str, state):
        draft_result = self.module.draft_decode(
            current, past_seq_len, self.process.build_noise_embedding(current)
        )
        if sampling is None or draft_sample_method == "greedy":
            rng = None
            temperature = 1.0
        else:
            rng = sampling.rng
            temperature = float(sampling.params.temperature)
        draft, proposal = self.process.select_draft(
            draft_result,
            self.module.num_draft_tokens,
            rng=rng,
            draft_sample_method=draft_sample_method,
            temperature=temperature,
            vocab_size=int(self.process.embedding_weight.shape[0]),
        )
        verify, target_hidden = self.module.verify(
            current, draft, past_seq_len,
            self.process.build_verify_block(current, draft),
        )
        accepted, next_token = self.process.verify_speculative(
            verify,
            draft,
            verify_length=self.module.block_size,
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
            accepted_tokens = accepted_tokens[:accepted_eos + 1]
        emitted = len(accepted_tokens) + int(emit_bonus)
        self.module.rollback_linear_cache(emitted)
        self.module.commit_draft_context(target_hidden, past_seq_len, emitted)
        self.module.advance(emitted)
        self._record_round(state, draft, accepted_tokens, emitted, past_seq_len)
        return accepted_tokens, next_token, emit_bonus

    @staticmethod
    def _record_round(state, draft, accepted_tokens, emitted: int, past_seq_len: int) -> None:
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

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        max_new_tokens: int | None = 256,
        images: Any = None,
    ) -> Iterator[str]:
        self.perf.reset(preserve_prefixes=("llm_dflash.load",))
        self.clear_session()
        e2e_span = self.perf.start_span(_E2E_SCOPE)
        ttft_span = self.perf.start_span(_TTFT_SCOPE)
        self._e2e_span = e2e_span
        ttft_open = True
        self._completed = False
        try:
            token_ids, embeddings = self._prepare_prompt(prompt, system_prompt, images)
            prefill = self.module.prefill(
                PrefillInputs(embeddings=embeddings, input_length=int(token_ids.size)),
                feed_draft_context=True,
            )
            sampling = getattr(self, "sampling", None)
            draft_sample_method = str(
                getattr(self, "draft_sample_method", "greedy") or "greedy"
            )
            current = self._sample_prefill(
                prefill.logits, int(token_ids.size), sampling, draft_sample_method
            )
            self.perf.end(ttft_span)
            ttft_open = False

            state = HmQwen35DflashGenerationState()
            state.input_tokens = int(token_ids.size)
            state.generated_ids.append(current)

            yield from self._emit_text(state)
            if current in self.process.stop_token_ids:
                yield from self._finalize(state)
                return

            past_seq_len = self.module.context_length

            if max_new_tokens is None:
                max_new_tokens = max(
                    0, self.module.context_max_length - self.module.context_length
                )

            while True:
                if self.module.context_length >= self.module.context_max_length:
                    break
                if len(state.generated_ids) >= max_new_tokens:
                    break
                # A speculative round emits up to block_size tokens (num_draft
                # tokens + one bonus token) and verifies a full block of
                # positions. Stop before the round when the remaining context or
                # token budget cannot fit a full block, so verify never runs on
                # out-of-bounds positions past the KV context.
                remaining_context = self.module.context_max_length - self.module.context_length
                remaining_tokens = max_new_tokens - len(state.generated_ids)
                if min(remaining_context, remaining_tokens) < self.module.block_size:
                    break

                accepted_tokens, next_token, emit_bonus = self._speculate(
                    current, past_seq_len, sampling, draft_sample_method, state
                )

                for draft_token in accepted_tokens:
                    state.generated_ids.append(draft_token)
                    yield from self._emit_text(state)
                    if draft_token in self.process.stop_token_ids:
                        current = draft_token
                        yield from self._finalize(state)
                        return

                if emit_bonus:
                    state.generated_ids.append(next_token)
                    yield from self._emit_text(state)
                    if next_token in self.process.stop_token_ids:
                        yield from self._finalize(state)
                        return
                    current = next_token

                past_seq_len = self.module.context_length
                if len(state.generated_ids) >= max_new_tokens:
                    break

            yield from self._finalize(state)
        finally:
            if ttft_open:
                self.perf.end(ttft_span)
            self.perf.end(e2e_span)
            self._e2e_span = None
            if not self._completed:
                # A failed/interrupted run invalidates the Module session; the
                # next generate() clears it before reusing the device state.
                self.module._mark_invalid()

    def _finalize(self, state: HmQwen35DflashGenerationState) -> Iterator[str]:
        # Flush any text still buffered by decode_text (its end may not be a
        # stable character); without this the tail of the answer is dropped.
        yield from self._emit_text(state, final=True)
        self.perf.set_metrics(
            "llm_dflash",
            input_tokens=int(state.input_tokens),
            output_tokens=len(state.generated_ids),
            decode_tokens=max(0, len(state.generated_ids) - 1),
            draft_tokens=state.proposed_tokens,
            accepted_draft_tokens=state.accepted_draft_tokens,
            speculative_rounds=state.dflash_rounds,
            verify_tokens=state.dflash_rounds * self.module.verify_length,
        )
        state.sampling = None
        self._last_state = state
        self._completed = True

    def _emit_text(self, state: HmQwen35DflashGenerationState, *, final: bool = False) -> Iterator[str]:
        delta = self.process.decode_text(state, final=final)
        if delta:
            self.perf.pause(self._e2e_span)
            try:
                yield delta
            finally:
                self.perf.resume(self._e2e_span)

    @property
    def context_length(self) -> int:
        return self.module.context_length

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
            "accepted_per_round": (
                state.accepted_draft_tokens / state.dflash_rounds
                if state.dflash_rounds > 0
                else 0.0
            ),
            "emitted_per_round": (
                state.accepted_tokens / state.dflash_rounds
                if state.dflash_rounds > 0
                else 0.0
            ),
            "tail_rounds": state.tail_rounds,
            "tail_proposed_tokens": state.tail_proposed_tokens,
            "tail_accepted_draft_tokens": state.tail_accepted_draft_tokens,
            "tail_acceptance_rate": (
                100.0 * state.tail_accepted_draft_tokens / state.tail_proposed_tokens
                if state.tail_proposed_tokens > 0
                else 0.0
            ),
            "mid_rounds": state.mid_rounds,
            "mid_proposed_tokens": state.mid_proposed_tokens,
            "mid_accepted_draft_tokens": state.mid_accepted_draft_tokens,
            "mid_acceptance_rate": (
                100.0 * state.mid_accepted_draft_tokens / state.mid_proposed_tokens
                if state.mid_proposed_tokens > 0
                else 0.0
            ),
            "over_rounds": state.over_rounds,
            "over_proposed_tokens": state.over_proposed_tokens,
            "over_accepted_draft_tokens": state.over_accepted_draft_tokens,
            "over_acceptance_rate": (
                100.0 * state.over_accepted_draft_tokens / state.over_proposed_tokens
                if state.over_proposed_tokens > 0
                else 0.0
            ),
        }


__all__ = [
    "HmQwen35DflashDraftResult",
    "HmQwen35DflashEngine",
    "HmQwen35DflashGenerationState",
    "HmQwen35DflashModule",
    "HmQwen35DflashMultimodalPrepared",
    "HmQwen35DflashPrefillResult",
    "HmQwen35DflashProcess",
    "HmQwen35DflashVerifyResult",
]
