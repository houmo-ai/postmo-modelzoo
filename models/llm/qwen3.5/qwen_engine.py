# Copyright (c) 2026 HOUMO AI
#
# File: qwen_engine.py
# Description:
#   Qwen3.5 text and vision request orchestration, sampling, and streaming.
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

"""Qwen3.5 text and vision Engine: request loop, sampling, and streaming."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.checkpoint import PrefillDumpWriter
from postmo_engine.core import (
    EngineRequest,
    OutputChunk,
    PostMoEngine,
    RequestResult,
    StopReason,
)
from qwen_module import Qwen35Module
from postmo_engine.perf import PerfTracker
from qwen_process import Qwen35Process
from qwen_types import Qwen35Request
from postmo_engine.sampling import SamplingContext, SamplingParams, TokenSampler, is_pure_greedy

_LLM_E2E_SCOPE = "llm.e2e"
_LLM_TTFT_SCOPE = "llm.ttft"
_LLM_PREFILL_SCOPE = "llm.prefill"
_LLM_DECODE_SCOPE = "llm.decode"


def _device_argmax_loaded(module: Qwen35Module) -> bool:
    return bool(module._decode_inv_block is not None or module._argmax_single is not None)


def _local_dump_images(images: tuple[object, ...]) -> tuple[Path, ...]:
    paths = []
    for image in images:
        if not isinstance(image, (str, Path)):
            raise TypeError(
                "Qwen3.5 Prefill dump only supports local image paths; "
                f"got {type(image).__name__}"
            )
        value = str(image)
        if value.startswith("file://"):
            value = value[7:]
        elif "://" in value:
            raise ValueError(
                "Qwen3.5 Prefill dump only supports local image paths; "
                f"got URI {value!r}"
            )
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"dump image does not exist: {path}")
        paths.append(path)
    return tuple(paths)


class Qwen35Engine(PostMoEngine):
    """Orchestrate one Qwen3.5 text request without owning Runtime tensors."""

    def __init__(
        self,
        process: Qwen35Process,
        module: Qwen35Module,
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
    ) -> "Qwen35Engine":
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
            raise ValueError("Qwen35Engine only supports batch=1")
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
        module = Qwen35Module(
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
        process = Qwen35Process(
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

    def generate(self, request: EngineRequest | Qwen35Request) -> Iterator[OutputChunk]:
        if isinstance(request, Qwen35Request):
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
            raise TypeError("request must be an EngineRequest or Qwen35Request")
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
