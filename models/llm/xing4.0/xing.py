# Copyright (c) 2026 HOUMO AI
#
# File: xing.py
# Description: Xing4.0 text Processor, Runtime Module, and PostMo Engine.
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

"""Xing4.0 text generation using model-local PostMo contracts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import errno
from pathlib import Path
from typing import Any

import numpy as np

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.backend.tensor import numpy_dtype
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
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams, TokenSampler


@dataclass(frozen=True)
class XingSignature:
    embedding: str
    embedding_shape: tuple[int, ...]
    valid_length: str
    current_length: str
    caches: tuple[str, ...]
    logits: str
    embedding_dtype: np.dtype
    valid_length_dtype: np.dtype
    current_length_dtype: np.dtype
    cache_outputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class XingRequest:
    request_id: str
    prompt: str
    max_new_tokens: int | None
    keep_history: bool = False
    system_prompt: str | None = None
    enable_thinking: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.prompt, str) or not self.prompt:
            raise ValueError("prompt must be a non-empty string")
        if self.max_new_tokens is not None and (
            isinstance(self.max_new_tokens, bool) or self.max_new_tokens <= 0
        ):
            raise ValueError("max_new_tokens must be greater than zero")
        if not isinstance(self.keep_history, bool):
            raise TypeError("keep_history must be a boolean")
        if self.system_prompt is not None and not isinstance(self.system_prompt, str):
            raise TypeError("system_prompt must be a string or None")
        if not isinstance(self.enable_thinking, bool):
            raise TypeError("enable_thinking must be a boolean")


def _tensor_item(item: dict[str, Any]) -> dict[str, Any]:
    info = item.get("info")
    return info if isinstance(info, dict) and "name" in info else item


def parse_signature(model_info: str) -> XingSignature:
    metadata = json.loads(model_info)
    inputs = {_tensor_item(item)["name"]: _tensor_item(item) for item in metadata["input"]}
    outputs = {_tensor_item(item)["name"]: _tensor_item(item) for item in metadata["output"]}
    embeddings = [name for name, item in inputs.items() if len(item.get("shape", ())) == 3]
    if len(embeddings) != 1:
        raise ValueError(f"expected one rank-3 embedding input, found {embeddings}")
    if "logits" not in outputs:
        raise ValueError("Xing graph is missing logits output")
    caches = tuple(name for name in inputs if "kcache" in name or "vcache" in name)
    if not caches:
        raise ValueError("Xing graph does not expose KV cache inputs")
    for required in ("valid_length", "current_length"):
        if required not in inputs:
            raise ValueError(f"Xing graph is missing {required!r} input")
    return XingSignature(
        embedding=embeddings[0],
        embedding_shape=tuple(int(dim) for dim in inputs[embeddings[0]]["shape"]),
        valid_length="valid_length",
        current_length="current_length",
        caches=caches,
        logits="logits",
        embedding_dtype=numpy_dtype(inputs[embeddings[0]]["dtype"]),
        valid_length_dtype=numpy_dtype(inputs["valid_length"]["dtype"]),
        current_length_dtype=numpy_dtype(inputs["current_length"]["dtype"]),
        cache_outputs=tuple(name for name in outputs if "kcache" in name or "vcache" in name),
    )


class XingProcess(PostMoProcessor):
    """Own Xing tokenizer, embedding lookup, sampling, and text decoding."""

    def __init__(self, tokenizer_path: str | Path, embedding_path: str | Path, *, sampler=None):
        from transformers import AutoTokenizer
        import torch

        self.tokenizer_path = Path(tokenizer_path).resolve()
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path, trust_remote_code=True)
        embedding = torch.load(embedding_path, map_location="cpu", weights_only=False)
        if isinstance(embedding, dict):
            embedding = embedding.get("weight", embedding)
        elif hasattr(embedding, "weight"):
            embedding = embedding.weight
        if hasattr(embedding, "detach"):
            embedding = embedding.detach().cpu().numpy()
        self.embedding = np.ascontiguousarray(np.asarray(embedding))
        if self.embedding.ndim != 2:
            raise ValueError(f"Xing embedding must be rank 2, got {self.embedding.shape}")
        self.sampler = sampler or TokenSampler()
        generation_path = self.tokenizer_path / "generation_config.json"
        self.generation_config = (
            json.loads(generation_path.read_text(encoding="utf-8"))
            if generation_path.is_file() else {}
        )
        eos = self.generation_config.get("eos_token_id", self.tokenizer.eos_token_id)
        eos_values = eos if isinstance(eos, (list, tuple, set)) else (eos,)
        self.eos_token_ids = frozenset(
            int(value) for value in eos_values if value is not None
        )

    def preprocess(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool = True,
    ) -> np.ndarray:
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        path = Path(prompt)
        try:
            is_file = path.is_file()
        except OSError as error:
            if error.errno != errno.ENAMETOOLONG:
                raise
            is_file = False
        if is_file:
            prompt = path.read_text(encoding="utf-8")
        messages = [{"role": "user", "content": prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        else:
            if enable_thinking:
                raise ValueError("Xing tokenizer has no chat template for enable_thinking")
            if system_prompt:
                prompt = f"{system_prompt}\n{prompt}"
        encoded = self.tokenizer([prompt], return_tensors="np")
        ids = np.asarray(encoded["input_ids"], dtype=np.int64)
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("Xing tokenizer must return non-empty batch-1 input_ids")
        if ids.min() < 0 or ids.max() >= self.embedding.shape[0]:
            raise ValueError("token ID is outside the embedding vocabulary")
        return ids

    def build_prefill_inputs(self, prepared: np.ndarray) -> PrefillInputs:
        return PrefillInputs(
            embeddings=np.ascontiguousarray(self.embedding[prepared]),
            input_length=int(prepared.shape[1]),
        )

    def build_decode_inputs(self, token_id: int) -> DecodeInputs:
        return DecodeInputs(embedding=np.ascontiguousarray(self.embedding[token_id].reshape(1, 1, -1)))

    def sample_prefill_outputs(self, outputs: PrefillOutputs, context: SamplingContext):
        return self.sampler.sample(outputs.logits, context)

    def sample_decode_outputs(self, outputs: DecodeOutputs, context: SamplingContext):
        return self.sampler.sample(outputs.logits, context)

    def decode_text(self, token_ids: tuple[int, ...], emitted_text: str, *, final: bool = False) -> str:
        text = self.tokenizer.decode(
            list(token_ids), skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).lstrip()
        # Withhold trailing whitespace until more text arrives, matching the
        # reference's final strip() without retracting already streamed text.
        text = text.rstrip()
        if not final:
            # Only trailing replacement characters may be incomplete UTF-8.
            # Once followed by decoded text, retain them so a malformed byte
            # sequence cannot block every subsequent streaming chunk.
            text = text.rstrip("\ufffd").rstrip()
        if not text.startswith(emitted_text):
            if final:
                raise ValueError("final decoded text differs from the already emitted prefix")
            return ""
        delta = text[len(emitted_text):]
        return delta


class XingModule(PostMoModule):
    """Own Runtime graphs, shared KV cache, Prefill chunking, and context."""

    def __init__(
        self,
        backend: PostMoBackend,
        prefill_path: str | Path,
        decode_path: str | Path,
        *,
        context_max_length: int,
        ndevice: int = 1,
        perf: PerfTracker | None = None,
    ):
        self.backend = backend
        self.perf = perf or backend.perf
        self.session_state = ModuleSessionState()
        if ndevice == 1:
            manager = backend.create_weight_manager(0)
        else:
            manager = backend.create_weight_manager(device_ids=tuple(range(ndevice)))
        prefill_info = backend.model_info(prefill_path)
        decode_info = backend.model_info(decode_path)
        self.prefill_signature = parse_signature(prefill_info)
        self.decode_signature = parse_signature(decode_info)
        self._cache_metadata = {}
        for role, info in (("prefill", prefill_info), ("decode", decode_info)):
            metadata = json.loads(info)
            self._cache_metadata[role] = {
                direction: {_tensor_item(item)["name"]: _tensor_item(item) for item in metadata[direction]}
                for direction in ("input", "output")
            }
        if self.prefill_signature.embedding_shape[-1] != self.decode_signature.embedding_shape[-1]:
            raise ValueError("Xing prefill/decode embedding widths differ")
        if self.prefill_signature.caches != self.decode_signature.caches:
            raise ValueError("Xing prefill/decode cache inputs differ")
        for name in self.prefill_signature.caches:
            prefill_cache = self._cache_metadata["prefill"]["input"][name]
            decode_cache = self._cache_metadata["decode"]["input"][name]
            if (prefill_cache["shape"], prefill_cache["dtype"]) != (
                decode_cache["shape"], decode_cache["dtype"]
            ):
                raise ValueError(f"Prefill/Decode cache shape or dtype differs: {name}")
            if int(prefill_cache["shape"][-2]) != int(context_max_length):
                raise ValueError(f"cache capacity differs from model context: {name}")
        self.prefill_length = self.prefill_signature.embedding_shape[1]
        self.embedding_size = self.prefill_signature.embedding_shape[2]
        self._context_max_length = int(context_max_length)
        if self._context_max_length <= 0:
            raise ValueError("context_max_length must be positive")
        backend.prepare_model_group(manager, model_paths=(prefill_path, decode_path))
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
            dummy_inputs=self.decode_signature.caches,
        )
        self._bind_caches()

    @property
    def context_length(self) -> int:
        return self.session_state.context_length

    @property
    def context_max_length(self) -> int:
        return self._context_max_length

    def _bind_caches(self) -> None:
        # KVCache updates persistent inputs in place; graphs expose only logits.
        for name in self.prefill_signature.caches:
            cache = self.backend.get_device_input(self.prefill_model, name)
            self.backend.bind_device_input(self.decode_model, name, cache)

    def clear_session(self) -> None:
        # Reset is also the recovery path for an INVALID session.
        try:
            for name in self.prefill_signature.caches:
                self.backend.zero_tensor(self.backend.get_device_input(self.prefill_model, name))
        except Exception:
            self._mark_invalid()
            raise
        self.session_state = ModuleSessionState()

    def _run(self, model, signature: XingSignature, embeddings, valid_length: int, current_length: int):
        values = {
            signature.embedding: np.ascontiguousarray(embeddings, dtype=signature.embedding_dtype),
            signature.valid_length: np.asarray([valid_length], dtype=signature.valid_length_dtype),
            signature.current_length: np.asarray([current_length], dtype=signature.current_length_dtype),
        }
        self.backend.set_host_inputs(model, values)
        self.backend.run(model)
        return self.backend.get_output(model, signature.logits)

    def prefill(self, inputs: PrefillInputs) -> PrefillOutputs:
        embeddings = np.asarray(inputs.embeddings)
        if embeddings.ndim == 2:
            embeddings = embeddings[None, ...]
        if embeddings.shape != (1, inputs.input_length, self.embedding_size):
            raise ValueError("Prefill embeddings have incompatible shape")
        if self.context_length + inputs.input_length > self.context_max_length:
            raise ValueError("Prefill exceeds Xing context capacity")
        self._begin_execution()
        try:
            logits = None
            for start in range(0, inputs.input_length, self.prefill_length):
                current = min(self.prefill_length, inputs.input_length - start)
                chunk = np.zeros((1, self.prefill_length, self.embedding_size), dtype=embeddings.dtype)
                chunk[:, :current] = embeddings[:, start : start + current]
                logits = self._run(
                    self.prefill_model,
                    self.prefill_signature,
                    chunk,
                    self.context_length + start,
                    current,
                )
            logits = np.asarray(logits)
            if logits.ndim >= 2 and logits.shape[-2] > 1:
                last_valid = min(logits.shape[-2], current) - 1
                logits = logits[..., last_valid : last_valid + 1, :]
            self.session_state.context_length += inputs.input_length
            self._mark_valid()
            return PrefillOutputs(logits=logits)
        except Exception:
            self._mark_invalid()
            raise

    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        if self.context_length >= self.context_max_length:
            raise ValueError("Decode exceeds Xing context capacity")
        embedding = np.asarray(inputs.embedding).reshape(1, 1, self.embedding_size)
        self._begin_execution()
        try:
            logits = self._run(self.decode_model, self.decode_signature, embedding, self.context_length, 1)
            self.session_state.context_length += 1
            self._mark_valid()
            return DecodeOutputs(logits=logits)
        except Exception:
            self._mark_invalid()
            raise


class XingEngine(PostMoEngine):
    """Orchestrate Xing request preprocessing, sampling, and text streaming."""

    def __init__(self, process: XingProcess, module: XingModule, *, sampling_params=None):
        self.process = process
        self.module = module
        self.sampling_params = sampling_params or SamplingParams()
        self.perf = module.perf
        self.last_result: RequestResult | None = None

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        model_format: str = "hmm",
        model_name: str | None = None,
        model_size: str | None = None,
        prefill_path: str | Path | None = None,
        decode_path: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        embedding_path: str | Path | None = None,
        backend: PostMoBackend | None = None,
        ndevice: int = 1,
        ncore: int | None = None,
        sampling_params: SamplingParams | None = None,
        perf: bool = False,
    ) -> "XingEngine":
        runtime_root = Path(model_dir).expanduser().resolve()
        if not runtime_root.is_dir():
            raise NotADirectoryError(runtime_root)
        if model_format not in ("hmm", "hmonnx"):
            raise ValueError(f"unsupported Xing model format: {model_format}")
        if backend is None:
            tracker = PerfTracker.create(enabled=perf, aggregate_parents=False)
            backend = TcimBackend(perf=tracker)
        else:
            tracker = backend.perf
        export_dirs = [
            path for path in (
                runtime_root,
                runtime_root / "hmquant",
                *sorted((runtime_root / "hmquant").glob("hmquant_*")),
            ) if (path / "hf_config").is_dir() and (path / "quant_embedding.pt").is_file()
        ]
        if model_format == "hmonnx":
            pairs = []
            for root in export_dirs:
                for candidate_prefill in sorted((root / "prefill").glob("*_prefill_with_act.onnx")):
                    prefix = candidate_prefill.name.removesuffix("_prefill_with_act.onnx")
                    candidate_decode = root / "decode" / f"{prefix}_decode_with_act.onnx"
                    if candidate_decode.is_file():
                        pairs.append((root, candidate_prefill, candidate_decode))
            if len(pairs) != 1 and (prefill_path is None or decode_path is None):
                raise ValueError(f"expected one Xing HMONNX Prefill/Decode pair under {runtime_root}, found {len(pairs)}")
            root = pairs[0][0] if len(pairs) == 1 else (export_dirs[0] if len(export_dirs) == 1 else runtime_root)
            if len(pairs) == 1:
                prefill_path = prefill_path or pairs[0][1]
                decode_path = decode_path or pairs[0][2]
        else:
            pairs = []
            expected_prefix = f"{model_name}-{model_size}" if model_name and model_size else None
            for candidate_prefill in sorted(runtime_root.glob("*_prefill.hmm*")):
                name = candidate_prefill.name
                prefix, suffix = name.split("_prefill.hmm", 1)
                candidate_decode = runtime_root / f"{prefix}_decode.hmm{suffix}"
                if (expected_prefix is None or prefix == expected_prefix) and candidate_decode.is_file():
                    pairs.append((candidate_prefill, candidate_decode))
            if len(pairs) != 1 and (prefill_path is None or decode_path is None):
                raise ValueError(f"expected one Xing HMM Prefill/Decode pair under {runtime_root}, found {len(pairs)}")
            if len(pairs) == 1:
                prefill_path = prefill_path or pairs[0][0]
                decode_path = decode_path or pairs[0][1]
            root = runtime_root
            if not (root / "hf_config").is_dir() or not (root / "quant_embedding.pt").is_file():
                if len(export_dirs) != 1 and (tokenizer_path is None or embedding_path is None):
                    raise FileNotFoundError(f"Xing tokenizer and embedding not found under {runtime_root}")
                if len(export_dirs) == 1:
                    root = export_dirs[0]
        prefill_path = Path(prefill_path).expanduser().resolve()
        decode_path = Path(decode_path).expanduser().resolve()
        prefill_info = json.loads(backend.model_info(prefill_path))
        if ncore is not None:
            if ncore <= 0:
                raise ValueError("ncore must be positive")
            if model_format == "hmm":
                for path, info in ((prefill_path, prefill_info), (decode_path, json.loads(backend.model_info(decode_path)))):
                    compiled_ncore = info.get("info", {}).get("core_num")
                    if compiled_ncore is not None and int(compiled_ncore) != ncore:
                        raise ValueError(f"HMM core count mismatch: {path}: compiled={compiled_ncore}, requested={ncore}")
        caches = [
            _tensor_item(item) for item in prefill_info["input"]
            if "kcache" in _tensor_item(item)["name"]
        ]
        if not caches or len(caches[0]["shape"]) < 3:
            raise ValueError(f"cannot infer KV cache capacity from {prefill_path}")
        context_max_length = int(caches[0]["shape"][-2])
        tokenizer_path = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else root / "hf_config"
        embedding_path = Path(embedding_path).expanduser().resolve() if embedding_path else root / "quant_embedding.pt"
        for path in (prefill_path, decode_path, embedding_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not tokenizer_path.is_dir():
            raise NotADirectoryError(tokenizer_path)
        module = XingModule(
            backend,
            prefill_path,
            decode_path,
            context_max_length=context_max_length,
            ndevice=ndevice,
            perf=tracker,
        )
        process = XingProcess(tokenizer_path, embedding_path)
        if process.embedding.shape[1] != module.embedding_size:
            raise ValueError("Xing embedding width does not match graph input")
        return cls(process, module, sampling_params=sampling_params)

    def clear_session(self) -> None:
        self.module.clear_session()

    def generate(self, request: EngineRequest | XingRequest) -> Iterator[OutputChunk]:
        if isinstance(request, XingRequest):
            keep_history = request.keep_history
            system_prompt = request.system_prompt
            enable_thinking = request.enable_thinking
        elif isinstance(request, EngineRequest):
            keep_history = False
            system_prompt = None
            enable_thinking = True
        else:
            raise TypeError("request must be an EngineRequest or XingRequest")
        self.last_result = None
        self.perf.start("llm.e2e")
        self.perf.start("llm.ttft")
        sampling = SamplingContext.create(self.sampling_params)
        sampled: list[int] = []
        visible: list[int] = []
        emitted_text = ""
        emitted_token_count = 0
        sequence = 0
        stop_reason = StopReason.MAX_NEW_TOKENS
        ttft_open = True
        e2e_open = True
        completed = False
        try:
            if not keep_history:
                self.clear_session()
            ids = self.process.preprocess(
                request.prompt,
                system_prompt=system_prompt,
                enable_thinking=enable_thinking,
            )
            with self.perf.scope("llm.prefill"):
                prefill = self.module.prefill(self.process.build_prefill_inputs(ids))
            prompt_tokens = tuple(int(token) for token in ids.reshape(-1))
            sampling = sampling.with_previous_tokens(prompt_tokens)
            token = self.process.sample_prefill_outputs(prefill, sampling).token_id
            self.perf.end("llm.ttft")
            ttft_open = False
            while True:
                sampled.append(token)
                if token in self.process.eos_token_ids:
                    stop_reason = StopReason.EOS
                    break
                visible.append(token)
                delta = self.process.decode_text(tuple(visible), emitted_text)
                if delta:
                    emitted_text += delta
                    chunk_tokens = tuple(visible[emitted_token_count:])
                    emitted_token_count = len(visible)
                    sequence += 1
                    self.perf.end("llm.e2e")
                    e2e_open = False
                    yield OutputChunk(request.request_id, sequence, delta, chunk_tokens, False)
                    self.perf.start("llm.e2e")
                    e2e_open = True
                if request.max_new_tokens is not None and len(sampled) >= request.max_new_tokens:
                    break
                if self.module.remaining_context <= 0:
                    stop_reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope("llm.decode"):
                    outputs = self.module.decode(self.process.build_decode_inputs(token))
                sampling = sampling.with_previous_tokens(prompt_tokens + tuple(visible))
                token = self.process.sample_decode_outputs(outputs, sampling).token_id
            tail = self.process.decode_text(tuple(visible), emitted_text, final=True)
            if tail:
                chunk_tokens = tuple(visible[emitted_token_count:])
                emitted_token_count = len(visible)
                sequence += 1
                emitted_text += tail
                yield OutputChunk(request.request_id, sequence, tail, chunk_tokens, False)
            sequence += 1
            self.last_result = RequestResult(
                request.request_id,
                stop_reason,
                int(ids.shape[1]),
                len(sampled),
                len(visible),
                max(0, len(sampled) - 1),
                sequence,
            )
            self.perf.set_metrics(
                "llm",
                input_tokens=int(ids.shape[1]),
                output_tokens=len(sampled),
                decode_tokens=max(0, len(sampled) - 1),
            )
            completed = True
            self.perf.end("llm.e2e")
            e2e_open = False
            yield OutputChunk(request.request_id, sequence, "", (), True, stop_reason)
        finally:
            if ttft_open:
                self.perf.end("llm.ttft")
            if e2e_open:
                self.perf.end("llm.e2e")
            if not completed:
                self.clear_session()
