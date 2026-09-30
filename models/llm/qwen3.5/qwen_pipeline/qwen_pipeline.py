# Copyright (c) 2026 HOUMO AI
#
# File: qwen_pipeline.py
# Description:
#   Qwen3.8 Pipeline signatures, CPU processing, Runtime module, and engine.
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

"""Qwen3.8 two-stage Pipeline model-local PostMo implementation."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import json
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any

import numpy as np

from postmo_engine.backend import PostMoBackend, TcimBackend
from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    EngineRequest,
    ModuleSessionState,
    OutputChunk,
    PostMoEngine,
    PostMoModule,
    PrefillInputs,
    PrefillOutputs,
    RequestResult,
    SessionStatus,
    StopReason,
)
from postmo_engine.perf import PerfTracker
from postmo_engine.sampling import SamplingContext, SamplingParams


@dataclass(frozen=True)
class HmQwen35PipelineSignature:
    embeddings: str
    embedding_shape: tuple[int, ...]
    valid_length: str
    current_length: str
    attention_mask: str
    positions: tuple[str, str, str]
    states: tuple[str, ...]
    logits: str | None
    boundary: str | None
    prefill_length: int
    embedding_size: int


def parse_signature(backend: PostMoBackend, model: Any) -> HmQwen35PipelineSignature:
    names = backend.input_names(model)
    infos = {name: backend.input_info(model, name) for name in names}
    embedding = next(
        (name for name in names if len(tuple(infos[name].shape)) == 3), None
    )
    if embedding is None:
        raise ValueError("pipeline graph has no rank-3 embedding input")
    def required(*candidates: str) -> str:
        for name in candidates:
            if name in names:
                return name
        raise ValueError(f"pipeline graph is missing input {candidates[0]!r}")
    outputs = backend.output_names(model)
    return HmQwen35PipelineSignature(
        embeddings=embedding,
        embedding_shape=tuple(infos[embedding].shape),
        valid_length=required("valid_length"),
        current_length=required("current_length"),
        attention_mask=required("linear_attn_mask", "attention_mask"),
        positions=(
            required("time_position_ids"),
            required("hight_position_ids", "height_position_ids"),
            required("width_position_ids"),
        ),
        states=tuple(name for name in names if "cache" in name or "recurrent_state" in name),
        logits="logits" if "logits" in outputs else None,
        boundary=next(
            (name for name in outputs if "cache" not in name and "recurrent_state" not in name and name != "logits"),
            None,
        ),
        prefill_length=int(infos[embedding].shape[1]),
        embedding_size=int(infos[embedding].shape[2]),
    )
MODEL_FAMILY_DIR = Path(__file__).resolve().parent.parent
if str(MODEL_FAMILY_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_FAMILY_DIR))

from qwen_shared import HmQwen35PreparedRequest, HmQwen35Process


HmQwen35PipelineRequest = HmQwen35PreparedRequest


class HmQwen35PipelineProcess(HmQwen35Process):
    """Use Qwen3.5-compatible text/vision preprocessing for the pipeline graph."""
def _state_output(name: str) -> str | None:
    if name.startswith("past_conv_cache_"):
        return name.replace("past_conv_cache_", "conv_cache_out_", 1)
    if name.startswith("past_recurrent_state_"):
        return name.replace("past_recurrent_state_", "recurrent_state_out_", 1)
    return None


def _is_state(name: str) -> bool:
    return "cache" in name or "recurrent_state" in name


def _set_inputs(backend, model, signature, activation, valid_length, current_length, positions):
    names = signature["inputs"]
    embedding_name = signature["embedding"]
    sequence = signature["sequence"]
    positions = np.asarray(positions, dtype=np.int32)
    if positions.shape[-1] < sequence:
        positions = np.pad(
            positions,
            ((0, 0), (0, sequence - positions.shape[-1])),
            mode="edge",
        )
    values = {
        embedding_name: np.ascontiguousarray(activation),
        signature["valid_length"]: np.array([valid_length], dtype=np.int32),
        signature["current_length"]: np.array([current_length], dtype=np.int32),
        signature["attention_mask"]: np.pad(
            np.ones((1, current_length), dtype=np.float16),
            ((0, 0), (0, sequence - current_length)),
        ),
    }
    for index, name in enumerate(signature["positions"]):
        values[name] = np.ascontiguousarray(positions[index])
    backend.set_host_inputs(model, values)


def _run_vision_request(backend, vision_models, payload):
    from qwen_shared import _build_vision_inputs

    pixels = np.asarray(payload["pixel_values"])
    grids = np.asarray(payload["image_grid_thw"]).reshape(-1, 3)
    features = []
    offset = 0
    available_gears = tuple(sorted(vision_models))
    for grid in grids:
        valid_patches = int(np.prod(grid))
        valid_tokens = valid_patches // 4
        gear = next((item for item in available_gears if valid_tokens <= item), None)
        if gear is None:
            raise ValueError(
                f"image needs {valid_tokens} tokens, available visual gears: {available_gears}"
            )
        visual = vision_models[gear]
        image = pixels[offset : offset + valid_patches]
        offset += valid_patches
        position_info = backend.input_info(visual, "position_weights")
        values, _ = _build_vision_inputs(
            image,
            grid,
            int(backend.input_info(visual, "pixel_values").shape[1]),
            np.dtype(position_info.dtype),
            int(payload["num_position_embeddings"]),
            int(payload["visual_rope_cache_length"]),
        )
        backend.set_host_inputs(visual, values)
        backend.run(visual)
        output_name = backend.output_names(visual)[0]
        output = np.asarray(backend.get_output(visual, output_name))
        features.append(output.reshape(-1, output.shape[-1])[:valid_tokens])
    return np.concatenate(features, axis=0)


def _run_model_request(backend, stage, command, payload, prefill, decode, prefill_sig, decode_sig):
    model = prefill if command == "prefill" else decode
    signature = prefill_sig if command == "prefill" else decode_sig
    _set_inputs(
        backend,
        model,
        signature,
        payload["activation"],
        payload["valid_length"],
        payload["current_length"],
        payload["positions"],
    )
    backend.run(model)
    outputs = backend.output_names(model)
    output_name = "logits" if stage == 1 else next(
        name for name in outputs if not _is_state(name)
    )
    return np.asarray(backend.get_output(model, output_name))


def _worker_signature(backend: PostMoBackend, model: Any, sequence: int) -> dict[str, Any]:
    """Describe the Runtime inputs used by one pipeline stage graph."""
    names = backend.input_names(model)

    def required(*candidates: str) -> str:
        return next(name for name in candidates if name in names)

    return {
        "inputs": names,
        "embedding": next(
            name for name in names
            if len(tuple(backend.input_info(model, name).shape)) == 3
        ),
        "sequence": sequence,
        "valid_length": required("valid_length"),
        "current_length": required("current_length"),
        "attention_mask": required("linear_attn_mask", "attention_mask"),
        "positions": (
            required("time_position_ids"),
            required("hight_position_ids", "height_position_ids"),
            required("width_position_ids"),
        ),
    }


@dataclass
class _PipelineStageRuntime:
    """Own the models and state buffers used inside one worker process."""

    backend: PostMoBackend
    stage: int
    prefill: Any
    decode: Any
    prefill_signature: dict[str, Any]
    decode_signature: dict[str, Any]
    vision_models: dict[int, Any]
    state_names: tuple[str, ...]
    prefill_outputs: set[str]
    decode_outputs: set[str]
    local_state_buffers: dict[str, tuple[Any, Any]]
    local_state_active: dict[str, int]

    @staticmethod
    def _is_local_state(name: str) -> bool:
        return "conv_cache" in name or "recurrent_state" in name

    def initialize_states(self) -> None:
        """Bind shared states and create ping-pong buffers for local states."""
        for name in self.state_names:
            if self._is_local_state(name):
                self._initialize_local_state(name)
            else:
                self._initialize_shared_state(name)
        self.rebind_local_states()
        self._zero_local_states()

    def _initialize_local_state(self, name: str) -> None:
        state = self.backend.get_device_input(self.prefill, name)
        output = _state_output(name)
        alternate = (
            self.backend.get_device_output(self.prefill, output)
            if output in self.prefill_outputs
            else self.backend.clone_tensor(state)
        )
        self.local_state_buffers[name] = (state, alternate)
        self.local_state_active[name] = 0

    def _initialize_shared_state(self, name: str) -> None:
        state = self.backend.get_device_input(self.prefill, name)
        output = _state_output(name)
        self.backend.bind_device_input(self.decode, name, state)
        if output in self.prefill_outputs:
            self.backend.bind_device_output(self.prefill, output, state)
        if output in self.decode_outputs:
            self.backend.bind_device_output(self.decode, output, state)
        self.backend.zero_tensor(state)

    def rebind_local_states(self) -> None:
        """Bind each graph to the active input and inactive output buffer."""
        for name, buffers in self.local_state_buffers.items():
            active = self.local_state_active[name]
            current = buffers[active]
            next_buffer = buffers[1 - active]
            output = _state_output(name)
            self.backend.bind_device_input(self.prefill, name, current)
            self.backend.bind_device_input(self.decode, name, current)
            if output in self.prefill_outputs:
                self.backend.bind_device_output(self.prefill, output, next_buffer)
            if output in self.decode_outputs:
                self.backend.bind_device_output(self.decode, output, next_buffer)

    def commit_local_states(self, command: str) -> None:
        """Publish state outputs only after the selected graph succeeds."""
        outputs = self.prefill_outputs if command == "prefill" else self.decode_outputs
        for name in self.local_state_active:
            if _state_output(name) in outputs:
                self.local_state_active[name] = 1 - self.local_state_active[name]
        self.rebind_local_states()

    def clear_states(self) -> None:
        """Reset shared and ping-pong state buffers for a new request."""
        shared_names = (
            name for name in self.state_names
            if name not in self.local_state_buffers
        )
        for name in shared_names:
            self.backend.zero_tensor(self.backend.get_device_input(self.prefill, name))
        self._zero_local_states()
        for name in self.local_state_active:
            self.local_state_active[name] = 0
        self.rebind_local_states()

    def _zero_local_states(self) -> None:
        for buffers in self.local_state_buffers.values():
            for state in buffers:
                self.backend.zero_tensor(state)

    def run_model(self, command: str, payload: dict[str, Any]) -> np.ndarray:
        """Run one Prefill or Decode graph and commit its local state."""
        output = _run_model_request(
            self.backend,
            self.stage,
            command,
            payload,
            self.prefill,
            self.decode,
            self.prefill_signature,
            self.decode_signature,
        )
        self.commit_local_states(command)
        return output


def _load_vision_models(
    backend: PostMoBackend,
    manager: Any,
    stage: int,
    vision_paths: dict[int, str],
) -> dict[int, Any]:
    """Load visual gears only in the first pipeline stage."""
    if stage != 0:
        return {}
    return {
        int(gear): backend.load_model(
            path,
            model_category="llm",
            model_role=f"vision_m{gear}",
            weight_manager=manager,
        )
        for gear, path in sorted(vision_paths.items())
    }


def _load_stage_runtime(
    stage: int,
    model_dir: str,
    model_prefix: str,
    vision_paths: dict[int, str],
    perf_enabled: bool,
) -> tuple[_PipelineStageRuntime, int, int]:
    """Load both language graphs and initialize one stage's state buffers."""
    backend = TcimBackend(perf=PerfTracker.create(enabled=perf_enabled))
    manager = backend.create_weight_manager(stage)
    root = Path(model_dir)
    prefill_path = root / f"{model_prefix}_prefill_part{stage}.hmm"
    decode_path = root / f"{model_prefix}_decode_part{stage}.hmm"
    backend.prepare_model_group(manager, model_paths=(prefill_path, decode_path))
    prefill = backend.load_model(
        prefill_path,
        model_category="llm",
        model_role="prefill",
        weight_manager=manager,
    )
    prefill_inputs = backend.input_names(prefill)
    embedding = next(
        name for name in prefill_inputs
        if len(tuple(backend.input_info(prefill, name).shape)) == 3
    )
    prefill_signature = _worker_signature(
        backend,
        prefill,
        int(backend.input_info(prefill, embedding).shape[1]),
    )
    sequence = int(prefill_signature["sequence"])
    embedding_size = int(backend.input_info(prefill, prefill_signature["embedding"]).shape[2])
    state_names = tuple(name for name in prefill_signature["inputs"] if _is_state(name))
    decode = backend.load_model(
        decode_path,
        model_category="llm",
        model_role="decode",
        weight_manager=manager,
        dummy_inputs=state_names,
    )
    runtime = _PipelineStageRuntime(
        backend=backend,
        stage=stage,
        prefill=prefill,
        decode=decode,
        prefill_signature=prefill_signature,
        decode_signature=_worker_signature(backend, decode, 1),
        vision_models=_load_vision_models(backend, manager, stage, vision_paths),
        state_names=state_names,
        prefill_outputs=set(backend.output_names(prefill)),
        decode_outputs=set(backend.output_names(decode)),
        local_state_buffers={},
        local_state_active={},
    )
    runtime.initialize_states()
    return runtime, sequence, embedding_size


def _serve_stage(runtime: _PipelineStageRuntime, request_q: Any, response_q: Any) -> None:
    """Serve worker commands until the parent requests shutdown."""
    while True:
        command, payload = request_q.get()
        if command == "close":
            response_q.put(("closed", runtime.stage))
            return
        if command == "clear":
            runtime.clear_states()
            response_q.put(("ok", runtime.stage))
        elif command == "perf_snapshot":
            response_q.put(("perf_snapshot", runtime.stage, runtime.backend.perf.summary()))
        elif command == "vision":
            output = _run_vision_request(runtime.backend, runtime.vision_models, payload)
            response_q.put(("output", runtime.stage, output))
        else:
            response_q.put(("output", runtime.stage, runtime.run_model(command, payload)))


def _worker_main(
    stage: int,
    model_dir: str,
    model_prefix: str,
    vision_paths: dict[int, str],
    perf_enabled: bool,
    request_q: Any,
    response_q: Any,
) -> None:
    """Load one pipeline stage and serve prefill/decode requests forever."""
    try:
        runtime, sequence, embedding_size = _load_stage_runtime(
            stage,
            model_dir,
            model_prefix,
            vision_paths,
            perf_enabled,
        )
        response_q.put(("ready", stage, sequence, embedding_size))
        _serve_stage(runtime, request_q, response_q)
    except Exception as error:
        response_q.put(("error", stage, repr(error)))


class HmQwen35PipelineModule(PostMoModule):
    """Own two persistent device workers and pipeline their activations."""

    def __init__(
        self,
        backend,
        model_dir: str | Path,
        model_prefix: str,
        *,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        perf=None,
    ):
        del backend
        self.perf = perf
        self.session_state = ModuleSessionState()
        self.vision_paths = dict(vision_paths or {})
        self.vision_min_pixels = int(vision_min_pixels)
        self.num_position_embeddings = int(num_position_embeddings)
        self.visual_rope_cache_length = int(visual_rope_cache_length)
        self.patch_size = int(patch_size)
        self._request_queues = [mp.Queue(maxsize=2) for _ in range(2)]
        self._response_queues = [mp.Queue(maxsize=2) for _ in range(2)]
        self._workers = []
        for stage in range(2):
            worker = mp.Process(
                target=_worker_main,
                args=(stage, str(model_dir), model_prefix, self.vision_paths, bool(self.perf.enabled),
                      self._request_queues[stage], self._response_queues[stage]),
                name=f"qwen38_pipeline_stage_{stage}",
            )
            worker.start()
            self._workers.append(worker)
        ready = [self._response_queues[stage].get() for stage in range(2)]
        for response in ready:
            if response[0] != "ready":
                self.close()
                raise RuntimeError(f"pipeline worker failed during startup: {response}")
        self._prefill_length = ready[0][2]
        self._embedding_size = ready[0][3]
        self._context_max_length = 262144
        self.clear_session()

    @property
    def context_length(self) -> int:
        return self.session_state.context_length

    @property
    def context_max_length(self) -> int:
        return self._context_max_length

    @property
    def prefill_length(self) -> int:
        return self._prefill_length

    @property
    def embedding_size(self) -> int:
        return self._embedding_size

    def _call(self, stage: int, command: str, payload=None):
        self._send(stage, command, payload)
        response = self._receive(stage)
        if response[0] == "output":
            return response[2]
        return None

    def _send(self, stage: int, command: str, payload=None) -> None:
        worker = self._workers[stage]
        if not worker.is_alive():
            raise RuntimeError(f"pipeline worker {stage} exited with {worker.exitcode}")
        self._request_queues[stage].put((command, payload))

    def _receive(self, stage: int):
        response = self._response_queues[stage].get()
        if response[0] == "error":
            raise RuntimeError(f"pipeline worker {stage} failed: {response[2]}")
        return response

    def clear_session(self) -> None:
        for stage in range(2):
            self._call(stage, "clear")
        self.session_state = ModuleSessionState()

    def worker_perf_reports(self) -> tuple[Any, ...]:
        """Return immutable Backend perf snapshots from both pipeline workers."""
        for stage in range(2):
            self._send(stage, "perf_snapshot")
        reports = []
        for stage in range(2):
            response = self._receive(stage)
            if response[0] != "perf_snapshot":
                raise RuntimeError(f"unexpected perf response from stage {stage}: {response}")
            reports.append(response[2])
        return tuple(reports)

    def close(self) -> None:
        for stage in range(2):
            if self._workers[stage].is_alive():
                self._request_queues[stage].put(("close", None))
        for worker in self._workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _run_pipeline(self, command, activation, valid_length, current_length, positions):
        payload = {
            "activation": np.asarray(activation),
            "valid_length": int(valid_length),
            "current_length": int(current_length),
            "positions": np.asarray(positions),
        }
        boundary = self._call(0, command, payload)
        payload["activation"] = boundary
        return self._call(1, command, payload)

    def _run_prefill_pipeline(self, payloads: list[dict]) -> np.ndarray:
        """Overlap stage 0 and stage 1 while processing prefill chunks."""
        if not payloads:
            raise ValueError("prefill payloads must not be empty")

        # Prime stage 0, then keep one request in flight on each stage.
        self._send(0, "prefill", payloads[0])
        final_output = None
        for index in range(len(payloads)):
            response = self._receive(0)
            if response[0] != "output":
                raise RuntimeError(f"unexpected stage 0 response: {response}")
            boundary = response[2]

            stage1_payload = dict(payloads[index])
            stage1_payload["activation"] = boundary
            self._send(1, "prefill", stage1_payload)

            if index + 1 < len(payloads):
                self._send(0, "prefill", payloads[index + 1])

            if index > 0:
                response = self._receive(1)
                if response[0] != "output":
                    raise RuntimeError(f"unexpected stage 1 response: {response}")
                final_output = response[2]

        # Drain the last stage 1 result after stage 0 has submitted every chunk.
        if payloads:
            response = self._receive(1)
            if response[0] != "output":
                raise RuntimeError(f"unexpected stage 1 response: {response}")
            final_output = response[2]
        return np.asarray(final_output)

    @property
    def vision_patch_capacity(self) -> int:
        # Visual gear names are merged image-token capacities. The processor
        # works with pre-merge patches, with four patches per output token.
        return max(self.vision_paths, default=0) * 4

    def run_vision(self, pixel_values: Any, image_grid_thw: Any) -> np.ndarray:
        if not self.vision_paths:
            raise ValueError("no visual HMM models are configured")
        return self._call(
            0,
            "vision",
            {
                "pixel_values": np.asarray(pixel_values),
                "image_grid_thw": np.asarray(image_grid_thw),
                "num_position_embeddings": self.num_position_embeddings,
                "visual_rope_cache_length": self.visual_rope_cache_length,
            },
        )

    def prefill(self, inputs: PrefillInputs) -> PrefillOutputs:
        embeddings = np.asarray(inputs.embeddings)
        positions = np.asarray(inputs.positions)
        self._begin_execution()
        logits = None
        try:
            payloads = []
            for start in range(0, inputs.input_length, self.prefill_length):
                current = min(self.prefill_length, inputs.input_length - start)
                activation = np.zeros(
                    (1, self.prefill_length, self.embedding_size), dtype=embeddings.dtype
                )
                activation[:, :current] = embeddings[:, start:start + current]
                payloads.append(
                    {
                        "activation": activation,
                        "valid_length": self.context_length + start,
                        "current_length": current,
                        "positions": positions[:, start:start + current] + self.context_length,
                    }
                )
            logits = self._run_prefill_pipeline(payloads)
            self.session_state.context_length += inputs.input_length
            self._mark_valid()
            return PrefillOutputs(logits=logits)
        except Exception:
            self._mark_invalid()
            raise

    def decode(self, inputs: DecodeInputs) -> DecodeOutputs:
        self._begin_execution()
        try:
            position = self.context_length if inputs.position is None else int(inputs.position)
            logits = self._run_pipeline(
                "decode", np.asarray(inputs.embedding).reshape(1, 1, self.embedding_size),
                self.context_length, 1, np.full((3, 1), position, dtype=np.int32),
            )
            self.session_state.context_length += 1
            self._mark_valid()
            return DecodeOutputs(logits=logits)
        except Exception:
            self._mark_invalid()
            raise
_LLM_E2E_SCOPE = "llm.e2e"
_LLM_TTFT_SCOPE = "llm.ttft"


@dataclass(frozen=True)
class HmQwen35PipelineEngineRequest:
    request_id: str
    prompt: str
    max_new_tokens: int
    images: tuple[Any, ...] = ()
    system_prompt: str | None = None
    image_after: bool = False


class HmQwen35PipelineEngine(PostMoEngine):
    def __init__(self, process, module, *, sampling_params=None, perf=None):
        self.process = process
        self.module = module
        self.sampling_params = sampling_params or SamplingParams()
        self.perf = perf if perf is not None else module.perf
        self.last_result = None

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        model_prefix: str,
        tokenizer_path: str | Path,
        embedding_path: str | Path,
        vision_paths: dict[int, str] | None = None,
        vision_min_pixels: int = 65536,
        num_position_embeddings: int = 2304,
        visual_rope_cache_length: int = 3072,
        patch_size: int = 16,
        ndevice: int = 2,
        batch: int = 1,
        sampling_params: SamplingParams | None = None,
        perf: bool = False,
    ) -> "HmQwen35PipelineEngine":
        if ndevice != 2:
            raise ValueError("HmQwen35PipelineEngine requires ndevice=2")
        if batch != 1:
            raise ValueError("HmQwen35PipelineEngine only supports batch=1")
        tracker = PerfTracker.create(enabled=perf)
        backend = TcimBackend(perf=tracker)
        module = HmQwen35PipelineModule(
            backend,
            model_dir,
            model_prefix,
            vision_paths=vision_paths,
            vision_min_pixels=vision_min_pixels,
            num_position_embeddings=num_position_embeddings,
            visual_rope_cache_length=visual_rope_cache_length,
            patch_size=patch_size,
            perf=tracker,
        )
        process = HmQwen35PipelineProcess(
            tokenizer_path,
            embedding_path,
            module.embedding_size,
            vision_min_pixels=vision_min_pixels,
            vision_max_pixels=module.vision_patch_capacity * patch_size**2,
            patch_size=patch_size,
        )
        return cls(
            process,
            module,
            sampling_params=sampling_params,
            perf=tracker,
        )

    def clear_session(self) -> None:
        self.module.clear_session()

    def worker_perf_reports(self):
        """Return Backend-owned timing snapshots for the two pipeline stages."""
        return self.module.worker_perf_reports()

    def generate(self, request: EngineRequest | HmQwen35PipelineEngineRequest) -> Iterator[OutputChunk]:
        if isinstance(request, HmQwen35PipelineEngineRequest):
            request_id = request.request_id
            prompt = request.prompt
            max_new_tokens = request.max_new_tokens
            images = request.images
            system_prompt = request.system_prompt
            image_after = request.image_after
        elif isinstance(request, EngineRequest):
            request_id = request.request_id
            prompt = request.prompt
            max_new_tokens = request.max_new_tokens
            images = ()
            system_prompt = None
            image_after = False
        else:
            raise TypeError("request must be an EngineRequest or HmQwen35PipelineEngineRequest")
        if images and not self.module.vision_paths:
            raise ValueError("no Qwen3.5 Vision graphs are loaded")
        if system_prompt is None:
            system_prompt = "介绍一下这些图片" if images else "You are a helpful assistant."
        self.perf.start(_LLM_E2E_SCOPE)
        self.perf.start(_LLM_TTFT_SCOPE)
        e2e_open = True
        ttft_open = True
        completed = False
        sampling = SamplingContext.create(self.sampling_params)
        try:
            self.clear_session()
            prepared = self.process.preprocess(
                prompt,
                images=images,
                system_prompt=system_prompt,
                image_after=image_after,
            )
            rope_delta = 0
            if prepared.uses_vision:
                with self.perf.scope("llm.vision"):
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
                )
            prefill_inputs = self.process.build_prefill_inputs(prepared)
            with self.perf.scope("llm.prefill"):
                prefill_outputs = self.module.prefill(prefill_inputs)
            token = self.process.sample_prefill_outputs(
                prefill_outputs,
                sampling,
            ).token_id
            sampled = [token]
            visible = []
            emitted = ""
            sequence = 0
            decode_count = 0
            stop_reason = StopReason.MAX_NEW_TOKENS
            self.perf.end(_LLM_TTFT_SCOPE)
            ttft_open = False
            while True:
                if token in self.process.eos_token_ids:
                    stop_reason = StopReason.EOS
                    break
                visible.append(token)
                delta = self.process.decode_text(tuple(visible), emitted)
                if delta:
                    emitted += delta
                    sequence += 1
                    self.perf.end(_LLM_E2E_SCOPE)
                    e2e_open = False
                    yield OutputChunk(request_id, sequence, delta, (token,), False)
                    self.perf.start(_LLM_E2E_SCOPE)
                    e2e_open = True
                if len(sampled) >= max_new_tokens:
                    break
                if self.module.remaining_context <= 0:
                    stop_reason = StopReason.CONTEXT_CAPACITY
                    break
                with self.perf.scope("llm.decode"):
                    outputs = self.module.decode(
                        self.process.build_decode_inputs(
                            token,
                            position=self.module.context_length + rope_delta,
                        )
                    )
                    decode_count += 1
                    token = self.process.sample_decode_outputs(
                        outputs,
                        sampling.with_previous_tokens(sampled),
                    ).token_id
                sampled.append(token)
            remainder = self.process.decode_text(tuple(visible), emitted, final=True)
            if remainder:
                sequence += 1
                self.perf.end(_LLM_E2E_SCOPE)
                e2e_open = False
                yield OutputChunk(request_id, sequence, remainder, (), False)
                self.perf.start(_LLM_E2E_SCOPE)
                e2e_open = True
            sequence += 1
            self.last_result = RequestResult(
                request_id,
                stop_reason,
                prefill_inputs.input_length,
                len(sampled),
                len(visible),
                decode_count,
                sequence,
            )
            self.perf.set_metrics(
                "llm",
                input_tokens=prefill_inputs.input_length,
                output_tokens=len(sampled),
                decode_tokens=decode_count,
            )
            completed = True
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
                e2e_open = False
            yield OutputChunk(request_id, sequence, "", (), True, stop_reason)
        finally:
            if ttft_open:
                self.perf.end(_LLM_TTFT_SCOPE)
            if e2e_open:
                self.perf.end(_LLM_E2E_SCOPE)
            if not completed:
                self.clear_session()

__all__ = [
    "HmQwen35PipelineEngine",
    "HmQwen35PipelineEngineRequest",
    "HmQwen35PipelineModule",
    "HmQwen35PipelineProcess",
    "HmQwen35PipelineRequest",
    "HmQwen35PipelineSignature",
    "parse_signature",
]
