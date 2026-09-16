# Copyright (c) 2026 HOUMO AI
#
# File: qwen_pipeline_module.py
# Description:
#   Two-process Runtime module for the Qwen3.8 Pipeline model.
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

"""Two-process Runtime module for the Qwen3.8 pipeline model."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Any
import numpy as np

from postmo_engine.core import (
    DecodeInputs,
    DecodeOutputs,
    ModuleSessionState,
    PostMoModule,
    PrefillInputs,
    PrefillOutputs,
    SessionStatus,
)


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
    from qwen_module import _build_vision_inputs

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


def _worker_main(stage: int, model_dir: str, model_prefix: str, vision_paths, perf_enabled, request_q, response_q):
    """Load one pipeline stage and serve prefill/decode requests forever."""
    try:
        from postmo_engine.backend import TcimBackend
        from postmo_engine.perf import PerfTracker

        root = Path(model_dir)
        backend = TcimBackend(perf=PerfTracker.create(enabled=perf_enabled))
        manager = backend.create_weight_manager(stage)
        prefill_path = root / f"{model_prefix}_prefill_part{stage}.hmm"
        decode_path = root / f"{model_prefix}_decode_part{stage}.hmm"
        backend.prepare_model_group(
            manager,
            model_paths=(prefill_path, decode_path),
        )
        prefill = backend.load_model(
            prefill_path,
            model_category="llm",
            model_role="prefill",
            weight_manager=manager,
        )
        input_names = backend.input_names(prefill)
        embedding = next(
            name for name in input_names
            if len(tuple(backend.input_info(prefill, name).shape)) == 3
        )
        sequence = int(backend.input_info(prefill, embedding).shape[1])
        embedding_size = int(backend.input_info(prefill, embedding).shape[2])
        def signature(model, sequence_length):
            names = backend.input_names(model)
            required = lambda *items: next(name for name in items if name in names)
            return {
                "inputs": names,
                "embedding": next(
                    name for name in names
                    if len(tuple(backend.input_info(model, name).shape)) == 3
                ),
                "sequence": sequence_length,
                "valid_length": required("valid_length"),
                "current_length": required("current_length"),
                "attention_mask": required("linear_attn_mask", "attention_mask"),
                "positions": (
                    required("time_position_ids"),
                    required("hight_position_ids", "height_position_ids"),
                    required("width_position_ids"),
                ),
            }
        prefill_sig = signature(prefill, sequence)
        state_names = tuple(name for name in input_names if _is_state(name))
        decode = backend.load_model(
            decode_path,
            model_category="llm",
            model_role="decode",
            weight_manager=manager,
            dummy_inputs=state_names,
        )
        decode_sig = signature(decode, 1)
        vision_models = {}
        if stage == 0:
            for gear, path in sorted(vision_paths.items()):
                vision_models[int(gear)] = backend.load_model(
                    path,
                    model_category="llm",
                    model_role=f"vision_m{gear}",
                    weight_manager=manager,
                )
        prefill_outputs = set(backend.output_names(prefill))
        decode_outputs = set(backend.output_names(decode))
        for name in state_names:
            state = backend.get_device_input(prefill, name)
            backend.bind_device_input(decode, name, state)
            output = _state_output(name)
            if output in prefill_outputs:
                backend.bind_device_output(prefill, output, state)
            if output in decode_outputs:
                backend.bind_device_output(decode, output, state)
            backend.zero_tensor(state)
        response_q.put(("ready", stage, sequence, embedding_size))
        while True:
            command, payload = request_q.get()
            if command == "close":
                response_q.put(("closed", stage))
                return
            if command == "clear":
                for name in state_names:
                    backend.zero_tensor(backend.get_device_input(prefill, name))
                response_q.put(("ok", stage))
                continue
            if command == "perf_snapshot":
                response_q.put(("perf_snapshot", stage, backend.perf.summary()))
                continue
            if command == "vision":
                output = _run_vision_request(backend, vision_models, payload)
                response_q.put(("output", stage, output))
                continue
            output = _run_model_request(
                backend,
                stage,
                command,
                payload,
                prefill,
                decode,
                prefill_sig,
                decode_sig,
            )
            response_q.put(("output", stage, output))
    except Exception as error:
        response_q.put(("error", stage, repr(error)))


class QwenPipelineModule(PostMoModule):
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
