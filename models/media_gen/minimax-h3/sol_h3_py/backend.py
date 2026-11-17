# Copyright (c) 2026 HOUMO AI
#
# File: backend.py
# Description:
#   Adapt tcim_lite HMM session inputs and outputs, asynchronous
#   execution, and memory-mapped model source ownership.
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
#
# Sol-H3 licensing:
# This file's Apache-2.0 license covers the HOUMO integration code only.
# Model weights and separately downloaded author sources retain their own terms.
# See models/media_gen/minimax-h3/README.MD, repository-root NOTICE and
# THIRD_PARTY_NOTICES, under "MiniMax Sol-H3", for sources and conditions.

"""SDK session I/O and mmap source ownership."""
from __future__ import annotations

import gc
import mmap
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from postmo_engine.perf import PerfTracker

from .host import require_finite
from .deployment import canonical_hmm_inputs, name_map

class MappedModelBuffer:
    """Own a read-only model mapping; sessions retain it while native views exist."""

    def __init__(self, path):
        self.mapping = None
        self.view = None
        with Path(path).open("rb") as source:
            self.size = os.fstat(source.fileno()).st_size
            if not self.size:
                raise ValueError(f"Empty compiled model: {path}")
            self.mapping = mmap.mmap(source.fileno(), self.size, access=mmap.ACCESS_READ)
        self.view = memoryview(self.mapping)

    def __len__(self):
        return self.size

    def prefetch(self, cancel):
        # NumPy touches one byte per page in C, releasing the GIL. Bound each
        # chunk's RSS; DONTNEED keeps the file cache available to later loads.
        chunk = 64 * 2**20
        for start in range(0, self.size, chunk):
            if cancel.is_set():
                return False
            count = min(chunk, self.size - start)
            pages = np.frombuffer(self.view, dtype=np.uint8, count=count, offset=start)[::mmap.PAGESIZE]
            try:
                pages.sum(dtype=np.uint64)
            finally:
                del pages
            self.mapping.madvise(mmap.MADV_DONTNEED, start, count)
        return not cancel.is_set()

    def discard_resident_pages(self):
        self.mapping.madvise(mmap.MADV_DONTNEED)

    def close(self):
        if self.view is not None:
            self.view.release()
            self.view = None
        if self.mapping is not None:
            self.mapping.close()
            self.mapping = None

    def __del__(self):
        self.close()


class HmmSession:
    """Strict named ABI adapter; host outputs own their memory after release."""

    def __init__(
        self,
        tcim,
        manager,
        entry,
        graph,
        *,
        model_bytes=None,
        weight_manager=None,
        perf=None,
        perf_path="sol_h3.models.hmm",
    ):
        self.perf = perf if perf is not None else PerfTracker.create(enabled=False)
        self.perf_path = perf_path
        self._call_span = None
        self._infer_span = None
        io_lazy_mode = entry.get("deployment", {}).get("io_lazy_mode")
        if io_lazy_mode is not None and type(io_lazy_mode) is not bool:
            raise ValueError("io_lazy_mode must be False, True or None")
        self._cpu_device = tcim.runtime.Device.CPU
        self.weight_manager = (
            tcim.runtime.WeightManager(manager)
            if weight_manager is None
            else weight_manager
        )
        self.option = tcim.runtime.Option(self.weight_manager)
        if io_lazy_mode is not None:
            self.option.enable_io_lazy_mode(io_lazy_mode)
        # The SDK borrows .hmms storage until Module destruction. Keep its
        # owner, even after the runtime's prefetch cache drops this source.
        self._model_source_keepalive = model_bytes if len(entry["devices"]) > 1 else None
        payload = model_bytes.view if isinstance(model_bytes, MappedModelBuffer) else model_bytes
        self.model = (
            tcim.runtime.load(str(entry["path"]), option=self.option)
            if payload is None
            else tcim.runtime.load_from_mem(payload, option=self.option)
        )
        if isinstance(model_bytes, MappedModelBuffer):
            model_bytes.discard_resident_pages()
        self.inputs = name_map(
            [self.model.get_input_name(i) for i in range(self.model.get_num_inputs())]
        )
        self.inputs = canonical_hmm_inputs(self.inputs, graph)
        self.outputs = name_map(
            [self.model.get_output_name(i) for i in range(self.model.get_num_outputs())]
        )
        if set(self.inputs) != set(graph["input_names"]):
            raise ValueError(
                f"HMM input ABI mismatch: {list(self.inputs)} != {graph['input_names']}"
            )
        self.specs = {}
        for name in graph["input_names"]:
            actual = self.inputs[name]
            info = self.model.get_input_info(actual)
            shape, dtype = tuple(int(d) for d in info.shape), np.dtype(info.dtype)
            if any(d <= 0 for d in shape) or dtype not in (
                np.dtype("float16"),
                np.dtype("int32"),
                np.dtype("int8"),
            ):
                raise ValueError(f"Invalid HMM input {actual}: {shape}, {dtype}")
            self.specs[name] = (shape, dtype)
        self.cache_names = {
            name
            for name in self.inputs
            if re.fullmatch(r"(?:key|value)_cache_\d+", name)
        }
        if any(
            dtype == np.dtype("int8") and n not in self.cache_names
            for n, (_, dtype) in self.specs.items()
        ):
            raise ValueError("Only compiler-packed KV caches may have INT8 interfaces")
        # KV caches are mutable inputs, not explicit model outputs.
        actual_outputs = set(self.outputs.values())
        ordinary = [self.outputs.get(n) for n in graph["output_names"]]
        if None in ordinary or actual_outputs != set(ordinary):
            raise ValueError(
                "HMM output ABI mismatch; expected the published outputs and in-place KV caches"
            )
        self.output_names = ordinary
        self.cache_ready = False
        self._pending_inputs = None
        logger.info(
            f"[HMM] Loaded {entry['path']} devices={entry['devices']}; inputs={len(self.inputs)} outputs={len(self.outputs)}",
        )

    def reset_caches(self):
        with self.perf.scope(f"{self.perf_path}.reset_caches"):
            for name in sorted(self.cache_names):
                shape, dtype = self.specs[name]
                # One layer at a time avoids a full host copy of all 100 caches.
                self.model.set_input(self.inputs[name], np.zeros(shape, dtype=dtype))
        self.cache_ready = True

    def enable_async_polling(self, runtime):
        """Own a stream with a nonblocking completion query for bridge scheduling."""
        if not hasattr(runtime.Stream, "try_sync"):
            raise RuntimeError(
                "Automatic bridge scheduling requires tcim.runtime.Stream.try_sync; use a compatible tcim_lite SDK"
            )
        if not hasattr(self, "bridge_stream"):
            self.bridge_stream = runtime.Stream()
            self.model.set_stream(self.bridge_stream)

    def ready(self):
        return self.bridge_stream.try_sync()

    def run(self, values, *, persistent=False):
        self.submit(values, persistent=persistent)
        return self.collect()

    def submit(self, values, *, persistent=False):
        """Upload and enqueue without waiting; retain buffers until collect()."""
        if self._pending_inputs is not None:
            raise RuntimeError("HMM session already has an outstanding invocation")
        expected = set(self.inputs) - (self.cache_names if persistent else set())
        if set(values) != expected or (persistent and not self.cache_ready):
            raise ValueError(
                "Missing/unknown HMM inputs or uninitialized persistent caches"
            )
        self._call_span = self.perf.start_span(f"{self.perf_path}.call")
        try:
            staged = []
            with self.perf.scope(f"{self.perf_path}.set_input"):
                for name, value in values.items():
                    shape, dtype = self.specs[name]
                    if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
                        raise ValueError(f"{name} must be a CPU torch.Tensor")
                    require_finite(value, name=name)
                    array = np.ascontiguousarray(
                        value.detach().contiguous().numpy().astype(dtype, copy=False)
                    )
                    if array.shape != shape:
                        raise ValueError(f"{name}: HMM expects {shape}, got {array.shape}")
                    if np.issubdtype(dtype, np.floating) and not np.isfinite(array).all():
                        raise ValueError(f"{name} overflowed while staging to {dtype}")
                    self.model.set_input(self.inputs[name], array)
                    staged.append(array)  # Retain staging buffers until sync completes.
            self._pending_inputs = staged
            # A handle permits concurrent replicas of the same component. This
            # measures enqueue-to-sync wall time, including delayed collection.
            self._infer_span = self.perf.start_span(f"{self.perf_path}.infer")
            self.model.run(sync=False)
        except BaseException:
            # Submission may have partially enqueued work. Drain before cleanup
            # without replacing the original error.
            try:
                if self._pending_inputs is not None:
                    self.collect()
            except BaseException:
                pass
            self._finish_perf_spans()
            raise

    def _finish_perf_spans(self):
        for attribute in ("_infer_span", "_call_span"):
            span = getattr(self, attribute)
            if span is not None:
                self.perf.end(span)
                setattr(self, attribute, None)

    def collect(self):
        """Return CPU snapshots whose storage survives session release/reuse."""
        if self._pending_inputs is None:
            raise RuntimeError("HMM session has no outstanding invocation")

        def download(name):
            output = self.model.get_dev_output(name)
            array = output.to_host().numpy()
            # Device downloads own fresh storage, retained by NumPy's Buffer
            # capsule and then torch.from_numpy. CPU outputs may be reused by
            # the model; copy those and preserve the existing contiguous ABI.
            if output.device == self._cpu_device or not array.flags.c_contiguous:
                array = array.copy(order="C")
            return torch.from_numpy(array)

        try:
            if getattr(self, "poll_before_collect", False):
                # Yield the GIL while the device runs so Python file prefetch
                # can progress even with SDK bindings that block in sync().
                try:
                    while not self.ready():
                        time.sleep(0.01)
                except BaseException:
                    # Drain submitted work before caller cleanup can free its
                    # input staging, modules or device allocations.
                    try:
                        self.model.sync()
                    except Exception:
                        pass
                    raise
            self.model.sync()
            if self._infer_span is not None:
                self.perf.end(self._infer_span)
                self._infer_span = None
            with self.perf.scope(f"{self.perf_path}.get_output"):
                result = tuple(download(name) for name in self.output_names)
                require_finite(result, name="HMM outputs")
            return result
        finally:
            self._pending_inputs = None
            self._finish_perf_spans()

    def release(self):
        self.model = None
        self.bridge_stream = None
        self.option = None
        self.weight_manager = None
        self.cache_ready = False
        gc.collect()
        self._model_source_keepalive = None


def print_device_memory(device_ids, *, checkpoint):
    """Best-effort HAL snapshot; values are SDK-reported MB, across all processes.

    This reports available memory, not the largest allocatable buffer or the
    transient peak during model loading. No device manager/model is created.
    """
    import ctypes
    from ctypes.util import find_library

    class MemoryInfo(ctypes.Structure):
        # hm_sys.h: struct hm_mem_info, all fields in MB.
        _fields_ = [
            (name, ctypes.c_uint32) for name in ("mem_total", "mem_used", "mem_avail")
        ]

    logger.info(f"[Device Memory] {checkpoint}; device-wide, SDK units=MB")
    try:
        candidates = []
        sdk_path = os.getenv("HOUMO_SDK_PATH")
        if sdk_path:
            candidates.extend(
                str(Path(sdk_path) / relative)
                for relative in ("hal/lib/libhal_xh2a.so", "lib/libhal_xh2a.so")
            )
        candidates.extend([find_library("hal_xh2a"), "libhal_xh2a.so"])
        library = None
        errors = []
        for candidate in dict.fromkeys(candidates):
            if not candidate:
                continue
            try:
                library = ctypes.CDLL(candidate)
                query = library.hm_sys_get_mem_info
                break
            except (OSError, AttributeError) as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError("Cannot load HAL memory query: " + "; ".join(errors))
        query.argtypes = [ctypes.c_int, ctypes.POINTER(MemoryInfo)]
        query.restype = ctypes.c_int
    except Exception as exc:
        logger.warning(f"[Device Memory] WARNING: {exc}")
        return

    for device in device_ids:
        try:
            info = MemoryInfo()
            status = query(device, ctypes.byref(info))
            if status != 0:
                raise RuntimeError(f"hm_sys_get_mem_info returned {status}")
            if (
                not info.mem_total
                or max(info.mem_used, info.mem_avail) > info.mem_total
            ):
                raise ValueError("HAL returned invalid memory counters")
            logger.info(
                f"[Device Memory] device={device} total={info.mem_total} MB "
                f"used={info.mem_used} MB available={info.mem_avail} MB",
            )
        except Exception as exc:
            logger.warning(f"[Device Memory] WARNING: device={device}: {exc}")


def apply_ltx_midguide(state, rope, policy, step, original, refiner_frames):
    """Native clean-frame guide at steps 0/1, disabled again at step 2."""
    target, frame_tokens = policy["target_tokens"], policy["first_frame_tokens"]
    frames = (4, 10) if refiner_frames == 121 else (12, 30)
    if step < 2:
        begin = frames[step] * frame_tokens
        guide = state.clean_video[:, begin : begin + frame_tokens]
        state.video[:, target:].copy_(guide)
        state.clean_video[:, target:].copy_(guide)
        for i in original:
            rope[i][:, :, target:].copy_(rope[i][:, :, begin : begin + frame_tokens])
        state.video_valid_length.fill_(target + frame_tokens)
    else:
        state.video[:, target:].zero_()
        state.clean_video[:, target:].zero_()
        for i in original:
            rope[i][:, :, target:].copy_(original[i])
        state.video_valid_length.fill_(target)

__all__ = [
    'HmmSession',
    'MappedModelBuffer',
    'apply_ltx_midguide',
    'print_device_memory',
]
