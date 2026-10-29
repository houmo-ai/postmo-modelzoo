# Copyright (c) 2026 HOUMO AI
#
# File: tcim.py
# Description:
#   Thin tcim_lite driver helpers. Direct calls into ``tcim_lite.runtime`` —
#   no Engine/Module/Processor abstraction. Everything here is lazy-imported
#   so ``--help`` never touches the NPU runtime.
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
"""Thin tcim_lite driver helpers.

Direct calls into ``tcim_lite.runtime`` — no Engine/Module/Processor
abstraction. Everything here is lazy-imported so ``--help`` never touches
the NPU runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def runtime() -> Any:
    """Import and return tcim_lite.runtime (deferred until first use)."""
    try:
        import tcim_lite as tcim
    except ImportError as exc:
        raise ImportError("tcim_lite is required for the postmo backend") from exc
    return tcim.runtime


def create_weight_manager(
    rt: Any, ndevice: int, device_ids: tuple[int, ...] | None = None
) -> Any:
    if device_ids is None:
        if ndevice <= 0:
            raise ValueError("ndevice must be a positive integer")
        device_ids = tuple(range(ndevice))
    if len(device_ids) == 1:
        return rt.WeightManager(int(device_ids[0]))
    manager = rt.DevManager(list(device_ids), "Xh2HalBackend")
    return rt.WeightManager(manager)


def model_info(rt: Any, path: str | Path) -> str:
    return rt.load_model_info(str(path))


def prepare_model_group(rt: Any, manager: Any, paths: tuple[str, ...]) -> None:
    prepare = getattr(rt, "prepare_model_group", None)
    if callable(prepare):
        prepare(manager, [str(p) for p in paths])


def load_model(
    rt: Any,
    path: str | Path,
    manager: Any,
    *,
    dummy_inputs: tuple[str, ...] = (),
) -> Any:
    option = rt.Option(manager)
    if dummy_inputs:
        option.set_dummy_tensors(list(dummy_inputs))
    return rt.load(str(path), option=option)


def input_names(model: Any) -> tuple[str, ...]:
    return tuple(model.get_input_name(i) for i in range(model.get_num_inputs()))


def output_names(model: Any) -> tuple[str, ...]:
    return tuple(model.get_output_name(i) for i in range(model.get_num_outputs()))


def input_info(model: Any, name: str) -> Any:
    return model.get_input_info(name)


def set_host_inputs(model: Any, values: dict[str, Any]) -> None:
    """Validate + contiguous + set a batch of named host inputs."""
    for name, value in values.items():
        array = np.asarray(value)
        info = model.get_input_info(name)
        shape = tuple(int(d) for d in info.shape)
        if array.shape != shape:
            expected = int(np.prod(shape, dtype=np.int64))
            if array.size != expected:
                raise ValueError(
                    f"input {name!r} expects shape {shape}, got {array.shape}"
                )
            array = array.reshape(shape)
        model.set_input(name, np.ascontiguousarray(array))


def run_model(model: Any) -> None:
    model.run()
    model.sync()


def get_output(model: Any, name: str) -> np.ndarray:
    out = model.get_output(name)
    value = out.numpy() if hasattr(out, "numpy") else out
    return np.array(value, copy=True)


def to_host(value: Any) -> np.ndarray:
    if hasattr(value, "to_host"):
        host = value.to_host(True)
        array = host.numpy() if hasattr(host, "numpy") else np.asarray(host)
    elif hasattr(value, "numpy"):
        array = value.numpy()
    else:
        array = np.asarray(value)
    return np.array(array, copy=True)


def zero_tensor(tensor: Any) -> None:
    if hasattr(tensor, "set_zero"):
        tensor.set_zero()
    else:
        np.asarray(tensor).fill(0)


def tensor_shape(tensor: Any) -> tuple[int, ...]:
    info = getattr(tensor, "info", None)
    if info is not None and getattr(info, "shape", None) is not None:
        return tuple(int(d) for d in info.shape)
    return tuple(int(d) for d in np.asarray(tensor).shape)


def tensor_dtype(tensor: Any) -> np.dtype | None:
    info = getattr(tensor, "info", None)
    dtype = getattr(info, "dtype", None) if info is not None else None
    return np.dtype(dtype) if dtype is not None else None


def clone_tensor(tensor: Any) -> Any:
    clone = getattr(tensor, "clone", None)
    if callable(clone):
        return clone(True)
    return np.array(to_host(tensor), copy=True)


def tensors_match(a: Any, b: Any) -> bool:
    """Shape+dtype equality used for buffer-aliasing decisions."""
    return tensor_shape(a) == tensor_shape(b) and tensor_dtype(a) == tensor_dtype(b)


def copy_tensor_roi(
    source: Any,
    destination: Any,
    *,
    source_start: tuple[int, ...],
    destination_start: tuple[int, ...],
    shape: tuple[int, ...],
) -> None:
    """Device-to-device rectangular copy via select_roi (falls back to host)."""
    if hasattr(source, "select_roi") and hasattr(destination, "select_roi"):
        source_roi = source.select_roi(list(source_start), list(shape))
        destination_roi = destination.select_roi(list(destination_start), list(shape))
        if source_roi is None:
            source_roi = source.clone(True)
        source_roi.copy_to(destination_roi)
        return
    src = np.asarray(to_host(source))
    dst = np.asarray(to_host(destination))
    slices = tuple(slice(s, s + n) for s, n in zip(source_start, shape))
    dst_slices = tuple(slice(s, s + n) for s, n in zip(destination_start, shape))
    dst[dst_slices] = src[slices]


def copy_tensor_via_host(source: Any, destination: Any) -> None:
    """Full-tensor copy routed through host memory (multi-device CompND)."""
    host = np.ascontiguousarray(to_host(source))
    if hasattr(destination, "to_host"):
        copied = destination.to_host(True)
        copied.numpy()[...] = host.reshape(copied.numpy().shape)
        copied.copy_to(destination)
        return
    np.copyto(np.asarray(destination), host, casting="no")


def copy_window_via_host(
    source: Any, destination: Any, source_seq: int, length: int
) -> None:
    """Copy ``[:, :, source_seq:source_seq+length, :]`` to ``[:, :, :length, :]``."""
    host = np.ascontiguousarray(to_host(source))
    copied = destination.to_host(True)
    view = copied.numpy()
    window = host.reshape(view.shape)[:, :, source_seq : source_seq + length, :]
    view[:, :, :length, :] = window
    copied.copy_to(destination)
