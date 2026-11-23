# Copyright (c) 2026 HOUMO AI
#
# File: runtime_backend.py
# Description:
#   PostMo Backend for Runtime implementations using the TCIM-style API.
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

"""PostMo Backend for Runtime implementations using the TCIM-style API."""

from typing import Any

import numpy as np

from .base import PostMoBackend
from .tensor import TensorInfo


def _load_tcim_runtime():
    try:
        import tcim_lite as tcim
    except ImportError as exc:
        raise ImportError("tcim_lite is required to use TcimBackend") from exc
    return tcim.runtime


class RuntimeBackend(PostMoBackend):
    """PostMo backend using a TCIM-style Runtime implementation."""

    def __init__(
        self,
        *,
        perf=None,
        runtime=None,
    ) -> None:
        super().__init__(perf=perf)
        self._runtime = runtime if runtime is not None else _load_tcim_runtime()

    def create_weight_manager(
        self,
        device_id: int = 0,
        *,
        device_ids: tuple[int, ...] | None = None,
    ) -> Any:
        if device_ids is None:
            device_ids = (device_id,)
        if not device_ids or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in device_ids
        ):
            raise ValueError("device_ids must contain non-negative integers")
        if len(set(device_ids)) != len(device_ids):
            raise ValueError("device_ids must not contain duplicates")
        if len(device_ids) == 1:
            return self._runtime.WeightManager(device_ids[0])
        manager = self._runtime.DevManager(list(device_ids), "Xh2HalBackend")
        return self._runtime.WeightManager(manager)

    def model_info(self, path) -> str:
        return self._runtime.load_model_info(str(path))

    @property
    def model_suffixes(self) -> tuple[str, ...]:
        return tuple(
            getattr(self._runtime, "MODEL_SUFFIXES", super().model_suffixes)
        )

    def _prepare_model_group(
        self,
        weight_manager: Any,
        model_paths: tuple[str, ...],
    ) -> None:
        prepare = getattr(self._runtime, "prepare_model_group", None)
        if callable(prepare):
            prepare(weight_manager, model_paths)

    def _input_names(self, model: Any) -> tuple[str, ...]:
        return tuple(model.get_input_name(index) for index in range(model.get_num_inputs()))

    def _output_names(self, model: Any) -> tuple[str, ...]:
        return tuple(model.get_output_name(index) for index in range(model.get_num_outputs()))

    def _input_info(self, model: Any, name: str) -> Any:
        return model.get_input_info(name)

    def _output_info(self, model: Any, name: str) -> Any:
        return model.get_output_info(name)

    def _get_device_input(self, model: Any, name: str) -> Any:
        return model.get_dev_input(name)

    def _get_device_output(self, model: Any, name: str) -> Any:
        return model.get_dev_output(name)

    def _bind_device_input(self, model: Any, name: str, tensor: Any) -> None:
        model.set_dev_input(name, tensor)

    def _bind_device_output(self, model: Any, name: str, tensor: Any) -> None:
        model.set_dev_output(name, tensor)

    def _tensor_info(self, tensor: Any, *, name: str = "") -> TensorInfo:
        return TensorInfo.from_runtime(tensor, name=name)

    def _zero_tensor(self, tensor: Any) -> None:
        if hasattr(tensor, "set_zero"):
            tensor.set_zero()
            return
        np.asarray(tensor).fill(0)

    def _copy_tensor(self, source: Any, destination: Any) -> None:
        if hasattr(source, "copy_to"):
            source.copy_to(destination)
            return
        np.copyto(np.asarray(destination), self._to_host(source, copy=False), casting="no")

    def _clone_tensor(self, tensor: Any) -> Any:
        if hasattr(tensor, "clone"):
            return tensor.clone(True)
        return np.array(self._to_host(tensor), copy=True)

    def _tensor_to_host(self, tensor: Any) -> np.ndarray:
        return self._to_host(tensor, copy=True)

    def _copy_output_roi_to_host(self, model: Any, name: str, *, start: tuple[int, ...], shape: tuple[int, ...]) -> Any:
        output = model.get_dev_output(name)
        region = output.select_roi(list(start), list(shape))
        return region.to_host(True)

    def _copy_tensor_roi(
        self,
        source: Any,
        destination: Any,
        *,
        source_start: tuple[int, ...],
        destination_start: tuple[int, ...],
        shape: tuple[int, ...],
    ) -> None:
        source_roi = source.select_roi(list(source_start), list(shape))
        destination_roi = destination.select_roi(list(destination_start), list(shape))
        if source is destination:
            source_roi = source_roi.clone(True)
        source_roi.copy_to(destination_roi)

    def _prepare_model_load(
        self,
        path: str,
        *,
        weight_manager: Any,
        dummy_inputs: tuple[str, ...],
    ) -> Any:
        del path
        option = self._runtime.Option(weight_manager)
        if dummy_inputs:
            option.set_dummy_tensors(list(dummy_inputs))
        return option

    def _load_prepared_model(self, path: str, prepared: Any) -> Any:
        return self._runtime.load(path, option=prepared)

    def _prepare_host_input(self, model: Any, name: str, value: Any) -> np.ndarray:
        array = np.asarray(value)
        info = model.get_input_info(name)
        shape = tuple(int(dimension) for dimension in info.shape)
        if array.shape != shape:
            expected_size = int(np.prod(shape, dtype=np.int64))
            if array.size != expected_size:
                raise ValueError(
                    f"input {name!r} expects shape {shape}, got {array.shape}"
                )
            array = array.reshape(shape)
        return np.ascontiguousarray(array)

    def _set_prepared_host_input(
        self,
        model: Any,
        name: str,
        value: np.ndarray,
    ) -> None:
        model.set_input(name, value)

    def _run_and_sync(self, model: Any) -> None:
        model.run()
        model.sync()

    def _copy_output_to_host(self, model: Any, name: str) -> Any:
        return model.get_output(name)

    def _normalize_host_output(self, output: Any) -> np.ndarray:
        value = output.numpy() if hasattr(output, "numpy") else output
        return np.array(value, copy=True)

    @staticmethod
    def _to_host(value: Any, *, copy: bool = True) -> np.ndarray:
        if hasattr(value, "to_host"):
            host = value.to_host(True)
            array = host.numpy() if hasattr(host, "numpy") else np.asarray(host)
        elif hasattr(value, "numpy"):
            array = value.numpy()
        else:
            array = np.asarray(value)
        return np.array(array, copy=True) if copy else np.ascontiguousarray(array)


# Retain the established public name while callers migrate to RuntimeBackend.
TcimBackend = RuntimeBackend
