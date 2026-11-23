# Copyright (c) 2026 HOUMO AI
#
# File: base.py
# Description:
#   Backend-independent runtime model execution contract.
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

"""Backend-independent runtime model execution contract."""

from abc import ABC, abstractmethod
from pathlib import Path
from collections.abc import Sequence
from numbers import Integral
from typing import Any

from postmo_engine.perf import PerfTracker
from .tensor import TensorHandle, TensorInfo

_INPUT_NAME = "input name"
_OUTPUT_NAME = "output name"


class ModelHandle:
    """Opaque model handle retaining its performance identity and owner."""

    __slots__ = ("__backend_token", "__raw_model", "model_category", "model_role")

    def __init__(
        self,
        backend_token: object,
        raw_model: Any,
        model_category: str,
        model_role: str,
    ) -> None:
        self.__backend_token = backend_token
        self.__raw_model = raw_model
        self.model_category = model_category
        self.model_role = model_role

    def _unwrap(self, backend_token: object) -> Any:
        if backend_token is not self.__backend_token:
            raise ValueError("model handle belongs to a different backend")
        return self.__raw_model


class PostMoBackend(ABC):
    """Template-method contract enforcing stable model timing boundaries.

    Public methods own validation, opaque-handle checks, and performance
    collection. Implementations provide only the protected runtime hooks.
    """

    def __init__(
        self,
        *,
        perf: PerfTracker | None = None,
    ) -> None:
        self._perf = perf if perf is not None else PerfTracker.create(enabled=False)
        self.__backend_token = object()

    @property
    def perf(self) -> PerfTracker:
        return self._perf

    @property
    def model_suffixes(self) -> tuple[str, ...]:
        """Artifact suffixes accepted by the default model-directory loader."""
        return (".hmms", ".hmm")

    def load_model(
        self,
        path: str | Path,
        *,
        model_category: str,
        model_role: str,
        weight_manager: Any,
        dummy_inputs: tuple[str, ...] = (),
    ) -> ModelHandle:
        """Load one runtime model and bind its stable performance identity.

        Runtime options are prepared before timing. Only the implementation's
        actual model-load hook is measured under ``<category>.load.<role>_model``.
        """
        model_category = self._normalize_name(model_category, name="model_category")
        model_role = self._normalize_name(model_role, name="model_role")
        normalized_path = str(Path(path))
        normalized_dummy_inputs = self._normalize_names(
            dummy_inputs,
            name="dummy_inputs",
        )
        prepared = self._prepare_model_load(
            normalized_path,
            weight_manager=weight_manager,
            dummy_inputs=normalized_dummy_inputs,
        )
        with self._perf.scope(
            self._scope_path_parts(
                model_category,
                "load",
                f"{model_role}_model",
            )
        ):
            raw_model = self._load_prepared_model(normalized_path, prepared)
        return ModelHandle(self.__backend_token, raw_model, model_category, model_role)

    def set_host_input(self, model: ModelHandle, name: str, value: Any) -> None:
        """Validate host input and measure only its runtime H2D API call."""
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_INPUT_NAME)
        prepared_value = self._prepare_host_input(raw_model, normalized_name, value)
        with self._perf.scope(self._scope_path(model, "set_input")):
            self._set_prepared_host_input(raw_model, normalized_name, prepared_value)

    def set_host_inputs(self, model: ModelHandle, values: dict[str, Any]) -> None:
        """Set all host inputs for one model execution in one measured stage."""
        raw_model = self._unwrap_model(model)
        if not isinstance(values, dict):
            raise TypeError("values must be a dict")
        if not values:
            raise ValueError("values must not be empty")
        prepared = []
        for name, value in values.items():
            normalized_name = self._normalize_name(name, name=_INPUT_NAME)
            prepared.append(
                (
                    normalized_name,
                    self._prepare_host_input(raw_model, normalized_name, value),
                )
            )
        with self._perf.scope(self._scope_path(model, "set_input")):
            for name, value in prepared:
                self._set_prepared_host_input(raw_model, name, value)

    def initialize_host_input(self, model: ModelHandle, name: str, value: Any) -> None:
        """Set initialization/reset data without recording request H2D timing."""
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_INPUT_NAME)
        prepared_value = self._prepare_host_input(raw_model, normalized_name, value)
        self._set_prepared_host_input(raw_model, normalized_name, prepared_value)

    def run(self, model: ModelHandle) -> None:
        """Run and synchronize a model as one measured runtime operation."""
        raw_model = self._unwrap_model(model)
        with self._perf.scope(self._scope_path(model, "run")):
            self._run_and_sync(raw_model)

    def get_output(self, model: ModelHandle, name: str) -> Any:
        """Measure only runtime D2H, then normalize the host result."""
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_OUTPUT_NAME)
        with self._perf.scope(self._scope_path(model, "get_output")):
            host_output = self._copy_output_to_host(raw_model, normalized_name)
        return self._normalize_host_output(host_output)

    def get_output_roi(self, model: ModelHandle, name: str, *, start: Sequence[int], shape: Sequence[int]) -> Any:
        """Copy only a rectangular output region from device to Host."""
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_OUTPUT_NAME)
        info = self._output_info(raw_model, normalized_name)
        start = self._validate_roi(info.shape, start, shape, name="output ROI")
        shape = self._normalize_integer_sequence(shape, name="ROI shape")
        with self._perf.scope(self._scope_path(model, "get_output")):
            host_output = self._copy_output_roi_to_host(raw_model, normalized_name, start=start, shape=shape)
        return self._normalize_host_output(host_output)

    def input_names(self, model: ModelHandle) -> tuple[str, ...]:
        return self._input_names(self._unwrap_model(model))

    def output_names(self, model: ModelHandle) -> tuple[str, ...]:
        return self._output_names(self._unwrap_model(model))

    def input_info(self, model: ModelHandle, name: str) -> Any:
        raw_model = self._unwrap_model(model)
        return self._input_info(raw_model, self._normalize_name(name, name=_INPUT_NAME))

    def get_device_input(self, model: ModelHandle, name: str) -> Any:
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_INPUT_NAME)
        return self._wrap_tensor(
            self._get_device_input(raw_model, normalized_name),
            name=normalized_name,
        )

    def get_device_output(self, model: ModelHandle, name: str) -> Any:
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_OUTPUT_NAME)
        return self._wrap_tensor(
            self._get_device_output(raw_model, normalized_name),
            name=normalized_name,
        )

    def bind_device_input(self, model: ModelHandle, name: str, tensor: Any) -> None:
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_INPUT_NAME)
        raw_tensor = self._unwrap_tensor(tensor)
        self._require_compatible_tensor(
            raw_tensor,
            self._input_info(raw_model, normalized_name),
            name=normalized_name,
        )
        self._bind_device_input(raw_model, normalized_name, raw_tensor)

    def bind_device_output(self, model: ModelHandle, name: str, tensor: Any) -> None:
        raw_model = self._unwrap_model(model)
        normalized_name = self._normalize_name(name, name=_OUTPUT_NAME)
        raw_tensor = self._unwrap_tensor(tensor)
        destination = self._output_info(raw_model, normalized_name)
        self._require_compatible_tensor(raw_tensor, destination, name=normalized_name)
        self._bind_device_output(raw_model, normalized_name, raw_tensor)

    def tensor_info(self, tensor: Any, *, name: str = "") -> TensorInfo:
        return self._tensor_info(self._unwrap_tensor(tensor), name=name)

    def zero_tensor(self, tensor: Any) -> None:
        self._zero_tensor(self._unwrap_tensor(tensor))

    def copy_tensor(self, source: Any, destination: Any) -> None:
        raw_source = self._unwrap_tensor(source)
        raw_destination = self._unwrap_tensor(destination)
        self._require_compatible_tensor(raw_source, raw_destination, name="copied tensor")
        self._copy_tensor(raw_source, raw_destination)

    def copy_tensor_roi(
        self,
        source: Any,
        destination: Any,
        *,
        source_start: Sequence[int] | None = None,
        destination_start: Sequence[int] | None = None,
        shape: Sequence[int],
        src_start: Sequence[int] | None = None,
        dst_start: Sequence[int] | None = None,
    ) -> None:
        """Copy one rectangular tensor region without exposing Runtime tensors.

        ``src_start``/``dst_start`` are accepted as aliases for the legacy
        ``tcim_tensor_utils.copy_tensor_roi`` parameter names.
        """
        if source_start is None:
            source_start = src_start
        elif src_start is not None:
            raise TypeError("pass only one of source_start and src_start")
        if destination_start is None:
            destination_start = dst_start
        elif dst_start is not None:
            raise TypeError("pass only one of destination_start and dst_start")
        if source_start is None or destination_start is None:
            raise TypeError("source_start and destination_start are required")
        raw_source = self._unwrap_tensor(source)
        raw_destination = self._unwrap_tensor(destination)
        source_info = self._tensor_info(raw_source, name="source")
        destination_info = self._tensor_info(raw_destination, name="destination")
        source_start = self._validate_roi(
            source_info.shape,
            source_start,
            shape,
            name="source ROI",
        )
        destination_start = self._validate_roi(
            destination_info.shape,
            destination_start,
            shape,
            name="destination ROI",
        )
        normalized_shape = self._normalize_integer_sequence(shape, name="ROI shape")
        if source_info.dtype != destination_info.dtype:
            raise TypeError(
                "tensor ROI dtype mismatch: "
                f"source={source_info.dtype}, destination={destination_info.dtype}"
            )
        self._copy_tensor_roi(
            raw_source,
            raw_destination,
            source_start=source_start,
            destination_start=destination_start,
            shape=normalized_shape,
        )

    def clone_tensor(self, tensor: Any) -> TensorHandle:
        raw_tensor = self._unwrap_tensor(tensor)
        cloned = self._clone_tensor(raw_tensor)
        return self._wrap_tensor(cloned, name=self.tensor_info(tensor).name)

    def tensor_to_host(self, tensor: Any) -> Any:
        """Synchronously copy one Runtime tensor into independent Host data."""
        return self._tensor_to_host(self._unwrap_tensor(tensor))

    @staticmethod
    def _normalize_integer_sequence(values: Sequence[int], *, name: str) -> tuple[int, ...]:
        try:
            normalized = tuple(values)
        except TypeError as error:
            raise TypeError(f"{name} must be a sequence of integers") from error
        if any(
            isinstance(value, bool) or not isinstance(value, Integral)
            for value in normalized
        ):
            raise TypeError(f"{name} must contain only integers")
        return tuple(int(value) for value in normalized)

    @classmethod
    def _validate_roi(
        cls,
        tensor_shape: tuple[int, ...],
        start: Sequence[int],
        shape: Sequence[int],
        *,
        name: str,
    ) -> tuple[int, ...]:
        normalized_start = cls._normalize_integer_sequence(start, name=f"{name} start")
        normalized_shape = cls._normalize_integer_sequence(shape, name=f"{name} shape")
        if len(normalized_start) != len(tensor_shape) or len(normalized_shape) != len(tensor_shape):
            raise ValueError(f"{name} rank must match tensor rank {len(tensor_shape)}")
        for axis, (offset, extent, limit) in enumerate(
            zip(normalized_start, normalized_shape, tensor_shape)
        ):
            if offset < 0 or offset >= limit:
                raise ValueError(f"{name} start[{axis}] is outside tensor dimension {limit}")
            if extent <= 0:
                raise ValueError(f"{name} shape[{axis}] must be positive")
            if offset + extent > limit:
                raise ValueError(f"{name} exceeds tensor dimension {axis}")
        return normalized_start

    def _unwrap_model(self, model: ModelHandle) -> Any:
        if not isinstance(model, ModelHandle):
            raise TypeError("model must be a ModelHandle")
        return model._unwrap(self.__backend_token)

    def _wrap_tensor(self, tensor: Any, *, name: str = "") -> TensorHandle:
        if isinstance(tensor, TensorHandle):
            return tensor
        return TensorHandle(self.__backend_token, tensor, self._tensor_info(tensor, name=name))

    def _unwrap_tensor(self, tensor: Any) -> Any:
        if isinstance(tensor, TensorHandle):
            return tensor._unwrap(self.__backend_token)
        return tensor

    def _require_compatible_tensor(self, source: Any, destination: Any, *, name: str) -> None:
        source_info = self._tensor_info(source, name=name)
        destination_info = self._tensor_info(destination, name=name)
        if not source_info.matches(destination_info):
            raise ValueError(
                f"{name} tensor mismatch: source {source_info.shape}/{source_info.dtype} "
                f"vs destination {destination_info.shape}/{destination_info.dtype}"
            )

    @staticmethod
    def _scope_path_parts(category: str, role: str, operation: str) -> str:
        return f"{category}.{role}.{operation}"

    @staticmethod
    def _scope_path(model: ModelHandle, operation: str) -> str:
        return PostMoBackend._scope_path_parts(
            model.model_category, model.model_role, operation
        )

    @staticmethod
    def _normalize_name(value: str, *, name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{name} must be a string")
        if not value or value.strip() != value:
            raise ValueError(f"{name} must be a non-empty trimmed string")
        return value

    @classmethod
    def _normalize_names(
        cls,
        values: tuple[str, ...],
        *,
        name: str,
    ) -> tuple[str, ...]:
        if not isinstance(values, tuple):
            raise TypeError(f"{name} must be a tuple")
        normalized = tuple(
            cls._normalize_name(value, name=f"{name} item") for value in values
        )
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{name} must not contain duplicates")
        return normalized

    @abstractmethod
    def create_weight_manager(
        self,
        device_id: int = 0,
        *,
        device_ids: tuple[int, ...] | None = None,
    ) -> Any:
        """Create the Runtime weight manager used by related models."""

    @abstractmethod
    def model_info(self, path: str | Path) -> str:
        """Return Runtime model metadata without loading the executable model."""

    def prepare_model_group(
        self,
        weight_manager: Any,
        *,
        model_paths: tuple[str | Path, ...],
    ) -> None:
        """Declare related Runtime artifacts before any member is loaded.

        Backends whose Runtime does not require explicit model grouping may
        leave this as a no-op.
        """
        if not isinstance(model_paths, tuple):
            raise TypeError("model_paths must be a tuple")
        if len(model_paths) < 2:
            raise ValueError("model_paths must contain at least two paths")
        self._prepare_model_group(weight_manager, tuple(str(Path(path)) for path in model_paths))

    def _prepare_model_group(
        self,
        weight_manager: Any,
        model_paths: tuple[str, ...],
    ) -> None:
        """Prepare a Runtime-specific model group when required."""

    @abstractmethod
    def _input_names(self, model: Any) -> tuple[str, ...]:
        """Return Runtime input port names."""

    @abstractmethod
    def _output_names(self, model: Any) -> tuple[str, ...]:
        """Return Runtime output port names."""

    @abstractmethod
    def _input_info(self, model: Any, name: str) -> Any:
        """Return Runtime input metadata."""

    @abstractmethod
    def _output_info(self, model: Any, name: str) -> Any:
        """Return Runtime output metadata."""

    @abstractmethod
    def _get_device_input(self, model: Any, name: str) -> Any:
        """Return a borrowed Runtime input tensor handle."""

    def _get_device_output(self, model: Any, name: str) -> Any:
        """Return a borrowed Runtime output tensor handle when supported."""
        raise NotImplementedError("device output handles are not supported by this backend")

    @abstractmethod
    def _bind_device_input(self, model: Any, name: str, tensor: Any) -> None:
        """Bind an existing device tensor as model input without copying."""

    @abstractmethod
    def _bind_device_output(self, model: Any, name: str, tensor: Any) -> None:
        """Bind an existing device tensor as model output without copying."""

    @abstractmethod
    def _tensor_info(self, tensor: Any, *, name: str = "") -> TensorInfo:
        """Normalize Runtime tensor metadata."""

    @abstractmethod
    def _zero_tensor(self, tensor: Any) -> None:
        """Zero a Runtime tensor in place."""

    @abstractmethod
    def _copy_tensor(self, source: Any, destination: Any) -> None:
        """Copy tensor data without changing destination identity."""

    @abstractmethod
    def _clone_tensor(self, tensor: Any) -> Any:
        """Allocate an independent Runtime tensor with copied data."""

    def _tensor_to_host(self, tensor: Any) -> Any:
        """Copy a Runtime tensor to Host without assigning model semantics."""
        raise NotImplementedError("tensor-to-host copy is not supported by this backend")

    def _copy_output_roi_to_host(self, model: Any, name: str, *, start: tuple[int, ...], shape: tuple[int, ...]) -> Any:
        raise NotImplementedError("output ROI copy is not supported by this backend")

    def _copy_tensor_roi(
        self,
        source: Any,
        destination: Any,
        *,
        source_start: tuple[int, ...],
        destination_start: tuple[int, ...],
        shape: tuple[int, ...],
    ) -> None:
        """Copy an ROI using Runtime tensor views and copy primitives."""
        raise NotImplementedError("tensor ROI copy is not supported by this backend")

    @abstractmethod
    def _prepare_model_load(
        self,
        path: str,
        *,
        weight_manager: Any,
        dummy_inputs: tuple[str, ...],
    ) -> Any:
        """Prepare runtime load options outside the measured load operation."""

    @abstractmethod
    def _load_prepared_model(self, path: str, prepared: Any) -> Any:
        """Call only the runtime model-load API."""

    @abstractmethod
    def _prepare_host_input(self, model: Any, name: str, value: Any) -> Any:
        """Normalize and validate host data outside measured H2D."""

    @abstractmethod
    def _set_prepared_host_input(self, model: Any, name: str, value: Any) -> None:
        """Call only the runtime Host-to-device input API."""

    @abstractmethod
    def _run_and_sync(self, model: Any) -> None:
        """Call runtime run followed by runtime synchronization."""

    @abstractmethod
    def _copy_output_to_host(self, model: Any, name: str) -> Any:
        """Call only the runtime Device-to-host output API."""

    @abstractmethod
    def _normalize_host_output(self, output: Any) -> Any:
        """Produce the public host result outside measured D2H."""
