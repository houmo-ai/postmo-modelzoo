# Copyright (c) 2026 HOUMO AI
#
# File: qwen3_asr_assets.py
# Description:
#   Resolve Qwen3-ASR and ForcedAligner HMM/HMONNX assets from a model directory.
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

"""Resolve Qwen3-ASR graph and host-weight paths from a model directory."""

from __future__ import annotations

from pathlib import Path

from postmo_engine.backend import PostMoBackend


def graph_suffixes(backend: PostMoBackend, ndevice: int) -> tuple[str, ...]:
    suffixes = backend.model_suffixes
    if ndevice == 1:
        suffixes = tuple(suffix for suffix in suffixes if suffix != ".hmms")
    return suffixes


def _hmonnx_marker(model_name: str | None, model_size: str | None) -> str:
    if not model_name or not model_size:
        return ""
    return f"{model_name}_{model_size}"


def resolve_graph_path(
    root: Path,
    role: str,
    *,
    explicit,
    prefix: str,
    suffixes: tuple[str, ...],
    marker: str = "",
) -> Path:
    if explicit is not None:
        return Path(explicit)
    if ".onnx" in suffixes:
        directory = root / "hmquant" / role
        nested = directory / "hmonnx"
        search = nested if nested.is_dir() else directory
        matches = tuple(
            path
            for suffix in suffixes
            for path in (
                *sorted(search.glob(f"hmquant_*{suffix}")),
                *sorted(search.glob(f"*{suffix}")),
            )
        )
        unique = tuple(dict.fromkeys(matches))
        if marker:
            unique = tuple(path for path in unique if marker in path.name)
        if len(unique) != 1:
            raise ValueError(f"model directory must contain one {role} HMONNX for {marker or role}: {search}")
        return unique[0]
    matches = tuple(path for suffix in suffixes for path in root.glob(f"{prefix}{role}{suffix}"))
    if len(matches) != 1:
        raise ValueError(f"model directory must contain one {role} graph: {root}")
    return matches[0]


def resolve_model_assets(
    model_dir,
    backend: PostMoBackend,
    *,
    model_name: str | None,
    model_size: str | None,
    encode_path,
    prefill_path,
    decode_path,
    embedding_path,
    processor_path,
    ndevice: int,
    require_decode: bool,
):
    root = Path(model_dir)
    required = [encode_path, prefill_path, embedding_path, processor_path]
    if require_decode:
        required.append(decode_path)
    if any(path is None for path in required) and not root.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {root}")
    prefix = ""
    if model_name is not None or model_size is not None:
        if not model_name or not model_size:
            raise ValueError("model_name and model_size must be provided together")
        prefix = f"{model_name}-{model_size}_"
    suffixes = graph_suffixes(backend, ndevice)
    marker = _hmonnx_marker(model_name, model_size)
    encode_path = resolve_graph_path(
        root, "encode", explicit=encode_path, prefix=prefix, suffixes=suffixes, marker=marker
    )
    prefill_path = resolve_graph_path(
        root, "prefill", explicit=prefill_path, prefix=prefix, suffixes=suffixes, marker=marker
    )
    if require_decode:
        decode_path = resolve_graph_path(
            root, "decode", explicit=decode_path, prefix=prefix, suffixes=suffixes, marker=marker
        )
    if embedding_path is None:
        embedding_path = root / "hmquant" / "quant_embedding.pt"
    if processor_path is None:
        processor_path = root / "hmquant" / "hf_config"
    return encode_path, prefill_path, decode_path, embedding_path, processor_path


def create_weight_manager(backend: PostMoBackend, ndevice: int):
    if ".onnx" in backend.model_suffixes:
        return backend.create_weight_manager(device_ids=tuple(range(ndevice)))
    from hmatc.python.get_hm_devices import get_hm_devices

    return backend.create_weight_manager(device_ids=tuple(get_hm_devices(ndevice)))
