#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: hmm_naming.py
# Description:
#   Generate canonical names and repository paths for HMM model archives.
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

"""Canonical naming rules for classic HMM ZIP artifacts."""

import re
from dataclasses import dataclass
from typing import Optional, Union

LengthValue = Union[int, str]


@dataclass(frozen=True)
class HMMNameSpec:
    model_name: str
    model_size: str
    target: str
    version: str
    quant_type: str = ""
    prefill_len: Optional[LengthValue] = None
    context_len: Optional[LengthValue] = None
    batch: Optional[int] = None
    device: Optional[int] = None
    core: Optional[int] = None
    hmm_suffix: str = ""


def generate_hmm_archive_name(spec: HMMNameSpec, *, strict: bool = True) -> str:
    """Generate the established HMM ZIP filename.

    Optional fields are omitted when absent. In strict publishing mode, device and
    core are required because classic artifacts always carry both dimensions.
    """
    required = {
        "model_name": spec.model_name,
        "model_size": spec.model_size,
        "target": spec.target,
        "version": normalize_version(spec.version),
    }
    missing = [name for name, value in required.items() if not str(value).strip()]
    if strict:
        missing.extend(
            name
            for name, value in (("device", spec.device), ("core", spec.core))
            if value is None
        )
    if missing:
        raise ValueError("missing HMM naming fields: " + ", ".join(missing))

    has_prefill_len = spec.prefill_len not in (None, "")
    has_context_len = spec.context_len not in (None, "")
    if has_prefill_len and not has_context_len:
        raise ValueError(
            "prefill_len cannot be specified without context_len; "
            "provide context_len or omit prefill_len"
        )

    for label, value in required.items():
        _validate_component(label, str(value))
    suffix = str(spec.hmm_suffix).strip(" _")
    if suffix:
        _validate_component("hmm_suffix", suffix)

    parts = [f"hmm_{spec.target}_{spec.model_name}-{spec.model_size}"]
    quant_type = normalize_quant_type(spec.quant_type)
    if quant_type:
        _validate_component("quant_type", quant_type)
        parts.append(quant_type)
    if has_prefill_len:
        parts.append(format_length(spec.prefill_len))
    if has_context_len:
        parts.append(format_length(spec.context_len))
    if spec.batch is not None and spec.batch > 0:
        parts.append(f"b{_positive_int('batch', spec.batch)}")
    if spec.device is not None:
        device = _positive_int("device", spec.device)
        parts.append(f"{device}chip" if device == 1 else f"{device}chips")
    if spec.core is not None:
        core = _positive_int("core", spec.core)
        parts.append(f"{core}core" if core == 1 else f"{core}cores")
    if suffix:
        parts.append(suffix)
    parts.append(f"v{normalize_version(spec.version)}")
    return "_".join(parts) + ".zip"


def generate_hmm_repository_path(spec: HMMNameSpec, *, strict: bool = True) -> str:
    """Generate the path relative to the Dadao repository root."""
    filename = generate_hmm_archive_name(spec, strict=strict)
    return (
        f"models/{spec.target}-v{normalize_version(spec.version)}/"
        f"{spec.model_name}/{filename}"
    )


def normalize_quant_type(value: str) -> str:
    """Strip compiler-specific quantization suffixes from artifact names."""
    quant_type = str(value).strip()
    match = re.match(r"^(w\d+(?:w\d+)*a\d+(?:a\d+)*)", quant_type)
    return match.group(1) if match else quant_type


def normalize_version(value: str) -> str:
    version = str(value).strip().lower()
    return version[1:] if version.startswith("v") else version


def format_length(value: LengthValue) -> str:
    """Preserve explicit k/m spellings and compact integer byte counts."""
    if isinstance(value, str):
        text = value.strip().lower()
        if not re.fullmatch(r"\d+(?:\.\d+)?[km]?", text):
            raise ValueError(f"invalid HMM length: {value!r}")
        return text
    number = int(value)
    if number <= 0:
        raise ValueError(f"HMM length must be positive: {number}")
    if number % (1024 * 1024) == 0:
        return f"{number // (1024 * 1024)}m"
    if number % 1024 == 0:
        return f"{number // 1024}k"
    if number % 512 == 0:
        return f"{number / 1024:g}k"
    return str(number)


def _positive_int(label: str, value: int) -> int:
    number = int(value)
    if number <= 0:
        raise ValueError(f"{label} must be positive: {number}")
    return number


def _validate_component(label: str, value: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9.+-]+", value):
        raise ValueError(f"invalid {label}: {value!r}")
