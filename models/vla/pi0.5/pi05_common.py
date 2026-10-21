#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: pi05_common.py
# Description: Shared paths and artifact resolution for PI0.5 demo entrypoints.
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

"""PI0.5 demo entrypoints shared paths and artifact resolution."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

import yaml

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODEL_ROOT / "output" / "xh2"


def resolve_model_dir(model: Path | None, config: Path | None) -> Path:
    """Resolve one compiled artifact directory without importing HMATC.

    Relative ``save_dir`` follows HMATC semantics and is resolved from the
    caller's current working directory, not from the YAML file's directory.
    """
    if model is not None:
        return model
    if config is None:
        return DEFAULT_MODEL_PATH
    if not config.is_file():
        raise FileNotFoundError(f"HMATC configuration not found: {config}")

    with config.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, Mapping):
        raise ValueError(f"HMATC configuration must be a mapping: {config}")

    save_dir = os.environ.get("HMATC_SAVE_DIR") or data.get("save_dir") or "./output"
    target = data.get("target") or os.environ.get("HOUMO_TARGET") or "xh2"
    if not isinstance(save_dir, str) or not save_dir.strip():
        raise ValueError("HMATC save_dir must be a non-empty string")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("HMATC target must be a non-empty string")
    if target.strip().lower() != "xh2":
        raise ValueError(f"PI0.5 demo only supports target 'xh2', got {target!r}")
    return Path(save_dir) / target
