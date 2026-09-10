# Copyright (c) 2026 HOUMO AI
#
# File: model_loader.py
# Description:
#   Load model-local PostMo implementations for fixed-length benchmarks.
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

"""Load model-local Process and Module implementations."""

from __future__ import annotations

import sys
from importlib import import_module
from pathlib import Path


_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_QWEN35_SOURCE = _REPOSITORY_ROOT / "models" / "llm" / "qwen3.5"


def load_model_components(model_name: str):
    """Return the fixed-length benchmark Process and Module classes."""
    if model_name != "qwen3.5" and not model_name.startswith("qwen3.5-"):
        raise ValueError(
            "postmo_perf currently supports only the qwen3.5 model-local "
            f"implementation, got {model_name!r}"
        )
    if not _QWEN35_SOURCE.is_dir():
        raise FileNotFoundError(
            f"Qwen3.5 model source directory does not exist: {_QWEN35_SOURCE}"
        )
    source = str(_QWEN35_SOURCE)
    if source not in sys.path:
        sys.path.insert(0, source)
    module_class = import_module("qwen_module").Qwen35Module
    process_class = import_module("qwen_process").Qwen35Process
    return process_class, module_class
