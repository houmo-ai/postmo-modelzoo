# Copyright (c) 2026 HOUMO AI
#
# File: _paths.py
# Description:
#   sys.path bootstrap for vendored imodelzoo code. The vendored qwen35
#   modules use bare-name imports (`from qwen_shared import ...`) exactly as
#   in imodelzoo, so both the vendor root (for `postmo_engine`, `hmatc`) and
#   the qwen35 dir must be importable. Called lazily by adapters only —
#   never at CLI parse time, so `--help` stays free of torch/tcim_lite
#   imports.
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
"""sys.path bootstrap for vendored imodelzoo code.

The vendored qwen35 modules use bare-name imports (`from qwen_shared import ...`)
exactly as in imodelzoo, so both the vendor root (for `postmo_engine`, `hmatc`)
and the qwen35 dir must be importable. Called lazily by adapters only — never
at CLI parse time, so `--help` stays free of torch/tcim_lite imports.
"""

from __future__ import annotations

import sys
from pathlib import Path

_VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "imodelzoo"
_QWEN35 = _VENDOR / "qwen35"


def ensure_vendor_paths() -> None:
    for path in (str(_VENDOR), str(_QWEN35)):
        if path not in sys.path:
            sys.path.insert(0, path)
