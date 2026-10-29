# Copyright (c) 2026 HOUMO AI
#
# File: __init__.py
# Description:
#   Public exports for PostMo on-device argmax helpers.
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

"""On-device argmax (inverse index / standalone HMM) helpers."""

from .hmm import StandaloneArgmaxHmm
from .inverse import (
    INV_BLOCK_KEYWORD,
    INV_OFFSET_KEYWORD,
    LOGITS_NAME,
    find_inv_outputs,
    inv_metadata,
    layout_from_model_info,
    rebuild_block_offset,
    rebuild_from_metadata,
)

__all__ = [
    "INV_BLOCK_KEYWORD",
    "INV_OFFSET_KEYWORD",
    "LOGITS_NAME",
    "StandaloneArgmaxHmm",
    "find_inv_outputs",
    "inv_metadata",
    "layout_from_model_info",
    "rebuild_block_offset",
    "rebuild_from_metadata",
]