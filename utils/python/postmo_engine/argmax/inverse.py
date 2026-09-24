# Copyright (c) 2026 HOUMO AI
#
# File: inverse.py
# Description:
#   Inverted-argmax (block/offset) decoding shared across PostMo models.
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

"""Inverted-argmax (block/offset) output helpers.

An on-device argmax graph may expose its result as a pair of inverted index
tensors (``token_inv_block`` / ``token_inv_offset``) instead of a full logits
tensor, so the host does not need to copy back the whole vocabulary.  These
helpers locate those outputs and rebuild the token ids from them.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

INV_BLOCK_KEYWORD = "token_inv_block"
INV_OFFSET_KEYWORD = "token_inv_offset"
LOGITS_NAME = "logits"


def find_inv_outputs(names: tuple[str, ...]) -> tuple[str | None, str | None]:
    """Locate the block/offset inverted-argmax output pair in a graph output list.

    Returns ``(block_name, offset_name)``, or ``(None, None)`` when the pair is
    not both present.
    """
    block = offset = None
    for name in names:
        if INV_BLOCK_KEYWORD in name:
            block = name
        elif INV_OFFSET_KEYWORD in name:
            offset = name
    if block is None or offset is None:
        return None, None
    return block, offset


def layout_from_model_info(model_info: str) -> tuple[int | None, int | None]:
    """Return ``(vocab_size, block_size)`` from ``custom_msg`` if present."""
    payload = json.loads(model_info)
    custom_raw = (payload.get("info") or {}).get("custom_msg") or "{}"
    custom = json.loads(custom_raw) if isinstance(custom_raw, str) else (custom_raw or {})
    vocab = int(custom["vocab_size"]) if custom.get("vocab_size") else None
    block = int(custom["block_size"]) if custom.get("block_size") else None
    return vocab, block


def rebuild_block_offset(
    inv_block: np.ndarray,
    inv_offset: np.ndarray,
    *,
    vocab_size: int,
    block_size: int,
) -> np.ndarray:
    """Decode inverted block/offset i16 outputs back to token ids."""
    num_blocks = vocab_size // block_size
    block = num_blocks - 1 - inv_block.astype(np.int32)
    offset = block_size - 1 - inv_offset.astype(np.int32)
    token_ids = block * block_size + offset
    if np.any(token_ids < 0) or np.any(token_ids >= vocab_size):
        raise ValueError(f"rebuilt token ids out of range: {token_ids}")
    return token_ids.astype(np.int32)


def inv_metadata(
    inv_block: Any,
    inv_offset: Any,
    *,
    vocab_size: int,
    block_size: int,
) -> dict[str, Any]:
    """Pack inverted-argmax outputs for Process layout parsing."""
    return {
        INV_BLOCK_KEYWORD: np.asarray(inv_block),
        INV_OFFSET_KEYWORD: np.asarray(inv_offset),
        "vocab_size": int(vocab_size),
        "block_size": int(block_size),
    }


def rebuild_from_metadata(metadata: dict[str, Any] | None) -> np.ndarray | None:
    """Rebuild token ids from inverted-argmax metadata, or None when absent."""
    if not metadata:
        return None
    inv_block = metadata.get(INV_BLOCK_KEYWORD)
    inv_offset = metadata.get(INV_OFFSET_KEYWORD)
    if inv_block is None or inv_offset is None:
        return None
    return rebuild_block_offset(
        inv_block,
        inv_offset,
        vocab_size=int(metadata["vocab_size"]),
        block_size=int(metadata["block_size"]),
    )