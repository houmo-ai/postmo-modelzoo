# Copyright (c) 2026 HOUMO AI
#
# File: argmax.py
# Description:
#   Inverted block/offset argmax decoding and standalone token-argmax HMM.
#   The decode graph may emit ``token_inv_block``/``token_inv_offset`` int16
#   outputs (on-device argmax) instead of host logits, or a sibling
#   ``*_token_argmax_s*.hmm`` graph may consume the device logits tensor.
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
"""Inverted block/offset argmax decoding and standalone token-argmax HMM.

The decode graph may emit ``token_inv_block``/``token_inv_offset`` int16
outputs (on-device argmax) instead of host logits, or a sibling
``*_token_argmax_s*.hmm`` graph may consume the device logits tensor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from postmo_bench.engine import tcim

INV_BLOCK_KEYWORD = "token_inv_block"
INV_OFFSET_KEYWORD = "token_inv_offset"


def find_inv_outputs(names: tuple[str, ...]) -> tuple[str | None, str | None]:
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
    payload = json.loads(model_info)
    raw = (payload.get("info") or {}).get("custom_msg") or "{}"
    custom = json.loads(raw) if isinstance(raw, str) else (raw or {})
    vocab = int(custom["vocab_size"]) if custom.get("vocab_size") else None
    block = int(custom["block_size"]) if custom.get("block_size") else None
    return vocab, block


def rebuild_tokens(
    inv_block: np.ndarray,
    inv_offset: np.ndarray,
    *,
    vocab_size: int,
    block_size: int,
) -> np.ndarray:
    num_blocks = vocab_size // block_size
    block = num_blocks - 1 - np.asarray(inv_block, dtype=np.int32)
    offset = block_size - 1 - np.asarray(inv_offset, dtype=np.int32)
    token_ids = block * block_size + offset
    if np.any(token_ids < 0) or np.any(token_ids >= vocab_size):
        raise ValueError(f"rebuilt token ids out of range: {token_ids}")
    return token_ids.astype(np.int32)


class StandaloneArgmax:
    """A standalone token-argmax HMM fed by a device logits tensor."""

    _INPUT_DTYPE = np.float16

    def __init__(self, rt: Any, path: str | Path, manager: Any) -> None:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"token-argmax HMM not found: {path}")
        self._rt = rt
        self.path = path
        self.model = tcim.load_model(rt, path, manager)
        names = set(tcim.input_names(self.model))
        if "logits" not in names:
            raise ValueError(f"input 'logits' not found in {path}: {names}")
        self.inv_block, self.inv_offset = find_inv_outputs(tcim.output_names(self.model))
        if self.inv_block is None or self.inv_offset is None:
            raise ValueError(f"block-offset outputs not found in {path}")
        info = tcim.input_info(self.model, "logits")
        self._input_shape = tuple(int(d) for d in info.shape)
        if len(self._input_shape) != 3:
            raise ValueError(
                f"token-argmax logits input must be rank-3 [B,S,V], got {self._input_shape}"
            )
        _, graph_block = layout_from_model_info(tcim.model_info(rt, path))
        self.vocab_size = int(self._input_shape[-1])
        if graph_block is None or graph_block <= 0 or self.vocab_size % graph_block != 0:
            raise ValueError(
                f"token-argmax HMM {path} is missing custom_msg.block_size"
            )
        self.block_size = int(graph_block)
        self.seq_len = int(self._input_shape[1])

    def run(self, device_logits: Any) -> np.ndarray | None:
        """Bind device logits, run, return rebuilt token ids or None."""
        if device_logits is None:
            return None
        shape = tcim.tensor_shape(device_logits)
        if len(shape) != 3 or shape[1] != self.seq_len or shape[-1] != self.vocab_size:
            return None
        dtype = tcim.tensor_dtype(device_logits)
        if dtype is not None and dtype != self._INPUT_DTYPE:
            return None
        self.model.set_dev_input("logits", device_logits)
        tcim.run_model(self.model)
        inv_block = tcim.get_output(self.model, self.inv_block)
        inv_offset = tcim.get_output(self.model, self.inv_offset)
        return rebuild_tokens(
            inv_block, inv_offset,
            vocab_size=self.vocab_size, block_size=self.block_size,
        )
