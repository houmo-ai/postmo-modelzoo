# Copyright (c) 2026 HOUMO AI
#
# File: hmm.py
# Description:
#   Standalone on-device argmax HMM (Scheme B) binding shared by models.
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

"""Standalone on-device argmax HMM (Scheme B) with D2D skip-copy.

The standalone graph consumes ``logits`` and emits the inverted
``token_inv_block`` / ``token_inv_offset`` outputs.  When the upstream logits
arrive as a device ``TensorHandle`` on the same backend, it is bound into the
argmax HMM input directly (device-to-device skip-copy), so the full vocabulary
is never copied back to the host.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from postmo_engine.argmax.inverse import (
    INV_BLOCK_KEYWORD,
    INV_OFFSET_KEYWORD,
    LOGITS_NAME,
    find_inv_outputs,
    layout_from_model_info,
)
from postmo_engine.backend import PostMoBackend

_INPUT_DTYPE = np.dtype(np.float16)


class StandaloneArgmaxHmm:
    """A single seq-len standalone argmax HMM loaded through a backend."""

    def __init__(
        self,
        backend: PostMoBackend,
        hmm_path: str | Path,
        *,
        weight_manager: Any,
        seq_len: int | None = None,
        model_category: str = "argmax",
        model_role: str = "sample",
    ) -> None:
        path = Path(hmm_path)
        if not path.is_file():
            raise FileNotFoundError(f"token-argmax HMM not found: {path}")
        self._backend = backend
        self.path = path
        self.model = backend.load_model(
            path,
            model_category=model_category,
            model_role=model_role,
            weight_manager=weight_manager,
        )
        input_names = set(backend.input_names(self.model))
        output_names = backend.output_names(self.model)
        if LOGITS_NAME not in input_names:
            raise ValueError(f"input {LOGITS_NAME!r} not found in {path}: {input_names}")
        self.inv_block, self.inv_offset = find_inv_outputs(output_names)
        if self.inv_block is None or self.inv_offset is None:
            raise ValueError(
                f"block-offset outputs not found in {path}: "
                f"required=({INV_BLOCK_KEYWORD}, {INV_OFFSET_KEYWORD}), "
                f"available={output_names}"
            )
        self.input_name = LOGITS_NAME
        info = backend.input_info(self.model, LOGITS_NAME)
        self._input_shape = tuple(int(dimension) for dimension in info.shape)
        if len(self._input_shape) != 3:
            raise ValueError(
                f"token-argmax logits input must be rank-3 [B,S,V], "
                f"got shape {self._input_shape} in {path}"
            )
        _, graph_block = layout_from_model_info(backend.model_info(path))
        self.vocab_size = int(self._input_shape[-1])
        if graph_block is None or graph_block <= 0 or self.vocab_size % graph_block != 0:
            raise ValueError(
                f"token-argmax HMM {path} is missing custom_msg.block_size "
                f"(vocab_size={self.vocab_size}, block_size={graph_block})"
            )
        self.block_size = int(graph_block)
        if seq_len is None:
            seq_len = self._input_shape[1]
        self.seq_len = int(seq_len)

    def _collect_inv(self) -> tuple[np.ndarray, np.ndarray]:
        inv_block = np.asarray(self._backend.get_output(self.model, self.inv_block))
        inv_offset = np.asarray(self._backend.get_output(self.model, self.inv_offset))
        return inv_block, inv_offset

    def _bind_device_logits(self, tensor: Any) -> tuple[int, int] | None:
        """Bind a borrowed device logits tensor; return None to keep the host path."""
        if tensor is None:
            return None
        info = getattr(tensor, "info", None)
        shape = tuple(int(dimension) for dimension in getattr(info, "shape", ()) or ())
        if not shape:
            shape = self._input_shape
        if not shape or shape[-1] != self.vocab_size:
            raise ValueError(
                f"logits vocab {shape[-1] if shape else None} does not match token-argmax HMM "
                f"{self.path} compiled for vocab_size={self.vocab_size}."
            )
        if len(shape) != 3 or shape[1] != self.seq_len:
            return None
        dtype = getattr(info, "dtype", None)
        if dtype is not None and np.dtype(dtype) != _INPUT_DTYPE:
            return None
        self._backend.bind_device_input(self.model, self.input_name, tensor)
        return int(shape[0]), int(shape[1])

    def run_device_inv(self, tensor: Any) -> tuple[np.ndarray, np.ndarray] | None:
        """Bind device logits and return inverted-argmax outputs, or None to fall back."""
        if self._bind_device_logits(tensor) is None:
            return None
        self._backend.run(self.model)
        return self._collect_inv()