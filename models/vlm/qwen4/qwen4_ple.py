# Copyright (c) 2026 HOUMO AI
#
# File: qwen4_ple.py
# Description:
#   Host-side Qwen4 PLE lookup using memory-mapped packed table resources.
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

"""Host PLE preprocessing for Qwen3.8-Flash-Next."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _prime_after(value: int) -> int:
    value += 1
    while not _is_prime(value):
        value += 1
    return value


def qwen4_ple_specs(config_path: str | Path, prefill_inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """Rebuild Qwen4 PLE hash contracts from the packaged HF config and HMM signature."""
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    layer_ids = text.get("ple_layer_ids") or []
    if not layer_ids:
        raise ValueError(f"Qwen4 config has no PLE layers: {config_path}")
    ngram = int(text["ngram_size"])
    heads = int(text["heads_per_ngram"])
    vocab = int(text["vocab_size"])
    base = int(text["ngram_vocab_size_base"])
    seed = int(text["seed"])
    eos_value = text["eos_token_id"]
    eos = int(eos_value[0] if isinstance(eos_value, list) else eos_value)
    divisor = int(text.get("make_ngram_vocab_size_divisible_by", 128))
    specs = []
    for ple_index, model_layer_id in enumerate(layer_ids):
        layer_idx = int(model_layer_id) - 1
        input_name = f"ple_embeddings_{layer_idx}"
        if input_name not in prefill_inputs:
            raise ValueError(f"Prefill HMM signature is missing {input_name}")
        signature = prefill_inputs[input_name]
        if signature.dtype != np.dtype(np.float16):
            raise ValueError(f"Unsupported PLE input dtype for {input_name}: {signature.dtype}")
        output_dtype = "float16"
        ngram_heads = (ngram - 1) * heads
        sizes, offsets = [], []
        next_prime = base - 1
        for head_idx in range((ple_index + 1) * ngram_heads):
            next_prime = _prime_after(next_prime)
            if head_idx >= ple_index * ngram_heads:
                sizes.append(next_prime)
                offsets.append(sum(sizes[:-1]))
        total_rows = math.ceil(sum(sizes) / divisor) * divisor

        multiplier_bound = ((1 << 63) - 1) // max(vocab, 1)
        half_bound = max(1, multiplier_bound // 2)
        base_seed = seed + 10007 * ple_index
        multipliers = [
            2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
            for i in range(ngram)
        ]
        if len(signature.shape) < 3:
            raise ValueError(f"Invalid PLE input shape for {input_name}: {signature.shape}")
        # The exported table stores one embedding row per n-gram head. The
        # graph input concatenates (or exposes) all heads, so derive the row
        # width from the full graph contract rather than treating its last
        # dimension as a table row width.
        declared_embedding_dim = text.get("ple_embed_dim")
        graph_embedding_dim = math.prod(signature.shape[2:])
        total_embedding_dim = (
            int(declared_embedding_dim) if declared_embedding_dim is not None
            else graph_embedding_dim
        )
        if total_embedding_dim != graph_embedding_dim:
            raise ValueError(
                f"PLE embedding width mismatch for {input_name}: config has "
                f"{total_embedding_dim}, graph has {graph_embedding_dim}"
            )
        if total_embedding_dim % ngram_heads:
            raise ValueError(
                f"PLE embedding width {total_embedding_dim} is not divisible by "
                f"{ngram_heads} n-gram heads for {input_name}"
            )
        embedding_dim = total_embedding_dim // ngram_heads
        groups = (embedding_dim + 63) // 64
        if len(signature.shape) == 4 and tuple(signature.shape[-2:]) != (ngram_heads, embedding_dim):
            raise ValueError(
                f"PLE graph input {input_name} has incompatible head dimensions: "
                f"{signature.shape[-2:]}, expected {(ngram_heads, embedding_dim)}"
            )
        if len(signature.shape) not in (3, 4):
            raise ValueError(f"Unsupported PLE graph input rank for {input_name}: {signature.shape}")
        specs.append({
            "layer_idx": layer_idx,
            "input_name": input_name,
            "ngram_size": ngram,
            "heads_per_ngram": heads,
            "eos_token_id": eos,
            "multipliers": multipliers,
            "vocab_sizes": sizes,
            "offsets": offsets,
            "embedding_dim": embedding_dim,
            "input_shape": list(signature.shape),
            "output_dtype": output_dtype,
            "packed": {"path": "", "dtype": "int8", "shape": [total_rows, groups, 32]},
            "exponent": {"path": "", "dtype": "int16", "shape": [total_rows, groups, 1]},
        })
    return specs


def _resource_path(root: Path, relative: str) -> Path:
    root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"PLE resource escapes model directory: {relative}")
    return path


@lru_cache(maxsize=1)
def _sefp4_decode_table() -> np.ndarray:
    """Cache exact FP16 multiply results for every int16 exponent/nibble pair.

    Preserve the original power-then-multiply rounding, including subnormals,
    overflow and 0 * inf. A shared 2 MiB table replaces per-token FP16 math.
    """
    exponents = np.arange(65536, dtype=np.uint16).view(np.int16)
    mantissas = np.arange(16, dtype=np.int16)
    mantissas[8:] -= 16
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scales = np.power(np.float16(2), exponents.astype(np.float16))
        table = scales[:, None] * mantissas.astype(np.float16)[None, :]
    table.flags.writeable = False
    return table


class HostPLETable:
    """Open packed/exponent PLE arrays read-only and dequantize requested rows."""

    def __init__(self, root: str | Path, spec: dict[str, Any]) -> None:
        self.spec = spec
        self._decode_table = _sefp4_decode_table()
        embedding_dim = int(spec["embedding_dim"])
        groups = (embedding_dim + 63) // 64
        arrays = []
        resource_paths = []
        for key, dtype, tail in (
            ("packed", np.dtype("i1"), (groups, 32)),
            ("exponent", np.dtype("<i2"), (groups, 1)),
        ):
            item = spec[key]
            shape = tuple(int(value) for value in item["shape"])
            if item["dtype"] != ("int8" if key == "packed" else "int16") or len(shape) != 3 or shape[1:] != tail:
                raise ValueError(f"Invalid Qwen4 PLE {key} shape/dtype")
            path = _resource_path(Path(root), str(item["path"]))
            expected_bytes = int(np.prod(shape, dtype=object)) * dtype.itemsize
            if path.stat().st_size != expected_bytes:
                raise ValueError(f"PLE {key} file size mismatch: {path}")
            resource_paths.append(path)
            arrays.append(np.memmap(path, mode="r", dtype=dtype, shape=shape))
        self.packed, self.exponent = arrays
        self.packed_path, self.exponent_path = resource_paths
        if self.packed.shape[0] != self.exponent.shape[0]:
            raise ValueError("PLE packed/exponent row counts differ")
        if spec.get("output_dtype") != "float16":
            raise ValueError("Qwen3.8-Flash-Next export requires FP16 PLE embeddings")

    def lookup(self, indices: np.ndarray) -> np.ndarray:
        ids = np.asarray(indices)
        if ids.dtype.kind not in "iu":
            raise TypeError("PLE row indices must be integers")
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.packed.shape[0]):
            raise IndexError("PLE row index is outside the packed table")
        selected = self.packed[ids]
        exponent = self.exponent[ids]
        raw = selected.view(np.uint8)
        # Gather compressed rows first; write low/high nibbles directly into
        # the final interleaved FP16 storage without int16 mantissa arrays.
        values = np.empty((*raw.shape[:-1], 64), dtype=np.float16)
        exp_indices = exponent.astype(np.uint16, copy=False)
        values[..., 0::2] = self._decode_table[exp_indices, raw & 15]
        values[..., 1::2] = self._decode_table[exp_indices, raw >> 4]
        head_embeddings = values.reshape(*ids.shape, -1)[..., : int(self.spec["embedding_dim"])]
        input_shape = tuple(int(value) for value in self.spec["input_shape"])
        current_shape = (int(ids.shape[0]), int(ids.shape[1]), *input_shape[2:])
        output = (
            head_embeddings.reshape(current_shape)
            if len(input_shape) == 3
            else head_embeddings
        )
        if tuple(output.shape) != current_shape:
            raise ValueError(
                f"PLE lookup produced shape {tuple(output.shape)}, expected graph input {current_shape}"
            )
        return np.ascontiguousarray(output)


def compute_ngram_ids(
    token_ids: np.ndarray,
    history: np.ndarray,
    spec: dict[str, Any],
    current_length: int,
) -> np.ndarray:
    """Match Qwen4's signed-int64 PLE hash, including EOS segment boundaries."""
    ids = np.asarray(token_ids)
    old = np.asarray(history)
    ngram = int(spec["ngram_size"])
    heads = int(spec["heads_per_ngram"])
    eos = int(spec["eos_token_id"])
    if ids.ndim != 2 or ids.dtype.kind not in "iu":
        raise ValueError("PLE token ids must have integer [batch, sequence] shape")
    if old.shape != (ids.shape[0], ngram - 1) or old.dtype.kind not in "iu":
        raise ValueError("PLE history shape/dtype does not match the hash specification")
    if not 0 <= int(current_length) <= ids.shape[1]:
        raise ValueError("current_length is outside the PLE input sequence")
    multipliers = [int(value) for value in spec["multipliers"]]
    vocab = [int(value) for value in spec["vocab_sizes"]]
    offsets = [int(value) for value in spec["offsets"]]
    if ngram < 2 or heads < 1 or len(multipliers) != ngram:
        raise ValueError("Invalid PLE ngram/hash configuration")
    if len(vocab) != (ngram - 1) * heads or len(offsets) != len(vocab) or min(vocab) <= 0:
        raise ValueError("Invalid PLE vocab/offset configuration")

    valid_ids = ids.astype(np.int64, copy=True)
    valid_ids[:, int(current_length):] = eos
    full = np.concatenate((old.astype(np.int64), valid_ids), axis=1)
    if ids.shape[1] > 8:
        # Compute all sequence positions together. A previous EOS excludes
        # itself and every earlier token from subsequent n-grams.
        positions = np.arange(full.shape[1], dtype=np.int64)[None, :]
        boundaries = np.maximum.accumulate(np.where(full == eos, positions + 1, 0), axis=1)
        starts = boundaries[:, ngram - 2:-1]
        current = full[:, ngram - 1:]
        mixed = current.view(np.uint64) * np.uint64(multipliers[0] & _MASK64)
        result = np.empty((*ids.shape, len(vocab)), dtype=np.int64)
        for shift in range(1, ngram):
            prior_positions = positions[:, ngram - 1:] - shift
            prior = np.where(prior_positions >= starts,
                             full[:, ngram - 1 - shift:full.shape[1] - shift], eos)
            mixed ^= prior.view(np.uint64) * np.uint64(multipliers[shift] & _MASK64)
            begin = (shift - 1) * heads
            result[..., begin:begin + heads] = (
                mixed.view(np.int64)[..., None] % np.asarray(vocab[begin:begin + heads], dtype=np.int64)
                + np.asarray(offsets[begin:begin + heads], dtype=np.int64)
            )
        return result

    result = np.empty((*ids.shape, len(vocab)), dtype=np.int64)
    mask = (1 << 64) - 1
    for batch, row in enumerate(full):
        segment_start = 0
        for position, token in enumerate(row):
            if position >= ngram - 1:
                mixed = (int(token) * multipliers[0]) & mask
                for width in range(2, ngram + 1):
                    prior = row[position - width + 1] if position - width + 1 >= segment_start else eos
                    mixed ^= (int(prior) * multipliers[width - 1]) & mask
                    signed = mixed - (1 << 64) if mixed >= (1 << 63) else mixed
                    for head in range(heads):
                        index = (width - 2) * heads + head
                        result[batch, position - (ngram - 1), index] = signed % vocab[index] + offsets[index]
            if int(token) == eos:
                segment_start = position + 1
    return result
