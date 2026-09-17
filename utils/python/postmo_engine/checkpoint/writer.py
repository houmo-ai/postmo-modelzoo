# Copyright (c) 2026 HOUMO AI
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

"""Atomic Prompt and Tokenizer checkpoint writer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .types import PreprocessCheckpoint


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class PreprocessCheckpointWriter:
    """Write one request without exposing partially complete output."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir).expanduser()

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        with path.open("w", encoding="utf-8") as stream:
            json.dump(_json_value(value), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _write_text(path: Path, value: str) -> None:
        with path.open("w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _write_array(path: Path, value: Any) -> np.ndarray:
        array = np.ascontiguousarray(np.asarray(value))
        if array.dtype.hasobject:
            raise TypeError(f"checkpoint tensor {path.name!r} must not use object dtype")
        with path.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        return array

    def write(self, checkpoint: PreprocessCheckpoint) -> Path:
        if not isinstance(checkpoint, PreprocessCheckpoint):
            raise TypeError("checkpoint must be a PreprocessCheckpoint")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        request_dir = self.output_dir / checkpoint.request_id
        temporary = self.output_dir / f".{checkpoint.request_id}.tmp"
        if request_dir.exists() or temporary.exists():
            raise FileExistsError(f"checkpoint request already exists: {request_dir}")

        tokenizer_dir = temporary / "tokenizer"
        try:
            tokenizer_dir.mkdir(parents=True)
            input_ids = self._write_array(tokenizer_dir / "input_ids.npy", checkpoint.input_ids)
            attention_mask = None
            if checkpoint.attention_mask is not None:
                attention_mask = self._write_array(
                    tokenizer_dir / "attention_mask.npy",
                    checkpoint.attention_mask,
                )
            self._write_text(temporary / "prompt.txt", checkpoint.rendered_prompt)
            self._write_json(
                temporary / "request.json",
                {
                    "raw_prompt": checkpoint.raw_prompt,
                    "messages": checkpoint.messages,
                },
            )
            self._write_json(
                tokenizer_dir / "metadata.json",
                {
                    **checkpoint.metadata,
                    "input_ids": {
                        "file": "tokenizer/input_ids.npy",
                        "shape": input_ids.shape,
                        "dtype": input_ids.dtype.name,
                    },
                    "attention_mask": None
                    if attention_mask is None
                    else {
                        "file": "tokenizer/attention_mask.npy",
                        "shape": attention_mask.shape,
                        "dtype": attention_mask.dtype.name,
                    },
                },
            )
            self._write_json(
                temporary / "manifest.json",
                {
                    "schema_version": 1,
                    "checkpoint_type": "preprocess",
                    "status": "complete",
                    "request_id": checkpoint.request_id,
                    "points": ["prompt", "tokenizer"],
                    "model_execution": False,
                },
            )
            os.replace(temporary, request_dir)
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return request_dir
