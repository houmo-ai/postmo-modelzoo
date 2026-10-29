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

"""Atomic Qwen3.5 preprocess and Prefill dump writer."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import yaml


def _yaml_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _yaml_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_yaml_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"value of type {type(value).__name__} is not YAML serializable")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PrefillDumpSession:
    """Write all dump points for one request into one temporary directory."""

    def __init__(
        self,
        output_dir: Path,
        request_id: str,
        *,
        dump_type: str = "qwen35_prefill",
    ) -> None:
        if not isinstance(dump_type, str) or not dump_type:
            raise ValueError("dump_type must be a non-empty string")
        self.output_dir = output_dir
        self.request_id = request_id
        self.dump_type = dump_type
        self.request_dir = output_dir / request_id
        self.temporary = output_dir / f".{request_id}.tmp"
        self._request_written = False
        self._rendered_prompt_written = False
        self._input_ids_written = False
        self._execution_metadata_written = False
        self._chunks: dict[int, dict[str, Any]] = {}
        self._complete = False

        output_dir.mkdir(parents=True, exist_ok=True)
        if self.request_dir.exists() or self.temporary.exists():
            raise FileExistsError(f"checkpoint request already exists: {self.request_dir}")
        self.temporary.mkdir()

    @staticmethod
    def _write_yaml(path: Path, value: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            yaml.safe_dump(
                _yaml_value(value),
                stream,
                allow_unicode=True,
                sort_keys=False,
            )
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _write_text(path: Path, value: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _write_array(path: Path, value: Any) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        array = np.ascontiguousarray(np.asarray(value))
        if array.dtype.hasobject:
            raise TypeError(f"checkpoint tensor {path.name!r} must not use object dtype")
        with path.open("wb") as stream:
            np.save(stream, array, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        return {
            "shape": list(array.shape),
            "dtype": array.dtype.name,
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }

    def write_request(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        images: tuple[Any, ...],
        enable_thinking: bool,
        image_after: bool,
    ) -> None:
        if self._request_written:
            raise RuntimeError("request dump has already been written")
        request_dir = self.temporary / "request"
        self._write_text(request_dir / "prompt_raw.txt", prompt)
        image_records = []
        for index, image in enumerate(images):
            if not isinstance(image, (str, Path)):
                raise TypeError("Qwen3.5 demo dump only supports image paths")
            source = Path(image).expanduser()
            if not source.is_file():
                raise FileNotFoundError(f"image does not exist: {source}")
            destination = (
                request_dir / "images" / f"image_{index:04d}{source.suffix.lower()}"
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            image_records.append(
                {
                    "index": index,
                    "original_name": source.name,
                    "file": str(destination.relative_to(self.temporary)),
                    "size": destination.stat().st_size,
                    "sha256": _sha256(destination),
                }
            )
        self._write_yaml(
            request_dir / "request.yaml",
            {
                "system_prompt": system_prompt,
                "enable_thinking": enable_thinking,
                "image_after": image_after,
                "images": image_records,
            },
        )
        self._request_written = True

    def write_rendered_prompt(self, value: str) -> None:
        self._write_text(self.temporary / "preprocess" / "prompt_rendered.txt", value)
        self._rendered_prompt_written = True

    def write_input_ids(self, value: Any, *, tokenizer: str | None) -> None:
        path = self.temporary / "preprocess" / "input_ids.npy"
        metadata = self._write_array(path, value)
        self._write_yaml(
            self.temporary / "preprocess" / "metadata.yaml",
            {
                "tokenizer": tokenizer,
                "input_ids": {
                    "file": "preprocess/input_ids.npy",
                    **metadata,
                },
            },
        )
        self._input_ids_written = True

    def write_execution_metadata(self, value: dict[str, Any]) -> None:
        if self._execution_metadata_written:
            raise RuntimeError("execution metadata has already been written")
        if not isinstance(value, dict) or not value:
            raise ValueError("execution metadata must be a non-empty dict")
        self._write_yaml(self.temporary / "execution.yaml", value)
        self._execution_metadata_written = True

    def _write_tensors(
        self,
        chunk_index: int,
        category: str,
        tensors: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if not tensors:
            raise ValueError(f"Prefill Chunk {category} must not be empty")
        records = []
        directory = self.temporary / "prefill" / f"chunk_{chunk_index:06d}" / category
        for index, (name, value) in enumerate(tensors.items()):
            path = directory / f"tensor_{index:04d}.npy"
            metadata = self._write_array(path, value)
            records.append(
                {
                    "name": name,
                    "file": str(path.relative_to(self.temporary)),
                    **metadata,
                }
            )
        return records

    def write_prefill_inputs(
        self,
        chunk_index: int,
        tensors: dict[str, Any],
        *,
        is_final: bool,
    ) -> None:
        if chunk_index in self._chunks:
            raise RuntimeError(f"Prefill Chunk {chunk_index} has already been written")
        record = {
            "chunk_index": chunk_index,
            "is_final": is_final,
            "input_policy": "all" if is_final else "exclude_state",
            "inputs": self._write_tensors(chunk_index, "inputs", tensors),
            "outputs": [],
        }
        self._chunks[chunk_index] = record
        self._write_chunk_metadata(chunk_index)

    def write_prefill_outputs(self, chunk_index: int, tensors: dict[str, Any]) -> None:
        if chunk_index not in self._chunks:
            raise RuntimeError(f"Prefill Chunk {chunk_index} inputs have not been written")
        record = self._chunks[chunk_index]
        if not record["is_final"]:
            raise ValueError("Prefill outputs may only be written for the final Chunk")
        if record["outputs"]:
            raise RuntimeError("final Prefill outputs have already been written")
        record["outputs"] = self._write_tensors(chunk_index, "outputs", tensors)
        self._write_chunk_metadata(chunk_index)

    def _write_chunk_metadata(self, chunk_index: int) -> None:
        path = (
            self.temporary
            / "prefill"
            / f"chunk_{chunk_index:06d}"
            / "metadata.yaml"
        )
        self._write_yaml(path, self._chunks[chunk_index])

    def complete(self) -> Path:
        if self._complete:
            raise RuntimeError("dump session has already been completed")
        if not (
            self._request_written
            and self._rendered_prompt_written
            and self._input_ids_written
        ):
            raise RuntimeError("request and preprocess dump points are incomplete")
        chunks = [self._chunks[index] for index in sorted(self._chunks)]
        chunk_indexes = [item["chunk_index"] for item in chunks]
        if chunk_indexes != list(range(len(chunks))):
            raise RuntimeError("Prefill Chunk indexes must be consecutive from zero")
        if any(item["is_final"] for item in chunks[:-1]):
            raise RuntimeError("only the last Prefill Chunk may be final")
        if not chunks or not chunks[-1]["is_final"] or not chunks[-1]["outputs"]:
            raise RuntimeError("Prefill dump points are incomplete")
        self._write_yaml(
            self.temporary / "manifest.yaml",
            {
                "schema_version": 1,
                "dump_type": self.dump_type,
                "status": "complete",
                "request_id": self.request_id,
                "chunk_count": len(chunks),
                "artifacts": {
                    "request": "request/request.yaml",
                    "rendered_prompt": "preprocess/prompt_rendered.txt",
                    "input_ids": "preprocess/input_ids.npy",
                    **(
                        {"execution": "execution.yaml"}
                        if self._execution_metadata_written
                        else {}
                    ),
                },
                "prefill": {
                    "chunks": [
                        f"prefill/chunk_{item['chunk_index']:06d}/metadata.yaml"
                        for item in chunks
                    ],
                },
            },
        )
        os.replace(self.temporary, self.request_dir)
        self._complete = True
        return self.request_dir

    def abort(self) -> None:
        if not self._complete:
            shutil.rmtree(self.temporary, ignore_errors=True)


class PrefillDumpWriter:
    """Create atomic request dump sessions under one output directory."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir).expanduser()

    def begin(
        self,
        request_id: str,
        *,
        dump_type: str = "qwen35_prefill",
    ) -> PrefillDumpSession:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        if Path(request_id).name != request_id or request_id in {".", ".."}:
            raise ValueError("request_id must be a single path component")
        if not isinstance(dump_type, str) or not dump_type:
            raise ValueError("dump_type must be a non-empty string")
        return PrefillDumpSession(
            self.output_dir,
            request_id,
            dump_type=dump_type,
        )
