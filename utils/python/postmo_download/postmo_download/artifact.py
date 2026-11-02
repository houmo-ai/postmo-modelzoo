#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: artifact.py
# Description:
#   Data models for querying, downloading, and verifying model artifacts.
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

"""Shared model artifact data structures."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ArtifactFile:
    """One immutable file belonging to a model artifact."""

    path: str
    url: str
    size: int
    sha256: str = ""
    md5: str = ""
    extract: bool = False
    target_path: str = ""
    role: str = "model"

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ArtifactFile":
        path = str(value.get("path", "")).strip()
        url = str(value.get("url", "")).strip()
        sha256 = str(value.get("sha256", "")).strip().lower()
        md5 = str(value.get("md5", "")).strip().lower()
        size = int(value.get("size", 0))
        if not path or not url:
            raise ValueError("artifact file requires path and url")
        if size <= 0:
            raise ValueError(f"artifact file has invalid size: {path}")
        if sha256 and (
            len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256)
        ):
            raise ValueError(f"artifact file has invalid sha256: {path}")
        if md5 and (
            len(md5) != 32 or any(char not in "0123456789abcdef" for char in md5)
        ):
            raise ValueError(f"artifact file has invalid md5: {path}")
        if not sha256 and not md5:
            raise ValueError(f"artifact file requires sha256 or md5: {path}")
        return cls(
            path=path,
            url=url,
            size=size,
            sha256=sha256,
            md5=md5,
            extract=bool(value.get("extract", False)),
            target_path=str(value.get("target_path", "")).strip(),
            role=str(value.get("role", "model")).strip() or "model",
        )

    @property
    def checksum_algorithm(self) -> str:
        """Prefer SHA-256 when the repository exposes it."""
        return "sha256" if self.sha256 else "md5"

    @property
    def checksum(self) -> str:
        """Return the expected checksum for the preferred algorithm."""
        return self.sha256 or self.md5


@dataclass(frozen=True)
class ModelArtifact:
    """A model artifact returned by the remote registry."""

    artifact_id: str
    artifact_type: str
    model_name: str
    model_size: str
    target: str
    version: str
    quant_type: str = ""
    prefill_len: Optional[int] = None
    context_len: Optional[int] = None
    batch: Optional[int] = None
    device: Optional[int] = None
    core: Optional[int] = None
    total_size: int = 0
    revision: str = ""
    manifest_digest: str = ""
    files: List[ArtifactFile] = field(default_factory=list)
    suffix: str = ""

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "ModelArtifact":
        artifact_id = str(value.get("artifact_id", "")).strip()
        if not artifact_id:
            raise ValueError("artifact requires artifact_id")
        files = [ArtifactFile.from_dict(item) for item in value.get("files", [])]
        total_size = int(value.get("total_size", 0)) or sum(item.size for item in files)
        return cls(
            artifact_id=artifact_id,
            artifact_type=str(value.get("artifact_type", "hmm")).strip() or "hmm",
            model_name=str(value.get("model_name", "")).strip(),
            model_size=str(value.get("model_size", "")).strip(),
            target=str(value.get("target", "")).strip(),
            version=str(value.get("version", "")).strip(),
            quant_type=str(value.get("quant_type", "")).strip(),
            prefill_len=_optional_int(value.get("prefill_len")),
            context_len=_optional_int(value.get("context_len")),
            batch=_optional_int(value.get("batch")),
            device=_optional_int(value.get("device")),
            core=_optional_int(value.get("core")),
            total_size=total_size,
            revision=str(value.get("revision", "")).strip(),
            manifest_digest=str(value.get("manifest_digest", "")).strip().lower(),
            files=files,
            suffix=str(value.get("suffix", "")).strip(),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass(frozen=True)
class QueryCriteria:
    """Normalized remote artifact query."""

    artifact_type: str = "hmm"
    model_name: str = ""
    model_size: str = ""
    target: str = ""
    version: str = ""
    quant_type: str = ""
    quant_type_explicit: bool = False
    prefill_len: Optional[int] = None
    context_len: Optional[int] = None
    batch: Optional[int] = None
    device: Optional[int] = None
    core: Optional[int] = None
    model_key: str = ""
    resource_type: str = ""
    all_versions: bool = False
    repository_dir: str = ""

    def to_params(self) -> Dict[str, Any]:
        """Return non-empty values using the registry's field names."""
        values = asdict(self)
        values["type"] = values.pop("artifact_type")
        values.pop("quant_type_explicit")
        values.pop("all_versions")
        values.pop("repository_dir")
        return {
            key: value
            for key, value in values.items()
            if value is not None and value != ""
        }

    def to_cache_dict(self) -> Dict[str, Any]:
        """Return a stable representation for query-cache fingerprints."""
        values = self.to_params()
        values["quant_type_explicit"] = self.quant_type_explicit
        values["all_versions"] = self.all_versions
        values["repository_dir"] = self.repository_dir
        return values


@dataclass(frozen=True)
class RegistryResult:
    """One registry response and its catalog revision."""

    artifacts: List[ModelArtifact]
    catalog_revision: str = ""


def _optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)
