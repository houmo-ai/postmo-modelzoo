#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: model_download.py
# Description:
#   Orchestrate model queries, resumable downloads, extraction, and verification.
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

"""High-level model download operations."""

import hashlib
import importlib.util
import json
import os
import re
import tarfile
import time
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import requests

from .artifact import ArtifactFile, ModelArtifact, QueryCriteria, RegistryResult
from .common import transfer_progress
from .model_config import resolve_model_config
from .registry import ArtifactRegistryClient

RECEIPT_NAME = ".postmo-download-artifact.json"
RECEIPT_CHECKSUM_PATTERNS = {"sha256": r"[0-9a-fA-F]{64}", "md5": r"[0-9a-fA-F]{32}"}
QUERY_CACHE_TTL_SECONDS = 30 * 60


class ModelDownloadError(RuntimeError):
    """Raised when a model download operation cannot complete safely."""


class QueryCache:
    """Persist query-index mappings without exposing internal artifact IDs."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir or _default_cache_dir() / "queries"

    def save(self, criteria: QueryCriteria, result: RegistryResult) -> Path:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        now = int(time.time())
        payload = {
            "schema_version": 1,
            "query": criteria.to_cache_dict(),
            "catalog_revision": result.catalog_revision,
            "created_at": now,
            "expires_at": now + QUERY_CACHE_TTL_SECONDS,
            "items": [
                {
                    "index": index,
                    "artifact_id": artifact.artifact_id,
                    "manifest_digest": artifact.manifest_digest,
                }
                for index, artifact in enumerate(result.artifacts)
            ],
        }
        path = self._path(criteria)
        _write_json_atomic(path, payload)
        return path

    def resolve(
        self,
        criteria: QueryCriteria,
        index: int,
        current_result: RegistryResult,
    ) -> ModelArtifact:
        path = self._path(criteria)
        if not path.is_file():
            raise ModelDownloadError(
                "no matching query result cache; run model query with the same "
                "conditions before using --id"
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ModelDownloadError(f"invalid query result cache: {path}") from error

        if payload.get("query") != criteria.to_cache_dict():
            raise ModelDownloadError("query conditions do not match the cached result")
        if int(payload.get("expires_at", 0)) < int(time.time()):
            raise ModelDownloadError(
                "query result cache has expired; run model query again"
            )
        cached_revision = str(payload.get("catalog_revision", ""))
        if (
            cached_revision
            and current_result.catalog_revision
            and cached_revision != current_result.catalog_revision
        ):
            raise ModelDownloadError("artifact catalog changed; run model query again")

        selected = next(
            (item for item in payload.get("items", []) if item.get("index") == index),
            None,
        )
        if selected is None:
            raise ModelDownloadError(f"model ID is outside the cached result: {index}")
        artifact = next(
            (
                item
                for item in current_result.artifacts
                if item.artifact_id == selected.get("artifact_id")
            ),
            None,
        )
        if artifact is None:
            raise ModelDownloadError("selected artifact no longer exists; query again")
        cached_digest = str(selected.get("manifest_digest", ""))
        if cached_digest and artifact.manifest_digest != cached_digest:
            raise ModelDownloadError("selected artifact manifest changed; query again")
        return artifact

    def _path(self, criteria: QueryCriteria) -> Path:
        encoded = json.dumps(
            criteria.to_cache_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        fingerprint = hashlib.sha256(encoded).hexdigest()
        return self.cache_dir / f"{fingerprint}.json"


class ArtifactDownloader:
    """Download immutable files with Range resume and atomic completion."""

    def __init__(
        self,
        retries: int = 3,
        timeout: Tuple[float, float] = (10.0, 60.0),
        session: Optional[requests.Session] = None,
    ) -> None:
        self.retries = retries
        self.timeout = timeout
        self.session = session or requests.Session()

    def download(self, artifact_file: ArtifactFile, download_dir: Path) -> Path:
        destination = _safe_join(download_dir, artifact_file.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with _lock_download(destination):
            return self._download_locked(artifact_file, destination)

    def _download_locked(self, artifact_file: ArtifactFile, destination: Path) -> Path:
        if _file_matches(
            destination,
            artifact_file.size,
            artifact_file.checksum,
            artifact_file.checksum_algorithm,
        ):
            return destination

        partial = destination.with_name(destination.name + ".partial")
        if partial.exists() and partial.stat().st_size == artifact_file.size:
            try:
                _verify_file(
                    partial,
                    artifact_file.size,
                    artifact_file.checksum,
                    artifact_file.checksum_algorithm,
                    display_name=artifact_file.path,
                )
            except ModelDownloadError:
                partial.unlink()
            else:
                os.replace(str(partial), str(destination))
                return destination
        last_error: Optional[Exception] = None
        for _ in range(self.retries):
            try:
                checksum = self._download_once(artifact_file, partial)
                _verify_file(
                    partial,
                    artifact_file.size,
                    artifact_file.checksum,
                    artifact_file.checksum_algorithm,
                    display_name=artifact_file.path,
                    calculated_checksum=checksum,
                )
                os.replace(str(partial), str(destination))
                return destination
            except ModelDownloadError as error:
                last_error = error
                if partial.exists():
                    partial.unlink()
            except (OSError, requests.RequestException) as error:
                last_error = error
                if (
                    isinstance(error, requests.HTTPError)
                    and error.response is not None
                    and error.response.status_code == 416
                    and partial.exists()
                ):
                    partial.unlink()
        raise ModelDownloadError(
            f"failed to download {artifact_file.path} after {self.retries} attempts: "
            f"{last_error}"
        )

    def _download_once(self, artifact_file: ArtifactFile, partial: Path) -> str:
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > artifact_file.size:
            partial.unlink()
            offset = 0
        headers: Dict[str, str] = {}
        algorithm = artifact_file.checksum_algorithm
        if offset:
            headers["Range"] = f"bytes={offset}-"
            # Read the existing prefix before opening the response to keep the
            # connection from sitting idle while hashing a large partial file.
            digest = _file_digest(
                partial, algorithm, f"Verifying partial {artifact_file.path}"
            )
        else:
            digest = hashlib.new(algorithm)
        with self.session.get(
            artifact_file.url,
            headers=headers,
            stream=True,
            timeout=self.timeout,
        ) as response:
            response.raise_for_status()
            append = offset > 0 and response.status_code == 206
            if append:
                content_range = response.headers.get("Content-Range", "")
                expected_prefix = f"bytes {offset}-"
                if not content_range.startswith(expected_prefix):
                    raise ModelDownloadError(
                        "invalid Content-Range while resuming "
                        f"{artifact_file.path}: {content_range!r}"
                    )
            if offset and not append:
                digest = hashlib.new(algorithm)
            progress = transfer_progress(
                artifact_file.size,
                f"Downloading {artifact_file.path}",
                initial=offset if append else 0,
            )
            try:
                with partial.open("ab" if append else "wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                            digest.update(chunk)
                            progress.update(len(chunk))
            finally:
                progress.close()
        return digest.hexdigest()


@contextmanager
def _lock_download(destination: Path) -> Iterator[None]:
    # Keep the lock file in place so contenders always lock the same inode.
    path = destination.with_name(f".{destination.name}.download.lock")
    with path.open("ab") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ModelDownloadError(
                f"cannot lock download destination {destination}: {error}"
            ) from error
        yield


class ModelDownloadService:
    """Coordinate registry queries, transfers, extraction, and receipts."""

    def __init__(
        self,
        registry: Optional[ArtifactRegistryClient],
        cache: Optional[QueryCache] = None,
        downloader: Optional[ArtifactDownloader] = None,
    ) -> None:
        self.registry = registry
        self.cache = cache or QueryCache()
        self.downloader = downloader or ArtifactDownloader()

    def query(self, criteria: QueryCriteria, save: bool = True) -> RegistryResult:
        result = self._registry().query(criteria)
        if save:
            self.cache.save(criteria, result)
        return result

    def repository_info(self) -> Tuple[str, str]:
        """Return the selected registry source and repository URL."""
        return self._registry().resolve_repository()

    def pull_hmm(
        self,
        criteria: QueryCriteria,
        selected_id: Optional[int] = None,
        download_dir: str = "",
        extract_dir: str = "",
        non_interactive: bool = False,
        model_dir: str = "",
    ) -> Path:
        result = self._registry().query(criteria)
        if selected_id is not None:
            artifact = self.cache.resolve(criteria, selected_id, result)
        else:
            artifact = _select_artifact(result.artifacts, non_interactive)

        return self.transfer_artifact(
            artifact,
            resource_type="hmm",
            download_dir=download_dir,
            extract_dir=extract_dir,
            model_dir=model_dir,
        )

    def transfer_artifact(
        self,
        artifact: ModelArtifact,
        resource_type: str,
        download_dir: str,
        extract_dir: str,
        model_dir: str,
        run_hook: bool = True,
    ) -> Path:
        """Transfer one already selected artifact."""

        base_dir = Path(model_dir).resolve() if model_dir else Path.cwd()
        package_dir = (
            Path(download_dir).expanduser().resolve()
            if download_dir
            else base_dir / ".postmo-download"
        )
        explicit_extract = bool(extract_dir)
        extraction_base = (
            Path(extract_dir).expanduser().resolve() if explicit_extract else base_dir
        )

        planned_extract_dirs = []
        for artifact_file in artifact.files:
            if not (
                artifact_file.extract
                or (explicit_extract and _is_archive(Path(artifact_file.path)))
            ):
                continue
            if explicit_extract:
                planned_extract_dirs.append(extraction_base)
            elif artifact_file.target_path:
                planned_extract_dirs.append(
                    _safe_join(extraction_base, artifact_file.target_path)
                )
            else:
                planned_extract_dirs.append(
                    extraction_base / "output" / (artifact.target or "hmm")
                )
        print(f"Download directory: {package_dir}")
        print(
            "Extract directory: "
            + (
                str(planned_extract_dirs[0])
                if planned_extract_dirs
                else str(extraction_base)
            )
        )

        receipt_files: List[Dict[str, Any]] = []
        receipt_dir: Optional[Path] = None
        for artifact_file in artifact.files:
            local_path = self.downloader.download(artifact_file, package_dir)
            receipt_files.append(
                _receipt_file(
                    local_path,
                    artifact_file.checksum,
                    artifact_file.checksum_algorithm,
                )
            )
            if artifact_file.extract or (explicit_extract and _is_archive(local_path)):
                if explicit_extract:
                    destination = extraction_base
                elif artifact_file.target_path:
                    destination = _safe_join(extraction_base, artifact_file.target_path)
                else:
                    destination = (
                        extraction_base / "output" / (artifact.target or "hmm")
                    )
                _extract_archive(local_path, destination)
                receipt_dir = destination

        if not artifact.files:
            raise ModelDownloadError(
                f"artifact has no downloadable files: {artifact.artifact_id}"
            )
        receipt_dir = receipt_dir or package_dir
        if run_hook:
            _run_model_hook(
                model_dir,
                {
                    "resource_type": resource_type,
                    "model_name": artifact.model_name,
                    "model_size": artifact.model_size,
                    "model_dir": model_dir,
                    "download_dir": str(package_dir),
                    "extract_dir": str(receipt_dir),
                    "downloaded_files": [item["local_path"] for item in receipt_files],
                },
            )
        _write_receipt(
            receipt_dir,
            {
                "schema_version": 1,
                "artifact_type": artifact.artifact_type,
                "artifact_id": artifact.artifact_id,
                "manifest_digest": artifact.manifest_digest,
                "model_name": artifact.model_name,
                "model_size": artifact.model_size,
                "target": artifact.target,
                "version": artifact.version,
                "revision": artifact.revision,
                "download_dir": str(package_dir),
                "extract_dir": str(receipt_dir),
                "downloaded_at": _utc_now(),
                "files": receipt_files,
            },
        )
        return receipt_dir

    def pull_file(
        self,
        remote_path: str,
        download_dir: str = "",
        extract_dir: str = "",
        model_dir: str = "",
    ) -> Path:
        """Download one exact JFrog/OSS path using the common transfer core."""
        artifact = self._registry().resolve_file(remote_path)
        return self.transfer_artifact(
            artifact,
            resource_type="raw",
            download_dir=download_dir,
            extract_dir=extract_dir,
            model_dir=model_dir,
            run_hook=False,
        )

    def pull_model_dir(
        self,
        resource_type: str,
        model_dir: str,
        config_path: str = "",
        model_name: str = "",
        model_size: str = "",
        target: str = "",
        version: str = "",
        selected_id: Optional[int] = None,
        download_dir: str = "",
        extract_dir: str = "",
        non_interactive: bool = True,
        ignore_patterns: Optional[Sequence[str]] = None,
        revision: str = "",
    ) -> List[Path]:
        config = resolve_model_config(model_dir, config_path, model_name, model_size)
        if resource_type == "hmm":
            criteria = config.hmm_criteria(target=target, version=version)
            return [
                self.pull_hmm(
                    criteria,
                    selected_id=selected_id,
                    download_dir=download_dir,
                    extract_dir=extract_dir,
                    non_interactive=non_interactive,
                    model_dir=str(config.model_dir),
                )
            ]
        if resource_type != "raw":
            raise ModelDownloadError(
                f"unsupported model-dir resource type: {resource_type}"
            )
        if config.modelscope_repos:
            modelscope_parent = (
                Path(download_dir).expanduser().resolve()
                if download_dir
                else config.model_dir
            )
            destinations = [
                pull_modelscope(
                    repository.repo_id,
                    download_dir=str(
                        modelscope_parent / repository.local_dir.name
                        if download_dir and repository.local_dir is not None
                        else repository.local_dir
                        if repository.local_dir is not None
                        else modelscope_parent
                        / repository.repo_id.rstrip("/").rsplit("/", 1)[-1]
                    ),
                    ignore_patterns=ignore_patterns,
                    revision=revision,
                )
                for repository in config.modelscope_repos
            ]
            hook_ran = _run_model_hook(
                str(config.model_dir),
                {
                    "resource_type": "raw",
                    "model_name": config.model_name,
                    "model_size": config.model_size,
                    "model_dir": str(config.model_dir),
                    "download_dir": str(config.model_dir),
                    "extract_dir": "",
                    "downloaded_files": [str(path) for path in destinations],
                },
            )
            if hook_ran:
                for destination in destinations:
                    _refresh_receipt_files(destination)
            return destinations
        raise ModelDownloadError(
            f"model config has no modelscope_repo: {config.model_dir}; "
            "declare auxiliary files explicitly with --path"
        )

    def _registry(self) -> ArtifactRegistryClient:
        if self.registry is None:
            raise ModelDownloadError(
                "artifact registry URL is required for this operation; use "
                "--registry-url or POSTMO_MODEL_REGISTRY_URL"
            )
        return self.registry


def effective_version(requested: str) -> str:
    """Resolve --version, HOUMO_VERSION, and the all sentinel."""
    value = requested.strip()
    if value.lower() == "all":
        return ""
    return value or os.getenv("HOUMO_VERSION", "").strip()


def pull_modelscope(
    repo_id: str,
    download_dir: str = "",
    revision: str = "",
    ignore_patterns: Optional[Sequence[str]] = None,
    parent_dir: Optional[Path] = None,
) -> Path:
    """Download one ModelScope snapshot and write a verification receipt."""
    repository = repo_id.strip()
    if not repository:
        raise ModelDownloadError("ModelScope repo ID is required")
    repository_name = repository.rstrip("/").rsplit("/", 1)[-1]
    if download_dir:
        destination = Path(download_dir).expanduser().resolve()
    else:
        destination = (parent_dir or Path.cwd()) / repository_name
    destination.mkdir(parents=True, exist_ok=True)
    try:
        from modelscope import snapshot_download

        kwargs: Dict[str, Any] = {
            "model_id": repository,
            "local_dir": str(destination),
        }
        if revision:
            kwargs["revision"] = revision
        if ignore_patterns:
            kwargs["ignore_patterns"] = list(ignore_patterns)
        model_id = kwargs.pop("model_id")
        snapshot_download(model_id, **kwargs)
    except ImportError as error:
        raise ModelDownloadError(
            "ModelScope support requires the existing modelscope package"
        ) from error
    except Exception as error:
        raise ModelDownloadError(f"ModelScope download failed: {error}") from error

    files = [
        _receipt_file(path, _sha256(path), relative_to=destination)
        for path in sorted(destination.rglob("*"))
        if path.is_file() and not path.is_symlink() and path.name != RECEIPT_NAME
    ]
    resolved_revision = _modelscope_resolved_revision(destination)
    _write_receipt(
        destination,
        {
            "schema_version": 1,
            "artifact_type": "raw",
            "source": "modelscope",
            "repo_id": repository,
            "requested_revision": revision,
            "resolved_revision": resolved_revision,
            "ignore_patterns": list(ignore_patterns or []),
            "download_dir": str(destination),
            "extract_dir": "",
            "downloaded_at": _utc_now(),
            "files": files,
        },
    )
    return destination


def verify_receipt(path: str) -> List[str]:
    """Verify every file described by a local download receipt."""
    target = Path(path).expanduser().resolve()
    receipt_path = target if target.is_file() else target / RECEIPT_NAME
    if not receipt_path.is_file():
        raise ModelDownloadError(f"download receipt not found: {receipt_path}")
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ModelDownloadError(f"invalid download receipt: {receipt_path}") from error

    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, list) or not files:
        return [f"invalid download receipt: {receipt_path}: expected a non-empty files list"]
    errors: List[str] = []
    for index, item in enumerate(files):
        if not isinstance(item, dict):
            errors.append(f"invalid receipt file entry {index}: expected an object")
            continue
        local_value = item.get("local_path")
        expected_size = item.get("size")
        digests = {
            algorithm: item[algorithm]
            for algorithm in RECEIPT_CHECKSUM_PATTERNS
            if algorithm in item
        }
        if (
            not isinstance(local_value, str)
            or not local_value.strip()
            or "\x00" in local_value
            or type(expected_size) is not int
            or expected_size < 0
            or not digests
            or any(
                not isinstance(digest, str)
                or re.fullmatch(RECEIPT_CHECKSUM_PATTERNS[algorithm], digest) is None
                for algorithm, digest in digests.items()
            )
        ):
            errors.append(
                f"invalid receipt file entry {index}: expected path, size and checksum"
            )
            continue
        local_path = Path(local_value)
        if not local_path.is_absolute():
            local_path = receipt_path.parent / local_path
        if not local_path.is_file():
            errors.append(f"missing file: {local_path}")
            continue
        if local_path.stat().st_size != expected_size:
            errors.append(f"size mismatch: {local_path}")
            continue
        for algorithm, digest in digests.items():
            if _checksum(local_path, algorithm) != digest.lower():
                errors.append(f"{algorithm} mismatch: {local_path}")
    return errors


def _select_artifact(
    artifacts: Sequence[ModelArtifact], non_interactive: bool
) -> ModelArtifact:
    if not artifacts:
        raise ModelDownloadError("no matching model artifacts")
    if len(artifacts) == 1:
        return artifacts[0]
    if non_interactive:
        raise ModelDownloadError(
            f"query returned {len(artifacts)} artifacts; add filters to select one"
        )
    while True:
        try:
            selected = int(input(f"Select model ID [0-{len(artifacts) - 1}]: "))
        except EOFError as error:
            raise ModelDownloadError(
                "interactive model selection requires stdin; use "
                "--non-interactive with --id"
            ) from error
        except ValueError:
            print("Invalid model ID.")
            continue
        if 0 <= selected < len(artifacts):
            return artifacts[selected]
        print("Invalid model ID.")


def _extract_archive(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    lower_name = archive.name.lower()
    if lower_name.endswith(".zip"):
        _extract_zip(archive, destination)
        return
    if lower_name.endswith((".tar", ".tar.gz", ".tgz", ".tar.xz")):
        _extract_tar(archive, destination)
        return
    raise ModelDownloadError(f"unsupported archive format: {archive}")


def _extract_zip(archive: Path, destination: Path) -> None:
    with zipfile.ZipFile(archive) as value:
        members = value.infolist()
        for member in members:
            _validate_zip_member(destination, member)
        progress = _extraction_progress(
            archive, sum(member.file_size for member in members)
        )
        try:
            for member in members:
                _extract_zip_member(value, member, destination, progress)
        finally:
            if progress is not None:
                progress.close()


def _validate_zip_member(destination: Path, member: zipfile.ZipInfo) -> None:
    _validate_archive_member(destination, member.filename)
    file_type = (member.external_attr >> 16) & 0o170000
    if file_type == 0o120000:
        raise ModelDownloadError(
            f"archive contains a symbolic link: {member.filename}"
        )
    if file_type not in (0, 0o040000, 0o100000):
        raise ModelDownloadError(f"archive contains a special file: {member.filename}")


def _extract_zip_member(
    archive: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    destination: Path,
    progress: Any,
) -> None:
    target = _safe_join(destination, member.filename)
    if member.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, target.open("wb") as output:
        _copy_with_progress(source, output, progress)
    permissions = (member.external_attr >> 16) & 0o777
    if permissions:
        target.chmod(permissions)


def _extract_tar(archive: Path, destination: Path) -> None:
    with tarfile.open(archive, "r:*") as value:
        members = value.getmembers()
        for member in members:
            _validate_tar_member(destination, member)
        progress = _extraction_progress(
            archive, sum(member.size for member in members if member.isfile())
        )
        try:
            for member in members:
                _extract_tar_member(value, member, destination, progress)
        finally:
            if progress is not None:
                progress.close()


def _validate_tar_member(destination: Path, member: tarfile.TarInfo) -> None:
    _validate_archive_member(destination, member.name)
    if member.issym() or member.islnk():
        raise ModelDownloadError(f"archive contains a link: {member.name}")
    if not (member.isfile() or member.isdir()):
        raise ModelDownloadError(f"archive contains a special file: {member.name}")


def _extract_tar_member(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    destination: Path,
    progress: Any,
) -> None:
    target = _safe_join(destination, member.name)
    if member.isdir():
        target.mkdir(parents=True, exist_ok=True)
        return
    source = archive.extractfile(member)
    if source is None:
        raise ModelDownloadError(f"cannot read archive member: {member.name}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with source, target.open("wb") as output:
        _copy_with_progress(source, output, progress)
    target.chmod(member.mode & 0o777)


def _extraction_progress(archive: Path, total: int) -> Any:
    return transfer_progress(total, f"Extracting {archive.name}")


def _copy_with_progress(source: Any, output: Any, progress: Any) -> None:
    while True:
        chunk = source.read(4 * 1024 * 1024)
        if not chunk:
            return
        output.write(chunk)
        if progress is not None:
            progress.update(len(chunk))


def _is_archive(path: Path) -> bool:
    return path.name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz"))


def _validate_archive_member(destination: Path, member_name: str) -> None:
    member = PurePosixPath(member_name)
    if member.is_absolute() or ".." in member.parts:
        raise ModelDownloadError(f"unsafe archive member: {member_name}")
    _safe_join(destination, member_name)


def _safe_join(base: Path, relative_path: str) -> Path:
    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise ModelDownloadError(f"unsafe relative path: {relative_path}")
    target = base.joinpath(*relative.parts).resolve()
    base_resolved = base.resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as error:
        raise ModelDownloadError(
            f"path escapes destination: {relative_path}"
        ) from error
    return target


def _run_model_hook(model_dir: str, context: Dict[str, Any]) -> bool:
    if not model_dir:
        return False
    hook_path = Path(model_dir).resolve() / "model_download_hook.py"
    if not hook_path.is_file():
        return False
    spec = importlib.util.spec_from_file_location(
        f"houmo_examples_model_download_hook_{hashlib.sha256(str(hook_path).encode()).hexdigest()}",
        hook_path,
    )
    if spec is None or spec.loader is None:
        raise ModelDownloadError(f"cannot load model download hook: {hook_path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        postprocess = getattr(module, "postprocess")
        postprocess(context)
    except Exception as error:
        raise ModelDownloadError(f"model download hook failed: {error}") from error
    return True


def _write_receipt(directory: Path, payload: Dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RECEIPT_NAME
    _write_json_atomic(path, payload)
    return path


def _refresh_receipt_files(directory: Path) -> None:
    """Include files created or changed by a model hook in its receipt."""
    receipt_path = directory / RECEIPT_NAME
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ModelDownloadError(
            f"cannot refresh download receipt: {receipt_path}"
        ) from error
    payload["files"] = [
        _receipt_file(path, _sha256(path), relative_to=directory)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_symlink() and path.name != RECEIPT_NAME
    ]
    _write_receipt(directory, payload)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(str(partial), str(path))


def _receipt_file(
    path: Path,
    checksum: str,
    checksum_algorithm: str = "sha256",
    relative_to: Optional[Path] = None,
) -> Dict[str, Any]:
    local_path = (
        str(path.relative_to(relative_to)) if relative_to else str(path.resolve())
    )
    result = {
        "local_path": local_path,
        "size": path.stat().st_size,
    }
    result[checksum_algorithm] = checksum
    return result


def _verify_file(
    path: Path,
    expected_size: int,
    expected_checksum: str,
    checksum_algorithm: str,
    display_name: str = "",
    calculated_checksum: Optional[str] = None,
) -> None:
    if path.stat().st_size != expected_size:
        raise ModelDownloadError(f"downloaded file size mismatch: {path}")
    if calculated_checksum is None:
        calculated_checksum = _checksum(
            path,
            checksum_algorithm,
            progress_desc=f"Verifying {display_name or path.name}",
        )
    if calculated_checksum != expected_checksum:
        raise ModelDownloadError(
            f"downloaded file {checksum_algorithm} mismatch: {path}"
        )


def _file_matches(
    path: Path,
    expected_size: int,
    expected_checksum: str,
    checksum_algorithm: str,
) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected_size
        and _checksum(path, checksum_algorithm, f"Verifying {path.name}") == expected_checksum
    )


def _sha256(path: Path) -> str:
    return _checksum(path, "sha256")


def _checksum(path: Path, algorithm: str, progress_desc: str = "") -> str:
    return _file_digest(path, algorithm, progress_desc).hexdigest()


def _file_digest(path: Path, algorithm: str, progress_desc: str = "") -> Any:
    digest = hashlib.new(algorithm)
    size = path.stat().st_size
    if not progress_desc and size >= 64 * 1024 * 1024:
        progress_desc = f"Verifying {path.name}"
    progress = transfer_progress(size, progress_desc) if progress_desc else None
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
                if progress is not None:
                    progress.update(len(chunk))
    finally:
        if progress is not None:
            progress.close()
    return digest


def _modelscope_resolved_revision(destination: Path) -> str:
    """Read the immutable revision recorded by the ModelScope SDK, if present."""
    version_file = destination / ".mv"
    if not version_file.is_file():
        return ""
    try:
        value = version_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if value.startswith("Revision:"):
        return value[len("Revision:") :].split(",", 1)[0].strip()
    return value


def _default_cache_dir() -> Path:
    configured = os.getenv("POSTMO_CACHE_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    xdg_cache = os.getenv("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser().resolve() / "houmo-examples"
    return Path.home() / ".cache" / "houmo-examples"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
