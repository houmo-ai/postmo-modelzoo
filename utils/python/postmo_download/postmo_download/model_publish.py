#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: model_publish.py
# Description:
#   Package HMM model directories and publish archives to JFrog.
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

"""Package HMM model directories and publish archives to JFrog."""

from __future__ import annotations

import hashlib
import os
import re
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote, urlparse

import requests

from .common import transfer_progress
from .model_config import ResolvedModelConfig, list_model_specs, resolve_model_config
from .hmm_naming import HMMNameSpec, generate_hmm_archive_name

JFROG_RELEASE_MODELS_URL = "http://artifactory.houmo.ai/artifactory/Dadao/models"
DOWNLOAD_RECEIPT_NAME = ".postmo-download-artifact.json"
PACKAGE_CHUNK_SIZE = 4 * 1024 * 1024


class ModelPublishError(RuntimeError):
    """Raised when packaging or publishing cannot complete safely."""


@dataclass(frozen=True)
class PublishSpec:
    hmm_dir: Path
    archive_path: Path
    archive_name: str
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
    hmm_suffix: str = ""
    repository_dir: str = ""


@dataclass(frozen=True)
class PublishResult:
    archive_path: Path
    upload_url: str = ""
    uploaded: bool = False
    already_exists: bool = False


def resolve_archive_upload_spec(archive_path: str) -> PublishSpec:
    """Build the minimal publish specification for an existing ZIP archive."""
    value = str(archive_path or "").strip()
    if not value:
        raise ModelPublishError("--archive-path cannot be empty or whitespace")
    archive = Path(value).expanduser().resolve()
    if not archive.is_file():
        raise ModelPublishError(f"archive does not exist: {archive}")
    if archive.suffix.lower() != ".zip":
        raise ModelPublishError("--archive-path must point to a .zip file")
    return PublishSpec(
        hmm_dir=archive.parent,
        archive_path=archive,
        archive_name=archive.name,
        model_name="",
        model_size="",
        target="",
        version="",
    )


def resolve_custom_archive_spec(
    source_dir: str, archive_name: str, output_dir: str = ""
) -> PublishSpec:
    """Resolve an explicitly named ZIP without requiring HMM model metadata."""
    source_value = str(source_dir or "").strip()
    if not source_value:
        raise ModelPublishError("--hmm-dir cannot be empty or whitespace")
    source = Path(source_value).expanduser().resolve()
    if not source.is_dir():
        raise ModelPublishError(f"HMM model directory does not exist: {source}")
    final_name = archive_name.strip()
    if Path(final_name).name != final_name or not final_name.lower().endswith(".zip"):
        raise ModelPublishError("--archive-name must be a plain .zip filename")
    destination_dir = (
        Path(output_dir).expanduser().resolve() if output_dir else source.parent
    )
    return PublishSpec(
        hmm_dir=source,
        archive_path=destination_dir / final_name,
        archive_name=final_name,
        model_name="",
        model_size="",
        target="",
        version="",
    )


def resolve_publish_spec(
    hmm_dir: str,
    model_dir: str = "",
    config_path: str = "",
    model_name: str = "",
    model_size: str = "",
    target: str = "",
    version: str = "",
    quant_type: str = "",
    prefill_len: Optional[int] = None,
    context_len: Optional[int] = None,
    batch: Optional[int] = None,
    device: Optional[int] = None,
    core: Optional[int] = None,
    hmm_suffix: str = "",
    output_dir: str = "",
    archive_name: str = "",
) -> PublishSpec:
    """Resolve package metadata from config/environment plus CLI overrides."""
    source_value = str(hmm_dir or "").strip()
    if not source_value:
        raise ModelPublishError("--hmm-dir cannot be empty or whitespace")
    source = Path(source_value).expanduser().resolve()
    if not source.is_dir():
        raise ModelPublishError(f"HMM model directory does not exist: {source}")

    config = _resolve_optional_config(
        source, model_dir, config_path, model_name, model_size, quant_type
    )
    resolved_name, resolved_size, resolved_target, resolved_version = (
        _resolve_publish_name_fields(
            source, config, model_name, model_size, target, version
        )
    )

    spec_values = {
        "quant_type": quant_type.strip() or (config.quant_type if config else ""),
        "prefill_len": (
            prefill_len
            if prefill_len is not None
            else (config.prefill_len if config else None)
        ),
        "context_len": (
            context_len
            if context_len is not None
            else (config.context_len if config else None)
        ),
        "batch": batch if batch is not None else (config.batch if config else None),
        "device": device if device is not None else (config.device if config else None),
        "core": core if core is not None else (config.core if config else None),
        "hmm_suffix": hmm_suffix.strip() or (config.hmm_suffix if config else ""),
    }
    repository_dir = (
        config.hmm_repository_dir if config and config.hmm_repository_dir else resolved_name
    )
    try:
        generated_name = generate_hmm_archive_name(
            HMMNameSpec(
                model_name=resolved_name,
                model_size=resolved_size,
                target=resolved_target,
                version=resolved_version,
                **spec_values,
            )
        )
    except ValueError as error:
        raise ModelPublishError(f"cannot generate HMM archive name: {error}") from error
    final_name = archive_name.strip() or generated_name
    if Path(final_name).name != final_name or not final_name.lower().endswith(".zip"):
        raise ModelPublishError("--archive-name must be a plain .zip filename")
    destination_dir = (
        Path(output_dir).expanduser().resolve() if output_dir else source.parent
    )
    return PublishSpec(
        hmm_dir=source,
        archive_path=destination_dir / final_name,
        archive_name=final_name,
        model_name=resolved_name,
        model_size=resolved_size,
        target=resolved_target,
        version=resolved_version,
        repository_dir=repository_dir,
        **spec_values,
    )


def _resolve_publish_name_fields(
    source: Path,
    config: Optional[ResolvedModelConfig],
    model_name: str,
    model_size: str,
    target: str,
    version: str,
) -> tuple[str, str, str, str]:
    """Resolve and validate the fields required by canonical HMM names."""
    resolved_name = model_name.strip() or (config.model_name if config else "")
    resolved_size = model_size.strip() or (config.model_size if config else "")
    resolved_target = target.strip() or os.getenv("HOUMO_TARGET", "").strip()
    if (
        not resolved_target
        and re.fullmatch(r"[A-Za-z0-9.-]+", source.name)
        and source.name.lower().startswith(("xh", "xg"))
    ):
        resolved_target = source.name
    resolved_version = version.strip() or os.getenv("HOUMO_VERSION", "").strip()
    if resolved_version.lower().startswith("v"):
        resolved_version = resolved_version[1:]

    fields = (
        ("model name", "--name", resolved_name),
        ("model size", "--size", resolved_size),
        ("target", "--target or HOUMO_TARGET", resolved_target),
        ("version", "--version or HOUMO_VERSION", resolved_version),
    )
    missing = [f"{label} ({option})" for label, option, value in fields if not value]
    if missing:
        raise ModelPublishError(
            "cannot generate HMM archive name; missing " + ", ".join(missing)
        )
    for label, _option, value in fields:
        _validate_name_component(label, value)
    return resolved_name, resolved_size, resolved_target, resolved_version


def package_hmm_directory(spec: PublishSpec, overwrite: bool = False) -> Path:
    """Create a rootless, uncompressed ZIP of directories and regular files."""
    destination = spec.archive_path
    temporary_prefix = f".{destination.name}."
    legacy_partial = destination.with_name(destination.name + ".partial")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise ModelPublishError(
            f"archive already exists: {destination}; use --overwrite to replace it"
        )
    directories = []
    files = []
    ignored_receipts = []
    for path in sorted(spec.hmm_dir.rglob("*")):
        if path == destination or path == legacy_partial or (
            path.parent == destination.parent
            and path.name.startswith(temporary_prefix)
            and path.name.endswith(".partial")
        ):
            continue
        if path.is_symlink():
            raise ModelPublishError(f"HMM directory contains a symbolic link: {path}")
        if path.is_dir():
            directories.append(path)
        elif path.is_file() and path.name == DOWNLOAD_RECEIPT_NAME:
            ignored_receipts.append(path)
        elif path.is_file():
            files.append(path)
    if not files:
        raise ModelPublishError(
            f"HMM model directory contains no files: {spec.hmm_dir}"
        )
    print(
        f"Packaging contents: {len(files)} files in {len(directories)} directories",
        flush=True,
    )
    if ignored_receipts:
        print(
            f"Ignored download receipts: {len(ignored_receipts)}",
            flush=True,
        )

    total = sum(path.stat().st_size for path in files)
    partial = destination.with_name(
        f"{temporary_prefix}{uuid.uuid4().hex}.partial"
    )
    # Reserve the name exclusively and retain the normal output file mode.
    partial.touch(exist_ok=False)
    progress = None
    try:
        progress = transfer_progress(total, f"Packaging {destination.name}")
        with zipfile.ZipFile(
            partial,
            "w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            for path in directories:
                relative = path.relative_to(spec.hmm_dir).as_posix().rstrip("/") + "/"
                archive.write(path, relative)
            for path in files:
                _write_zip_file(
                    archive,
                    path,
                    path.relative_to(spec.hmm_dir).as_posix(),
                    progress,
                )
        if overwrite:
            os.replace(partial, destination)
        else:
            try:
                os.link(partial, destination)
            except FileExistsError as error:
                raise ModelPublishError(
                    f"archive already exists: {destination}; use --overwrite to replace it"
                ) from error
    finally:
        partial.unlink(missing_ok=True)
        if progress is not None:
            progress.close()
    return destination


def _write_zip_file(
    archive: zipfile.ZipFile,
    source_path: Path,
    archive_name: str,
    progress: Any,
) -> None:
    """Write one file in chunks so large-file progress remains responsive."""
    info = zipfile.ZipInfo.from_file(source_path, archive_name)
    info.compress_type = archive.compression
    with source_path.open("rb") as source, archive.open(
        info, "w", force_zip64=True
    ) as destination:
        for chunk in iter(lambda: source.read(PACKAGE_CHUNK_SIZE), b""):
            destination.write(chunk)
            if progress is not None:
                progress.update(len(chunk))


def publish_hmm_archive(
    spec: PublishSpec,
    repository_url: str = "",
    username: str = "",
    password: str = "",
    overwrite: bool = False,
    session: Optional[requests.Session] = None,
    upload_url: str = "",
    upload_timeout: float = 43200,
) -> PublishResult:
    """Upload one package and verify its JFrog metadata."""
    archive = spec.archive_path
    if upload_timeout <= 0:
        raise ModelPublishError("--upload-timeout must be positive")
    if not archive.is_file():
        raise ModelPublishError(f"archive does not exist: {archive}")
    user = username or os.getenv("JFROG_USER", "").strip()
    secret = password or os.getenv("JFROG_PASSWORD", "")
    if not user or not secret:
        raise ModelPublishError(
            "JFrog upload requires JFROG_USER and JFROG_PASSWORD environment variables"
        )
    resolved_upload_url = build_publish_url(
        spec, repository_url=repository_url, upload_url=upload_url
    )
    metadata_url = _storage_url(resolved_upload_url)
    client = session or requests.Session()
    size = archive.stat().st_size
    sha256 = ""
    md5 = ""
    print(f"Checking remote artifact: {resolved_upload_url}", flush=True)

    try:
        existing = client.get(metadata_url, auth=(user, secret), timeout=15)
        if existing.status_code == 200:
            payload = existing.json()
            checksums = (
                payload.get("checksums", {}) if isinstance(payload, dict) else {}
            )
            remote_size = int(payload.get("size", 0))
            same = False
            if remote_size == size:
                print(
                    "Remote artifact has the same size; comparing checksums...",
                    flush=True,
                )
                print(f"Verifying local archive: {archive}", flush=True)
                sha256, md5 = _checksums(archive, size)
                same = (
                    str(checksums.get("sha256", "")).lower() == sha256
                    or str(checksums.get("md5", "")).lower() == md5
                )
            if same:
                return PublishResult(
                    archive, resolved_upload_url, uploaded=False, already_exists=True
                )
            if not overwrite:
                raise ModelPublishError(
                    "remote artifact already exists with different content: "
                    f"{resolved_upload_url}; "
                    "use --overwrite to replace it"
                )
            print("Remote content differs; --overwrite is enabled.", flush=True)
        elif existing.status_code != 404:
            existing.raise_for_status()
        else:
            print("Remote artifact does not exist; starting upload.", flush=True)

        print(f"Uploading archive: {resolved_upload_url}", flush=True)
        with archive.open("rb") as stream:
            upload_stream = _ProgressReader(stream, size, f"Uploading {archive.name}")
            try:
                headers = {
                    "Content-Type": "application/zip",
                    "Content-Length": str(size),
                }
                if sha256 and md5:
                    headers.update(
                        {
                            "X-Checksum-Sha256": sha256,
                            "X-Checksum-Md5": md5,
                        }
                    )
                try:
                    response = client.put(
                        resolved_upload_url,
                        data=upload_stream,
                        auth=(user, secret),
                        headers=headers,
                        timeout=(15, upload_timeout),
                    )
                except requests.Timeout as error:
                    if upload_stream.bytes_read != size:
                        raise
                    print(
                        "Upload response timed out after all bytes were read; "
                        "checking JFrog metadata before reporting failure...",
                        flush=True,
                    )
                    sha256, md5 = upload_stream.checksums()
                    _poll_uploaded_metadata(
                        client, metadata_url, (user, secret), size, sha256, md5, error
                    )
                    return PublishResult(archive, resolved_upload_url, uploaded=True)
                response.raise_for_status()
                sha256, md5 = upload_stream.checksums()
            finally:
                upload_stream.close()
        print("Verifying uploaded artifact metadata...", flush=True)
        _poll_uploaded_metadata(
            client, metadata_url, (user, secret), size, sha256, md5
        )
    except requests.RequestException as error:
        raise ModelPublishError(f"JFrog upload failed: {error}") from error
    return PublishResult(archive, resolved_upload_url, uploaded=True)


def _poll_uploaded_metadata(
    client: requests.Session,
    metadata_url: str,
    auth: tuple[str, str],
    size: int,
    sha256: str,
    md5: str,
    original_error: Optional[Exception] = None,
) -> None:
    """Confirm the uploaded content without issuing another PUT."""
    last_error = original_error
    for attempt in range(12):
        try:
            response = client.get(metadata_url, auth=auth, timeout=15)
            response.raise_for_status()
            payload = response.json()
            checksums = payload.get("checksums", {})
            if int(payload.get("size", 0)) == size and (
                str(checksums.get("sha256", "")).lower() == sha256
                or str(checksums.get("md5", "")).lower() == md5
            ):
                print("Upload confirmed by remote size and checksum.", flush=True)
                return
            last_error = ValueError("remote size or checksum does not match")
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code in (401, 403):
                raise
            last_error = error
        except (requests.RequestException, ValueError, TypeError, AttributeError) as error:
            last_error = error
        if attempt < 11:
            print(f"Waiting for JFrog metadata ({attempt + 1}/12)...", flush=True)
            time.sleep(10)
    raise ModelPublishError(
        "upload result unconfirmed: remote size/checksum could not be confirmed; "
        "the remote artifact may still be processing. Retry with --archive-path "
        "or --upload-only to check it without repackaging. "
        f"Last verification error: {last_error}"
    ) from last_error


def build_publish_url(
    spec: PublishSpec, repository_url: str = "", upload_url: str = ""
) -> str:
    direct_url = upload_url.strip()
    if upload_url and not direct_url:
        raise ModelPublishError("--upload-url cannot be empty or whitespace")
    if direct_url:
        normalized_url = direct_url.rstrip("/")
        parsed = urlparse(normalized_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or "/artifactory/" not in parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ModelPublishError(
                "--upload-url must be an HTTP(S) JFrog directory or .zip URL "
                "without query parameters or fragments"
            )
        if parsed.path.lower().endswith(".zip"):
            return normalized_url
        return f"{normalized_url}/{quote(spec.archive_name, safe='._+-')}"
    repo = (
        repository_url
        or os.getenv("POSTMO_JFROG_RELEASE_URL", "")
        or JFROG_RELEASE_MODELS_URL
    ).rstrip("/")
    remote_relative = "/".join(
        quote(value, safe="._+-")
        for value in (
            f"{spec.target}-v{spec.version}",
            spec.repository_dir or spec.model_name,
            spec.archive_name,
        )
    )
    return f"{repo}/{remote_relative}"


def _resolve_optional_config(
    hmm_dir: Path,
    model_dir: str,
    config_path: str,
    model_name: str,
    model_size: str,
    quant_type: str,
) -> Optional[ResolvedModelConfig]:
    directory = None
    selected_config = config_path
    if model_dir:
        directory = Path(model_dir).expanduser().resolve()
    elif config_path:
        requested = Path(config_path).expanduser()
        candidates = (
            [requested] if requested.is_absolute() else [Path.cwd() / requested]
        )
        if not requested.is_absolute():
            candidates.extend(
                parent / requested for parent in (hmm_dir, *hmm_dir.parents)
            )
        explicit = next((path.resolve() for path in candidates if path.is_file()), None)
        if explicit is None:
            raise ModelPublishError(f"model config does not exist: {config_path}")
        directory = explicit.parent
        selected_config = str(explicit)
    else:
        for candidate in (hmm_dir, *hmm_dir.parents):
            if any(
                (candidate / filename).is_file()
                for filename in (
                    "config.yaml",
                    "config.yml",
                    "model_specs.yaml",
                    "model_specs.yml",
                )
            ):
                directory = candidate
                break
    if directory is None:
        return None
    model_name, model_size = _resolve_publish_identity(
        hmm_dir,
        list_model_specs(str(directory), selected_config),
        model_name,
        model_size,
    )
    resolved = resolve_model_config(
        str(directory), selected_config, model_name, model_size, quant_type
    )
    return resolved


def _resolve_publish_identity(
    hmm_dir: Path,
    configured: list[tuple[str, str]],
    model_name: str,
    model_size: str,
) -> tuple[str, str]:
    if not configured:
        return model_name, model_size
    requested_name = model_name.strip()
    requested_size = model_size.strip()
    candidates = [
        identity
        for identity in configured
        if (not requested_name or identity[0] == requested_name)
        and (not requested_size or identity[1] == requested_size)
    ]
    if (requested_name or requested_size) and not candidates:
        raise ModelPublishError(
            f"requested model identity is not declared in config: "
            f"{requested_name or '*'} / {requested_size or '*'}"
        )
    detected = _detect_hmm_identities(hmm_dir, configured)
    if len(detected) > 1:
        values = ", ".join(f"{name}/{size}" for name, size in sorted(detected))
        raise ModelPublishError(
            f"HMM directory contains multiple model specifications: {values}"
        )
    if detected:
        identity = next(iter(detected))
        if candidates and identity not in candidates:
            raise ModelPublishError(
                f"HMM directory contains {identity[0]}/{identity[1]}, not the "
                "requested model specification"
            )
        return identity
    if len(candidates) == 1:
        return candidates[0]
    raise ModelPublishError(
        "cannot determine a unique model specification from HMM directory; "
        "specify both --name and --size"
    )


def _detect_hmm_identities(
    hmm_dir: Path, configured: list[tuple[str, str]]
) -> set[tuple[str, str]]:
    detected: set[tuple[str, str]] = set()
    files = list(hmm_dir.rglob("*.hmm")) + list(hmm_dir.rglob("*.hmms"))
    for path in files:
        stem = path.stem.lower()
        for identity in configured:
            name, size = (item.lower() for item in identity)
            if stem.startswith((f"{name}-{size}_", f"{name}_{size}_")):
                detected.add(identity)
    return detected


def _validate_name_component(label: str, value: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9.+-]+", value):
        raise ModelPublishError(f"invalid {label}: {value!r}")


def _storage_url(artifact_url: str) -> str:
    marker = "/artifactory/"
    if marker not in artifact_url:
        raise ModelPublishError(f"invalid JFrog URL: {artifact_url}")
    prefix, tail = artifact_url.split(marker, 1)
    return f"{prefix}/artifactory/api/storage/{tail}"


def _checksums(path: Path, total: int) -> tuple[str, str]:
    """Calculate SHA-256 and MD5 in one pass with visible progress."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    progress = transfer_progress(total, f"Verifying {path.name}")
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                sha256.update(chunk)
                md5.update(chunk)
                if progress is not None:
                    progress.update(len(chunk))
    finally:
        if progress is not None:
            progress.close()
    return sha256.hexdigest(), md5.hexdigest()


class _ProgressReader:
    def __init__(self, stream: Any, total: int, description: str) -> None:
        self.stream = stream
        self.total = total
        self.progress = transfer_progress(total, description)
        self.sha256 = hashlib.sha256()
        self.md5 = hashlib.md5()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        chunk = self.stream.read(size)
        self.bytes_read += len(chunk)
        self.sha256.update(chunk)
        self.md5.update(chunk)
        if self.progress is not None:
            self.progress.update(len(chunk))
        if chunk and self.bytes_read == self.total:
            print("Upload data read; waiting for JFrog response...", flush=True)
        return chunk

    def __len__(self) -> int:
        return self.total

    def checksums(self) -> tuple[str, str]:
        return self.sha256.hexdigest(), self.md5.hexdigest()

    def close(self) -> None:
        if self.progress is not None:
            self.progress.close()
