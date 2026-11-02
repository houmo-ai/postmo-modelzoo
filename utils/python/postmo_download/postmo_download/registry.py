#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: registry.py
# Description:
#   Discover model artifacts from the existing JFrog and OSS repositories.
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

"""Repository discovery, HMM filename parsing, filtering, and ordering."""

import hashlib
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import requests

from .artifact import ArtifactFile, ModelArtifact, QueryCriteria, RegistryResult
from .common import parse_context_length
from .hmm_naming import normalize_quant_type

JFROG_REPO = "http://artifactory.houmo.ai/artifactory/Dadao"
OSS_REPO = "https://llmoss.houmoai.com/Dadao"
OSS_FILE_RECORD_API = "https://developer.houmoai.com/api/product/oss_jfrog_file_record/"
OSS_FILE_INFO_API = OSS_FILE_RECORD_API + "get_file_info/"
OSS_MODEL_RECORD_LIMIT = 50
OSS_CATALOG_PAGE_SIZE = 2000


class RegistryError(RuntimeError):
    """Raised when the model repository cannot satisfy a request."""


class ArtifactRegistryClient:
    """Discover artifacts from JFrog internally or the OSS index externally."""

    def __init__(
        self,
        base_url: str = "",
        token: str = "",
        timeout: float = 15.0,
        session: Optional[requests.Session] = None,
        source_hint: str = "",
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.source_hint = source_hint.strip().lower()
        if self.source_hint not in ("", "jfrog", "oss"):
            raise RegistryError(f"unsupported repository source: {source_hint}")
        detected_source = _repository_type(self.base_url) if self.base_url else ""
        if (
            self.source_hint
            and detected_source in ("jfrog", "oss")
            and detected_source != self.source_hint
        ):
            raise RegistryError(
                f"repository URL is {detected_source}, but --source is "
                f"{self.source_hint}: {self.base_url}"
            )
        self.timeout = timeout
        self.session = session or requests.Session()
        self.headers = {"Accept": "application/json"}
        self._resolved_repository: Optional[Tuple[str, str]] = None
        if token:
            self.headers["Authorization"] = f"Bearer {token}"

    def query(self, criteria: QueryCriteria) -> RegistryResult:
        """Query the selected repository and apply deterministic filtering."""
        if criteria.artifact_type != "hmm":
            raise RegistryError(
                "JFrog/OSS discovery currently supports only HMM artifacts"
            )
        source, repository_url = self._resolve_repository()
        catalog_revision = ""
        if source == "jfrog":
            artifacts = self._query_jfrog(repository_url, criteria)
        elif source == "oss":
            artifacts = self._query_oss(repository_url, criteria)
        else:
            catalog_result = self._query_catalog_api(repository_url, criteria)
            artifacts = catalog_result.artifacts
            catalog_revision = catalog_result.catalog_revision

        filtered = [item for item in artifacts if artifact_matches(item, criteria)]
        if not criteria.version and not criteria.all_versions:
            filtered = _latest_version_artifacts(filtered)
        filtered = sort_artifacts(_deduplicate_artifacts(filtered))
        revision_value = "\n".join(
            f"{item.artifact_id}:{item.manifest_digest}" for item in filtered
        )
        revision = catalog_revision or hashlib.sha256(
            revision_value.encode("utf-8")
        ).hexdigest()
        return RegistryResult(filtered, revision)

    def resolve_file(self, remote_path: str) -> ModelArtifact:
        """Resolve one exact repository path without scanning the HMM catalog."""
        source, repository_url, relative_path = self._resolve_file_location(remote_path)
        if source == "jfrog":
            metadata = _require_object(
                self._get_json(
                    f"{_jfrog_storage_root(repository_url)}/{relative_path}"
                ),
                f"JFrog file {relative_path}",
            )
            checksums = metadata.get("checksums", {})
            size = int(metadata.get("size", 0))
            sha256 = str(checksums.get("sha256", "")).lower()
            md5 = str(checksums.get("md5", "")).lower()
        elif source == "oss":
            oss_path = f"Dadao/{relative_path}"
            payload = _require_object(
                self._get_json(OSS_FILE_INFO_API, params={"oss_path": oss_path}),
                f"OSS file {oss_path}",
            )
            if payload.get("code") != 1 or not isinstance(payload.get("data"), dict):
                raise RegistryError(f"OSS file does not exist: {oss_path}")
            data = payload["data"]
            size = int(data.get("content_length", 0))
            sha256 = ""
            md5 = str(data.get("md5", "")).lower()
        else:
            raise RegistryError(
                "exact --path downloads require a JFrog or OSS repository"
            )

        if size <= 0 or (not sha256 and not md5):
            raise RegistryError(f"invalid file metadata for {relative_path}")
        digest = sha256 or md5
        artifact_file = ArtifactFile(
            path=relative_path.rsplit("/", 1)[-1],
            url=f"{repository_url}/{relative_path}",
            size=size,
            sha256=sha256,
            md5=md5,
        )
        return ModelArtifact(
            artifact_id=hashlib.sha256(
                f"{source}:{relative_path}:{digest}".encode("utf-8")
            ).hexdigest(),
            artifact_type="raw",
            model_name="",
            model_size="",
            target="",
            version="",
            total_size=size,
            revision=digest,
            manifest_digest=digest,
            files=[artifact_file],
        )

    def _resolve_file_location(self, remote_path: str) -> Tuple[str, str, str]:
        value = remote_path.strip()
        if not value:
            raise RegistryError("remote --path cannot be empty")
        parsed = urlparse(value)
        if parsed.scheme:
            source = _repository_type(value)
            if source not in ("jfrog", "oss"):
                raise RegistryError(f"unsupported repository URL: {value}")
            marker = "/Dadao/"
            if marker not in parsed.path:
                raise RegistryError(f"repository URL must contain {marker}: {value}")
            prefix, relative_path = value.split(marker, 1)
            repository_url = f"{prefix}/Dadao"
        else:
            source, repository_url = self._resolve_repository()
            relative_path = value
            if relative_path.startswith("Dadao/"):
                relative_path = relative_path[len("Dadao/") :]
        relative_path = relative_path.strip("/")
        parts = relative_path.split("/")
        if not relative_path or any(part in ("", ".", "..") for part in parts):
            raise RegistryError(f"invalid repository path: {remote_path}")
        return source, repository_url, relative_path

    def _resolve_repository(self) -> Tuple[str, str]:
        if self._resolved_repository is not None:
            return self._resolved_repository
        if self.base_url:
            self._resolved_repository = (
                self.source_hint or _repository_type(self.base_url),
                self.base_url,
            )
            return self._resolved_repository

        configured = os.getenv("HOUMO_MODELZOO_URL", "").strip().rstrip("/")
        jfrog_url = configured if "artifactory" in configured else JFROG_REPO
        try:
            response = self.session.get(
                _jfrog_storage_root(jfrog_url),
                headers=self.headers,
                timeout=min(self.timeout, 10.0),
            )
            response.raise_for_status()
            self._resolved_repository = ("jfrog", jfrog_url)
        except requests.RequestException:
            self._resolved_repository = ("oss", OSS_REPO)
        return self._resolved_repository

    def resolve_repository(self) -> Tuple[str, str]:
        """Return and cache the repository selected for this client."""
        return self._resolve_repository()

    def _query_jfrog(
        self, repository_url: str, criteria: QueryCriteria
    ) -> List[ModelArtifact]:
        storage_root = _jfrog_storage_root(repository_url)
        root = _require_object(
            self._get_json(f"{storage_root}/models"), "JFrog models directory"
        )
        artifacts: List[ModelArtifact] = []
        for child in root.get("children", []):
            if not child.get("folder"):
                continue
            parsed_version = _parse_version_directory(str(child.get("uri", "")))
            if parsed_version is None:
                continue
            target, version = parsed_version
            if criteria.target and target.lower() != criteria.target.lower():
                continue
            if criteria.version and not version_matches(version, criteria.version):
                continue
            if not criteria.model_name:
                continue
            model_root = _require_object(
                self._get_json(f"{storage_root}/models/{target}-v{version}"),
                f"JFrog model directory {target}-v{version}",
            )
            accepted_model_dirs = _repository_model_directories(
                criteria.model_name, criteria.model_size, criteria.repository_dir
            )
            model_dirs = [
                str(item.get("uri", "")).lstrip("/")
                for item in model_root.get("children", [])
                if item.get("folder")
                and str(item.get("uri", "")).lstrip("/").lower()
                in accepted_model_dirs
            ]
            for model_dir in model_dirs:
                relative_dir = f"models/{target}-v{version}/{model_dir}"
                try:
                    listing = _require_object(
                        self._get_json(f"{storage_root}/{relative_dir}"),
                        f"JFrog directory {relative_dir}",
                    )
                except RegistryError as error:
                    if _is_not_found(error):
                        continue
                    raise
                for item in listing.get("children", []):
                    if item.get("folder"):
                        continue
                    filename = str(item.get("uri", "")).lstrip("/")
                    parsed = parse_hmm_filename(
                        filename,
                        model_name=criteria.model_name,
                        target=target,
                        version=version,
                        expected_model_size=criteria.model_size,
                    )
                    if parsed is None or not artifact_matches(parsed, criteria):
                        continue
                    relative_path = f"{relative_dir}/{filename}"
                    metadata = _require_object(
                        self._get_json(f"{storage_root}/{relative_path}"),
                        f"JFrog file {relative_path}",
                    )
                    checksums = metadata.get("checksums", {})
                    artifacts.append(
                        _complete_artifact(
                            parsed,
                            source="jfrog",
                            relative_path=relative_path,
                            download_url=f"{repository_url}/{relative_path}",
                            size=int(metadata.get("size", 0)),
                            sha256=str(checksums.get("sha256", "")).lower(),
                            md5=str(checksums.get("md5", "")).lower(),
                        )
                    )
        return artifacts

    def _query_oss(
        self, repository_url: str, criteria: QueryCriteria
    ) -> List[ModelArtifact]:
        artifacts: List[ModelArtifact] = []
        matching_records: List[Tuple[Dict[str, Any], str, ModelArtifact, str, str]] = []
        for record in self._list_oss_records(criteria):
            oss_path = str(record.get("oss_path", "")).lstrip("/")
            relative_path = (
                oss_path[len("Dadao/") :] if oss_path.startswith("Dadao/") else oss_path
            )
            parsed_path = _parse_hmm_repository_path(
                relative_path,
                criteria.model_name,
                criteria.model_size,
                criteria.repository_dir,
            )
            if parsed_path is None:
                continue
            parsed, target, version = parsed_path
            if criteria.target and target.lower() != criteria.target.lower():
                continue
            if criteria.version and not version_matches(version, criteria.version):
                continue
            if not artifact_matches(parsed, criteria):
                continue
            matching_records.append((record, relative_path, parsed, target, version))

        if not criteria.version and not criteria.all_versions:
            matching_records = _latest_oss_records(matching_records)
        if len(matching_records) > OSS_MODEL_RECORD_LIMIT:
            raise RegistryError(
                "OSS query returned more than 50 records for one model/version; "
                "refine the query conditions"
            )

        for record, relative_path, parsed, _target, _version in matching_records:
            oss_path = str(record.get("oss_path", "")).lstrip("/")
            info = _require_object(
                self._get_json(
                    OSS_FILE_INFO_API,
                    params={"oss_path": oss_path},
                ),
                f"OSS file {oss_path}",
            )
            if info.get("code") != 1 or not isinstance(info.get("data"), dict):
                raise RegistryError(
                    f"OSS metadata query failed for {oss_path}: "
                    f"code={info.get('code')!r}, response={info!r}"
                )
            data = info["data"]
            artifacts.append(
                _complete_artifact(
                    parsed,
                    source="oss",
                    relative_path=relative_path,
                    download_url=f"{repository_url}/{relative_path}",
                    size=int(data.get("content_length", 0)),
                    md5=str(data.get("md5", record.get("md5", ""))).lower(),
                )
            )
        return artifacts

    def _list_oss_records(self, criteria: QueryCriteria) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        url = OSS_FILE_RECORD_API
        params: Optional[Dict[str, Any]] = {
            "oss_path": f"Dadao/models/{criteria.target + '-' if criteria.target else ''}",
            "model_name": criteria.model_name,
            # The API does not currently apply model/path filters. Fetch the
            # small catalog in one request, then enforce the per-model limit
            # locally before calling get_file_info.
            "page_size": OSS_CATALOG_PAGE_SIZE,
        }
        page_count = 0
        while url:
            page_count += 1
            if page_count > 1000:
                raise RegistryError("OSS file record pagination exceeded 1000 pages")
            payload = _require_object(
                self._get_json(url, params=params), "OSS file record page"
            )
            params = None  # `next` already contains the server's pagination query.
            page_records = payload.get("results", [])
            if not isinstance(page_records, list):
                raise RegistryError("OSS file record response has invalid results")
            records.extend(item for item in page_records if isinstance(item, dict))
            next_url = str(payload.get("next") or "")
            url = next_url.replace("http://", "https://", 1)
        return records

    def _query_catalog_api(
        self, repository_url: str, criteria: QueryCriteria
    ) -> RegistryResult:
        endpoint = repository_url
        if not endpoint.endswith("/api/v1/model-artifacts"):
            endpoint += "/api/v1/model-artifacts"
        payload = self._get_json(endpoint, params=criteria.to_params())
        raw_artifacts, catalog_revision = _parse_registry_payload(payload)
        try:
            artifacts = [ModelArtifact.from_dict(item) for item in raw_artifacts]
        except (TypeError, ValueError) as error:
            raise RegistryError(
                f"invalid artifact registry response: {error}"
            ) from error
        for artifact in artifacts:
            _validate_file_urls(artifact, endpoint)
        filtered = [item for item in artifacts if artifact_matches(item, criteria)]
        filtered = sort_artifacts(filtered)
        return RegistryResult(filtered, catalog_revision)

    def _get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Any:
        try:
            response = self.session.get(
                url,
                params=params,
                headers=self.headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as error:
            raise RegistryError(
                f"failed to query model repository {url}: {error}"
            ) from error
        return payload


def parse_hmm_filename(
    filename: str,
    model_name: str,
    target: str,
    version: str,
    expected_model_size: str = "",
) -> Optional[ModelArtifact]:
    """Parse the established HMM package filename into queryable fields."""
    stem = _strip_hmm_version(_strip_archive_suffix(filename), version)
    if stem is None:
        return None
    prefix = f"hmm_{target}_"
    if not stem.lower().startswith(prefix.lower()):
        return _parse_legacy_hmm_filename(
            stem, model_name, target, version, expected_model_size
        )
    payload = _strip_hmm_model_prefix(
        stem[len(prefix) :], model_name, expected_model_size
    )
    if payload is None:
        return None
    model_size, tokens = _extract_hmm_model_size(payload, expected_model_size)
    if not model_size:
        return None
    fields, lengths = _parse_hmm_tokens(tokens)
    suffix = "_".join(filter(None, (
        fields["suffix"], _hmm_version_suffix(filename, version)
    )))
    if _excluded_hmm_suffix(suffix):
        return None
    prefill_len, context_len = _resolve_hmm_lengths(lengths)

    return ModelArtifact(
        artifact_id="pending",
        artifact_type="hmm",
        model_name=model_name,
        model_size=model_size,
        target=target,
        version=normalize_version(version),
        quant_type=fields["quant_type"],
        prefill_len=prefill_len,
        context_len=context_len,
        batch=fields["batch"],
        device=fields["device"],
        core=fields["core"],
        suffix=suffix,
    )


def _excluded_hmm_suffix(suffix: str) -> bool:
    return any(marker in suffix.lower() for marker in ("backup", "bak", "lanyue"))


def _hmm_version_suffix(filename: str, version: str) -> str:
    stem = _strip_archive_suffix(filename)
    match = re.search(
        r"_v" + re.escape(normalize_version(version)) + r"(?=[_.]|$)",
        stem, re.IGNORECASE,
    )
    return stem[match.end():].strip("._") if match else ""


def _strip_hmm_version(stem: str, version: str) -> Optional[str]:
    version_match = re.search(
        r"_v" + re.escape(normalize_version(version)) + r"(?=[_.]|$)",
        stem,
        re.IGNORECASE,
    )
    if version_match is None:
        date_match = re.search(r"_\d{8}$", stem)
        return stem[: date_match.start()] if date_match is not None else None
    suffix = stem[version_match.end() :].lower()
    if "error" in suffix or "deprecated" in suffix:
        return None
    return stem[: version_match.start()]


def _strip_hmm_model_prefix(
    payload: str, model_name: str, expected_model_size: str
) -> Optional[str]:
    model_prefixes = []
    if expected_model_size:
        for separator in ("-", "_"):
            suffix = f"{separator}{expected_model_size}"
            if model_name.lower().endswith(suffix.lower()):
                model_prefixes.append(model_name[: -len(suffix)])
    model_prefixes.append(model_name)
    for model_prefix_name in model_prefixes:
        for separator in ("-", "_"):
            model_prefix = f"{model_prefix_name}{separator}"
            if payload.lower().startswith(model_prefix.lower()):
                return payload[len(model_prefix) :]
    return None


def _extract_hmm_model_size(
    payload: str, expected_model_size: str
) -> Tuple[str, List[str]]:
    if expected_model_size:
        size_variants = (expected_model_size, expected_model_size.replace("-", "_"))
        for size_variant in size_variants:
            if payload.lower() == size_variant.lower():
                return expected_model_size, []
            if payload.lower().startswith(size_variant.lower() + "_"):
                remainder = payload[len(size_variant) + 1 :]
                return expected_model_size, remainder.split("_")
    tokens = payload.split("_") if payload else []
    if not tokens or not tokens[0]:
        return "", []
    return tokens.pop(0), tokens


def _parse_hmm_tokens(tokens: Sequence[str]) -> Tuple[Dict[str, Any], List[int]]:
    fields: Dict[str, Any] = {
        "quant_type": "",
        "batch": None,
        "device": None,
        "core": None,
        "suffix": "",
    }
    lengths: List[Tuple[str, int]] = []
    for token in tokens:
        if re.fullmatch(r"w\d+(?:w\d+)*a\d+(?:a\d+)*(?:h\d+)?", token, re.IGNORECASE):
            fields["quant_type"] = normalize_quant_type(token)
        elif match := re.fullmatch(r"b(\d+)", token, re.IGNORECASE):
            fields["batch"] = int(match.group(1))
        elif match := re.fullmatch(r"(\d+)chips?", token, re.IGNORECASE):
            fields["device"] = int(match.group(1))
        elif match := re.fullmatch(r"(\d+)(?:cores?|c)", token, re.IGNORECASE):
            fields["core"] = int(match.group(1))
        elif re.fullmatch(r"\d+(?:\.\d+)?[km]?", token, re.IGNORECASE):
            lengths.append((token, parse_context_length(token)))
        else:
            fields["suffix"] = "_".join(filter(None, (fields["suffix"], token)))
    return fields, [value for _token, value in lengths]


def _resolve_hmm_lengths(
    lengths: Sequence[int],
) -> Tuple[Optional[int], Optional[int]]:
    if len(lengths) >= 2:
        return lengths[0], lengths[1]
    if not lengths:
        return None, None
    return None, lengths[0]


def _parse_legacy_hmm_filename(
    stem: str,
    model_name: str,
    target: str,
    version: str,
    expected_model_size: str,
) -> Optional[ModelArtifact]:
    """Parse legacy non-LLM packages such as model_xh2_b1_1core_O2_v1.3.0."""
    match = re.fullmatch(
        re.escape(model_name)
        + r"_"
        + re.escape(target)
        + r"_b(?P<batch>\d+)_(?P<core>\d+)cores?_(?P<opt>[^_]+)",
        stem,
        re.IGNORECASE,
    )
    if match is None:
        return None
    return ModelArtifact(
        artifact_id="pending",
        artifact_type="hmm",
        model_name=model_name,
        model_size="",
        target=target,
        version=normalize_version(version),
        batch=int(match.group("batch")),
        core=int(match.group("core")),
    )


def normalize_version(value: str) -> str:
    """Normalize an optional leading v for comparisons."""
    normalized = value.strip().lower()
    return normalized[1:] if normalized.startswith("v") else normalized


def version_matches(actual: str, requested: str) -> bool:
    """Compare versions while treating v1.2.0 and 1.2.0 as equal."""
    return normalize_version(actual) == normalize_version(requested)


def artifact_matches(artifact: ModelArtifact, criteria: QueryCriteria) -> bool:
    """Defensively enforce query filters after repository filename parsing."""
    if _excluded_hmm_suffix(artifact.suffix):
        return False
    string_fields = (
        (artifact.model_name, criteria.model_name),
        (artifact.model_size, criteria.model_size),
        (artifact.target, criteria.target),
    )
    for actual, requested in string_fields:
        if requested and actual.lower() != requested.lower():
            return False
    if criteria.quant_type:
        if artifact.quant_type:
            if normalize_quant_type(artifact.quant_type).lower() != normalize_quant_type(criteria.quant_type).lower():
                return False
        elif criteria.quant_type_explicit:
            return False
    if artifact.artifact_type.lower() != criteria.artifact_type.lower():
        return False
    if criteria.version and not version_matches(artifact.version, criteria.version):
        return False
    integer_fields = (
        (artifact.prefill_len, criteria.prefill_len),
        (artifact.context_len, criteria.context_len),
        (artifact.batch, criteria.batch),
        (artifact.device, criteria.device),
        (artifact.core, criteria.core),
    )
    return all(
        requested is None or actual == requested for actual, requested in integer_fields
    )


def _latest_version_artifacts(
    artifacts: Sequence[ModelArtifact],
) -> List[ModelArtifact]:
    if not artifacts:
        return []
    latest = max(artifacts, key=lambda item: _version_sort_key(item.version)).version
    return [item for item in artifacts if version_matches(item.version, latest)]


def artifact_sort_key(artifact: ModelArtifact) -> Tuple[Any, ...]:
    """Sort newest semantic versions first with deterministic tie breakers."""
    return (
        _version_sort_key(artifact.version),
        artifact.target.lower(),
        artifact.quant_type.lower(),
        artifact.prefill_len or -1,
        artifact.context_len or -1,
        artifact.batch or -1,
        artifact.device or -1,
        artifact.core or -1,
        artifact.artifact_id,
    )


def sort_artifacts(artifacts: Sequence[ModelArtifact]) -> List[ModelArtifact]:
    """Sort display/download candidates by their user-visible fields.

    Versions remain newest-first, preserving the version selection policy; all
    other fields follow the order shown in the candidate table.
    """
    ordered = list(artifacts)
    ordered.sort(key=lambda item: (item.suffix.lower(), tuple(f.path for f in item.files)))
    ordered.sort(key=lambda item: item.total_size or -1)
    ordered.sort(key=lambda item: item.core if item.core is not None else -1)
    ordered.sort(key=lambda item: item.device if item.device is not None else -1)
    ordered.sort(key=lambda item: item.batch if item.batch is not None else -1)
    ordered.sort(
        key=lambda item: item.prefill_len if item.prefill_len is not None else -1
    )
    ordered.sort(
        key=lambda item: item.context_len if item.context_len is not None else -1
    )
    ordered.sort(key=lambda item: item.quant_type.lower())
    ordered.sort(key=lambda item: _version_sort_key(item.version), reverse=True)
    ordered.sort(key=lambda item: item.target.lower())
    ordered.sort(key=lambda item: _model_size_sort_key(item.model_size))
    ordered.sort(key=lambda item: item.model_name.lower())
    return ordered


def _deduplicate_artifacts(artifacts: Sequence[ModelArtifact]) -> List[ModelArtifact]:
    """Keep one preferred filename for identical content within a model/version."""
    result: List[ModelArtifact] = []
    seen: set[tuple[Any, ...]] = set()
    def preference(item: ModelArtifact) -> Tuple[Any, ...]:
        names = tuple(f.path for f in item.files)
        return (
            any(_hmm_version_suffix(name, item.version) for name in names),
            bool(item.suffix), sum(len(name) for name in names), names,
        )
    for item in sorted(artifacts, key=preference):
        fingerprints = tuple(sorted(
            (f.size, "md5" if f.md5 else "sha256", f.md5 or f.sha256)
            for f in item.files
        ))
        if not fingerprints or any(not entry[2] for entry in fingerprints):
            result.append(item)
            continue
        key = (item.model_name.lower(), item.model_size.lower(),
               item.target.lower(), normalize_version(item.version), fingerprints)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _model_size_sort_key(value: str) -> Tuple[Any, ...]:
    normalized = value.strip().lower()
    match = re.match(r"(\d+(?:\.\d+)?)", normalized)
    if match:
        return (0, float(match.group(1)), normalized)
    return (1, normalized)


def _complete_artifact(
    parsed: ModelArtifact,
    source: str,
    relative_path: str,
    download_url: str,
    size: int,
    sha256: str = "",
    md5: str = "",
) -> ModelArtifact:
    if size <= 0 or (not sha256 and not md5):
        raise RegistryError(f"invalid file metadata for {relative_path}")
    digest = sha256 or md5
    artifact_id = hashlib.sha256(
        f"{source}:{relative_path}:{digest}".encode("utf-8")
    ).hexdigest()
    artifact_file = ArtifactFile(
        path=relative_path.rsplit("/", 1)[-1],
        url=download_url,
        size=size,
        sha256=sha256,
        md5=md5,
        extract=True,
        target_path=f"output/{parsed.target}",
    )
    return ModelArtifact(
        artifact_id=artifact_id,
        artifact_type=parsed.artifact_type,
        model_name=parsed.model_name,
        model_size=parsed.model_size,
        target=parsed.target,
        version=parsed.version,
        quant_type=parsed.quant_type,
        prefill_len=parsed.prefill_len,
        context_len=parsed.context_len,
        batch=parsed.batch,
        device=parsed.device,
        core=parsed.core,
        total_size=size,
        revision=digest,
        manifest_digest=digest,
        files=[artifact_file],
        suffix=parsed.suffix,
    )


def _parse_hmm_repository_path(
    relative_path: str,
    model_name: str,
    expected_model_size: str = "",
    repository_dir: str = "",
) -> Optional[Tuple[ModelArtifact, str, str]]:
    match = re.fullmatch(
        r"models/(?P<target>[^/]+)-v(?P<version>[^/]+)/(?P<model>[^/]+)/(?P<file>[^/]+)",
        relative_path,
    )
    if not match:
        return None
    directory_model = match.group("model")
    if directory_model.lower() not in _repository_model_directories(
        model_name, expected_model_size, repository_dir
    ):
        return None
    parsed = parse_hmm_filename(
        match.group("file"),
        model_name=model_name or directory_model,
        target=match.group("target"),
        version=match.group("version"),
        expected_model_size=expected_model_size,
    )
    if parsed is None:
        return None
    return parsed, match.group("target"), match.group("version")


def _repository_model_directories(
    model_name: str, model_size: str, repository_dir: str = ""
) -> set[str]:
    name = model_name.strip().lower()
    if not name:
        return set()
    directories = {name}
    if repository_dir:
        directories.add(repository_dir.strip().lower())
    if model_size:
        size = model_size.strip().lower()
        directories.update((f"{name}-{size}", f"{name}_{size}"))
    return directories


def _latest_oss_records(
    records: Sequence[Tuple[Dict[str, Any], str, ModelArtifact, str, str]],
) -> List[Tuple[Dict[str, Any], str, ModelArtifact, str, str]]:
    if not records:
        return []
    latest = max(records, key=lambda item: _version_sort_key(item[4]))[4]
    return [item for item in records if version_matches(item[4], latest)]


def _parse_version_directory(uri: str) -> Optional[Tuple[str, str]]:
    match = re.fullmatch(r"/?(?P<target>[^/]+)-v(?P<version>[^/]+)", uri)
    if not match:
        return None
    return match.group("target"), normalize_version(match.group("version"))


def _strip_archive_suffix(filename: str) -> str:
    for suffix in (".tar.gz", ".tar.xz", ".tgz", ".zip", ".tar"):
        if filename.lower().endswith(suffix):
            return filename[: -len(suffix)]
    return filename


def _repository_type(url: str) -> str:
    if "artifactory" in url:
        return "jfrog"
    if "llmoss" in url:
        return "oss"
    return "catalog"


def _jfrog_storage_root(repository_url: str) -> str:
    marker = "/artifactory/"
    if marker not in repository_url:
        raise RegistryError(f"invalid JFrog repository URL: {repository_url}")
    prefix, repository = repository_url.split(marker, 1)
    return f"{prefix}/artifactory/api/storage/{repository.strip('/')}"


def _version_sort_key(value: str) -> Tuple[Any, ...]:
    normalized = normalize_version(value)
    match = re.fullmatch(r"(\d+(?:\.\d+)*)(?:[-.]?([0-9a-z.-]+))?", normalized)
    if not match:
        return (0, (), 0, normalized)
    numbers = tuple(int(part) for part in match.group(1).split("."))
    prerelease = match.group(2) or ""
    return (1, numbers, 1 if not prerelease else 0, prerelease)


def _parse_registry_payload(payload: Any) -> Tuple[Iterable[Dict[str, Any]], str]:
    if isinstance(payload, list):
        return payload, ""
    if not isinstance(payload, dict):
        raise RegistryError("registry response must be an object or list")
    artifacts = payload.get("artifacts")
    data = payload.get("data")
    if artifacts is None and isinstance(data, dict):
        artifacts = data.get("artifacts")
    if artifacts is None and isinstance(data, list):
        artifacts = data
    if not isinstance(artifacts, list):
        raise RegistryError("registry response does not contain an artifacts list")
    nested_revision = ""
    if isinstance(data, dict):
        nested_revision = data.get("catalog_revision", data.get("revision", ""))
    revision = payload.get("catalog_revision", payload.get("revision", nested_revision))
    return artifacts, str(revision or "")


def _validate_file_urls(artifact: ModelArtifact, endpoint: str) -> None:
    for artifact_file in artifact.files:
        parsed = urlparse(artifact_file.url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise RegistryError(
                "artifact file URL must be an absolute HTTP(S) URL: "
                f"{artifact_file.url!r} (registry: {endpoint})"
            )


def _is_not_found(error: RegistryError) -> bool:
    message = str(error).lower()
    return "404" in message or "not found" in message


def _require_object(value: Any, description: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise RegistryError(f"{description} response must be an object")
    return value
