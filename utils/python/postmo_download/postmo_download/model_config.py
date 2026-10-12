#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: model_config.py
# Description:
#   Read existing model example configuration without extending its schema.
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

"""Compatibility reader for existing model config files."""

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .artifact import QueryCriteria
from .common import parse_context_length


@dataclass(frozen=True)
class ModelScopeRepository:
    """One ModelScope repository and its configured local destination."""

    repo_id: str
    local_dir: Optional[Path] = None


@dataclass(frozen=True)
class ResolvedModelConfig:
    """Fields already present in a model example's configuration."""

    model_dir: Path
    config_path: Optional[Path]
    model_key: str
    model_name: str
    model_size: str
    modelscope_repos: List[ModelScopeRepository] = field(default_factory=list)
    quant_type: str = ""
    prefill_len: Optional[int] = None
    context_len: Optional[int] = None
    batch: Optional[int] = None
    device: Optional[int] = None
    core: Optional[int] = None
    hmm_suffix: str = ""
    hmm_repository_dir: str = ""

    def hmm_criteria(self, target: str, version: str) -> QueryCriteria:
        """Build an HMM query from existing config values."""
        return QueryCriteria(
            artifact_type="hmm",
            model_name=self.model_name,
            model_size=self.model_size,
            target=target,
            version=version,
            quant_type=self.quant_type,
            prefill_len=self.prefill_len,
            context_len=self.context_len,
            batch=self.batch,
            device=self.device,
            core=self.core,
            repository_dir=self.hmm_repository_dir,
        )


def resolve_model_config(
    model_dir: str,
    config_path: str = "",
    model_name: str = "",
    model_size: str = "",
    quant_type: str = "",
) -> ResolvedModelConfig:
    """Resolve one model specification without mutating its config file."""
    directory = Path(model_dir).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"model directory does not exist: {directory}")
    selected_config = discover_config(directory, config_path)
    config = _load_yaml(selected_config) if selected_config else {}

    default_name = str(config.get("default_model_name", "")).strip()
    default_size = str(config.get("default_model_size", "")).strip()
    resolved_name = model_name.strip() or default_name or directory.name
    resolved_size = model_size.strip() or default_size

    model_configs = config.get("model_configs", {}) or {}
    selected: Dict[str, Any] = {}
    if isinstance(model_configs, dict):
        named_configs = model_configs.get(resolved_name, {}) or {}
        if isinstance(named_configs, dict) and resolved_size:
            selected = named_configs.get(resolved_size, {}) or {}

    model_section = config.get("model", {}) or {}
    build_section = config.get("build", {}) or {}
    if not isinstance(selected, dict):
        raise ValueError(
            f"invalid model config for {resolved_name}/{resolved_size}: expected object"
        )
    if not isinstance(model_section, dict):
        model_section = {}
    if not isinstance(build_section, dict):
        build_section = {}

    resolved_name = str(selected.get("model_name", resolved_name)).strip()
    resolved_size = str(
        selected.get("model_size", model_section.get("model_size", resolved_size))
    ).strip()
    repos = _normalize_repositories(
        selected.get("modelscope_repo", model_section.get("modelscope_repo", [])),
        selected_config.parent if selected_config else directory,
    )

    return ResolvedModelConfig(
        model_dir=directory,
        config_path=selected_config,
        model_key=_model_key(directory),
        model_name=resolved_name,
        model_size=resolved_size,
        modelscope_repos=repos,
        quant_type=_normalize_quant_type(quant_type or selected.get("quant_type", "")),
        prefill_len=_optional_int(
            _first_not_none(
                selected.get("prefill_length"),
                selected.get("prefill_len"),
                build_section.get("prefill_chunk_length"),
            )
        ),
        context_len=_optional_context_length(
            _first_not_none(
                selected.get("context_length"),
                selected.get("context_len"),
                build_section.get("context_length"),
            )
        ),
        batch=_optional_int(selected.get("batch", build_section.get("batch"))),
        device=_optional_int(selected.get("ndevice", build_section.get("ndevice"))),
        core=_optional_int(selected.get("ncore", build_section.get("ncore"))),
        hmm_suffix=str(selected.get("hmm_suffix", "")).strip(" _"),
        hmm_repository_dir=_hmm_repository_dir(selected.get("hmm_path", "")),
    )


def list_model_specs(
    model_dir: str, config_path: str = ""
) -> List[tuple[str, str]]:
    """List logical model identities declared by one example configuration."""
    directory = Path(model_dir).expanduser().resolve()
    selected_config = discover_config(directory, config_path)
    if selected_config is None:
        return []
    config = _load_yaml(selected_config)
    model_configs = config.get("model_configs", {}) or {}
    if not isinstance(model_configs, dict):
        return []
    identities: List[tuple[str, str]] = []
    for name, sizes in model_configs.items():
        if not isinstance(sizes, dict):
            continue
        for size, spec in sizes.items():
            value = spec if isinstance(spec, dict) else {}
            resolved_name = str(value.get("model_name", name)).strip()
            resolved_size = str(value.get("model_size", size)).strip()
            if resolved_name and resolved_size:
                identities.append((resolved_name, resolved_size))
    return identities

def discover_config(model_dir: Path, config_path: str = "") -> Optional[Path]:
    """Find an existing model config using the documented precedence."""
    explicit = config_path.strip() or os.getenv("MODEL_CONFIG", "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_absolute():
            path = model_dir / path
        path = path.resolve()
        if not path.is_file():
            raise ValueError(f"model config does not exist: {path}")
        return path

    config_candidates = [
        path
        for path in (model_dir / "config.yaml", model_dir / "config.yml")
        if path.is_file()
    ]
    if len(config_candidates) > 1:
        raise ValueError(
            "multiple model configs found; select one with --config: "
            + ", ".join(str(path) for path in config_candidates)
        )
    if config_candidates:
        return config_candidates[0]

    specs_candidates = [
        path
        for path in (model_dir / "model_specs.yaml", model_dir / "model_specs.yml")
        if path.is_file()
    ]
    if len(specs_candidates) > 1:
        raise ValueError(
            "multiple model spec files found; select one with --config: "
            + ", ".join(str(path) for path in specs_candidates)
        )
    return specs_candidates[0] if specs_candidates else None


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream) or {}
    if not isinstance(value, dict):
        raise ValueError(f"model config must contain a YAML object: {path}")
    return value


def _model_key(model_dir: Path) -> str:
    parts = model_dir.parts
    if "models" in parts:
        index = len(parts) - 1 - list(reversed(parts)).index("models")
        relative = parts[index + 1 :]
        if relative:
            return "/".join(relative)
    return model_dir.name


def _normalize_repositories(
    value: Any, config_dir: Path
) -> List[ModelScopeRepository]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    elif value in (None, ""):
        return []
    else:
        raise ValueError("modelscope_repo must be a string or list")
    repositories: List[ModelScopeRepository] = []
    for item in values:
        local_dir = None
        if isinstance(item, dict):
            local_value = str(item.get("local_dir", "")).strip()
            if local_value:
                local_dir = Path(local_value).expanduser()
                if not local_dir.is_absolute():
                    local_dir = config_dir / local_dir
                local_dir = local_dir.resolve()
            item = item.get("repo_id", "")
        normalized = str(item).strip()
        if normalized:
            repositories.append(ModelScopeRepository(normalized, local_dir))
    return repositories


def _first_not_none(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _hmm_repository_dir(value: Any) -> str:
    path = str(value).strip().strip("/")
    parts = path.split("/")
    if len(parts) >= 4 and parts[0] == "models":
        return parts[-2]
    return ""


def _optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return int(value)


def _optional_context_length(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    return parse_context_length(value)


def _normalize_quant_type(value: Any) -> str:
    """Match the quantization identifier used by existing HMM package names."""
    if isinstance(value, str):
        return _normalize_quant_string(value)
    entries = _quant_type_entries(value)
    if not entries:
        return ""
    llm_values = [quant for label, quant in entries if label.lower() == "llm"]
    if llm_values:
        return _normalize_quant_string(llm_values[0])
    normalized = [_normalize_quant_string(quant) for _label, quant in entries]
    counts = Counter(item for item in normalized if item)
    if not counts:
        return ""
    highest = max(counts.values())
    winners = [item for item, count in counts.items() if count == highest]
    if len(winners) != 1:
        raise ValueError(
            "composite quant_type has no llm entry and no unique most common "
            "quantization; specify --quant-type explicitly"
        )
    return winners[0]


def _quant_type_entries(value: Any) -> List[tuple[str, str]]:
    if isinstance(value, dict):
        return [(str(key), str(item)) for key, item in value.items()]
    if isinstance(value, list):
        entries: List[tuple[str, str]] = []
        for item in value:
            entries.extend(_quant_type_entries(item))
        return entries
    return []


def _normalize_quant_string(value: str) -> str:
    quant_type = value.strip()
    match = re.match(r"^(w\d+(?:w\d+)*a\d+(?:a\d+)*)", quant_type)
    return match.group(1) if match else quant_type
