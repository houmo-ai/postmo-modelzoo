#!/usr/bin/env python3
# Copyright 2025 HOUMO AI
#
# File: get_model.py
# Description:
#   Download Gemma4 raw checkpoints or released HMM artifacts.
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

"""Download Gemma4 raw checkpoints or released HMM artifacts."""

import argparse
import json
import os
from pathlib import Path

import yaml

from utils.common import first_not_none, get_houmo_version
from utils.download import hmatc_get_file

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_SPECS_PATH = MODEL_ROOT / "model_specs.yml"
HOUMO_TARGET = os.getenv("HOUMO_TARGET")
if HOUMO_TARGET != "xh2":
    raise RuntimeError(f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Gemma4 resources.")
    parser.add_argument(
        "--model_specs", "--model-specs", default=str(DEFAULT_MODEL_SPECS_PATH)
    )
    parser.add_argument(
        "--config", "--config_path", "--config-path", dest="config_path", default=None
    )
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_size", default=None)
    parser.add_argument(
        "--type", dest="file_type", choices=("raw", "hmm"), default="hmm"
    )
    parser.add_argument("--download_dir", default=None)
    parser.add_argument("--extract_dir", default=None)
    parser.add_argument("--source_type", choices=("jfrog", "modelscope"), default=None)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--prefill_length", type=int, default=None)
    parser.add_argument("--ndevice", type=int, default=None)
    parser.add_argument("--ncore", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--quant_type", default=None)
    parser.add_argument("--version", default=None, help="model version")
    parser.add_argument(
        "--force_download",
        "--force-download",
        action="store_true",
        help="refresh ModelScope snapshots even when local resources are complete",
    )
    return parser.parse_args(argv)


def _load_model_spec(
    path: str,
    model_name: str | None,
    model_size: str | None,
    config_path: str | None = None,
) -> tuple[Path, str, str, dict]:
    specs_path = Path(path).expanduser().resolve()
    with specs_path.open(encoding="utf-8") as stream:
        specs = yaml.safe_load(stream) or {}
    if not isinstance(specs, dict):
        raise ValueError("model_specs must be a mapping")

    model_configs = specs.get("model_configs")
    if not isinstance(model_configs, dict) or not model_configs:
        raise ValueError("model_specs.model_configs must be a non-empty mapping")
    if config_path is not None:
        requested_path = Path(config_path).expanduser().resolve()
        matches = []
        for candidate_name, size_configs in model_configs.items():
            if not isinstance(size_configs, dict):
                continue
            for candidate_size, candidate_spec in size_configs.items():
                if not isinstance(candidate_spec, dict):
                    continue
                configured_path = candidate_spec.get("config_path")
                if not isinstance(configured_path, str) or not configured_path.strip():
                    continue
                configured_path = Path(configured_path).expanduser()
                if not configured_path.is_absolute():
                    configured_path = specs_path.parent / configured_path
                if configured_path.resolve() == requested_path:
                    matches.append((str(candidate_name), str(candidate_size)))
        if not matches:
            raise ValueError(
                f"config path is not registered in model_specs: {requested_path}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"config path must map to exactly one model specification: {matches}"
            )
        bound_name, bound_size = matches[0]
        if model_name is not None and model_name != bound_name:
            raise ValueError(
                f"model_name {model_name!r} conflicts with config_path binding "
                f"{bound_name!r}"
            )
        if model_size is not None and str(model_size) != bound_size:
            raise ValueError(
                f"model_size {model_size!r} conflicts with config_path binding "
                f"{bound_size!r}"
            )
        selected_name, selected_size = bound_name, bound_size
    else:
        selected_name = model_name or specs.get("default_model_name")
        selected_size = model_size or specs.get("default_model_size")
    size_configs = model_configs.get(selected_name)
    if not isinstance(size_configs, dict):
        raise ValueError(f"unsupported model name: {selected_name!r}")
    model_spec = size_configs.get(selected_size)
    if not isinstance(model_spec, dict):
        raise ValueError(
            f"unsupported model specification: {selected_name}-{selected_size}"
        )
    if model_spec.get("model_name", selected_name) != selected_name or str(
        model_spec.get("model_size", selected_size)
    ) != str(selected_size):
        raise ValueError("model_specs entry identity does not match its keys")
    return specs_path, str(selected_name), str(selected_size), model_spec


def _format_context_length(value: int | str) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return f"{value / 1024:g}k"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("context_length must be a positive integer or non-empty string")


def _resolve_downloads(
    specs_path: Path, model_spec: dict, download_dir: str | None
) -> list[tuple[str, Path]]:
    entries = model_spec.get("modelscope_repo")
    if not isinstance(entries, list) or not entries:
        raise ValueError("modelscope_repo must be a non-empty list")

    root = Path(download_dir).expanduser().resolve() if download_dir else None
    downloads = []
    for index, entry in enumerate(entries):
        field = f"modelscope_repo[{index}]"
        if not isinstance(entry, dict) or set(entry) != {"repo_id", "local_dir"}:
            raise ValueError(f"{field} must contain exactly repo_id and local_dir")
        repo_id = entry["repo_id"]
        local_dir = entry["local_dir"]
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ValueError(f"{field}.repo_id must be a non-empty string")
        if not isinstance(local_dir, str) or not local_dir.strip():
            raise ValueError(f"{field}.local_dir must be a non-empty path string")
        configured_path = Path(local_dir).expanduser()
        target = (
            root / configured_path.name if root else specs_path.parent / configured_path
        )
        downloads.append((repo_id.strip(), target.resolve()))

    if len({repo_id for repo_id, _ in downloads}) != len(downloads):
        raise ValueError("ModelScope repo_id values must be unique")
    if len({path for _, path in downloads}) != len(downloads):
        raise ValueError("ModelScope local_dir values must be unique")
    return downloads


def _validate_snapshot(path: Path, *, require_tokenizer: bool) -> None:
    config_path = path / "config.json"
    if not config_path.is_file():
        raise RuntimeError(f"missing config.json in {path}")

    index_path = path / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open(encoding="utf-8") as stream:
            index = json.load(stream)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"invalid weight_map in {index_path}")
        missing = sorted(
            name for name in set(weight_map.values()) if not (path / name).is_file()
        )
        if missing:
            raise RuntimeError(f"missing weight shards in {path}: {missing}")
    elif not any(path.glob("*.safetensors")) and not any(
        path.glob("pytorch_model*.bin")
    ):
        raise RuntimeError(f"no model weights found in {path}")

    if require_tokenizer:
        if not (path / "tokenizer_config.json").is_file():
            raise RuntimeError(f"missing tokenizer_config.json in {path}")
        if (
            not (path / "tokenizer.json").is_file()
            and not (path / "tokenizer.model").is_file()
        ):
            raise RuntimeError(f"no tokenizer data found in {path}")


def _download_raw(downloads: list[tuple[str, Path]], force_download: bool) -> None:
    if not force_download:
        try:
            for index, (_, local_dir) in enumerate(downloads):
                _validate_snapshot(local_dir, require_tokenizer=index == 0)
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            print(f"Local Gemma4 resources are incomplete: {error}", flush=True)
        else:
            print("Reuse complete local Gemma4 resources.", flush=True)
            return

    from modelscope import snapshot_download

    for index, (repo_id, local_dir) in enumerate(downloads):
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Download ModelScope repository: {repo_id} -> {local_dir}", flush=True)
        snapshot_download(repo_id, local_dir=str(local_dir))
        _validate_snapshot(local_dir, require_tokenizer=index == 0)


def _download_hmm(
    args: argparse.Namespace, model_name: str, model_size: str, spec: dict
) -> None:
    if args.source_type not in {None, "jfrog"}:
        raise ValueError(
            "released Gemma4 HMM artifacts can only be downloaded from JFrog"
        )
    context_length = first_not_none(
        args.context_length, spec.get("context_length"), "2k"
    )
    version = first_not_none(args.version, spec.get("version"))
    if version is None:
        version = get_houmo_version()
    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": version,
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_size,
            "ncore": first_not_none(args.ncore, spec.get("ncore"), 2),
            "ndevice": first_not_none(args.ndevice, spec.get("ndevice"), 1),
            "context_len": _format_context_length(context_length),
            "prefill_len": first_not_none(
                args.prefill_length, spec.get("prefill_length"), 256
            ),
            "batch": first_not_none(args.batch, spec.get("batch"), 1),
            "quant_type": first_not_none(args.quant_type, spec.get("quant_type")),
        },
    }
    extract_dir = args.extract_dir or f"output/{model_size}/{HOUMO_TARGET}"
    _, result = hmatc_get_file(
        model_cfgs,
        "hmm",
        args.download_dir or "./models",
        extract_dir,
        "jfrog",
    )
    if not result.get("ret", False):
        raise RuntimeError(f"failed to download {model_name}-{model_size}: {result}")


def main(argv=None) -> None:
    args = parse_args(argv)
    specs_path, model_name, model_size, model_spec = _load_model_spec(
        args.model_specs, args.model_name, args.model_size, args.config_path
    )
    if args.file_type == "raw":
        if args.source_type not in {None, "modelscope"}:
            raise ValueError(
                "raw Gemma4 checkpoints can only be downloaded from ModelScope"
            )
        downloads = _resolve_downloads(specs_path, model_spec, args.download_dir)
        _download_raw(downloads, args.force_download)
        print(f"Gemma4 resources are ready for {model_name}-{model_size}.")
    else:
        _download_hmm(args, model_name, model_size, model_spec)


if __name__ == "__main__":
    main()
