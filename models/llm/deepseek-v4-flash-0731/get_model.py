#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description: Download DeepSeek-V4 Flash checkpoints or compiled models.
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

"""Download DeepSeek-V4 Flash raw checkpoints or released HMM artifacts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml

from hmatc.utils.utils import first_not_none, get_houmo_version, hmatc_get_file

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_SPECS_PATH = MODEL_ROOT / "model_specs.yml"
HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
if HOUMO_TARGET != "xh2":
    raise RuntimeError(f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_specs",
        "--model-specs",
        default=str(DEFAULT_MODEL_SPECS_PATH),
    )
    parser.add_argument("--config", "--config-path", dest="config_path")
    parser.add_argument("--model_name", "--model-name", dest="model_name")
    parser.add_argument("--model_size", "--model-size", dest="model_size")
    parser.add_argument(
        "--type",
        dest="file_type",
        choices=("raw", "hmm"),
        default="raw",
    )
    parser.add_argument("--download_dir", "--download-dir")
    parser.add_argument("--extract_dir", "--extract-dir")
    parser.add_argument("--source_type", "--source-type", choices=("jfrog", "modelscope"))
    parser.add_argument("--context_length", type=int)
    parser.add_argument("--prefill_length", type=int)
    parser.add_argument("--ndevice", type=int)
    parser.add_argument("--ncore", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--quant_type")
    parser.add_argument("--force-download", action="store_true")
    return parser.parse_args(argv)


def load_spec(path, model_name=None, model_size=None, config_path=None):
    specs_path = Path(path).expanduser().resolve()
    with specs_path.open(encoding="utf-8") as stream:
        specs = yaml.safe_load(stream) or {}
    configs = specs.get("model_configs")
    if not isinstance(configs, dict) or not configs:
        raise ValueError("model_specs.model_configs must be a non-empty mapping")

    if config_path:
        requested = Path(config_path).expanduser().resolve()
        matches = []
        for name, sizes in configs.items():
            if not isinstance(sizes, dict):
                continue
            for size, spec in sizes.items():
                if not isinstance(spec, dict) or not spec.get("config_path"):
                    continue
                candidate = Path(spec["config_path"]).expanduser()
                if not candidate.is_absolute():
                    candidate = specs_path.parent / candidate
                if candidate.resolve() == requested:
                    matches.append((str(name), str(size)))
        if len(matches) != 1:
            raise ValueError(
                "config path must map to exactly one model specification: " f"{matches}"
            )
        selected_name, selected_size = matches[0]
        if model_name is not None and model_name != selected_name:
            raise ValueError("model_name conflicts with config_path binding")
        if model_size is not None and str(model_size) != selected_size:
            raise ValueError("model_size conflicts with config_path binding")
    else:
        selected_name = model_name or specs.get("default_model_name")
        selected_size = model_size or specs.get("default_model_size")

    sizes = configs.get(selected_name)
    spec = sizes.get(selected_size) if isinstance(sizes, dict) else None
    if not isinstance(spec, dict):
        raise ValueError(
            f"unsupported model specification: {selected_name}-{selected_size}"
        )
    if spec.get("model_name") != selected_name or str(spec.get("model_size")) != str(
        selected_size
    ):
        raise ValueError("model specification identity does not match its mapping keys")
    return specs_path, str(selected_name), str(selected_size), spec


def resolve_downloads(specs_path, spec, download_dir=None):
    entries = spec.get("modelscope_repo")
    if not isinstance(entries, list) or not entries:
        raise ValueError("modelscope_repo must be a non-empty list")
    root = Path(download_dir).expanduser().resolve() if download_dir else None
    result = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != {"repo_id", "local_dir"}:
            raise ValueError(
                f"modelscope_repo[{index}] must contain repo_id and local_dir"
            )
        configured = Path(entry["local_dir"]).expanduser()
        target = root / configured.name if root else specs_path.parent / configured
        result.append((str(entry["repo_id"]), target.resolve()))
    return result


def validate_snapshot(path):
    required = ("config.json", "tokenizer_config.json", "tokenizer.json")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"missing required files in {path}: {missing}")

    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise RuntimeError(f"missing weight index: {index_path}")
    with index_path.open(encoding="utf-8") as stream:
        weight_map = (json.load(stream) or {}).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError(f"invalid weight_map in {index_path}")
    missing_shards = sorted(
        name for name in set(weight_map.values()) if not (path / name).is_file()
    )
    if missing_shards:
        raise RuntimeError(f"missing weight shards in {path}: {missing_shards}")


def download_raw(downloads, force_download=False):
    if not force_download:
        try:
            for _, local_dir in downloads:
                validate_snapshot(local_dir)
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            print(f"Local DeepSeek resources are incomplete: {error}", flush=True)
        else:
            print("Reuse complete local DeepSeek resources.", flush=True)
            return

    from modelscope import snapshot_download

    for repo_id, local_dir in downloads:
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Download ModelScope repository: {repo_id} -> {local_dir}", flush=True)
        snapshot_download(repo_id, local_dir=str(local_dir))
        validate_snapshot(local_dir)


def format_context_length(value):
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return f"{value / 1024:g}k"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("context_length must be a positive integer or non-empty string")


def download_hmm(args, model_name, model_size, spec):
    if args.source_type not in {None, "jfrog"}:
        raise ValueError(
            "released DeepSeek HMM artifacts can only be downloaded from JFrog"
        )
    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": get_houmo_version(),
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_size,
            "ncore": first_not_none(args.ncore, spec.get("ncore"), 2),
            "ndevice": first_not_none(args.ndevice, spec.get("ndevice"), 4),
            "context_len": format_context_length(
                first_not_none(
                    args.context_length,
                    spec.get("context_length"),
                    "256k",
                )
            ),
            "prefill_len": first_not_none(
                args.prefill_length,
                spec.get("prefill_length"),
                256,
            ),
            "batch": first_not_none(args.batch, spec.get("batch"), 1),
            "quant_type": first_not_none(
                args.quant_type,
                spec.get("quant_type"),
            ),
        },
    }
    extract_dir = args.extract_dir or f"output/{HOUMO_TARGET}"
    _, result = hmatc_get_file(
        model_cfgs,
        "hmm",
        args.download_dir or "./models",
        extract_dir,
        "jfrog",
    )
    if not result.get("ret", False):
        raise RuntimeError(f"failed to download {model_name}-{model_size}: {result}")


def main(argv=None):
    args = parse_args(argv)
    specs_path, model_name, model_size, spec = load_spec(
        args.model_specs,
        args.model_name,
        args.model_size,
        args.config_path,
    )
    if args.file_type == "raw":
        if args.source_type not in {None, "modelscope"}:
            raise ValueError(
                "raw DeepSeek checkpoints can only be downloaded from ModelScope"
            )
        download_raw(
            resolve_downloads(specs_path, spec, args.download_dir),
            args.force_download,
        )
        print(f"DeepSeek resources are ready for {model_name}-{model_size}.")
    else:
        download_hmm(args, model_name, model_size, spec)


if __name__ == "__main__":
    main()
