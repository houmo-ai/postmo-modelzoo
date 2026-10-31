#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

"""Download Ornith raw checkpoints or released HMM artifacts."""

import argparse
import os
from pathlib import Path

import yaml

from utils.common import first_not_none
from utils.download import hmatc_get_file

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_SPECS_PATH = MODEL_ROOT / "model_specs.yml"
HOUMO_TARGET = os.getenv("HOUMO_TARGET")
if HOUMO_TARGET != "xh2":
    raise RuntimeError(f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Ornith 1.0 resources.")
    parser.add_argument(
        "--model_specs", "--model-specs", default=str(DEFAULT_MODEL_SPECS_PATH)
    )
    parser.add_argument(
        "--config", "--config_path", "--config-path", dest="config_path", default=None
    )
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_size", default=None)
    parser.add_argument(
        "--type", dest="file_type", choices=["raw", "hmm"], default="hmm"
    )
    parser.add_argument("--download_dir", default="./models")
    parser.add_argument("--extract_dir", default=None)
    parser.add_argument("--source_type", choices=["jfrog", "modelscope"], default=None)
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--prefill_length", type=int, default=None)
    parser.add_argument("--ndevice", type=int, default=None)
    parser.add_argument("--ncore", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--quant_type", default=None)
    parser.add_argument("--version", default="v1.6.0")
    return parser.parse_args(argv)


def _load_model_spec(
    path: str,
    model_name: str | None,
    model_size: str | None,
    config_path: str | None = None,
) -> tuple[str, str, dict]:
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
                f"model_name {model_name!r} conflicts with config_path binding {bound_name!r}"
            )
        if model_size is not None and str(model_size) != bound_size:
            raise ValueError(
                f"model_size {model_size!r} conflicts with config_path binding {bound_size!r}"
            )
        selected_name, selected_size = bound_name, bound_size
    else:
        selected_name = model_name or specs.get("default_model_name")
        if selected_name is None and len(model_configs) == 1:
            selected_name = next(iter(model_configs))
        selected_size = model_size or specs.get("default_model_size")

    size_configs = model_configs.get(selected_name)
    if not isinstance(size_configs, dict) or not size_configs:
        raise ValueError(f"unsupported model name: {selected_name!r}")
    if selected_size is None and len(size_configs) == 1:
        selected_size = next(iter(size_configs))
    model_spec = size_configs.get(selected_size)
    if not isinstance(model_spec, dict):
        raise ValueError(
            f"unsupported model specification: {selected_name}-{selected_size}"
        )
    return str(selected_name), str(selected_size), model_spec


def _format_context_length(value: int | str) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return f"{value / 1024:g}k"
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("context_length must be a positive integer or non-empty string")


def main(argv=None) -> None:
    args = parse_args(argv)
    model_name, model_size, model_spec = _load_model_spec(
        args.model_specs, args.model_name, args.model_size, args.config_path
    )
    declared_name = model_spec.get("model_name", model_name)
    declared_size = model_spec.get("model_size", model_size)
    if declared_name != model_name or str(declared_size) != model_size:
        raise ValueError(
            "model_specs entry identity does not match its model_name/model_size keys"
        )

    context_length = first_not_none(
        args.context_length, model_spec.get("context_length"), "2k"
    )
    prefill_length = first_not_none(
        args.prefill_length, model_spec.get("prefill_length"), 256
    )
    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": args.version,
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_size,
            "ncore": first_not_none(args.ncore, model_spec.get("ncore"), 2),
            "ndevice": first_not_none(args.ndevice, model_spec.get("ndevice"), 1),
            "context_len": _format_context_length(context_length),
            "prefill_len": prefill_length,
            "batch": first_not_none(args.batch, model_spec.get("batch"), 1),
            "quant_type": first_not_none(args.quant_type, model_spec.get("quant_type")),
        },
    }

    if args.file_type == "raw":
        if args.source_type not in {None, "modelscope"}:
            raise ValueError(
                "raw Ornith checkpoints can only be downloaded from ModelScope"
            )
        source_type = "modelscope"
        repo_ids = model_spec.get("modelscope_repo")
        if (
            not isinstance(repo_ids, list)
            or not repo_ids
            or any(
                not isinstance(repo_id, str) or not repo_id.strip()
                for repo_id in repo_ids
            )
        ):
            raise ValueError(
                "modelscope_repo must be a non-empty list of repository IDs"
            )
        model_cfgs["modelscope_repo"] = {
            "repo_ids": [repo_id.strip() for repo_id in repo_ids],
        }
    else:
        if args.source_type not in {None, "jfrog"}:
            raise ValueError(
                "released Ornith HMM artifacts can only be downloaded from JFrog"
            )
        source_type = "jfrog"

    _, result = hmatc_get_file(
        model_cfgs,
        args.file_type,
        args.download_dir,
        args.extract_dir,
        source_type,
    )
    if not result.get("ret", False):
        raise RuntimeError(f"failed to download {model_name}-{model_size}: {result}")


if __name__ == "__main__":
    main()
