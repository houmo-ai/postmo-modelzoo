#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description:
#   Download Qwen3.8-Flash-Next raw checkpoint or released XH2 HMM artifacts.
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

"""Download Qwen3.8-Flash-Next raw weights or released XH2 HMM resources."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from utils.common import first_not_none, get_houmo_version, get_model_configs
from utils.download import hmatc_get_file

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = MODEL_ROOT / "config.yaml"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_path", dest="config_path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model_name")
    parser.add_argument("--model_size")
    parser.add_argument("--type", dest="file_type", choices=("raw", "hmm"), default="hmm")
    parser.add_argument("--download_dir", default=".", help="download directory")
    parser.add_argument("--raw-model-dir", "--raw_model_dir", dest="raw_model_dir",
                        help="exact destination directory for the raw HF checkpoint")
    parser.add_argument("--extract_dir", help="HMM extraction directory; defaults to output/xh2")
    parser.add_argument("--source_type", choices=("jfrog", "modelscope"))
    parser.add_argument("--repo_id", help="ModelScope repository ID for raw weights")
    parser.add_argument("--context_length")
    parser.add_argument("--prefill_length", type=int)
    parser.add_argument("--ndevice", type=int)
    parser.add_argument("--ncore", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--quant_type")
    parser.add_argument("--version", help="released artifact version; defaults to config/Houmo version")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    target = os.getenv("HOUMO_TARGET", "xh2")
    if target != "xh2":
        raise ValueError(f"Unsupported HOUMO_TARGET: {target}")

    default_size, default_name, model_configs = get_model_configs(str(args.config_path))
    model_name = first_not_none(args.model_name, default_name)
    model_size = first_not_none(args.model_size, default_size)
    spec = model_configs.get(model_name, {}).get(model_size)
    if not isinstance(spec, dict):
        raise ValueError(f"Unsupported model: {model_name}-{model_size}")

    repos = [args.repo_id] if args.repo_id else spec.get("modelscope_repo", [])
    if args.file_type == "raw" and len(repos) != 1:
        raise ValueError("Configure exactly one modelscope_repo or specify --repo_id for raw weights")
    source_type = args.source_type or ("modelscope" if args.file_type == "raw" else "jfrog")
    if args.file_type == "raw" and source_type != "modelscope":
        raise ValueError("Raw checkpoints must be downloaded from ModelScope")

    version = first_not_none(args.version, spec.get("version"))
    if version is None:
        version = get_houmo_version()
    model_cfgs = {
        "target": target,
        "version": version,
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_size,
            "ncore": first_not_none(args.ncore, spec.get("ncore"), 2),
            "ndevice": first_not_none(args.ndevice, spec.get("ndevice"), 1),
            "context_len": first_not_none(args.context_length, spec.get("context_length")),
            "prefill_len": first_not_none(args.prefill_length, spec.get("prefill_length"), 256),
            "batch": first_not_none(args.batch, spec.get("batch"), 1),
            "quant_type": first_not_none(args.quant_type, spec.get("quant_type"), "w4a8"),
        },
        # The shared downloader fetches these repositories for --type raw.
        # Keep the list empty for --type hmm to avoid downloading the HF snapshot.
        "modelscope_repo": {
            "repo_ids": repos if args.file_type == "raw" else [],
            "local_dirs": [str(Path(args.raw_model_dir).expanduser() if args.raw_model_dir else
                              Path(args.download_dir).expanduser() / repos[0].rsplit("/", 1)[-1])]
            if args.file_type == "raw" else [],
        },
    }

    extract_dir = args.extract_dir
    if args.file_type == "hmm" and extract_dir is None:
        extract_dir = spec.get("output_dir", "output/xh2")
    _, result = hmatc_get_file(
        model_cfgs,
        args.file_type,
        args.download_dir,
        extract_dir,
        source_type,
    )
    if not result.get("ret", False):
        raise RuntimeError(f"Failed to download {model_name}-{model_size}: {result}")


if __name__ == "__main__":
    main()
