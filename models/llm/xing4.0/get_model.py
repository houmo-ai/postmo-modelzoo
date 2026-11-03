#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description:
#   Download Xing4.0 raw checkpoints and released XH2 inference artifacts.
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

"""Download Xing4.0 raw checkpoints or released XH2 inference artifacts."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from utils.common import first_not_none, get_houmo_version, get_model_configs
from utils.download import hmatc_get_file

MODEL_ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_path", dest="config_path", default=str(MODEL_ROOT / "config.yaml"))
    parser.add_argument("--model_name")
    parser.add_argument("--model_size")
    parser.add_argument("--type", dest="file_type", choices=("raw", "hmm"), default="hmm")
    parser.add_argument("--download_dir", default=".", help="raw snapshot parent or downloaded archive directory")
    parser.add_argument("--extract_dir", help="HMM extraction directory; defaults to output/xh2")
    parser.add_argument("--source_type", choices=("jfrog", "modelscope"))
    parser.add_argument("--repo_id", help="ModelScope repository ID for raw weights")
    parser.add_argument("--context_length", help="released context label, for example 32k")
    parser.add_argument("--prefill_length", type=int)
    parser.add_argument("--ndevice", type=int)
    parser.add_argument("--ncore", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--quant_type")
    parser.add_argument("--version", help="released model version; defaults to the current Houmo version")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    target = os.getenv("HOUMO_TARGET", "xh2")
    if target != "xh2":
        raise ValueError(f"Unsupported HOUMO_TARGET: {target}")
    default_size, default_name, model_configs = get_model_configs(args.config_path)
    name = first_not_none(args.model_name, default_name)
    size = first_not_none(args.model_size, default_size)
    spec = model_configs.get(name, {}).get(size)
    if not isinstance(spec, dict):
        raise ValueError(f"Unsupported model: {name}-{size}")

    # Use the shared downloader for both raw snapshots and published artifacts.
    # Keep raw repositories out of HMM-only downloads to avoid fetching HF files.
    repos = [args.repo_id] if args.repo_id else spec.get("modelscope_repo", [])
    if args.file_type == "raw" and len(repos) != 1:
        raise ValueError("Configure one modelscope_repo or specify --repo_id for raw weights")
    source_type = args.source_type or ("modelscope" if args.file_type == "raw" else "jfrog")
    if args.file_type == "raw" and source_type != "modelscope":
        raise ValueError("Raw checkpoints require --source_type modelscope")

    model_cfgs = {
        "target": target,
        "version": args.version or get_houmo_version(),
        "model_type": "llm",
        "model_name": name,
        "model_info": {
            "model_size": size,
            "ncore": first_not_none(args.ncore, spec.get("ncore"), 2),
            "ndevice": first_not_none(args.ndevice, spec.get("ndevice"), 1),
            "context_len": first_not_none(args.context_length, spec.get("context_length")),
            "prefill_len": first_not_none(args.prefill_length, spec.get("prefill_length"), 256),
            "batch": first_not_none(args.batch, spec.get("batch"), 1),
            "quant_type": first_not_none(args.quant_type, spec.get("quant_type"), "w4a8"),
        },
        "modelscope_repo": {
            "repo_ids": repos if args.file_type == "raw" else [],
            "local_dirs": [str(Path(args.download_dir).expanduser() / "Xing4.0-29B-A4B")]
            if args.file_type == "raw" else [],
        },
    }
    extract_dir = args.extract_dir
    if args.file_type == "hmm" and extract_dir is None:
        extract_dir = spec.get("output_dir", "output/xh2")
    _, result = hmatc_get_file(
        model_cfgs, args.file_type, args.download_dir, extract_dir, source_type,
    )
    if not result.get("ret", False):
        raise RuntimeError(f"Failed to download {name}-{size}: {result}")


if __name__ == "__main__":
    main()
