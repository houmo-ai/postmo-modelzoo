# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description:
#   Download WeMM-Embedding raw checkpoints or precompiled HMM model assets
#   according to config.yaml.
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

import argparse
import os
from pathlib import Path

from utils.common import first_not_none, get_houmo_version, get_model_configs
from utils.download import hmatc_get_file

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

HOUMO_CORE_NUM = int(os.getenv("HOUMO_CORE_NUM", 2))
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.yaml"


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Download WeMM-Embedding model assets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # fmt: off
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--type", dest="file_type", choices=("raw", "hmm"), default="hmm", help="resource type to download")
    parser.add_argument("--download_dir", default=".", help="directory used to save downloaded files")
    parser.add_argument("--extract_dir", default=None, help="directory used to extract downloaded files")
    parser.add_argument("--source_type", choices=("jfrog", "modelscope"), default="jfrog", help="download source")
    parser.add_argument("--model_name", default=None, help="model name")
    parser.add_argument("--model_size", default=None, help="model size")
    parser.add_argument("--context_length", default=None, help="context length")
    parser.add_argument("--prefill_length", type=int, default=None, help="prefill chunk length")
    parser.add_argument("--batch", type=int, default=None, help="batch size")
    parser.add_argument("--ndevice", type=int, default=None, help="device number")
    parser.add_argument("--ncore", type=int, default=None, help="number of cores")
    parser.add_argument("--quant_type", default=None, help="quantization type")
    # fmt: on
    return parser.parse_args()


def main() -> None:
    args = get_args()
    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    model_name = first_not_none(args.model_name, default_model_name)
    model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(model_name, {}).get(model_size, {})
    if not model_config:
        raise ValueError(
            f"No model configuration found for model_name={model_name!r}, "
            f"model_size={model_size!r} in {args.config_path}"
        )

    repositories = model_config.get("modelscope_repo", [])
    if args.file_type == "raw" and (
        not repositories
        or not all(isinstance(repo, str) and repo for repo in repositories)
    ):
        raise ValueError(
            f"model configuration for {model_name}-{model_size} must define "
            "a non-empty modelscope_repo list"
        )

    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": get_houmo_version(),
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_size,
            "ncore": first_not_none(
                args.ncore, model_config.get("ncore", HOUMO_CORE_NUM)
            ),
            "ndevice": first_not_none(args.ndevice, model_config.get("ndevice", 1)),
            "context_len": first_not_none(
                args.context_length, model_config.get("context_length", "256k")
            ),
            "prefill_len": first_not_none(
                args.prefill_length, model_config.get("prefill_length", 256)
            ),
            "batch": first_not_none(args.batch, model_config.get("batch", 1)),
            "quant_type": first_not_none(
                args.quant_type, model_config.get("quant_type", "w4a8")
            ),
        },
        "modelscope_repo": {"repo_ids": repositories},
    }
    if args.file_type == "hmm":
        del model_cfgs["modelscope_repo"]

    _, result = hmatc_get_file(
        model_cfgs,
        args.file_type,
        args.download_dir,
        args.extract_dir,
        args.source_type,
    )
    if result.get("ret", False) is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
