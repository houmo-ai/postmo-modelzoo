# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description:
#   Download the pre-compiled Qwen3.8 pipeline HMM model.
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

from utils.common import first_not_none, get_model_configs
from utils.download import hmatc_get_file

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def get_args() -> argparse.Namespace:
    """Parse command-line arguments for the HMM download."""
    parser = argparse.ArgumentParser(
        description="Download the pre-compiled Qwen3.8 pipeline HMM model."
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="path to config.yaml",
    )
    parser.add_argument(
        "--type",
        dest="file_type",
        type=str,
        default="hmm",
        choices=["hmm"],
        help="resource type (only hmm is supported)",
    )
    parser.add_argument(
        "--download_dir",
        dest="download_dir",
        type=str,
        default=".",
        help="where to save the downloaded model",
    )
    parser.add_argument(
        "--extract_dir",
        dest="extract_dir",
        type=str,
        default=None,
        help="where to extract the downloaded model",
    )
    parser.add_argument(
        "--source_type",
        dest="source_type",
        type=str,
        default="jfrog",
        choices=["jfrog", "modelscope"],
        help="download source",
    )
    parser.add_argument("--context_length", type=str, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--ndevice", type=int, default=None)
    parser.add_argument("--ncore", type=int, default=None)
    parser.add_argument("--prefill_length", type=int, default=None)
    parser.add_argument("--quant_type", type=str, default=None)
    parser.add_argument("--version", type=str, default="v1.5.0")
    return parser.parse_args()


def _find_model_config(model_name: str, model_size: str, model_configs: dict) -> dict:
    """Find a model entry when the config key differs from its output name."""
    model_config = model_configs.get(model_name, {}).get(model_size)
    if model_config is not None:
        return model_config
    for config in model_configs.values():
        candidate = config.get(model_size, {})
        if candidate.get("model_name") == model_name:
            return candidate
    raise ValueError(
        f"No model configuration found for model_name={model_name!r}, "
        f"model_size={model_size!r}"
    )


def main() -> None:
    args = get_args()
    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    model_name = default_model_name
    model_size = default_model_size
    model_config = _find_model_config(model_name, model_size, model_configs)

    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": args.version,
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_config.get("model_size", model_size),
            "ncore": first_not_none(args.ncore, model_config.get("ncore", 2)),
            "ndevice": first_not_none(args.ndevice, model_config.get("ndevice", 1)),
            "context_len": first_not_none(
                args.context_length, model_config.get("context_length", "256k")
            ),
            "prefill_len": first_not_none(
                args.prefill_length, model_config.get("prefill_length", 256)
            ),
            "batch": first_not_none(args.batch, model_config.get("batch", 1)),
            "quant_type": first_not_none(
                args.quant_type, model_config.get("quant_type", "wmix_amix")
            ),
        },
        "modelscope_repo": {
            "repo_ids": model_config.get("modelscope_repo", []),
        },
    }

    _, ret_dict = hmatc_get_file(
        model_cfgs,
        args.file_type,
        args.download_dir,
        args.extract_dir,
        args.source_type,
    )
    if not ret_dict.get("ret", False):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
