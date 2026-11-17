# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description:
#   Download MiniMax-H3 model assets and checkpoints according to model_specs.yml.
#   Resolves the selected model size and retrieves files for HMM, quantization,
#   compilation, or inference workflows. The main model tree is fetched from the
#   MiniMax/MiniMax-H3 repo and the turbo checkpoints from lightx2v/Minimax-h3-Turbo.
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
#
# Sol-H3 licensing:
# This file's Apache-2.0 license covers the HOUMO integration code only.
# Model weights and separately downloaded author sources retain their own terms.
# See models/media_gen/minimax-h3/README.MD, repository-root NOTICE and
# THIRD_PARTY_NOTICES, under "MiniMax Sol-H3", for sources and conditions.
#
# Weight terms: MiniMax-H3 / Turbo / FastH3 LoRA: MiniMax H3 Community License;
# LTX-2.5: LTX-2.x Community License; LBH H3 upscaler: Apache-2.0.
# The H3-to-LTX adapter model card does not assign a separate weight license.

import os
import argparse
from contextlib import chdir, nullcontext
from pathlib import Path

import yaml

from utils.common import first_not_none, get_houmo_version, get_model_configs
from utils.download import hmatc_get_file

from prepare_quant_inputs import (
    prepare_quant_inputs,
    quant_assets_dir,
    stage_quant_assets,
)

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"
DEFAULT_MODEL_SPECS_PATH = os.path.join(os.path.dirname(__file__), "model_specs.yml")
HMM_DEMO_ASSETS_PATH = "models/dataset/sol-h3-hmm-demo-assets-20261116.zip"


def get_args(argv=None) -> argparse.Namespace:
    """Parse commandline."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_specs",
        "--model-specs",
        dest="model_specs",
        type=str,
        default=DEFAULT_MODEL_SPECS_PATH,
        help="path to model_specs.yml",
    )
    parser.add_argument(
        "-c",
        "--config",
        "--config_path",
        "--config-path",
        dest="config_path",
        default=None,
        help="HMATC YAML path registered in model_specs.yml",
    )
    parser.add_argument(
        "--type",
        dest="file_type",
        type=str,
        default="hmm",
        choices=["raw", "hmm"],
        help="which resource to get, choice in [raw, hmm]",
    )
    parser.add_argument(
        "--download_dir",
        dest="download_dir",
        type=str,
        default=".",
        help="override repository destinations from model_specs.yml",
    )
    parser.add_argument(
        "--extract_dir",
        dest="extract_dir",
        type=str,
        default=None,
        help="HMM extraction directory, or prepared quantization input directory for raw files",
    )
    parser.add_argument(
        "--source_type",
        dest="source_type",
        type=str,
        default="jfrog",
        choices=["jfrog", "modelscope"],
        help="download the model from which source",
    )
    parser.add_argument(
        "--model_name",
        dest="model_name",
        type=str,
        default=None,
        help="model name",
    )
    parser.add_argument(
        "--model_size",
        dest="model_size",
        type=str,
        default=None,
        help="model size",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        default=None,
        help="device number",
    )
    parser.add_argument(
        "--ncore",
        dest="ncore",
        type=int,
        default=None,
        help="number of cores",
    )
    parser.add_argument(
        "--quant_type",
        dest="quant_type",
        type=str,
        default=None,
        help="quantization type",
    )
    args = parser.parse_args(argv)
    return args


def _load_model_spec(path, model_name=None, model_size=None, config_path=None):
    """Select the model and the variant bound to its HMATC config."""
    specs_path = Path(path).expanduser().resolve()
    default_size, default_name, model_configs = get_model_configs(str(specs_path))
    name = first_not_none(model_name, default_name)
    size = first_not_none(model_size, default_size)
    base = model_configs[name][size]
    variants = base.get("variants", {"default": {}})
    if config_path is None:
        variant = variants[base.get("default_variant", "default")]
    else:
        requested = Path(config_path).expanduser().resolve()
        for variant in variants.values():
            variant_path = variant.get("config_path", base.get("config_path", ""))
            if (
                specs_path.parent / Path(variant_path).expanduser()
            ).resolve() == requested:
                break
        else:
            raise ValueError(
                f"config path is not registered for {name}-{size}: {requested}"
            )
    return specs_path, name, size, {**base, **variant}


def modelscope_repositories(model_config, specs_path, download_dir):
    """Map the six repositories to configured or overridden local directories."""
    entries = model_config["modelscope_repo"]
    local_dirs = []
    for entry in entries:
        configured = Path(entry["local_dir"]).expanduser()
        destination = (
            Path(download_dir).expanduser() / configured.name
            if download_dir is not None
            else specs_path.parent / configured
        )
        local_dirs.append(str(destination.resolve()))
    return {
        "repo_ids": [entry["repo_id"] for entry in entries],
        "local_dirs": local_dirs,
    }


def main(argv=None):
    args = get_args(argv)
    specs_path, model_name, model_size, model_config = _load_model_spec(
        args.model_specs, args.model_name, args.model_size, args.config_path
    )

    ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    ncore = first_not_none(args.ncore, model_config.get("ncore", 2))
    quant_type = first_not_none(args.quant_type, model_config.get("quant_type", "w8a8"))
    hmm_suffix = model_config.get("hmm_suffix", "")

    model_cfgs = {
        "target": HOUMO_TARGET,
        "version": model_config.get("version") or get_houmo_version(),
        "model_type": "llm",
        "model_name": model_name,
        "raw_files": {
            "raw_path": "models/raw/other/sol-h3-hmquant-assets-20261116.zip",
        },
        "model_info": {
            "model_size": model_size,
            "ncore": ncore,
            "ndevice": ndevice,
            "batch": 1,
            "quant_type": quant_type,
            "hmm_suffix": hmm_suffix,
        },
    }

    if args.file_type == "raw":
        model_cfgs["modelscope_repo"] = modelscope_repositories(
            model_config, specs_path, args.download_dir
        )
    else:
        model_cfgs["default_files"] = [HMM_DEMO_ASSETS_PATH]

    config_path = (
        Path(args.config_path).expanduser().resolve()
        if args.config_path is not None
        else specs_path.parent / model_config["config_path"]
    )
    config = yaml.safe_load(config_path.read_text())
    extract_dir = args.extract_dir
    if extract_dir is None:
        if args.file_type == "raw":
            extract_dir = str(
                (
                    specs_path.parent / Path(config["model"]["model_dir"]).expanduser()
                ).resolve()
            )
        else:
            extract_dir = str(
                specs_path.parent / Path(config["save_dir"]).expanduser() / HOUMO_TARGET
            )

    # Raw archives include importable author code. Extract them beside the
    # model inventory so Python bytecode cannot change its source fingerprint.
    assets_dir = quant_assets_dir(extract_dir) if args.file_type == "raw" else None
    download_dir = args.download_dir
    download_context = nullcontext()
    if args.file_type == "hmm":
        # default_files extracts into cwd. Preserve caller-relative destinations
        # before switching to the example where assets/ belongs beside prompts.
        download_dir = os.path.abspath(download_dir) if download_dir else ""
        extract_dir = os.path.abspath(extract_dir)
        download_context = chdir(Path(__file__).resolve().parent)
    with download_context:
        _, ret_dict = hmatc_get_file(
            model_cfgs,
            args.file_type,
            download_dir,
            str(assets_dir) if assets_dir is not None else extract_dir,
            args.source_type,
        )
    if ret_dict.get("ret", False) is False:
        raise SystemExit(1)

    if args.file_type == "raw":
        supplement = model_config.get("calibration_assets")
        stage_quant_assets(
            extract_dir,
            assets_dir,
            calibration_assets=assets_dir / supplement if supplement else None,
        )
        downloads = model_cfgs["modelscope_repo"]
        prepare_quant_inputs(
            config_path,
            dict(zip(downloads["repo_ids"], downloads["local_dirs"], strict=True)),
            base_dir=specs_path.parent,
            model_dir=Path(extract_dir).expanduser().resolve(),
            assets_dir=assets_dir,
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise SystemExit(str(error)) from error
