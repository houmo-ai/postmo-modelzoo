# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   Qwen3-ASR and Qwen3-ForcedAligner Merak quantization workflow entry point.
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

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
from pathlib import Path

from hmatc.utils.monitor import ProcessMemoryMonitor
from hmatc.utils.utils import check_gpu, first_not_none, get_model_configs

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def get_default_model_dir(model_config: dict) -> str:
    repo_ids = model_config.get("modelscope_repo", [])
    if repo_ids:
        return repo_ids[0].rsplit("/", maxsplit=1)[-1]
    model_name = model_config.get("model_name", "qwen3-asr")
    model_size = model_config.get("model_size", "0.6b")
    return f"{model_name}-{model_size}"


def find_configs_merak_dir() -> str:
    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Python package xhmodel_merak not found")

    xhmodel_merak_dir = next(iter(spec.submodule_search_locations))
    configs_merak_dir = os.path.join(os.path.dirname(xhmodel_merak_dir), "configs_merak")
    if not os.path.isdir(configs_merak_dir):
        raise FileNotFoundError(
            f"configs_merak directory not found next to xhmodel_merak: {configs_merak_dir}"
        )
    return configs_merak_dir


def _remove_output_dir_if_needed(output_dir: str, force: bool) -> None:
    path = Path(output_dir)
    if force and path.exists():
        shutil.rmtree(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Run the Qwen3-ASR / Qwen3-ForcedAligner Merak workflow.",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="path to config.yaml",
    )
    parser.add_argument(
        "--model",
        "--model_dir",
        dest="model",
        type=str,
        default=None,
        help="HF model directory",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        choices=["qwen3-asr", "qwen3-forcealigner"],
        help="model name in config.yaml",
    )
    parser.add_argument(
        "--model_size",
        type=str,
        default=None,
        help="model size in config.yaml",
    )
    parser.add_argument(
        "--out-dir",
        "--output_dir",
        dest="out_dir",
        type=str,
        default=f"output/{HOUMO_TARGET}/hmquant",
        help="export output directory",
    )
    parser.add_argument(
        "--work_dir",
        type=str,
        default="./work_dirs",
        help="quant work directory",
    )
    parser.add_argument(
        "--quant_config_path",
        type=str,
        default=None,
        help="explicit workflow YAML path; overrides workflow_config from config.yaml",
    )
    parser.add_argument("--device", default="cuda", help="device for quant/export/golden")
    parser.add_argument("--debug", action="store_true", help="pass debug=True to the workflow")
    parser.add_argument(
        "--quant-type",
        dest="quant_type",
        default=None,
        help="quant type, default is w8a8_sefp",
    )
    parser.add_argument(
        "--gen_golden",
        "--dump-golden",
        dest="gen_golden",
        action="store_true",
        help="dump golden data after export",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.py",
        help="unused legacy argument kept for CLI compatibility",
    )
    parser.add_argument(
        "--max_audio_length",
        type=int,
        default=None,
        help="override encoder max_audio_length",
    )
    parser.add_argument(
        "--prefix_token_budget",
        type=int,
        default=None,
        help="override ASR prefill_decode.prefix_token_budget",
    )
    parser.add_argument(
        "--sequence_length",
        type=int,
        default=None,
        help="override ForcedAligner prefill.sequence_length",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="remove existing export output directory before running",
    )
    return parser.parse_args()


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    args.model_name = first_not_none(args.model_name, default_model_name)
    if args.model_size is None:
        if args.model_name == default_model_name:
            args.model_size = default_model_size
        else:
            args.model_size = next(
                iter(model_configs.get(args.model_name, {})), default_model_size
            )
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    if not model_config:
        raise ValueError(
            f"Unsupported model combination '{args.model_name}-{args.model_size}'"
        )
    args.model = os.path.abspath(
        first_not_none(args.model, get_default_model_dir(model_config))
    )
    args.quant_type = first_not_none(
        args.quant_type, model_config.get("quant_type", "w8a8_sefp")
    )
    args.max_audio_length = first_not_none(
        args.max_audio_length, model_config.get("max_audio_length")
    )
    if args.quant_config_path is None:
        workflow_config = model_config.get("workflow_config", "")
        args.quant_config_path = os.path.join(find_configs_merak_dir(), workflow_config)
    if not os.path.isfile(args.quant_config_path):
        raise FileNotFoundError(f"Workflow config not found: {args.quant_config_path}")
    return args


def _build_config_overrides(args: argparse.Namespace) -> dict:
    overrides: dict = {}
    if args.max_audio_length is not None:
        overrides["export.audio.max_audio_length"] = args.max_audio_length
    if args.quant_type is not None:
        if args.model_name == "qwen3-forcealigner":
            overrides["export.audio.quant_type"] = args.quant_type
            overrides["export.prefill.quant_type"] = args.quant_type
        else:
            overrides["export.components.encoder.quant_type"] = args.quant_type
            overrides["export.components.prefill_decode.quant_type"] = args.quant_type
    if args.prefix_token_budget is not None:
        overrides["export.components.prefill_decode.prefix_token_budget"] = (
            args.prefix_token_budget
        )
    if args.sequence_length is not None:
        overrides["export.prefill.sequence_length"] = args.sequence_length
    return overrides


def main(args: argparse.Namespace) -> None:
    print(args)

    from xhmodel_merak.workflows import AutoWorkflow

    workflow = AutoWorkflow.from_config(
        model_dir=args.model,
        config_path=args.quant_config_path,
        debug=args.debug,
    )
    config_overrides = _build_config_overrides(args)
    quant_output_dir = os.path.join(args.work_dir, f"{args.model_name}_quant")
    quant_result = workflow.quant(
        output_dir=quant_output_dir,
        device=args.device,
        config_overrides=config_overrides,
    )
    print(f"quant_result: {quant_result}")

    _remove_output_dir_if_needed(args.out_dir, args.overwrite)
    export_result = workflow.export(
        quant_result=quant_result,
        output_dir=args.out_dir,
        device=args.device,
        config_overrides=config_overrides,
    )
    print(f"export_result: {export_result}")

    if args.gen_golden:
        golden_dir = workflow.dump_golden(
            export_result=export_result,
            device=args.device,
        )
        print(f"golden_dir: {golden_dir}")


if __name__ == "__main__":
    args = resolve_args(parse_args())
    assert check_gpu() is True, "Error: Not found GPU device."
    with ProcessMemoryMonitor(interval=2, quiet=True) as monitor:
        main(args)
    print(
        f"\n=== Quantization completed. Peak memory: {monitor.peak_memory_mb:.2f} MB ==="
    )
