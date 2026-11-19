# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   Qwen3.8-Flash-Next quantization, HMONNX export, and Golden generation entry point.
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

"""Run Qwen3.8-Flash-Next Merak quantization, Visual/Prefill/Decode export and Golden."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from pathlib import Path

import yaml

MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"


def find_configs_merak_dir() -> Path:
    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Python package xhmodel_merak not found; install xh2modelzoo first")
    return Path(next(iter(spec.submodule_search_locations))).parent / "configs_merak"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_path", dest="config_path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_size", default=None)
    parser.add_argument("--model_dir", type=Path, default=None, help="raw or existing quantized HF checkpoint")
    parser.add_argument("--quant_config_path", type=Path, default=None, help="explicit Merak workflow YAML")
    parser.add_argument("--work_dir", type=Path, default=Path("work_dirs"))
    parser.add_argument("--output_dir", type=Path, default=Path("output/xh2/hmquant"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--context_length", default=None, help="export context capacity, e.g. 256k")
    parser.add_argument("--prefill_length", type=int, default=None)
    parser.add_argument("--export-from-quanted-model", action="store_true", help="skip quantization and export model_dir")
    parser.add_argument("--quant-only", action="store_true", help="quantize without exporting")
    parser.add_argument("--dump-golden", action="store_true")
    parser.add_argument("--golden-prompt", default="你好，请简要介绍一下自己。")
    parser.add_argument("--golden-image", type=Path, default=None, help="image used for Visual Golden")
    parser.add_argument("--overwrite", action="store_true", help="replace existing export/output directories")
    args = parser.parse_args(argv)
    args.config_path = args.config_path.expanduser().resolve()
    config = yaml.safe_load(args.config_path.read_text(encoding="utf-8"))
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    model_config = config["model_configs"][args.model_name][args.model_size]
    args.model_dir = (args.model_dir or Path(model_config["modelscope_repo"][0].rsplit("/", 1)[-1])).expanduser().resolve()
    args.quant_config_path = (args.quant_config_path or find_configs_merak_dir() / model_config["workflow_config"]).expanduser().resolve()
    if not args.quant_config_path.is_file():
        raise FileNotFoundError(args.quant_config_path)
    from hmatc.utils.utils import parse_context_length
    args.context_length = parse_context_length(args.context_length or model_config["context_length"])
    args.prefill_length = args.prefill_length if args.prefill_length is not None else int(model_config["prefill_length"])
    if not 0 < args.prefill_length <= args.context_length:
        parser.error("require 0 < prefill_length <= context_length")
    if args.quant_only and (args.export_from_quanted_model or args.dump_golden):
        parser.error("--quant-only cannot be combined with export-from-quanted-model or dump-golden")
    args.work_dir = args.work_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().absolute()
    args.quant_dir = args.work_dir / "qwen3_8_flash_next_quant"
    args.export_dir = args.work_dir / "qwen3_8_flash_next_export"
    # Do not erase a checkpoint or a published package through overlapping paths.
    destinations = [args.export_dir, args.output_dir]
    if not args.export_from_quanted_model:
        destinations.append(args.quant_dir)
    for destination in destinations:
        if args.model_dir.is_relative_to(destination.resolve()):
            parser.error(f"output path contains source checkpoint: {destination}")
    if args.export_dir.is_relative_to(args.output_dir.resolve()) or args.output_dir.resolve().is_relative_to(args.export_dir):
        parser.error("output_dir and the temporary export directory must be separate")
    for destination in (args.export_dir, args.output_dir.resolve()):
        if args.quant_dir.is_relative_to(destination) or destination.is_relative_to(args.quant_dir):
            parser.error("export/output directories must not overlap the quantized checkpoint directory")
    if args.golden_image is not None:
        args.golden_image = args.golden_image.expanduser().resolve()
        if not args.golden_image.is_file():
            raise FileNotFoundError(args.golden_image)
    return args


def _check_destination(path: Path, overwrite: bool) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to replace a symlink: {path}; choose a new output path")
    if path.exists() and not path.is_dir():
        raise ValueError(f"Expected directory: {path}")
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(f"Directory is not empty: {path}; use --overwrite or a new output path")


def _export_root(export_dir: Path) -> Path:
    candidates = [export_dir] if (export_dir / "golden_meta_info.json").is_file() else []
    candidates.extend(p.parent for p in export_dir.glob("hmquant*/golden_meta_info.json"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one HMONNX export under {export_dir}, found {candidates}")
    return candidates[0]


def _move_hmquant_to_output(export_dir: Path, target: Path, overwrite: bool) -> None:
    source = _export_root(export_dir)
    _check_destination(target, overwrite)
    if source.resolve() == target.resolve() or target.resolve().is_relative_to(source.resolve()):
        raise ValueError("output_dir must be outside the generated HMONNX package")
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    print(f"hmquant contents moved to: {target}", flush=True)


def main(argv=None) -> None:
    args = parse_args(argv)
    if not args.model_dir.is_dir():
        raise FileNotFoundError(args.model_dir)
    if not args.quant_only:
        _check_destination(args.export_dir, args.overwrite)
        _check_destination(args.output_dir, args.overwrite)
    from xhmodel_merak.xh_llm.workflows import AutoLLMWorkflow
    workflow = AutoLLMWorkflow.from_config(model_dir=str(args.model_dir), config_path=str(args.quant_config_path))
    quant_kwargs = {"config_overrides": {"quant": None}} if args.export_from_quanted_model else {}
    quantized = workflow.quant(output_dir=str(args.quant_dir), device=args.device, **quant_kwargs)
    print(f"quant_result: {quantized}", flush=True)
    if args.quant_only:
        return
    if args.export_dir.exists():
        shutil.rmtree(args.export_dir)
    export_overrides = {
        "export.model.context_max_length": args.context_length,
        "export.model.prefill_chunk_length": args.prefill_length,
        "export.model.visual_config.enable": True,
    }
    exported = workflow.export(quant_result=quantized, output_dir=str(args.export_dir),
                               device=args.device, config_overrides=export_overrides)
    print(f"export_result: {exported}", flush=True)
    if args.dump_golden:
        messages = {"text": args.golden_prompt}
        if args.golden_image is not None:
            messages["image"] = str(args.golden_image)
        golden = workflow.dump_golden(export_result=exported, device=args.device, input_messages=messages)
        print(f"Golden generated for: {golden}", flush=True)
    _move_hmquant_to_output(Path(exported.work_dir), args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
