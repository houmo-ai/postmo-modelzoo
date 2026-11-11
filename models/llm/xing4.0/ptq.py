# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   Xing4.0 quantization, HMONNX export, and Golden generation entry point.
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

"""Run the Xing4.0 Merak quantization and HMONNX export workflow."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
from pathlib import Path

import yaml


MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
DEFAULT_RAW_MODEL_DIR = Path("Xing4.0-29B-A4B")


def _workflow_config_path(config_path: Path, workflow_path: str) -> Path:
    path = Path(workflow_path).expanduser()
    if path.is_absolute():
        return path
    candidates = []
    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is not None and spec.submodule_search_locations:
        package_dir = Path(next(iter(spec.submodule_search_locations)))
        candidates.append(package_dir.parent / "configs_merak" / path)
    candidates.append(config_path.parent / path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"workflow config {workflow_path!r} was not found in {candidates}")


def parse_args() -> argparse.Namespace:
    invocation_dir = Path.cwd().resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", "--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model_name", default=None, help="model name in config.yaml")
    parser.add_argument("--model_size", default=None, help="model size in config.yaml")
    parser.add_argument("--model_dir", "--model-dir", type=Path, default=DEFAULT_RAW_MODEL_DIR, help="raw Xing HF model directory")
    parser.add_argument("--quant_config_path", type=Path, default=None, help="explicit Merak workflow YAML")
    parser.add_argument("--work_dir", "--work-dir", type=Path, default=invocation_dir / "work_dirs", help="work directory under the invocation directory")
    parser.add_argument("--output_dir", type=Path, default=Path("output/xh2/hmquant"), help="final HMONNX directory")
    parser.add_argument("--context_length", default=None, help="export context length; defaults to config.yaml")
    parser.add_argument("--prefill_length", type=int, default=None, help="export Prefill chunk length; defaults to config.yaml")
    parser.add_argument("--export-from-quanted-model", action="store_true", help="skip quantization; model_dir is an existing quantized HF model")
    parser.add_argument("--quant_dir", type=Path, default=None, help="quantized HF directory; defaults to work_dir/xing4_0_quant")
    parser.add_argument("--export_dir", type=Path, default=None, help="HMONNX directory; defaults to output_dir for golden-only, otherwise work_dir/xing4_0_export")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--offload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable GPTQModel disk offload during quantization (default: enabled; use --no-offload to disable)",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing export directory")
    parser.add_argument("--bits", type=int, default=None, help="override quant.bits in the workflow YAML")
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--quant-only", action="store_true", help="quantize and stop")
    phases.add_argument("--export-only", action="store_true", help="export an existing quantized HF directory")
    phases.add_argument("--golden-only", action="store_true", help="generate Golden from an existing export")
    parser.add_argument("--dump-golden", action="store_true", help="generate Prefill and Decode Golden after export")
    parser.add_argument("--golden-prompt", default="你好，请介绍一下你自己。")
    args = parser.parse_args()

    config_path = args.config_path.expanduser().resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    model_config = config.get("model_configs", {}).get(args.model_name, {}).get(args.model_size)
    if model_config is None:
        raise ValueError(f"unsupported model {args.model_name}-{args.model_size} in {config_path}")
    args.quant_config_path = (
        args.quant_config_path.expanduser().resolve()
        if args.quant_config_path is not None
        else _workflow_config_path(config_path, model_config["workflow_config"])
    )
    if not args.quant_config_path.is_file():
        raise FileNotFoundError(args.quant_config_path)
    args.model_dir = args.model_dir.expanduser().resolve()
    def invocation_path(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else invocation_dir / path

    args.work_dir = invocation_path(args.work_dir).absolute()
    if not args.work_dir.resolve().is_relative_to(invocation_dir):
        parser.error(f"--work_dir must stay under the invocation directory {invocation_dir}: {args.work_dir}")
    args.quant_dir = (args.quant_dir or args.work_dir / "xing4_0_quant").expanduser().resolve()
    default_export_dir = args.output_dir if args.golden_only else args.work_dir / "xing4_0_export"
    args.export_dir = (args.export_dir or default_export_dir).expanduser().absolute()
    from hmatc.utils.utils import parse_context_length

    context_length = args.context_length if args.context_length is not None else model_config.get("context_length", "8k")
    args.context_length = parse_context_length(context_length)
    args.prefill_length = args.prefill_length if args.prefill_length is not None else int(model_config.get("prefill_length", 256))
    if args.context_length <= 0 or args.prefill_length <= 0:
        parser.error("context_length and prefill_length must be positive")
    if args.prefill_length > args.context_length:
        parser.error("prefill_length must not exceed context_length")
    args.output_dir = args.output_dir.expanduser().absolute()
    # Check resolved destinations too: a work_dirs symlink must not redirect
    # writes into the Merak source checkout or an earlier exported model.
    writes_quant = not (args.export_only or args.export_from_quanted_model or args.golden_only)
    if writes_quant and not args.quant_dir.resolve().is_relative_to(args.work_dir.resolve()):
        parser.error(f"quantization output must be under --work_dir: {args.quant_dir}")
    if not args.quant_only and not args.golden_only:
        if not args.export_dir.resolve().is_relative_to(args.work_dir.resolve()):
            parser.error(f"export output must be under --work_dir: {args.export_dir}")
    if args.golden_only and not args.export_dir.resolve().is_relative_to(invocation_dir):
        parser.error(f"Golden must be written to a local export under {invocation_dir}: {args.export_dir}")
    if args.export_only and args.export_from_quanted_model:
        parser.error("use either --export-only --quant_dir or --export-from-quanted-model --model_dir")
    if args.quant_only and args.export_from_quanted_model:
        parser.error("--quant-only cannot skip quantization")
    if not args.quant_only and not args.golden_only:
        source = args.quant_dir if args.export_only else args.model_dir
        for destination in (args.export_dir, args.output_dir):
            if source.is_relative_to(destination.resolve()) or args.quant_dir.is_relative_to(destination.resolve()):
                parser.error(f"output path must not contain source or quantized model: {destination}")
        if args.export_dir.resolve().is_relative_to(args.output_dir.resolve()) or args.output_dir.resolve().is_relative_to(args.export_dir.resolve()):
            parser.error("--output_dir and --export_dir must be separate directories")
    if args.bits is not None and not 1 <= args.bits <= 16:
        raise ValueError("--bits must be between 1 and 16")
    if args.quant_only and args.dump_golden:
        parser.error("--dump-golden requires an HMONNX export")
    return args


def _export_result(export_dir: Path):
    from build import find_export
    from xhmodel_merak.xh_llm.workflows.base import BaseLLMWorkflow
    from xhmodel_merak.xh_llm.workflows.result import ExportResult

    if not export_dir.is_dir():
        raise FileNotFoundError(export_dir)
    root = find_export(export_dir)
    # Merak's legacy workflow consumes the container of a hmquant* package.
    # Resolve the CLI artifact directory first and verify the workflow selects
    # that exact metadata, rather than silently using a sibling export.
    result = ExportResult(work_dir=str(root.parent), config_file="")
    selected_meta = Path(BaseLLMWorkflow._find_golden_meta_file(result)).resolve()
    if selected_meta != (root / "golden_meta_info.json").resolve():
        raise ValueError(f"Golden workflow selected an unexpected export: {selected_meta}")
    return result


def _checkpoint_dir(path: Path) -> Path:
    """Resolve a checkpoint or the single checkpoint in a quantization root."""
    if (path / "config.json").is_file():
        return path
    candidates = sorted(config.parent for config in path.glob("*/config.json"))
    if len(candidates) != 1:
        raise ValueError(f"expected one quantized checkpoint under {path}, found {candidates}")
    return candidates[0]


def _check_export_destination(export_dir: Path, overwrite: bool) -> None:
    if not export_dir.exists() and not export_dir.is_symlink():
        return
    if not overwrite:
        raise FileExistsError(f"export directory already exists: {export_dir}; use --overwrite")
    if export_dir.is_symlink() or not export_dir.is_dir():
        raise ValueError(f"refusing to replace a non-directory export path: {export_dir}")


def _check_publish_destination(target: Path, overwrite: bool) -> None:
    if target.is_symlink():
        raise ValueError(f"output_dir must be a regular directory, not a symlink: {target}; choose a new --output_dir")
    if target.exists() and (not target.is_dir() or any(target.iterdir())) and not overwrite:
        raise FileExistsError(f"output_dir is not empty: {target}; choose a new --output_dir or use --overwrite")


def _move_hmquant_to_output(export_dir: Path, target: Path, overwrite: bool) -> None:
    sources = sorted(path for path in export_dir.glob("hmquant_*") if path.is_dir())
    if len(sources) != 1:
        raise ValueError(f"expected one hmquant_* export under {export_dir}, found {sources}")
    source = sources[0]
    if target.resolve() == source.resolve() or target.resolve().is_relative_to(source.resolve()):
        raise ValueError("output_dir must be outside the generated hmquant directory")
    _check_publish_destination(target, overwrite)
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(source), str(target))
    print(f"hmquant contents moved to: {target}", flush=True)


def main() -> None:
    args = parse_args()
    print(f"Work directory: {args.work_dir}", flush=True)
    print(f"Quantized HF directory: {args.quant_dir}", flush=True)
    print(f"HMONNX export directory: {args.export_dir}", flush=True)
    from xhmodel_merak.xh_llm.workflows import AutoLLMWorkflow

    source_dir = args.quant_dir if args.export_only else args.model_dir
    if not args.golden_only and (args.export_only or args.export_from_quanted_model):
        source_dir = _checkpoint_dir(source_dir)
    if not args.golden_only and not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    if not args.golden_only and not args.quant_only:
        _check_export_destination(args.export_dir, args.overwrite)
    workflow = AutoLLMWorkflow.from_config(
        model_dir=str(source_dir), config_path=str(args.quant_config_path)
    )

    if not args.golden_only and not args.quant_only:
        _check_publish_destination(args.output_dir, args.overwrite)
    if args.golden_only:
        exported = _export_result(args.export_dir)
    else:
        overrides = {"quant.bits": args.bits} if args.bits is not None else {}
        if args.export_only or args.export_from_quanted_model:
            overrides["quant"] = None
        else:
            overrides["quant.offload_to_disk"] = args.offload
            print(f"GPTQModel disk offload: {'enabled' if args.offload else 'disabled'}", flush=True)
        quantized = workflow.quant(
            output_dir=str(args.quant_dir), device=args.device, config_overrides=overrides
        )
        print(f"quant_result: {quantized}", flush=True)
        if args.quant_only:
            return

        if args.export_dir.exists():
            shutil.rmtree(args.export_dir)
        export_overrides = {
            "export.model.context_max_length": args.context_length,
            "export.model.prefill_chunk_length": args.prefill_length,
        }
        if args.bits is not None:
            export_overrides["quant.bits"] = args.bits
        exported = workflow.export(
            quantized,
            output_dir=str(args.export_dir),
            device=args.device,
            config_overrides=export_overrides,
        )
        print(f"HMONNX exported to: {exported.work_dir}", flush=True)

    if args.dump_golden or args.golden_only:
        golden_meta = workflow.dump_golden(
            export_result=exported,
            device=args.device,
            input_messages={"text": args.golden_prompt},
        )
        print(f"Golden generated for: {golden_meta}", flush=True)

    if not args.golden_only:
        _move_hmquant_to_output(Path(exported.work_dir), args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
