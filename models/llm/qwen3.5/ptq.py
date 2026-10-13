# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   Qwen3.5 and Qwen3.6 Merak quantization workflow entry point.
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

"""Standard Qwen3.5/Qwen3.6 Merak workflow example.

Run this file from the repository root.  Model shape, quantization, visual
size, MTP/DFlash, and GDR options stay in YAML or ``CONFIG_OVERRIDES``; the
workflow API only needs paths plus ``QuantResult``.
"""

import argparse
import importlib.util
import os
import shutil
from pathlib import Path

from hmatc.utils.utils import first_not_none, get_model_configs

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def get_default_model_dir(model_config: dict) -> str:
    repo_ids = model_config.get("modelscope_repo", [])
    if repo_ids:
        return repo_ids[0].rsplit("/", maxsplit=1)[-1]
    model_name = model_config.get("model_name", "qwen3.6")
    model_size = model_config.get("model_size", "35b-a3b")
    return f"{model_name}-{model_size}"


def find_configs_merak_dir() -> str:
    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Python package xhmodel_merak not found")

    xhmodel_merak_dir = next(iter(spec.submodule_search_locations))
    configs_merak_dir = os.path.join(os.path.dirname(xhmodel_merak_dir), "configs_merak")
    if not os.path.isdir(configs_merak_dir):
        raise FileNotFoundError(f"configs_merak directory not found next to xhmodel_merak: {configs_merak_dir}")
    return configs_merak_dir


def _remove_output_dir_if_needed(output_dir: str, force: bool) -> None:
    path = Path(output_dir)
    if force and path.exists():
        shutil.rmtree(path)


def _move_hmquant_to_output(export_output_dir: str, target_dir: str) -> None:
    export_dir = Path(export_output_dir)
    hmquant_dirs = sorted(
        path for path in export_dir.iterdir() if path.is_dir() and path.name.startswith(f"hmquant_{HOUMO_TARGET}_")
    )
    if not hmquant_dirs:
        raise FileNotFoundError(f"No hmquant_{HOUMO_TARGET}_* directory found under {export_dir}")
    if len(hmquant_dirs) > 1:
        raise RuntimeError(f"Expected one hmquant_{HOUMO_TARGET}_* directory under {export_dir}, found: {hmquant_dirs}")

    source_dir = hmquant_dirs[0]
    target = Path(target_dir)
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)

    for item in source_dir.iterdir():
        destination_name = item.name
        shutil.move(str(item), str(target / destination_name))

    print(f"hmquant contents moved to: {target}")


def parse_args() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(description="Run the Qwen3.5/Qwen3.6 Merak quant/export workflow.")
    parser.add_argument("--config_path", type=str, default=DEFAULT_CONFIG_PATH, help="path to config.yaml")
    parser.add_argument("--model_name", type=str, default=None, help="Model name in config.yaml.")
    parser.add_argument("--model_size", type=str, default=None, help="Model size in config.yaml.")
    parser.add_argument("--model_dir", type=str, default=None, help="HF model directory; defaults to the model selected by model name and model size in config.yaml.")
    parser.add_argument("--quant_config_path", dest="quant_config_path", type=str, default=None, help="Explicit workflow YAML path; overrides workflow_config from config.yaml.")
    parser.add_argument("--output_dir", default=f"./output/{HOUMO_TARGET}/hmquant", help="output directory")
    parser.add_argument("--work_dir", type=str, default="./work_dirs", help="work directory")
    parser.add_argument("--device", default="cuda", help="Device for quant/export/golden/quick test. Default: cuda")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing export output directories before running.")
    parser.add_argument("--dump-golden", action="store_true", help="Dump golden data after export.")
    parser.add_argument("--quick-test", action="store_true", help="Run quick HMONNX test after export.")
    parser.add_argument("--export-from-quanted-model", action="store_true", help="if --model-dir is a quanted model, set this param to True")
    parser.add_argument("--bits", type=int, default=None, help="quantization bits, set this param to override config.yaml")
    parser.add_argument("--mtp", dest="mtp", action="store_true", default=False, help="enable mtp optimization")
    parser.add_argument("--lora", dest="lora", action="store_true", default=False, help="enable lora workflow")
    parser.add_argument("--dflash", dest="dflash", action="store_true", default=False, help="enable DFlash2 workflow for qwen3.8-27b")
    parser.add_argument("--context_length", type=str, default=None, help="DFlash2 workflow context length; supports 8k, 128k, or 256k")
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(args.config_path)
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})

    dflash_context_length = None
    if args.dflash:
        context_length_aliases = {
            "8k": "8k",
            "8192": "8k",
            "128k": "128k",
            "131072": "128k",
            "256k": "256k",
            "262144": "256k",
        }
        requested_context_length = str(args.context_length or "8k").lower()
        dflash_context_length = context_length_aliases.get(requested_context_length)
        if dflash_context_length is None:
            raise ValueError(
                "DFlash2 --context_length only supports 8k/8192, 128k/131072, or 256k/262144."
            )
    args.dflash_context_length = dflash_context_length

    args.model_dir = os.path.abspath(first_not_none(args.model_dir, get_default_model_dir(model_config)))
    args.lora_mtp_config_path = None

    if args.quant_config_path is None:
        workflow_config = model_config.get("workflow_config", "")
        configs_merak_dir = find_configs_merak_dir()
        if args.mtp and args.lora and workflow_config:
            args.lora_mtp_config_path = os.path.join(
                configs_merak_dir, workflow_config.removesuffix("_full.yaml") + "_lora.yaml"
            )
            workflow_config = workflow_config.removesuffix(".yaml") + "_mtp.yaml"
        elif args.lora and workflow_config:
            workflow_config = workflow_config.removesuffix("_full.yaml") + "_lora.yaml"
        elif args.mtp and workflow_config:
            workflow_config = workflow_config.removesuffix(".yaml") + "_mtp.yaml"
        elif args.dflash:
            if not workflow_config:
                raise FileNotFoundError(
                    f"DFlash2 requires a base workflow_config for {args.model_name}.{args.model_size}"
                )
            dflash_workflow = {
                "8k": "_dflash2_8k",
                # 128k_fa 尚未随 configs_merak 发布。已发布的 256k_fa 与其只差
                # context_max_length，下面覆盖为 131072。
                "128k": "_dflash2_256k_fa",
                "256k": "_dflash2_256k_fa",
            }
            dflash_suffix = dflash_workflow[args.dflash_context_length]
            workflow_config = workflow_config.removesuffix(".yaml") + dflash_suffix + ".yaml"
        args.quant_config_path = os.path.join(find_configs_merak_dir(), workflow_config)
    if not os.path.isfile(args.quant_config_path):
        raise FileNotFoundError(f"Workflow config not found: {args.quant_config_path}")

    default_output_dir = f"./output/{HOUMO_TARGET}/hmquant"
    if args.dflash and args.output_dir == default_output_dir:
        dflash_output = {"8k": "_8k", "128k": "_128k", "256k": "_256k"}
        dflash_suffix = dflash_output[args.dflash_context_length]
        args.output_dir = f"./output/{HOUMO_TARGET}/hmquant_dflash2{dflash_suffix}"

    # fmt: on
    return args


def main() -> None:
    args = parse_args()

    # 初始化工作流
    from xhmodel_merak.xh_llm.workflows import AutoLLMWorkflow

    lora_mtp_config = None
    if args.lora_mtp_config_path is not None:
        from xhmodel_merak.xh_llm.workflows.config import WorkflowConfig

        lora_workflow_config = WorkflowConfig.from_file(args.lora_mtp_config_path)
        lora_mtp_config = lora_workflow_config.export["model"].get("lora")
        if not isinstance(lora_mtp_config, dict) or not lora_mtp_config:
            raise ValueError(f"Missing non-empty export.model.lora in {args.lora_mtp_config_path}")

    workflow = AutoLLMWorkflow.from_config(
        model_dir=args.model_dir,
        config_path=args.quant_config_path,
    )
    if lora_mtp_config is not None:
        import yaml

        workflow.workflow_config.export["model"]["lora"] = lora_mtp_config
        print("Merged MTP + LoRA workflow config (in memory):")
        print(yaml.safe_dump(workflow.workflow_config.data, allow_unicode=True, sort_keys=False))

    # quant
    if args.dflash:
        dflash_work = {"8k": "", "128k": "_128k", "256k": "_256k"}
        dflash_suffix = dflash_work[args.dflash_context_length]
        quant_output_dir = f"{args.work_dir}/qwen3.8_27b_dflash2{dflash_suffix}_quant"
        export_output_dir = f"{args.work_dir}/qwen3.8_27b_dflash2{dflash_suffix}_export"
    else:
        quant_output_dir = f"{args.work_dir}/qwen3.5_quant"
        export_output_dir = f"{args.work_dir}/qwen3.5_export"
    if args.export_from_quanted_model:
        quant_result = workflow.quant(
            output_dir=quant_output_dir,
            device=args.device,
            # 从已量化的 HF 模型导出，需要跳过量化阶段
            config_overrides={"quant": None},
        )
    else:
        config_overrides = {}
        if args.bits and not args.dflash:
            config_overrides["quant.bits"] = args.bits
        if args.dflash and args.dflash_context_length == "128k":
            config_overrides["export.model.context_max_length"] = 131072
        quant_result = workflow.quant(
            output_dir=quant_output_dir,
            device=args.device,
            config_overrides=config_overrides,
        )
    print(f"quant_result: {quant_result}")

    # export
    _remove_output_dir_if_needed(export_output_dir, args.overwrite)
    config_overrides = {}
    if args.dflash and args.dflash_context_length == "128k":
        config_overrides["export.model.context_max_length"] = 131072
    export_result = workflow.export(
        quant_result=quant_result,
        output_dir=export_output_dir,
        device=args.device,
        config_overrides=config_overrides,
    )
    print(f"export_result: {export_result}")

    if args.dump_golden:
        workflow.dump_golden(
            export_result=export_result,
            device=args.device,
            input_messages={"text": "用中文简单介绍 Qwen3.5。"},
        )

    if args.quick_test:
        from xhmodel_merak.xh_llm.models.qwen3_5.hmonnx_validation import (
            print_quick_test_result,
            quick_test_hmonnx,
        )

        quick_result = quick_test_hmonnx(
            export_result,
            prompt="用中文简单介绍 Qwen3.5。",
            device=args.device,
            max_new_tokens=64,
            do_sample=False,
        )
        print_quick_test_result(quick_result)

    _move_hmquant_to_output(export_output_dir, args.output_dir)


if __name__ == "__main__":
    main()
