# Copyright 2025 HOUMO AI
#
# File: ptq.py
# Description:
#   Quantize Qwen3-VL-Reranker, export HMONNX models, and generate Golden data.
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

"""Quantize, export and generate Golden for Qwen3-VL-Reranker."""

import argparse
import importlib.util
import os
import shutil
import json
from pathlib import Path

import yaml

HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
def find_configs_merak_dir() -> str:
    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Python package xhmodel_merak not found")
    xhmodel_merak_dir = next(iter(spec.submodule_search_locations))
    configs_merak_dir = os.path.join(os.path.dirname(xhmodel_merak_dir), "configs_merak")
    if not os.path.isdir(configs_merak_dir):
        raise FileNotFoundError(f"configs_merak directory not found next to xhmodel_merak: {configs_merak_dir}")
    return configs_merak_dir


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--model_name", default=None, help="model name")
    parser.add_argument("--model_size", default=None, help="model size")
    parser.add_argument("--model_dir", default=None, help="raw or quantized HF model directory")
    parser.add_argument("--quant_config", dest="quant_config_path", default=None, help="workflow YAML")
    parser.add_argument("--work_dir", default="work_dirs", help="local quantization/export work directory")
    parser.add_argument("--output_dir", default=f"./output/{HOUMO_TARGET}/hmquant", help="HMONNX export directory")
    parser.add_argument("--export_dir", default=None, help="override output_dir for export or --golden-only")
    parser.add_argument("--device", default="cuda:0", help="quantization and HMONNX device")
    parser.add_argument("--context_length", type=int, default=None)
    parser.add_argument("--prefill_length", type=int, default=None)
    parser.add_argument("--quant-only", action="store_true")
    parser.add_argument("--export-from-quanted-model", action="store_true")
    parser.add_argument("--dump-golden", action="store_true")
    parser.add_argument("--golden-only", action="store_true")
    parser.add_argument("--input-json", default=None, help="Golden query/documents/instruction JSON")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    try:
        model = config["model_configs"][args.model_name][args.model_size]
    except KeyError as error:
        raise ValueError(f"Unsupported model: {args.model_name}-{args.model_size}") from error
    args.model_dir = args.model_dir or model["modelscope_repo"][0].rsplit("/", 1)[-1]
    if args.quant_config_path is None:
        workflow_config = model.get("workflow_config")
        if not workflow_config:
            raise ValueError(f"workflow_config is required for {args.model_name}-{args.model_size}")
        workflow_path = Path(workflow_config).expanduser()
        if not workflow_path.is_absolute():
            workflow_path = Path(find_configs_merak_dir()) / workflow_path
        args.quant_config_path = str(workflow_path)
    if not Path(args.quant_config_path).is_file():
        raise FileNotFoundError(f"Workflow config not found: {args.quant_config_path}")
    if args.quant_only and (args.golden_only or args.dump_golden or args.export_from_quanted_model):
        parser.error("--quant-only cannot be combined with Golden or export-only options")
    return args


def find_metadata(directory):
    root = Path(directory).expanduser().resolve()
    if root.is_file():
        return root
    direct = root / "golden_meta_info.json"
    if direct.is_file():
        return direct
    matches = sorted(root.rglob("golden_meta_info.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected one golden_meta_info.json under {root}, found {len(matches)}")
    return matches[0]


def flatten_export(directory):
    """Expose Prefill/Visual artifacts directly under the requested output."""
    root = Path(directory)
    candidates = [p for p in root.glob("hmquant_*") if p.is_dir() and (p / "golden_meta_info.json").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one exported model directory under {root}, found {len(candidates)}")
    source = candidates[0]
    children = list(source.iterdir())
    for child in children:
        if (root / child.name).exists():
            raise FileExistsError(f"Cannot flatten export: {root / child.name} already exists")
    # Metadata normally uses relative graph paths; fix absolute references too.
    for path in root.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".yaml", ".yml"):
            text = path.read_text(encoding="utf-8")
            updated = text.replace(str(source) + "/", str(root) + "/")
            if text != updated:
                path.write_text(updated, encoding="utf-8")
    for child in children:
        shutil.move(str(child), str(root / child.name))
    source.rmdir()
    print("HMONNX artifacts:", root)


def main():
    args = get_args()
    work_dir = Path(args.work_dir).expanduser().resolve()
    export_dir = Path(args.export_dir or args.output_dir).expanduser().resolve()
    inputs = json.loads(Path(args.input_json).read_text(encoding="utf-8")) if args.input_json else {
        "query": {"text": "存算一体有什么优势？"},
        "documents": [
            {"text": "存算一体减少数据搬运，降低功耗并提高计算效率。"},
            {"text": "今天的天气很好。"},
        ],
        "instruction": "Given a search query, retrieve relevant candidates that answer the query.",
    }
    if args.golden_only:
        from xhmodel_merak.xh_llm.models.qwen3_vl_reranker.workflow import dump_reranker_golden

        metadata = find_metadata(export_dir)
        print("Golden:", dump_reranker_golden(str(metadata), args.device, inputs))
        return

    from xhmodel_merak.xh_llm.workflows import AutoLLMWorkflow

    workflow = AutoLLMWorkflow.from_config(model_dir=str(Path(args.model_dir).expanduser().resolve()), config_path=args.quant_config_path)
    overrides = {}
    if args.context_length is not None:
        overrides["export.model.context_max_length"] = args.context_length
    if args.prefill_length is not None:
        overrides["export.model.prefill_chunk_length"] = args.prefill_length
    quant_overrides = dict(overrides)
    if args.export_from_quanted_model:
        quant_overrides["quant"] = None
    print("Work directory:", work_dir)
    result = workflow.quant(output_dir=str(work_dir / "qwen3_vl_reranker_quant"), device=args.device, config_overrides=quant_overrides)
    print("Quantization:", result)
    if args.quant_only:
        return
    result = workflow.export(quant_result=result, output_dir=str(export_dir), device=args.device, config_overrides=overrides)
    print("Export:", result)
    if args.dump_golden:
        print("Golden:", workflow.dump_golden(export_result=result, device=args.device, input_messages=inputs))
    flatten_export(export_dir)


if __name__ == "__main__":
    main()
