# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   WeMM-Embedding post-training quantization and HMONNX export entry.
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

from xhmodel_merak.workflows import AutoWorkflow
from xhquant.api import get_root_logger
from utils.common import first_not_none, find_configs_merak_dir, get_model_configs

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.yaml"
MODEL_SIZES = ("2b", "4b", "9b")


def get_default_model_dir(model_config: dict) -> str:
    """Resolve the local checkpoint directory from the first ModelScope repo."""

    repositories = model_config.get("modelscope_repo", [])
    if not repositories or not isinstance(repositories[0], str):
        raise ValueError(
            "model configuration must define a non-empty modelscope_repo list"
        )
    repository_name = repositories[0].rstrip("/").rsplit("/", maxsplit=1)[-1]
    if not repository_name:
        raise ValueError(f"invalid first modelscope_repo value: {repositories[0]!r}")
    return str(SCRIPT_DIR / repository_name)


def parse_args() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(
        description="Quantize and export a WeMM-Embedding model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--model_name", default=None, help="model name")
    parser.add_argument("--model_size", choices=MODEL_SIZES, default=None, help="model size")
    parser.add_argument("--model_dir", default=None, help="input Hugging Face model directory")
    parser.add_argument("--work_dir", default=None, help="quantized checkpoint output directory")
    parser.add_argument("--output_dir", default=None, help="HMONNX output directory")
    parser.add_argument("--quant_model_dir", default=None, help="reuse an existing quantized checkpoint")
    parser.add_argument("--skip_quant", action="store_true", help="reuse --quant_model_dir or work_dir instead of quantizing")
    parser.add_argument("--context_length", type=int, default=16384, help="maximum exported context length")
    parser.add_argument("--prefill_length", type=int, default=None, help="prefill chunk length")
    parser.add_argument("--device", default="cuda:0", help="quantization and export device")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dump_golden", action="store_true")
    parser.add_argument("--golden_text", default="Represent this input.")
    parser.add_argument("--debug", action="store_true")
    # fmt: on
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    if not model_config:
        raise ValueError(
            f"No model configuration found for model_name={args.model_name!r}, "
            f"model_size={args.model_size!r} in {args.config_path}"
        )

    args.model_dir = first_not_none(args.model_dir, get_default_model_dir(model_config))
    if args.context_length <= 0:
        parser.error("--context_length must be positive")
    args.prefill_length = first_not_none(
        args.prefill_length, model_config.get("prefill_length", 256)
    )
    args.work_dir = first_not_none(
        args.work_dir,
        str(SCRIPT_DIR / "work_dirs" / args.model_size),
    )
    args.output_dir = first_not_none(
        args.output_dir,
        str(SCRIPT_DIR / "output" / HOUMO_TARGET / f"hmquant_{args.model_size}"),
    )
    return args


def find_workflow_config(model_size: str) -> str:
    config_name = f"wemm_embedding_{model_size}_xh2a_w4a8.yaml"
    config_path = (
        find_configs_merak_dir()
        / "workflows"
        / "xh2a"
        / "llm_models"
        / "wemm_embedding"
        / model_size
        / config_name
    )
    if not config_path.is_file():
        raise FileNotFoundError(
            f"WeMM-Embedding workflow config not found: {config_path}"
        )
    return str(config_path)


def build_config_overrides(args: argparse.Namespace) -> dict[str, object]:
    return {
        "export.model.context_max_length": args.context_length,
        "export.model.prefill_chunk_length": args.prefill_length,
    }


def validate_model_dir(model_dir: str) -> Path:
    model_path = Path(model_dir).expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"WeMM-Embedding model directory not found: {model_path}"
        )
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"WeMM-Embedding model directory is missing config.json: {model_path}"
        )
    return model_path


def load_quant_result(args: argparse.Namespace, model_dir: Path):
    from xhmodel_merak.xh_llm.models.wemm_embedding.workflow import (
        XHWeMMEmbeddingWorkflow,
    )
    from xhmodel_merak.xh_llm.workflows.result import QuantResult

    quant_model_dir = Path(args.quant_model_dir or args.work_dir).expanduser().resolve()
    if not quant_model_dir.is_dir():
        raise FileNotFoundError(
            f"Quantized WeMM-Embedding model directory not found: {quant_model_dir}"
        )
    XHWeMMEmbeddingWorkflow.ensure_quant_provenance_aliases(quant_model_dir)
    return QuantResult(
        raw_model_dir=str(model_dir),
        quanted_model_dir=str(quant_model_dir),
    )


def flatten_export_output(output_dir: Path, export_result) -> None:
    """Move the generated model directory contents into ``output_dir``."""

    model_dirs = [
        path
        for path in output_dir.iterdir()
        if path.is_dir() and path.name.startswith("hmquant_")
    ]
    if len(model_dirs) != 1:
        names = ", ".join(path.name for path in model_dirs) or "none"
        raise RuntimeError(
            f"Expected one generated hmquant_* directory under {output_dir}, "
            f"found: {names}"
        )

    model_dir = model_dirs[0]
    artifacts = list(model_dir.iterdir())
    conflicts = [
        output_dir / source.name
        for source in artifacts
        if (output_dir / source.name).exists()
        or (output_dir / source.name).is_symlink()
    ]
    if conflicts:
        raise FileExistsError(
            "Cannot flatten export output because destinations exist: "
            + ", ".join(str(path) for path in conflicts)
        )
    for source in artifacts:
        destination = output_dir / source.name
        source.rename(destination)
    model_dir.rmdir()

    exported_meta = getattr(export_result, "meta", None)
    if hasattr(exported_meta, "exported_dir"):
        exported_meta.exported_dir = str(output_dir)


def main() -> None:
    args = parse_args()
    logger = get_root_logger()
    model_dir = validate_model_dir(args.model_dir)
    workflow_config = find_workflow_config(args.model_size)
    overrides = build_config_overrides(args)

    logger.info("Using model directory: %s", model_dir)
    logger.info("Using workflow config: %s", workflow_config)
    workflow = AutoWorkflow.from_config(
        model_dir=str(model_dir),
        config_path=workflow_config,
        seed=args.seed,
        debug=args.debug,
    )

    reuse_quant = args.skip_quant or args.quant_model_dir is not None
    if reuse_quant:
        quant_result = load_quant_result(args, model_dir)
    else:
        work_dir = Path(args.work_dir).expanduser().resolve()
        if work_dir.exists():
            raise FileExistsError(
                f"Quant output directory already exists: {work_dir}. "
                "Remove it, choose --work_dir, or use --skip_quant."
            )
        quant_result = workflow.quant(
            output_dir=str(work_dir),
            device=args.device,
            config_overrides=overrides,
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"Export output directory already exists: {output_dir}. "
            "Remove it or choose --output_dir."
        )
    export_result = workflow.export(
        quant_result=quant_result,
        output_dir=str(output_dir),
        device=args.device,
        config_overrides=overrides,
    )
    logger.info("Quant result: %s", quant_result)
    logger.info("Export result: %s", export_result)

    if args.dump_golden:
        golden_meta = workflow.dump_golden(
            export_result=export_result,
            device=args.device,
            input_messages={"text": args.golden_text},
        )
        logger.info("Golden metadata: %s", golden_meta)

    flatten_export_output(output_dir, export_result)
    logger.info("Export artifacts: %s", output_dir)


if __name__ == "__main__":
    main()
