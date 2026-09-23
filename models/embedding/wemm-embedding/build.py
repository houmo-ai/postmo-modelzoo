# Copyright (c) 2026 HOUMO AI
#
# File: build.py
# Description:
#   WeMM-Embedding HMM build tool. Compiles exported prefill and
#   visual HMONNX components into HMM models.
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

from loguru import logger

from hmatc.exec.xh2_exec import Xh2Exec
from utils.common import (
    find_hmonnx_file,
    first_not_none,
    get_model_configs,
    get_parallel_jobs,
    get_platform,
    parse_context_length,
)

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

HOUMO_CORE_NUM = int(os.getenv("HOUMO_CORE_NUM", 2))
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.yaml"
COMPONENTS = ("prefill", "visual")


def get_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Build WeMM-Embedding HMONNX components",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # fmt: off
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--model_dir", default=None, help="exported HMONNX directory; defaults to output/<target>/hmquant_<model_size>")
    parser.add_argument("--model_name", default=None, help="output Houmo model name")
    parser.add_argument("--model_size", default=None, help="model size")
    parser.add_argument("--output_dir", default=os.path.join("output", HOUMO_TARGET), help="build output directory")
    parser.add_argument("--component", nargs="+", choices=COMPONENTS, default=None, help="components to build; defaults to all components")
    parser.add_argument("--j", type=int, default=get_parallel_jobs(), help="build parallel jobs")
    parser.add_argument("--ncore", type=int, default=None, help="core number")
    parser.add_argument("--ndevice", type=int, default=None, help="device number")
    parser.add_argument("--batch", type=int, default=None, help="batch size")
    parser.add_argument("--context_length", type=int, default=None, help="maximum context length")
    parser.add_argument("--prefill_length", type=int, default=None, help="prefill chunk length")
    parser.add_argument("--flash_attention", nargs=2, type=int, choices=(0, 1, 2), default=(2, 2), metavar=("LLM", "VISUAL"), help="FlashAttention modes for language and visual components")
    parser.add_argument("--enable_common_subgraph", action="store_true", help="enable common subgraph optimization")
    parser.add_argument("--enable_xh2_stable_output", action="store_true", help="enable stable output")
    args = parser.parse_args()
    # fmt: on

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

    args.model_dir = first_not_none(
        args.model_dir,
        str(SCRIPT_DIR / "output" / HOUMO_TARGET / f"hmquant_{args.model_size}"),
    )
    args.ncore = first_not_none(args.ncore, model_config.get("ncore", HOUMO_CORE_NUM))
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    args.batch = first_not_none(args.batch, model_config.get("batch", 1))
    args.context_length = first_not_none(
        args.context_length,
        parse_context_length(model_config.get("context_length", "256k")),
    )
    args.prefill_length = first_not_none(
        args.prefill_length, model_config.get("prefill_length", 256)
    )
    return args


def discover_visual_models(model_dir: Path) -> list[tuple[str, Path]]:
    """Discover visual HMONNX models from ``visual_*`` directories."""

    visual_dirs = sorted(path for path in model_dir.glob("visual_*") if path.is_dir())
    if not visual_dirs:
        raise FileNotFoundError(
            f"No visual_* model directories found under {model_dir}"
        )
    visual_models = []
    for visual_dir in visual_dirs:
        suffix = visual_dir.name.removeprefix("visual_")
        visual_models.append(
            (suffix, Path(find_hmonnx_file(str(visual_dir), pattern="*.onnx")))
        )
    return visual_models


def main() -> None:
    args = get_args()
    logger.info(args)
    if get_platform() != "x86_64":
        raise RuntimeError("Only supported for compilation on the x86_64 platform.")

    model_dir = Path(args.model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(
            f"WeMM-Embedding HMONNX directory not found: {model_dir}"
        )
    if not (model_dir / "prefill").is_dir():
        raise FileNotFoundError(
            f"Prefill model directory not found: {model_dir / 'prefill'}"
        )
    logger.info("Using WeMM-Embedding export directory: {}", model_dir)
    selected_components = args.component or COMPONENTS
    llm_flash_attention, visual_flash_attention = args.flash_attention
    common_build_kwargs = {
        "output": args.output_dir,
        "ncore": args.ncore,
        "ndevice": args.ndevice,
        "enable_common_subgraph": args.enable_common_subgraph,
        "enable_xh2_stable_output": args.enable_xh2_stable_output,
        "parallel_jobs": args.j,
    }

    for component in selected_components:
        if component == "visual":
            for gear_suffix, hmonnx_path in discover_visual_models(model_dir):
                visual_build_kwargs = {
                    **common_build_kwargs,
                    "hmonnx": str(hmonnx_path),
                    "hmm_name": (
                        f"{args.model_name}-{args.model_size}_visual_{gear_suffix}"
                    ),
                    "flash_attn": visual_flash_attention,
                }
                logger.info(
                    "Build visual gear {} HMONNX: {}",
                    gear_suffix,
                    hmonnx_path,
                )
                Xh2Exec.build_from_hmonnx(**visual_build_kwargs)
            continue

        prefill_build_kwargs = {
            **common_build_kwargs,
            "hmonnx": find_hmonnx_file(str(model_dir / "prefill"), pattern="*.onnx"),
            "hmm_name": f"{args.model_name}-{args.model_size}_prefill",
            "flash_attn": llm_flash_attention,
            "context_length": args.context_length,
            "llm_batch": args.batch,
            "llm_opt": True,
            "is_prefill": True,
            "prefill_length": args.prefill_length,
        }
        logger.info("Build prefill HMONNX: {}", prefill_build_kwargs["hmonnx"])
        Xh2Exec.build_from_hmonnx(**prefill_build_kwargs)

    logger.info("\n=== Build completed. ===")


if __name__ == "__main__":
    main()
