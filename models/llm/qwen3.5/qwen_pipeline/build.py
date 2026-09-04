# Copyright (c) 2026 HOUMO AI
#
# File: build.py
# Description:
#   Split and build Qwen3.8 Pipeline prefill, decode, and visual models.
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
import glob
import multiprocessing
import os
import re
from pathlib import Path
from typing import Iterable

import onnx

from hmatc.exec.xh2_exec import Xh2Exec
from hmatc.utils.monitor import ProcessMemoryMonitor
from hmatc.utils.utils import (
    find_hmonnx_file,
    first_not_none,
    get_model_configs,
    get_platform,
    parse_context_length,
)

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

HOUMO_CORE_NUM = int(os.getenv("HOUMO_CORE_NUM", 2))
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")

KV_INPUT_RE = re.compile(r"model_layers_(\d+)_self_attn_([kv])cache_input$")
PAST_CONV_INPUT_RE = re.compile(r"past_conv_cache_([qkv])_(\d+)$")
PAST_RECURRENT_INPUT_RE = re.compile(r"past_recurrent_state_(\d+)$")
CONV_OUTPUT_RE = re.compile(r"conv_cache_out_([qkv])_(\d+)$")
RECURRENT_OUTPUT_RE = re.compile(r"recurrent_state_out_(\d+)$")
LATER_NORMAL_INPUTS = [
    "valid_length",
    "current_length",
    "linear_attn_mask",
    "time_position_ids",
    "hight_position_ids",
    "width_position_ids",
]
ONNX_PATTERN = "*.onnx"


def get_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Split and build Qwen3.8 prefill/decode models, and build visual models without splitting."
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="path to config.yaml",
    )
    parser.add_argument(
        "--model_dir",
        dest="model_dir",
        type=str,
        default=os.path.join("output", HOUMO_TARGET, "hmquant"),
        help="path to the qwen3-next-hmonnx model dir",
    )
    parser.add_argument(
        "--model_name",
        dest="model_name",
        type=str,
        default=None,
        help="output houmo model name",
    )
    parser.add_argument(
        "--model_size",
        dest="model_size",
        type=str,
        default=None,
        help="model size",
    )
    parser.add_argument(
        "--build_type",
        type=str,
        default="all",
        choices=["prefill", "decode", "visual", "all"],
        help="model type to build",
    )
    parser.add_argument(
        "--j",
        dest="j",
        type=int,
        default=multiprocessing.cpu_count(),
        help="build parallel jobs",
    )
    parser.add_argument(
        "--ncore",
        dest="ncore",
        type=int,
        default=2,
        help="core number",
    )
    parser.add_argument(
        "--context_length",
        dest="context_length",
        type=int,
        default=None,
        help="context length",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        default=None,
        help="device number",
    )
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        default=os.path.join("output", HOUMO_TARGET),
        help="build output dir",
    )
    parser.add_argument(
        "--prefill_length",
        dest="prefill_length",
        type=int,
        default=None,
        help="prefill length",
    )
    parser.add_argument(
        "--flash_attention",
        dest="flash_attention",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="flash attention optimization",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rebuild models even if the hmm output already exists",
    )
    parser.add_argument(
        "--split_num",
        "--split-num",
        dest="split_num",
        type=int,
        default=2,
        help="number of pipeline parts",
    )
    parser.add_argument(
        "--skip_split",
        action="store_true",
        help="build existing split ONNX models without splitting source models",
    )
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(args.config_path)
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size)
    if model_config is None:
        model_config = next(
            (
                sizes[args.model_size]
                for sizes in model_configs.values()
                if args.model_size in sizes
                and sizes[args.model_size].get("model_name") == args.model_name
            ),
            {},
        )
    args.ncore = first_not_none(args.ncore, model_config.get("ncore", HOUMO_CORE_NUM))
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    args.prefill_length = first_not_none(args.prefill_length, model_config.get("prefill_length", 256))
    if args.context_length is None:
        args.context_length = parse_context_length(model_config.get("context_length", "256k"))
    if args.context_length < 2048:
        args.flash_attention = 0
    if args.split_num < 2:
        raise ValueError("--split_num must be at least 2")
    return args


def ordered_unique(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(name for name in names if name))


def graph_input_names(graph) -> list[str]:
    initializer_names = {initializer.name for initializer in graph.initializer}
    return [value.name for value in graph.input if value.name not in initializer_names]


def available_indices(input_names: list[str]) -> tuple[list[int], list[int], list[int]]:
    kv = sorted({int(match.group(1)) for name in input_names if (match := KV_INPUT_RE.match(name))})
    conv = sorted({int(match.group(2)) for name in input_names if (match := PAST_CONV_INPUT_RE.match(name))})
    recurrent = sorted({int(match.group(1)) for name in input_names if (match := PAST_RECURRENT_INPUT_RE.match(name))})
    return kv, conv, recurrent


def validate_contiguous(name: str, indices: list[int]) -> None:
    if not indices:
        raise ValueError(f"No {name} found in the source ONNX model")
    expected = list(range(indices[-1] + 1))
    if indices != expected:
        raise ValueError(f"Non-contiguous {name} indices: {indices}")


def split_ranges(total: int, split_num: int) -> list[tuple[int, int]]:
    base, remainder = divmod(total, split_num)
    ranges = []
    start = 0
    for part in range(split_num):
        end = start + base + (1 if part < remainder else 0)
        ranges.append((start, end))
        start = end
    return ranges


def derive_inputs(graph, kv_range, conv_range, recurrent_range, normal_inputs) -> list[str]:
    result = []
    for name in graph_input_names(graph):
        kv_match = KV_INPUT_RE.match(name)
        conv_match = PAST_CONV_INPUT_RE.match(name)
        recurrent_match = PAST_RECURRENT_INPUT_RE.match(name)
        if kv_match:
            if kv_range[0] <= int(kv_match.group(1)) < kv_range[1]:
                result.append(name)
        elif conv_match:
            if conv_range[0] <= int(conv_match.group(2)) < conv_range[1]:
                result.append(name)
        elif recurrent_match:
            if recurrent_range[0] <= int(recurrent_match.group(1)) < recurrent_range[1]:
                result.append(name)
        elif normal_inputs is None or name in normal_inputs:
            result.append(name)
    return ordered_unique(result)


def derive_outputs(graph, conv_range, recurrent_range, include_other_outputs) -> list[str]:
    result = []
    for value in graph.output:
        name = value.name
        conv_match = CONV_OUTPUT_RE.match(name)
        recurrent_match = RECURRENT_OUTPUT_RE.match(name)
        if conv_match:
            if conv_range[0] <= int(conv_match.group(2)) < conv_range[1]:
                result.append(name)
        elif recurrent_match:
            if recurrent_range[0] <= int(recurrent_match.group(1)) < recurrent_range[1]:
                result.append(name)
        elif include_other_outputs:
            result.append(name)
    return ordered_unique(result)


def producer_index(graph, tensor_name: str) -> int | None:
    return next((index for index, node in enumerate(graph.node) if tensor_name in node.output), None)


def infer_boundary_tensor(graph, conv_end: int, recurrent_end: int) -> str:
    anchors = []
    if recurrent_end > 0 and (index := producer_index(graph, f"recurrent_state_out_{recurrent_end - 1}")) is not None:
        anchors.append(index)
    if conv_end > 0:
        for kind in "qkv":
            index = producer_index(graph, f"conv_cache_out_{kind}_{conv_end - 1}")
            if index is not None:
                anchors.append(index)
    next_anchors = []
    index = producer_index(graph, f"recurrent_state_out_{recurrent_end}")
    if index is not None:
        next_anchors.append(index)
    for kind in "qkv":
        index = producer_index(graph, f"conv_cache_out_{kind}_{conv_end}")
        if index is not None:
            next_anchors.append(index)
    if not anchors or not (later := [index for index in next_anchors if index > max(anchors)]):
        raise ValueError(f"Unable to infer split boundary at conv={conv_end}, recurrent={recurrent_end}")
    for index in range(min(later) - 1, max(anchors), -1):
        node = graph.node[index]
        outputs = [name for name in node.output if name]
        if node.op_type == "Add" and outputs and not outputs[-1].startswith("recurrent_state_out_"):
            return outputs[-1]
    raise ValueError(f"No residual Add output found at split boundary {conv_end}/{recurrent_end}")


def find_source_model(model_dir: str, stage: str) -> Path:
    stage_dir = Path(model_dir) / stage
    if not stage_dir.is_dir():
        raise FileNotFoundError(f"{stage} directory not found: {stage_dir}")
    candidates = sorted(path for path in stage_dir.glob(ONNX_PATTERN) if path.parent.name != "split")
    if len(candidates) != 1:
        raise ValueError(f"Expected one source ONNX under {stage_dir}, found: {candidates}")
    return candidates[0]


def split_model(model_path: Path, output_dir: Path, split_num: int, overwrite: bool) -> None:
    expected = [output_dir / f"{model_path.stem}_part{part}.onnx" for part in range(split_num)]
    if not overwrite and all(path.is_file() for path in expected):
        print(f"All {split_num} split models already exist under {output_dir}, skipping split.")
        return
    print(f"\n===> Splitting {model_path} into {split_num} parts")
    model = onnx.load(model_path, load_external_data=False)
    input_names = graph_input_names(model.graph)
    kv_indices, conv_indices, recurrent_indices = available_indices(input_names)
    validate_contiguous("self-attention KV cache", kv_indices)
    validate_contiguous("conv cache", conv_indices)
    validate_contiguous("recurrent state", recurrent_indices)
    totals = (len(kv_indices), len(conv_indices), len(recurrent_indices))
    if any(total < split_num for total in totals):
        raise ValueError(f"split_num={split_num} exceeds cache/state groups: {totals}")
    kv_ranges = split_ranges(totals[0], split_num)
    conv_ranges = split_ranges(totals[1], split_num)
    recurrent_ranges = split_ranges(totals[2], split_num)
    boundaries = [
        infer_boundary_tensor(model.graph, conv_ranges[part][1], recurrent_ranges[part][1])
        for part in range(split_num - 1)
    ]
    later_normal_inputs = {name for name in LATER_NORMAL_INPUTS if name in input_names}
    output_dir.mkdir(parents=True, exist_ok=True)
    for part, part_path in enumerate(expected):
        part_path.unlink(missing_ok=True)
        (part_path.parent / f"{part_path.stem}_external_data").unlink(missing_ok=True)
        inputs = derive_inputs(
            model.graph,
            kv_ranges[part],
            conv_ranges[part],
            recurrent_ranges[part],
            None if part == 0 else later_normal_inputs,
        )
        if part > 0:
            inputs = ordered_unique([boundaries[part - 1], *later_normal_inputs, *inputs])
        outputs = derive_outputs(
            model.graph,
            conv_ranges[part],
            recurrent_ranges[part],
            part == split_num - 1,
        )
        if part < split_num - 1:
            outputs = ordered_unique([*outputs, boundaries[part]])
        print(f"Extracting {part_path.name}: inputs={len(inputs)}, outputs={len(outputs)}")
        onnx.utils.extract_model(
            model_path,
            part_path,
            input_names=inputs,
            output_names=outputs,
            check_model=False,
            infer_shapes=False,
        )
        part_model = onnx.load(part_path, load_external_data=True)
        onnx.save_model(
            part_model,
            part_path,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=f"{part_path.stem}_external_data",
            size_threshold=1024,
            convert_attribute=False,
        )
        temporary_data = part_path.with_suffix(".onnx.data")
        if temporary_data.exists():
            temporary_data.unlink()


def prepare_split_models(args: argparse.Namespace, stage: str) -> None:
    split_model(
        find_source_model(args.model_dir, stage),
        Path(args.model_dir) / stage / "split",
        args.split_num,
        args.overwrite,
    )


def discover_visual_dirs(model_dir: str) -> list[str]:
    """Find complete visual model directories; visual graphs are never split."""
    return sorted(
        os.path.abspath(path)
        for path in glob.glob(os.path.join(model_dir, "vis*"))
        if os.path.isdir(path)
        and any(key in os.path.basename(path).lower() for key in ("visual", "vision"))
    )


def visual_model_name(model_name: str, model_size: str, visual_dir: str) -> str:
    folder_name = os.path.basename(visual_dir)
    if "_" not in folder_name:
        return f"{model_name}-{model_size}_visual"
    return f"{model_name}-{model_size}_visual_{folder_name.split('_', 1)[1]}"


def build_visual_models(args: argparse.Namespace) -> None:
    visual_dirs = discover_visual_dirs(args.model_dir)
    if not visual_dirs:
        raise FileNotFoundError(f"No visual model directories found under: {args.model_dir}")
    print(f"Found {len(visual_dirs)} visual model(s):")
    for visual_dir in visual_dirs:
        hmonnx_path = find_hmonnx_file(visual_dir)
        if not hmonnx_path:
            raise FileNotFoundError(f"No visual ONNX model found in: {visual_dir}")
        hmm_name = visual_model_name(args.model_name, args.model_size, visual_dir)
        hmm_model_path = os.path.join(args.output_dir, hmm_name + ".hmm")
        print(f"  - {hmonnx_path}")
        if os.path.exists(hmm_model_path) and not args.overwrite:
            print(f"  - {hmm_model_path} already exists, skipping build.")
            continue
        print(f"\n===> Building {hmm_name} from {hmonnx_path} without splitting")
        Xh2Exec.build_from_hmonnx(
            hmonnx=hmonnx_path,
            hmm_name=hmm_name,
            output=args.output_dir,
            ncore=args.ncore,
            flash_attn=args.flash_attention,
            enable_common_subgraph=True,
            parallel_jobs=args.j,
        )


def find_prefill_models(model_dir: str) -> list[tuple[str, str]]:
    split_dir = os.path.join(model_dir, "prefill", "split")
    model_paths = sorted(glob.glob(os.path.join(split_dir, ONNX_PATTERN)))
    if not model_paths:
        raise FileNotFoundError(f"No decode ONNX models found in: {split_dir}")
    return [
        (os.path.splitext(os.path.basename(model_path))[0].split("_")[-1], model_path) for model_path in model_paths
    ]


def find_decode_models(model_dir: str) -> list[tuple[str, str]]:
    split_dir = os.path.join(model_dir, "decode", "split")
    model_paths = sorted(glob.glob(os.path.join(split_dir, ONNX_PATTERN)))
    if not model_paths:
        raise FileNotFoundError(f"No decode ONNX models found in: {split_dir}")
    return [
        (os.path.splitext(os.path.basename(model_path))[0].split("_")[-1], model_path) for model_path in model_paths
    ]


def build_models(args: argparse.Namespace, model_type: str, models: list[tuple[str, str]]) -> None:
    is_prefill = model_type == "prefill"
    print(f"Found {len(models)} {model_type} model(s):")
    for _, model_path in models:
        print(f"  - {model_path}")

    for part_name, hmonnx_path in models:
        hmm_name = f"{args.model_name}-{args.model_size}_{model_type}_{part_name}"
        print(f"\n===> Building {hmm_name} from {hmonnx_path}")
        hmm_model_path = os.path.join(args.output_dir, hmm_name + ".hmm")
        if os.path.exists(hmm_model_path) and not args.overwrite:
            print(f"  - {hmm_model_path} already exists, skipping build.")
            continue
        build_kwargs = {
            "hmonnx": hmonnx_path,
            "hmm_name": hmm_name,
            "output": args.output_dir,
            "ncore": args.ncore,
            "ndevice": args.ndevice,
            "flash_attn": args.flash_attention,
            "context_length": args.context_length,
            "llm_opt": True,
            "parallel_jobs": args.j,
            "is_prefill": is_prefill,
        }
        if is_prefill:
            build_kwargs["prefill_length"] = args.prefill_length
        Xh2Exec.build_from_hmonnx(**build_kwargs)


def main() -> None:
    args = get_args()
    print(args)

    assert get_platform() == "x86_64", "Only supported for compilation on the x86_64 platform."
    os.makedirs(args.output_dir, exist_ok=True)

    with ProcessMemoryMonitor(interval=2, quiet=True) as monitor:
        if args.build_type in ["prefill", "all"]:
            if not args.skip_split:
                prepare_split_models(args, "prefill")
            build_models(args, "prefill", find_prefill_models(args.model_dir))
        if args.build_type in ["decode", "all"]:
            if not args.skip_split:
                prepare_split_models(args, "decode")
            build_models(args, "decode", find_decode_models(args.model_dir))
        if args.build_type in ["visual", "all"]:
            build_visual_models(args)

    print(f"\n=== All builds completed. Peak memory: {monitor.peak_memory_mb:.2f} MB ===")


if __name__ == "__main__":
    main()
