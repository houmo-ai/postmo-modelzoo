# Copyright (c) 2026 HOUMO AI
#
# File: build.py
# Description:
#   MiniCPM-V 4.7 Model Build and Test Tool - Python script for building and testing
#   MiniCPM-V 4.7 models.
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
import json
import multiprocessing
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from hmatc.exec.xh2_exec import Xh2Exec
from hmatc.utils.utils import (
    find_hmonnx_file,
    first_not_none,
    get_model_configs,
    get_platform,
    parse_context_length,
)

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

HOUMO_CORE_NUM = int(os.getenv("HOUMO_CORE_NUM", "2"))
GOLDEN_THRESH = 0.98
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")
DECODE_DIR_PATTERN = "*decode*"


def sanitize_name(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


def cosine_distance(data1: np.ndarray, data2: np.ndarray) -> float:
    if data1.shape != data2.shape:
        print(f"[error] shape not equal {data1.shape} vs {data2.shape}")
        return -1
    v1_d = data1.flatten().astype("float64")
    v2_d = data2.flatten().astype("float64")
    v1_d[v1_d == np.inf] = np.finfo(np.float16).max
    v2_d[v2_d == np.inf] = np.finfo(np.float16).max
    v1_d[v1_d == -np.inf] = np.finfo(np.float16).min
    v2_d[v2_d == -np.inf] = np.finfo(np.float16).min
    v1_norm = v1_d / np.linalg.norm(v1_d)
    v2_norm = v2_d / np.linalg.norm(v2_d)
    cosine_dist = np.dot(v1_norm, v2_norm)
    if np.isnan(cosine_dist):
        return -1
    return cosine_dist


def get_args() -> argparse.Namespace:
    """Parse commandline."""
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", dest="config_path", type=str, default=DEFAULT_CONFIG_PATH, help="path to config.yaml")
    parser.add_argument("--model_dir", dest="model_dir", type=str, default=os.path.join("output", HOUMO_TARGET, "hmquant"),
                        help="path to the model dir")
    parser.add_argument("--model_name", dest="model_name", type=str, default=None, help="output houmo model name")
    parser.add_argument("--model_size", dest="model_size", type=str, default=None, help="model size")
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, help="device number")
    parser.add_argument("--ncore", dest="ncore", type=int, default=None, help="core number")
    parser.add_argument("--batch", dest="batch", type=int, default=None, help="batch size")
    parser.add_argument("--context_length", dest="context_length", type=int, default=None, help="context_length")
    parser.add_argument(
        "--draft_context_length",
        dest="draft_context_length",
        type=int,
        default=None,
        help="KV length for the DSpark draft context graphs; defaults to context_length",
    )
    parser.add_argument("--prefill_length", dest="prefill_length", type=int, default=None, help="prefill_length")
    parser.add_argument("--j", dest="j", type=int, default=int(multiprocessing.cpu_count() * 0.7), help="build parallel jobs")
    parser.add_argument("--stage", dest="stage", type=str, default="build", choices=["build", "test", "all"], help="build stage")
    parser.add_argument("--output_dir", dest="output_dir", type=str, default=os.path.join("output", HOUMO_TARGET), help="build output dir")
    parser.add_argument("--flash_attention", dest="flash_attention", nargs=2, type=int, default=(2, 0),
                        help="FlashAttention modes for LLM and ViT; both support 0/1/2")
    parser.add_argument("--enable_common_subgraph", dest="enable_common_subgraph", action="store_true", default=False,
                        help="enable common subgraph optimization")
    parser.add_argument("--enable_xh2_stable_output", dest="enable_xh2_stable_output", action="store_true", default=False,
                        help="enable stable output")
    parser.add_argument("--overwrite", action="store_true", help="recompile models even when output artifacts already exist")
    # fmt: on

    args = parser.parse_args()
    default_model_size, default_model_name, model_configs = get_model_configs(args.config_path)
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    args.ncore = first_not_none(args.ncore, model_config.get("ncore", HOUMO_CORE_NUM))
    args.batch = first_not_none(args.batch, model_config.get("batch", 1))
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    args.prefill_length = first_not_none(args.prefill_length, model_config.get("prefill_length", 256))
    if args.context_length is None:
        args.context_length = parse_context_length(model_config.get("context_length", "256k"))
    if args.draft_context_length is None:
        args.draft_context_length = args.context_length
    if args.context_length < 2048:
        _, vit_flash_attention = args.flash_attention
        args.flash_attention = (0, vit_flash_attention)
    return args


def test(model_name, model_dir, output_dir, profile, batch=1) -> None:
    import tcim_lite

    print(f"\n===> {model_name} test start...")
    # load model
    model_path = os.path.join(output_dir, f"{model_name}.hmm")
    start = time.time()
    print(model_path)
    module = tcim_lite.runtime.load(model_path)
    profile["load"] = time.time() - start
    print(f'{model_name} load completed in {profile["load"]:.3f} s.', flush=True)

    # set input
    profile["set_input"] = 0
    input_num = module.get_num_inputs()
    for index in range(input_num):
        input_name = module.get_input_name(index)
        input_info = module.get_input_info(input_name)
        print(
            f"input_info[{input_name}] shape = {input_info.shape}, dtype = {input_info.dtype}, format = {input_info.format.name}"
        )
        input_files = glob.glob(
            f"{model_dir}/**/hmquant_*_{sanitize_name(input_name)}_*.npy",
            recursive=True,
        )
        if not input_files:
            raise FileNotFoundError(f"Golden input not found for {input_name} under {model_dir}")
        input_data_path = os.path.abspath(input_files[0])
        input_data = np.load(input_data_path).astype(input_info.dtype)
        input_data = np.concatenate([input_data for i in range(batch)], axis=0)
        print(f"golden input[{input_name}] shape = {input_data.shape}, dtype = {input_data.dtype}")
        start = time.time()
        module.set_input(input_name, input_data)
        profile["set_input"] += time.time() - start
    print(f'{model_name} set {input_num} inputs completed in {profile["set_input"]*1000:.3f} ms.')

    # infer model
    start = time.time()
    module.run()
    module.sync()
    profile["infer"] = time.time() - start
    print(f'{model_name} infer completed in {profile["infer"]*1000:.3f} ms.')

    # get output and compare with golden
    profile["get_output"] = 0
    result_check = True
    output_num = module.get_num_outputs()
    for index in range(output_num):
        output_name = module.get_output_name(index)
        output_info = module.get_output_info(output_name)
        print(
            f"output_info[{output_name}] shape = {output_info.shape}, dtype = {output_info.dtype}, format = {output_info.format.name}"
        )
        start = time.time()
        output_data = module.get_output(output_name).numpy()
        profile["get_output"] += time.time() - start
        print(f"output[{output_name}] shape = {output_data.shape}, dtype = {output_data.dtype}")
        output_files = glob.glob(f"{model_dir}/**/hmquant_*{sanitize_name(output_name)}*.npy", recursive=True)
        output_data_path = os.path.abspath(output_files[0]) if output_files else ""
        if os.path.exists(output_data_path):
            golden_output = np.load(output_data_path)
            golden_output = np.concatenate([golden_output for i in range(batch)], axis=0)
        else:
            result_check = False
            print(f"[warning] compare canceled while golden data not found -> {output_data_path}")
            continue
        if golden_output.shape == output_data.shape:
            cosine_dist = cosine_distance(golden_output, output_data)
            is_match = (golden_output == output_data).all()
            print(f"[compare] golden output [{output_name}] match={is_match}, similarity={cosine_dist:.6f}")
            if is_match:
                continue
            if cosine_dist < GOLDEN_THRESH:
                result_check = False
        else:
            result_check = False
            print(
                f"[compare] golden output [{output_name}] shape not match {golden_output.shape} vs {output_data.shape}"
            )
    print(f'{model_name} get {output_num} outputs completed in {profile["get_output"]*1000:.3f} ms.')
    if not result_check:
        print("[error] result check failed.")
        sys.exit(1)
    print(f"<=== {model_name} test success.")


def _first_existing_dir(model_dir: str, names: list[str]) -> str:
    for name in names:
        path = os.path.join(model_dir, name)
        if os.path.isdir(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Directory not found under {model_dir}: {' or '.join(names)}")


@dataclass(frozen=True)
class ModelDirs:
    """Resolved source directories for the main, visual, and DFlash graphs."""

    prefill: str
    decode: str
    visual: list[str]
    dflash_draft_context: str | None = None
    dflash_draft_context_decode: str | None = None
    dflash_draft_decode: str | None = None


def discover_decode_dir(model_dir: str) -> str:
    decode_dirs = sorted(
        os.path.abspath(path)
        for path in glob.glob(os.path.join(model_dir, DECODE_DIR_PATTERN))
        if os.path.isdir(path) and not any(key in os.path.basename(path) for key in ["mtp", "draft"])
    )
    if not decode_dirs:
        raise FileNotFoundError(f'No non-MTP subdirectory containing "decode" found under: {model_dir}')
    return decode_dirs[0]


def discover_visual_dirs(model_dir: str) -> list[str]:
    return sorted(
        os.path.abspath(path)
        for path in glob.glob(os.path.join(model_dir, "vis*"))
        if os.path.isdir(path) and any(key in os.path.basename(path) for key in ["vision", "visual"])
    )


def _graph_dir(model_dir: str, relative_hmonnx: str, label: str) -> str:
    graph = Path(model_dir) / relative_hmonnx
    if not graph.is_file():
        raise FileNotFoundError(f"{label} HMONNX not found: {graph}")
    return str(graph.resolve().parent)


def _dflash_graph(model_dir: str, spec: dict, draft_key: str, spec_key: str) -> str:
    draft = spec.get("draft") or {}
    relative = draft.get(draft_key) or spec.get(spec_key)
    if not relative:
        raise FileNotFoundError(f"DFlash {draft_key} is missing from export metadata")
    return _graph_dir(model_dir, relative, draft_key)


def discover_model_dirs(model_dir: str) -> ModelDirs:
    """Resolve flattened PTQ layouts and nested MiniCPM export layouts."""
    metadata_path = Path(model_dir) / "export_meta_info.json"
    if metadata_path.is_file():
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        llm = metadata["llm"]
        spec = llm.get("spec_decode") or {}
        if spec and spec.get("mode") != "dflash":
            raise ValueError(f"Unsupported spec_decode mode for this build flow: {spec.get('mode')}")
        dflash_dirs = {}
        if spec:
            dflash_dirs = {
                "dflash_draft_context": _dflash_graph(model_dir, spec, "context_hmonnx", "draft_context_onnx"),
                "dflash_draft_context_decode": _dflash_graph(
                    model_dir,
                    spec,
                    "context_decode_hmonnx",
                    "draft_context_decode_onnx",
                ),
                "dflash_draft_decode": _dflash_graph(model_dir, spec, "decode_hmonnx", "draft_decode_onnx"),
            }
        return ModelDirs(
            prefill=_graph_dir(model_dir, llm["prefill_hmonnx"], "prefill"),
            decode=_graph_dir(model_dir, llm["decode_hmonnx"], "decode"),
            visual=discover_visual_dirs(model_dir),
            **dflash_dirs,
        )
    return ModelDirs(
        prefill=_first_existing_dir(model_dir, ["prefill"]),
        decode=discover_decode_dir(model_dir),
        visual=discover_visual_dirs(model_dir),
    )


def _find_model_hmonnx(model_dir: str) -> str:
    """Visual gear exports place the graph in a hmonnx subdirectory."""
    nested_dir = os.path.join(model_dir, "hmonnx")
    graph_dir = nested_dir if os.path.isdir(nested_dir) else model_dir
    graph = find_hmonnx_file(graph_dir)
    if not isinstance(graph, str) or not os.path.isfile(graph):
        raise FileNotFoundError(f"HMONNX not found under: {graph_dir}")
    return graph


def create_main_build_tasks(
    model_dirs: ModelDirs,
    model_name: str,
    model_size: str,
    args: argparse.Namespace,
    llm_flash_attention: int,
) -> list[dict]:
    return [
        {
            "is_prefill": True,
            "hmonnx": _find_model_hmonnx(model_dirs.prefill),
            "hmm_name": f"{model_name}-{model_size}_prefill",
            "flash_attn": llm_flash_attention,
            "context_length": args.context_length,
            "prefill_length": args.prefill_length,
            "ndevice": args.ndevice,
            "enable_common_subgraph": args.enable_common_subgraph,
            "enable_xh2_stable_output": args.enable_xh2_stable_output,
            "llm_opt": True,
        },
        {
            "hmonnx": _find_model_hmonnx(model_dirs.decode),
            "hmm_name": f"{model_name}-{model_size}_decode",
            "llm_batch": args.batch,
            "flash_attn": llm_flash_attention,
            "context_length": args.context_length,
            "ndevice": args.ndevice,
            "enable_xh2_stable_output": args.enable_xh2_stable_output,
            "llm_opt": True,
        },
    ]


def create_dflash_build_tasks(
    model_dirs: ModelDirs,
    model_name: str,
    model_size: str,
    ndevice: int,
    context_length: int,
) -> list[dict]:
    """Create the three DFlash draft build tasks (context/context_decode/decode)."""
    # The draft is exported with flash_attention disabled, so its graphs have no
    # FlashAttention nodes to map.
    return [
        {
            "is_prefill": True,
            "hmonnx": _find_model_hmonnx(model_dirs.dflash_draft_context),
            "hmm_name": f"{model_name}-{model_size}_dflash_draft_context",
            "flash_attn": 0,
            "context_length": context_length,
            "ndevice": ndevice,
        },
        {
            "is_prefill": True,
            "hmonnx": _find_model_hmonnx(model_dirs.dflash_draft_context_decode),
            "hmm_name": f"{model_name}-{model_size}_dflash_draft_context_decode",
            "flash_attn": 0,
            "context_length": context_length,
            "ndevice": ndevice,
        },
        {
            # Draft decode KV and attn_mask are a fixed window, not the target
            # context. Passing context_length reshapes attn_mask incorrectly.
            "hmonnx": _find_model_hmonnx(model_dirs.dflash_draft_decode),
            "hmm_name": f"{model_name}-{model_size}_dflash_draft_decode",
            "llm_batch": 1,
            "flash_attn": 0,
            "ndevice": ndevice,
        },
    ]


def create_visual_build_tasks(
    visual_dirs: list[str],
    model_name: str,
    model_size: str,
    vit_flash_attention: int,
) -> list[dict]:
    return [
        {
            "hmonnx": _find_model_hmonnx(visual_dir),
            "hmm_name": _get_visual_model_name(model_name, model_size, visual_dir),
            "flash_attn": vit_flash_attention,
            "enable_common_subgraph": True,
        }
        for visual_dir in visual_dirs
    ]


def execute_build_tasks(
    build_tasks: list[dict],
    output_dir: str,
    ncore: int,
    parallel_jobs: int,
    overwrite: bool = False,
) -> None:
    """Compile tasks in order, reusing non-empty outputs unless overwrite is set."""
    for build_kwargs in build_tasks:
        suffix = ".hmms" if build_kwargs.get("ndevice", 1) > 1 else ".hmm"
        model_path = Path(output_dir) / f'{build_kwargs["hmm_name"]}{suffix}'
        if not overwrite and model_path.is_file() and model_path.stat().st_size > 0:
            print(f"Skip existing model: {model_path}")
            continue
        print(f'\n===> {build_kwargs["hmm_name"]} build start...')
        # This script owns reuse decisions, including explicit --overwrite.
        reuse_compile_results = os.environ.get("REUSE_COMPILE_RESULTS")
        os.environ["REUSE_COMPILE_RESULTS"] = "OFF"
        try:
            Xh2Exec.build_from_hmonnx(
                output=output_dir,
                ncore=ncore,
                parallel_jobs=parallel_jobs,
                **build_kwargs,
            )
        finally:
            if reuse_compile_results is None:
                os.environ.pop("REUSE_COMPILE_RESULTS", None)
            else:
                os.environ["REUSE_COMPILE_RESULTS"] = reuse_compile_results


def _get_visual_model_name(model_name: str, model_size: str, visual_dir: str) -> str:
    folder_name = os.path.basename(visual_dir)
    if "_" not in folder_name:
        return f"{model_name}-{model_size}_visual"

    resolution_suffix = folder_name.split("_", 1)[1]
    return f"{model_name}-{model_size}_visual_{resolution_suffix}"


def run_build_stage(args: argparse.Namespace) -> ModelDirs:
    """Build visual gears followed by the Prefill and Decode graphs."""
    assert get_platform() == "x86_64", "Only supported for compilation on the x86_64 platform."
    model_dirs = discover_model_dirs(args.model_dir)
    llm_flash_attention, vit_flash_attention = args.flash_attention
    visual_tasks = create_visual_build_tasks(model_dirs.visual, args.model_name, args.model_size, vit_flash_attention)
    main_tasks = create_main_build_tasks(model_dirs, args.model_name, args.model_size, args, llm_flash_attention)
    if model_dirs.dflash_draft_context:
        main_tasks.extend(
            create_dflash_build_tasks(
                model_dirs,
                args.model_name,
                args.model_size,
                args.ndevice,
                args.draft_context_length,
            )
        )
    execute_build_tasks(visual_tasks, args.output_dir, args.ncore, args.j, args.overwrite)
    execute_build_tasks(main_tasks, args.output_dir, args.ncore, args.j, args.overwrite)
    return model_dirs


def run_test_stage(args: argparse.Namespace, model_dirs: ModelDirs | None) -> None:
    """Run golden-data validation for the main and visual compiled models."""
    if model_dirs is None:
        model_dirs = discover_model_dirs(args.model_dir)
    test_tasks = [
        (f"{args.model_name}-{args.model_size}_prefill", model_dirs.prefill),
        (f"{args.model_name}-{args.model_size}_decode", model_dirs.decode),
    ]
    test_tasks.extend(
        (
            _get_visual_model_name(args.model_name, args.model_size, visual_dir),
            visual_dir,
        )
        for visual_dir in model_dirs.visual
    )
    if model_dirs.dflash_draft_context:
        test_tasks.extend(
            (
                f"{args.model_name}-{args.model_size}_{name}",
                getattr(model_dirs, name),
            )
            for name in (
                "dflash_draft_context",
                "dflash_draft_context_decode",
                "dflash_draft_decode",
            )
        )
    profile = {}
    for test_model_name, test_model_dir in test_tasks:
        test(test_model_name, test_model_dir, args.output_dir, profile)


def main() -> None:
    """Parse command-line options and dispatch the requested build/test stages."""
    args = get_args()
    print(args)
    model_dirs = None
    if args.stage in {"build", "all"}:
        model_dirs = run_build_stage(args)
    if args.stage in {"test", "all"}:
        run_test_stage(args, model_dirs)

    print("\n=== Build flow finished. ===")


if __name__ == "__main__":
    main()
