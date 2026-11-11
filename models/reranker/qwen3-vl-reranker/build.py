# Copyright (c) 2025 HOUMO AI
#
# File: build.py
# Description:
#  Qwen3-VL-Reranker-2B  Model Build and Test Tool - Python script for building and testing
# Qwen3-VL-Reranker-2B models.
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
import os
import shutil
import numpy as np
import time
import multiprocessing
import argparse
import glob
from dataclasses import dataclass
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

HOUMO_CORE_NUM = int(os.getenv("HOUMO_CORE_NUM", 2))
GOLDEN_THRESH = 0.98
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def sanitize_name(name: str):
    return name.replace(":", "_").replace("/", "_")

def cosine_distance(data1, data2):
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
    parser = argparse.ArgumentParser()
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
        help="path to the model dir",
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
        "--batch",
        dest="batch",
        type=int,
        default=None,
        help="batch size",
    )
    parser.add_argument(
        "--j",
        dest="j",
        type=int,
        default=max(1, int(multiprocessing.cpu_count() * 0.6)),
        help="build parallel jobs",
    )
    parser.add_argument(
        "--ncore",
        dest="ncore",
        type=int,
        default=None,
        help="core number",
    )
    parser.add_argument(
        "--context_length",
        dest="context_length",
        type=int,
        default=None,
        help="context_length",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        default=None,
        help="device number",
    )
    parser.add_argument(
        "--stage",
        dest="stage",
        type=str,
        default="build",
        help='build stage choise=["build", "test", "all"]',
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
        help="prefill_length",
    )
    parser.add_argument(
        "--flash_attention",
        dest="flash_attention",
        nargs=2,
        type=int,
        default=(2, 2),
        help="FlashAttention modes for LLM and ViT; both support 0/1/2",
    )
    parser.add_argument(
        "--enable_common_subgraph",
        dest="enable_common_subgraph",
        action="store_true",
        default=False,
        help="enable common subgraph optimization",
    )
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    args.ncore = first_not_none(args.ncore, model_config.get("ncore", HOUMO_CORE_NUM))
    args.batch = first_not_none(args.batch, model_config.get("batch", 1))
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    args.prefill_length = first_not_none(
        args.prefill_length, model_config.get("prefill_length", 256)
    )
    args.context_length = first_not_none(
        args.context_length,
        parse_context_length(model_config.get("context_length", "32k")),
    )
    return args


def find_golden_file(model_dir, tensor_name, direction):
    """Find a named Golden tensor within one component/captured step."""
    name = glob.escape(sanitize_name(tensor_name))
    # HMONNX V2 stores graph tensors directly as <tensor_name>.npy.
    matches = sorted(glob.glob(
        os.path.join(model_dir, "**", f"{name}.npy"), recursive=True
    ))
    if not matches:
        matches = sorted(glob.glob(
            os.path.join(model_dir, "**", f"hmquant_*_{name}_{direction}.npy"), recursive=True
        ))
    if not matches:
        matches = sorted(glob.glob(
            os.path.join(model_dir, "**", f"hmquant_*_{name}_*.npy"), recursive=True
        ))
    if not matches:
        raise FileNotFoundError(f"Golden {direction} for {tensor_name!r} not found under {model_dir}")
    return os.path.abspath(matches[0])


def test(model_name, model_dir, output_dir, profile, batch=1, prefix=None, reports=None):
    import tcim_lite

    print(f"\n===> {model_name} test start...")
    # load model
    model_path = os.path.join(output_dir, f"{model_name}.hmm")
    start = time.time()
    module = tcim_lite.runtime.load(model_path)
    profile["load"] = time.time() - start
    print(f'{model_name} load completed in {profile["load"]:.3f} s.', flush=True)

    # set input
    profile["set_input"] = 0
    if prefix is None:
        prefix = model_name
    input_num = module.get_num_inputs()
    # Select one capture, then keep all inputs and outputs in the same step.
    first_input = module.get_input_name(0)
    golden_dir = os.path.dirname(find_golden_file(model_dir, first_input, "input"))
    print(f"Golden capture: {golden_dir}")
    for id in range(input_num):
        input_name = module.get_input_name(id)
        input_info = module.get_input_info(input_name)
        print(
            f"input_info[{input_name}] shape = {input_info.shape}, dtype = {input_info.dtype}, format = {input_info.format.name}"
        )
        input_data_path = find_golden_file(golden_dir, input_name, "input")
        input_data = np.load(input_data_path, allow_pickle=False).astype(input_info.dtype)
        input_data = np.concatenate([input_data for i in range(batch)], axis=0)
        print(
            f"golden input[{input_name}] shape = {input_data.shape}, dtype = {input_data.dtype}"
        )
        start = time.time()
        module.set_input(input_name, input_data)
        profile["set_input"] += time.time() - start
    print(
        f'{model_name} set {input_num} inputs completed in {profile["set_input"]*1000:.3f} ms.'
    )

    # infer model
    start = time.time()
    module.run()
    module.sync()
    profile["infer"] = time.time() - start
    print(f'{model_name} infer completed in {profile["infer"]*1000:.3f} ms.')

    # Collect every output failure instead of aborting the test stage.
    reports = reports if reports is not None else []
    profile["get_output"] = 0
    model_passed = True
    for index in range(module.get_num_outputs()):
        output_name = module.get_output_name(index)
        row = {"model": model_name, "output": output_name, "cos": None,
               "passed": False, "reason": ""}
        try:
            start = time.time()
            output_data = module.get_output(output_name).numpy()
            profile["get_output"] += time.time() - start
            golden_path = find_golden_file(golden_dir, output_name, "output")
            golden = np.load(golden_path, allow_pickle=False)
            golden = np.concatenate([golden for _ in range(batch)], axis=0)
            if golden.shape != output_data.shape:
                row["reason"] = f"SHAPE: golden={golden.shape}, actual={output_data.shape}"
            elif not np.isfinite(golden).all() or not np.isfinite(output_data).all():
                row["reason"] = "NONFINITE: Golden or actual output contains NaN/Inf"
            elif np.array_equal(golden, output_data):
                row["passed"] = True
                if np.linalg.norm(golden.astype(np.float64).ravel()) > 0:
                    row["cos"] = 1.0
                row["reason"] = "EXACT_MATCH"
            elif np.linalg.norm(golden.astype(np.float64).ravel()) == 0 or np.linalg.norm(output_data.astype(np.float64).ravel()) == 0:
                row["reason"] = "ZERO_NORM: cosine undefined for unequal zero-norm outputs"
            else:
                row["cos"] = cosine_distance(golden, output_data)
                row["passed"] = row["cos"] >= GOLDEN_THRESH
                row["reason"] = "COS_PASS" if row["passed"] else f"COS_BELOW_THRESHOLD: required >= {GOLDEN_THRESH}"
        except FileNotFoundError as error:
            row["reason"] = f"GOLDEN_MISSING: {error}"
        except Exception as error:
            row["reason"] = f"OUTPUT_ERROR: {type(error).__name__}: {error}"
        reports.append(row)
        model_passed = model_passed and row["passed"]
        cos = "N/A" if row["cos"] is None else f"{row['cos']:.6f}"
        print(f"[compare] {output_name}: {'PASS' if row['passed'] else 'FAIL'}, cos={cos}, {row['reason']}")
    print(f"<=== {model_name} test {'success' if model_passed else 'failed'}.")
    return model_passed



@dataclass(frozen=True)
class ModelDirs:
    """Resolved source directories for the main and visual graphs."""

    prefill: str
    visual: list[str]


def discover_visual_dirs(model_dir: str) -> list[str]:
    return sorted(
        os.path.abspath(path)
        for path in glob.glob(os.path.join(model_dir, "vis*"))
        if os.path.isdir(path)
        and any(key in os.path.basename(path) for key in ["vision", "visual"])
    )


def discover_model_dirs(model_dir: str) -> ModelDirs:
    """Resolve the graph directories required by the selected build mode."""
    prefill_dir = os.path.join(model_dir, "prefill")
    visual_dirs = discover_visual_dirs(model_dir)

    return ModelDirs(
        prefill=prefill_dir,
        visual=visual_dirs,
    )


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
            "hmonnx": find_hmonnx_file(model_dirs.prefill),
            "hmm_name": f"{model_name}-{model_size}_prefill",
            "flash_attn": llm_flash_attention,
            "context_length": args.context_length,
            "prefill_length": args.prefill_length,
            "ndevice": args.ndevice,
            "enable_common_subgraph": args.enable_common_subgraph,
            "llm_opt": True,
        },
    ]


def create_visual_build_tasks(
    model_dirs: ModelDirs,
    model_name: str,
    model_size: str,
    vit_flash_attention: int,
) -> list[dict]:
    return [
        {
            "hmonnx": find_hmonnx_file(visual_dir),
            "hmm_name": _get_visual_model_name(model_name, model_size, visual_dir),
            "flash_attn": vit_flash_attention,
            "enable_common_subgraph": True,
        }
        for visual_dir in model_dirs.visual
    ]


def execute_build_tasks(
    build_tasks: list[dict], output_dir: str, ncore: int, parallel_jobs: int
) -> None:
    """Compile build tasks sequentially in their declared order."""
    for build_kwargs in build_tasks:
        print(f'\n===> {build_kwargs["hmm_name"]} build start...')
        Xh2Exec.build_from_hmonnx(
            output=output_dir,
            ncore=ncore,
            parallel_jobs=parallel_jobs,
            **build_kwargs,
        )


def _get_visual_model_name(model_name: str, model_size: str, visual_dir: str) -> str:
    folder_name = os.path.basename(visual_dir)
    if "_" not in folder_name:
        return f"{model_name}-{model_size}_visual"

    resolution_suffix = folder_name.split("_", 1)[1]
    return f"{model_name}-{model_size}_visual_{resolution_suffix}"


def run_build_stage(args: argparse.Namespace) -> ModelDirs | None:
    """Build the selected main and visual model graphs."""
    model_dir = args.model_dir
    model_name = args.model_name
    model_size = args.model_size
    output_dir = args.output_dir
    ncore = args.ncore
    j = args.j
    llm_flash_attention, vit_flash_attention = args.flash_attention
    assert (
        get_platform() == "x86_64"
    ), "Only supported for compilation on the x86_64 platform."

    model_dirs = discover_model_dirs(model_dir)

    # Visual graphs are adapter-independent and therefore compile only once.
    visual_tasks = create_visual_build_tasks(
        model_dirs, model_name, model_size, vit_flash_attention
    )
    execute_build_tasks(visual_tasks, output_dir, ncore, j)

    build_tasks = create_main_build_tasks(
        model_dirs,
        model_name,
        model_size,
        args,
        llm_flash_attention,
    )
    execute_build_tasks(build_tasks, output_dir, ncore, j)

    # Keep tokenizer resources beside the compiled model for separate CI inference.
    hf_config = os.path.join(model_dir, "hf_config")
    target_hf_config = os.path.join(output_dir, "hmquant", "hf_config")
    if os.path.isdir(hf_config) and not (
        os.path.exists(target_hf_config) and os.path.samefile(hf_config, target_hf_config)
    ):
        shutil.copytree(hf_config, target_hf_config, dirs_exist_ok=True)
    return model_dirs


def run_test_stage(args: argparse.Namespace, model_dirs: ModelDirs | None) -> bool:
    """Run golden-data validation for the main and visual compiled models."""
    if model_dirs is None:
        model_dirs = discover_model_dirs(args.model_dir)

    test_tasks = [
        (f"{args.model_name}-{args.model_size}_prefill", model_dirs.prefill),
    ]
    test_tasks.extend(
        (
            _get_visual_model_name(args.model_name, args.model_size, visual_dir),
            visual_dir,
        )
        for visual_dir in model_dirs.visual
    )
    profile = {}
    reports = []
    for test_model_name, test_model_dir in test_tasks:
        try:
            test(test_model_name, test_model_dir, args.output_dir, profile,
                 prefix=args.model_name, reports=reports)
        except Exception as error:
            reason = "GOLDEN_MISSING" if isinstance(error, FileNotFoundError) else "MODEL_ERROR"
            reports.append({"model": test_model_name, "output": "(model)", "cos": None,
                            "passed": False, "reason": f"{reason}: {type(error).__name__}: {error}"})
            print(f"[test] {test_model_name}: {reports[-1]['reason']}")
    print(f"\n=== All test results (cos threshold: {GOLDEN_THRESH}) ===")
    for row in reports:
        cos = "N/A" if row["cos"] is None else f"{row['cos']:.6f}"
        print(f"{'PASS' if row['passed'] else 'FAIL'} | {row['model']} | {row['output']} | cos={cos} | {row['reason']}")
    failed = sum(not row["passed"] for row in reports)
    print(f"Total: {len(reports)}, Passed: {len(reports) - failed}, Failed: {failed}")
    return failed == 0


if __name__ == "__main__":
    args = get_args()
    print(args)
    model_dirs = None
    tests_passed = True
    if args.stage == "build" or args.stage == "all":
        model_dirs = run_build_stage(args)

    if args.stage == "test" or args.stage == "all":
        tests_passed = run_test_stage(args, model_dirs)

    print("\n=== Build/Test completed. ===")

    if not tests_passed:
        raise SystemExit(1)
