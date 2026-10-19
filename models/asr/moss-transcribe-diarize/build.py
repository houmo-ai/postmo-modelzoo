# Copyright (c) 2025 HOUMO AI
#
# File: build.py
# Description:
#   MOSS-Transcribe-Diarize Model Build and Test Tool - Python script for
# building and testing MOSS-Transcribe-Diarize ASR models.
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
import numpy as np
import time
import multiprocessing
import argparse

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
GOLDEN_THRESH = 0.98
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def sanitize_name(name: str):
    return name.replace(":", "_").replace("/", "_")


def find_part_hmonnx(part_dir: str) -> str:
    candidates = []
    for search_dir in (os.path.join(part_dir, "hmonnx"), part_dir):
        if not os.path.isdir(search_dir):
            continue
        found = find_hmonnx_file(search_dir, return_type="all")
        if isinstance(found, str):
            found = [found]
        for path in found or []:
            if isinstance(path, str) and path.endswith(".onnx") and os.path.isfile(path):
                candidates.append(path)
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError(f"HMONNX file not found in {part_dir}")
    preferred = [
        path
        for path in candidates
        if "with_act" in os.path.basename(path) or "w8a8" in os.path.basename(path)
    ]
    return (preferred or candidates)[0]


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


def _validate_flash_attention(flash_vals: tuple) -> None:
    """Validates FlashAttention parameter values."""
    llm_val, encoder_val = flash_vals
    if llm_val not in [0, 1, 2]:
        raise ValueError(
            f"Prefill&Decode FlashAttention values only support 0/1/2, current value:{llm_val}"
        )
    if encoder_val not in [0, 1]:
        raise ValueError(
            f"Encoder FlashAttention values only support 0/1, current value:{encoder_val}"
        )


def get_args() -> argparse.Namespace:
    """Parse commandline."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_path",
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
        default=HOUMO_CORE_NUM,
        help="core number",
    )
    parser.add_argument(
        "--stage",
        dest="stage",
        type=str,
        default="build",
        choices=["build", "test", "all"],
        help="build stage",
    )
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        default=os.path.join("output", HOUMO_TARGET),
        help="build output dir",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        default=None,
        help="device number",
    )
    parser.add_argument(
        "--context_length",
        dest="context_length",
        type=int,
        default=None,
        help="context length",
    )
    parser.add_argument(
        "--flash_attention",
        dest="flash_attention",
        nargs=2,
        type=int,
        default=None,
        help="FlashAttention optimization switches: "
        "1st int = prefill/decode model switch (0=off, 1/2=on), "
        "2nd int = encoder model switch (0=off, 1=on); "
        "defaults to config.yaml (fallback: 0 0); "
        "e.g., --flash_attention 2 0 (prefill&decode=2, encoder=0)",
    )
    parser.add_argument(
        "--enable_common_subgraph",
        dest="enable_common_subgraph",
        action="store_true",
        default=False,
        help="enable common subgraph optimization",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="rebuild models even if the hmm output already exists",
    )

    args = parser.parse_args()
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
    args.ncore = first_not_none(args.ncore, model_config.get("ncore", HOUMO_CORE_NUM))
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    args.context_length = first_not_none(
        args.context_length,
        parse_context_length(model_config.get("context_length", "2k")),
    )
    args.flash_attention = first_not_none(
        args.flash_attention, model_config.get("flash_attention", (0, 0))
    )
    _validate_flash_attention(args.flash_attention)
    return args


def test(model_name, model_dir, output_dir, profile, batch=1, prefix=None):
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
    if prefix is None:
        prefix = model_name
    input_num = module.get_num_inputs()
    for id in range(input_num):
        input_name = module.get_input_name(id)
        input_info = module.get_input_info(input_name)
        print(
            f"input_info[{input_name}] shape = {input_info.shape}, dtype = {input_info.dtype}, format = {input_info.format.name}"
        )
        input_data_path = os.path.join(
            model_dir, f"hmquant_{prefix}_{sanitize_name(input_name)}_input.npy"
        )
        input_data = np.load(input_data_path).astype(input_info.dtype)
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

    # get output and compare with golden
    profile["get_output"] = 0
    result_check = True
    output_num = module.get_num_outputs()
    for id in range(output_num):
        output_name = module.get_output_name(id)
        output_info = module.get_output_info(output_name)
        print(
            f"output_info[{output_name}] shape = {output_info.shape}, dtype = {output_info.dtype}, format = {output_info.format.name}"
        )
        start = time.time()
        output_data = module.get_output(output_name).numpy()
        profile["get_output"] += time.time() - start
        print(
            f"output[{output_name}] shape = {output_data.shape}, dtype = {output_data.dtype}"
        )
        output_data_path = os.path.join(
            model_dir, f"hmquant_{prefix}_{sanitize_name(output_name)}_output.npy"
        )
        if os.path.exists(output_data_path):
            golden_output = np.load(output_data_path)
            golden_output = np.concatenate(
                [golden_output for i in range(batch)], axis=0
            )
        else:
            result_check = False
            print(
                f"[warning] compare canceled while golden data not found -> {output_data_path}"
            )
            continue
        if golden_output.shape == output_data.shape:
            cosine_dist = cosine_distance(golden_output, output_data)
            is_match = (golden_output == output_data).all()
            print(
                f"[compare] golden output [{output_name}] match={is_match}, similarity={cosine_dist:.6f}"
            )
            if is_match:
                continue
            if cosine_dist < GOLDEN_THRESH:
                result_check = False
        else:
            result_check = False
            print(
                f"[compare] golden output [{output_name}] shape not match {golden_output.shape} vs {output_data.shape}"
            )
    print(
        f'{model_name} get {output_num} ouputs completed in {profile["get_output"]*1000:.3f} ms.'
    )
    if not result_check:
        print("[error] result check failed.")
        exit(-1)
    print(f"<=== {model_name} test success.")


if __name__ == "__main__":
    args = get_args()
    print(args)
    llm_flash_attention, encoder_flash_attention = args.flash_attention
    profile = {}

    with ProcessMemoryMonitor(interval=2, quiet=True) as monitor:
        if args.stage == "build" or args.stage == "all":
            assert (
                get_platform() == "x86_64"
            ), "Only supported for compilation on the x86_64 platform."

            for suffix, subdir, flash_attention in (
                ("encode", "encode", encoder_flash_attention),
                ("prefill", "prefill", llm_flash_attention),
                ("decode", "decode", llm_flash_attention),
            ):
                part_dir = os.path.join(args.model_dir, subdir)
                if not os.path.exists(part_dir):
                    continue
                hmm_name = f"{args.model_name}-{args.model_size}_{suffix}"
                hmm_model_path = os.path.join(args.output_dir, f"{hmm_name}.hmm")
                if os.path.exists(hmm_model_path) and not args.overwrite:
                    print(f"  - {hmm_model_path} already exists, skipping build.")
                    continue
                Xh2Exec.build_from_hmonnx(
                    hmonnx=find_part_hmonnx(part_dir),
                    hmm_name=hmm_name,
                    output=args.output_dir,
                    ncore=args.ncore,
                    ndevice=args.ndevice,
                    flash_attn=flash_attention,
                    context_length=args.context_length,
                    parallel_jobs=args.j,
                    enable_common_subgraph=args.enable_common_subgraph,
                )

        if args.stage == "test" or args.stage == "all":
            for suffix in ("encode", "decode", "prefill"):
                part_dir = os.path.join(args.model_dir, suffix)
                if not os.path.exists(part_dir):
                    continue
                test(
                    f"{args.model_name}-{args.model_size}_{suffix}",
                    part_dir,
                    args.output_dir,
                    profile,
                    prefix=args.model_name,
                )
    print(
        f"\n=== Build/test completed. Peak memory: {monitor.peak_memory_mb:.2f} MB ==="
    )
