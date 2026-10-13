# Copyright (c) 2025 HOUMO AI
#
# File: build.py
# Description:
#   Qwen3.5 Model Build and Test Tool - Python script for building and testing
#   Qwen3.5 models.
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
import json
import numpy as np
import time
import multiprocessing
import argparse
import glob
from dataclasses import dataclass
from pathlib import Path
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


def find_lora_dirs(model_dir: str) -> list[str]:
    """Return validated LoRA adapter directories in deterministic build order."""
    lora_root = os.path.join(model_dir, "lora")
    if not os.path.isdir(lora_root):
        raise FileNotFoundError(f"LoRA directory not found: {lora_root}")

    lora_dirs = sorted(
        path for path in glob.glob(os.path.join(lora_root, "*")) if os.path.isdir(path)
    )
    if not lora_dirs:
        raise FileNotFoundError(f"No LoRA adapter directory found under: {lora_root}")

    for lora_dir in lora_dirs:
        adapter_name = os.path.basename(lora_dir)
        prefill_dir = os.path.join(lora_dir, "prefill")
        decode_dirs = sorted(
            path
            for path in glob.glob(os.path.join(lora_dir, DECODE_DIR_PATTERN))
            if os.path.isdir(path)
        )
        if not os.path.isdir(prefill_dir):
            raise FileNotFoundError(
                f"LoRA adapter {adapter_name} prefill directory not found: {prefill_dir}"
            )
        if not decode_dirs:
            raise FileNotFoundError(
                f'No LoRA adapter {adapter_name} subdirectory containing "decode" found under: {lora_dir}'
            )
    return lora_dirs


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
    parser.add_argument("--model_dir", dest="model_dir", type=str, default=os.path.join("output", HOUMO_TARGET, "hmquant"), help="path to the model dir")
    parser.add_argument("--model_name", dest="model_name", type=str, default=None, help="output houmo model name")
    parser.add_argument("--model_size", dest="model_size", type=str, default=None, help="model size")
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, help="device number")
    parser.add_argument("--ncore", dest="ncore", type=int, default=None, help="core number")
    parser.add_argument("--batch", dest="batch", type=int, default=None, help="batch size")
    parser.add_argument("--context_length", dest="context_length", type=int, default=None, help="context_length")
    parser.add_argument("--prefill_length", dest="prefill_length", type=int, default=None, help="prefill_length")
    parser.add_argument("--j", dest="j", type=int, default=int(multiprocessing.cpu_count() * 0.7), help="build parallel jobs")
    parser.add_argument("--stage", dest="stage", type=str, default="build", choices=["build", "test", "all"], help="build stage")
    parser.add_argument("--output_dir", dest="output_dir", type=str, default=os.path.join("output", HOUMO_TARGET), help="build output dir")
    parser.add_argument("--flash_attention", dest="flash_attention", nargs=2, type=int, default=(2, 2), help="FlashAttention modes for LLM and ViT; both support 0/1/2")
    parser.add_argument("--enable_common_subgraph", dest="enable_common_subgraph", action="store_true", default=False, help="enable common subgraph optimization")
    parser.add_argument("--enable_xh2_stable_output", dest="enable_xh2_stable_output", action="store_true", default=False, help="enable stable output")
    parser.add_argument("--mtp", dest="mtp", action="store_true", default=False, help="enable mtp optimization")
    parser.add_argument("--lora", dest="lora", action="store_true", default=False, help="enable lora mode")
    parser.add_argument("--dflash", dest="dflash", action="store_true", default=False, help="enable dflash2 mode")
    parser.add_argument("--argmax", dest="argmax", action="store_true", default=False, help="compile + validate the standalone token-argmax HMMs (Scheme B; ONNX must be exported first via argmax/token_argmax.py --action export)")
    parser.add_argument("--argmax-only", dest="argmax_only", action="store_true", default=False, help="skip main-graph (prefill/decode/visual/MTP) compilation; compile only the requested auxiliary graphs (--argmax and/or --fused). Useful when main-graph HMMs are pre-downloaded")
    parser.add_argument("--argmax-vocab-size", dest="argmax_vocab_size", type=int, default=248320, help="vocab size the argmax HMMs are compiled for")
    parser.add_argument("--argmax-block-size", dest="argmax_block_size", type=int, default=512, help="block size the argmax HMMs are compiled for")
    parser.add_argument(
        "--argmax-seq-lens",
        dest="argmax_seq_lens",
        type=int,
        nargs="+",
        default=None,
        help="sequence lengths to compile argmax HMMs for; "
        "default: [1, 5] for MTP, [1] otherwise",
    )
    parser.add_argument(
        "--fused",
        dest="fused_onnx",
        type=str,
        action="append",
        default=None,
        help="compile a pre-composed fused (Scheme A) ONNX into an HMM. "
        "Value is 'onnx_path' or 'onnx_path=hmm_name' (repeatable). "
        "The ONNX must already be fused via argmax/token_argmax.py --action compose.",
    )
    parser.add_argument(
        "--fused-llm-opt",
        dest="fused_llm_opt",
        action="store_true",
        default=False,
        help="compile fused HMMs with llm_opt=True (int8 KV cache); "
        "leave unset for float16 cache (e.g. fused MTP draft)",
    )
    # fmt: on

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
    if args.dflash:
        default_hmquant = os.path.join("output", HOUMO_TARGET, "hmquant")
        if args.context_length is None:
            args.context_length = parse_context_length(
                "256k" if args.ndevice > 1 else "128k"
            )
        if args.model_dir == default_hmquant:
            # Match ptq.py outputs: hmquant_dflash2_{8k,128k,256k}.
            if args.context_length == 262144:
                dflash_suffix = "_256k"
            elif args.context_length == 131072:
                dflash_suffix = "_128k"
            else:
                dflash_suffix = "_8k"
            args.model_dir = os.path.join(
                "output", HOUMO_TARGET, f"hmquant_dflash2{dflash_suffix}"
            )
    if args.context_length is None:
        args.context_length = parse_context_length(
            model_config.get("context_length", "256k")
        )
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
        input_data_path = os.path.abspath(input_files[0]) if input_files else ""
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
    for index in range(output_num):
        output_name = module.get_output_name(index)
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
        output_files = glob.glob(
            f"{model_dir}/**/hmquant_*{sanitize_name(output_name)}*.npy", recursive=True
        )
        output_data_path = os.path.abspath(output_files[0]) if output_files else ""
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
        f'{model_name} get {output_num} outputs completed in {profile["get_output"]*1000:.3f} ms.'
    )
    if not result_check:
        print("[error] result check failed.")
        exit(-1)
    print(f"<=== {model_name} test success.")


def _first_existing_dir(model_dir: str, names: list[str]) -> str:
    for name in names:
        path = os.path.join(model_dir, name)
        if os.path.isdir(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        f"Directory not found under {model_dir}: {' or '.join(names)}"
    )


@dataclass(frozen=True)
class ModelDirs:
    """Resolved source directories for the main and optional draft graphs."""

    prefill: str
    decode: str
    visual: list[str]
    mtp_draft_prefill: str | None = None
    mtp_draft_decode: str | None = None
    dflash_draft_context: str | None = None
    dflash_draft_context_decode: str | None = None
    dflash_draft_decode: str | None = None


def discover_decode_dir(model_dir: str) -> str:
    decode_dirs = sorted(
        os.path.abspath(path)
        for path in glob.glob(os.path.join(model_dir, DECODE_DIR_PATTERN))
        if os.path.isdir(path)
        and not any(key in os.path.basename(path) for key in ["mtp", "draft"])
    )
    if not decode_dirs:
        raise FileNotFoundError(
            f'No non-MTP subdirectory containing "decode" found under: {model_dir}'
        )
    return decode_dirs[0]


def discover_model_dirs(
    model_dir: str, include_mtp: bool = False, include_dflash: bool = False
) -> ModelDirs:
    """Resolve the graph directories required by the selected build mode."""
    prefill_dir = _first_existing_dir(model_dir, ["prefill"])
    decode_dir = discover_decode_dir(model_dir)

    visual_dirs = discover_visual_dirs(model_dir)

    mtp_draft_prefill = None
    mtp_draft_decode = None
    if include_mtp:
        mtp_draft_prefill = _first_existing_dir(
            model_dir, ["mtp_draft_prefill", "draft_prefill"]
        )
        mtp_draft_decode = _first_existing_dir(
            model_dir, ["mtp_draft_decode", "draft_decode"]
        )

    dflash_draft_context = None
    dflash_draft_context_decode = None
    dflash_draft_decode = None
    if include_dflash:
        dflash_draft_context = _first_existing_dir(model_dir, ["dflash_draft_context"])
        dflash_draft_context_decode = _first_existing_dir(
            model_dir, ["dflash_draft_context_decode"]
        )
        dflash_draft_decode = _first_existing_dir(model_dir, ["dflash_draft_decode"])

    return ModelDirs(
        prefill=prefill_dir,
        decode=decode_dir,
        visual=visual_dirs,
        mtp_draft_prefill=mtp_draft_prefill,
        mtp_draft_decode=mtp_draft_decode,
        dflash_draft_context=dflash_draft_context,
        dflash_draft_context_decode=dflash_draft_context_decode,
        dflash_draft_decode=dflash_draft_decode,
    )


def discover_lora_model_dirs(model_dir: str) -> ModelDirs:
    """Resolve the single LoRA adapter currently activated for compilation."""
    lora_dirs = find_lora_dirs(model_dir)
    if len(lora_dirs) > 1:
        raise RuntimeError(
            f"Expected one LoRA adapter directory under {os.path.join(model_dir, 'lora')}, found: {lora_dirs}"
        )
    lora_dir = lora_dirs[0]
    visual_dirs = discover_visual_dirs(model_dir)
    return ModelDirs(
        prefill=os.path.abspath(os.path.join(lora_dir, "prefill")),
        decode=discover_decode_dir(lora_dir),
        visual=visual_dirs,
    )


def discover_visual_dirs(model_dir: str) -> list[str]:
    return sorted(
        os.path.abspath(path)
        for path in glob.glob(os.path.join(model_dir, "vis*"))
        if os.path.isdir(path)
        and any(key in os.path.basename(path) for key in ["vision", "visual"])
    )


def prepare_lora_build_dirs(model_dir: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Temporarily isolate adapters so the compiler sees exactly one per round."""
    lora_dirs = find_lora_dirs(model_dir)
    if len(lora_dirs) <= 1:
        return lora_dirs, []

    lora_root = os.path.join(model_dir, "lora")
    backup_dirs = []
    for lora_dir in lora_dirs:
        backup_dir = os.path.join(model_dir, os.path.basename(lora_dir))
        if os.path.exists(backup_dir):
            raise FileExistsError(f"LoRA backup directory already exists: {backup_dir}")
        shutil.move(lora_dir, backup_dir)
        backup_dirs.append((backup_dir, lora_dir))

    os.makedirs(lora_root, exist_ok=True)
    return [backup_dir for backup_dir, _ in backup_dirs], backup_dirs


def restore_lora_build_dirs(backup_dirs: list[tuple[str, str]]) -> None:
    """Restore all temporarily isolated adapters to the original LoRA tree."""
    for backup_dir, lora_dir in backup_dirs:
        if os.path.exists(lora_dir):
            shutil.move(lora_dir, backup_dir)
    for backup_dir, lora_dir in backup_dirs:
        if os.path.exists(backup_dir):
            os.makedirs(os.path.dirname(lora_dir), exist_ok=True)
            shutil.move(backup_dir, lora_dir)


def rename_lora_input_dirs(
    output_dir: str, model_name: str, model_size: str, adapter_name: str
) -> None:
    """Preserve the generated LoRA inputs under adapter-specific names."""
    adapter_suffix = sanitize_name(adapter_name)
    for stage in ["prefill", "decode"]:
        source_dir = os.path.join(
            output_dir, f"{model_name}-{model_size}_{stage}_lora_input"
        )
        if not os.path.exists(source_dir):
            continue
        target_dir = os.path.join(
            output_dir, f"{model_name}-{model_size}_{adapter_suffix}_{stage}_lora_input"
        )
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        shutil.move(source_dir, target_dir)


def remove_lora_compile_results(
    output_dir: str, model_name: str, model_size: str
) -> None:
    """Remove same-name HMM results so a LoRA round cannot reuse another adapter."""
    if not os.path.isdir(output_dir):
        return
    hmm_names = {
        f"{model_name}-{model_size}_{stage}" for stage in ["prefill", "decode"]
    }
    for file_name in os.listdir(output_dir):
        result_path = os.path.join(output_dir, file_name)
        if os.path.isfile(result_path) and os.path.splitext(file_name)[0] in hmm_names:
            os.remove(result_path)


def enable_lora_build_params(build_tasks: list[dict]) -> None:
    """Request runtime-switchable LoRA inputs for the main prefill/decode graphs."""
    for build_kwargs in build_tasks:
        if build_kwargs["hmm_name"].endswith(("_prefill", "_decode")):
            build_kwargs["enable_bundle_lora_param"] = True


def create_mtp_build_tasks(
    model_dirs: ModelDirs,
    model_name: str,
    model_size: str,
    llm_flash_attention: int,
    ndevice: int,
    context_length: int,
) -> list[dict]:
    return [
        {
            "is_prefill": True,
            "hmonnx": find_hmonnx_file(model_dirs.mtp_draft_prefill),
            "hmm_name": f"{model_name}-{model_size}_prefill_mtp",
            "flash_attn": llm_flash_attention,
            "context_length": context_length,
            "ndevice": ndevice,
        },
        {
            "hmonnx": find_hmonnx_file(model_dirs.mtp_draft_decode),
            "hmm_name": f"{model_name}-{model_size}_decode_mtp",
            "flash_attn": llm_flash_attention,
            "context_length": context_length,
            "ndevice": ndevice,
        },
    ]


def create_dflash_build_tasks(
    model_dirs: ModelDirs,
    model_name: str,
    model_size: str,
    llm_flash_attention: int,
    ndevice: int,
    context_length: int,
) -> list[dict]:
    """Create the three DFlash2 draft build tasks (context/context_decode/decode)."""
    return [
        {
            "is_prefill": True,
            "hmonnx": find_hmonnx_file(model_dirs.dflash_draft_context),
            "hmm_name": f"{model_name}-{model_size}_dflash_draft_context",
            "flash_attn": llm_flash_attention,
            "context_length": context_length,
            "ndevice": ndevice,
        },
        {
            "is_prefill": True,
            "hmonnx": find_hmonnx_file(model_dirs.dflash_draft_context_decode),
            "hmm_name": f"{model_name}-{model_size}_dflash_draft_context_decode",
            "flash_attn": llm_flash_attention,
            "context_length": context_length,
            "ndevice": ndevice,
        },
        {
            # Draft decode KV and attn_mask are a fixed window (2320), not
            # the target context. Passing context_length makes the compiler
            # reshape attn_mask to (1, 1, block, context_length).
            "hmonnx": find_hmonnx_file(model_dirs.dflash_draft_decode),
            "hmm_name": f"{model_name}-{model_size}_dflash_draft_decode",
            "llm_batch": 1,
            "flash_attn": 0,
            "ndevice": ndevice,
        },
    ]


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
            "enable_common_subgraph": (
                args.enable_common_subgraph if not args.mtp else False
            ),
            "enable_xh2_stable_output": args.enable_xh2_stable_output,
            "llm_opt": True,
        },
        {
            "hmonnx": find_hmonnx_file(model_dirs.decode),
            "hmm_name": f"{model_name}-{model_size}_decode",
            "llm_batch": args.batch if not args.mtp else 1,
            "flash_attn": llm_flash_attention,
            "context_length": args.context_length,
            "ndevice": args.ndevice,
            "enable_xh2_stable_output": args.enable_xh2_stable_output,
            "llm_opt": True,
        },
    ]


def create_visual_build_tasks(
    model_dir: str,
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
        for visual_dir in discover_visual_dirs(model_dir)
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


def build_lora_adapters(
    lora_build_dirs: list[str],
    lora_backup_dirs: list[tuple[str, str]],
    model_dir: str,
    output_dir: str,
    model_name: str,
    model_size: str,
    run_build,
) -> ModelDirs:
    """Compile every LoRA adapter while retaining only the final main HMM files."""
    if not lora_backup_dirs:
        remove_lora_compile_results(output_dir, model_name, model_size)
        model_dirs = run_build()
        adapter_name = os.path.basename(lora_build_dirs[0])
        rename_lora_input_dirs(output_dir, model_name, model_size, adapter_name)
        return model_dirs

    try:
        return build_backed_up_lora_adapters(
            lora_build_dirs, model_dir, output_dir, model_name, model_size, run_build
        )
    finally:
        restore_lora_build_dirs(lora_backup_dirs)


def build_backed_up_lora_adapters(
    lora_build_dirs: list[str],
    model_dir: str,
    output_dir: str,
    model_name: str,
    model_size: str,
    run_build,
) -> ModelDirs:
    """Activate, compile, and deactivate each isolated adapter in turn."""
    model_dirs = None
    for lora_build_dir in lora_build_dirs:
        adapter_name = os.path.basename(lora_build_dir)
        active_lora_dir = os.path.join(model_dir, "lora", adapter_name)
        print(f"\n===> LoRA adapter build start: {lora_build_dir}")
        shutil.move(lora_build_dir, active_lora_dir)
        try:
            remove_lora_compile_results(output_dir, model_name, model_size)
            model_dirs = run_build()
        finally:
            rename_lora_input_dirs(output_dir, model_name, model_size, adapter_name)
            shutil.move(active_lora_dir, lora_build_dir)
    return model_dirs


def _get_visual_model_name(model_name: str, model_size: str, visual_dir: str) -> str:
    folder_name = os.path.basename(visual_dir)
    if "_" not in folder_name:
        return f"{model_name}-{model_size}_visual"

    resolution_suffix = folder_name.split("_", 1)[1]
    return f"{model_name}-{model_size}_visual_{resolution_suffix}"


def build_argmax(
    *,
    output_dir: str,
    model_name: str,
    model_size: str,
    ncore: int,
    j: int,
    vocab_size: int,
    block_size: int,
    seq_lens: list[int],
    target: str = "xh2",
) -> list[Path]:
    """Compile + validate the standalone block_offset_i16 token-argmax HMMs.

    The argmax ONNX must already exist (produce it separately with
    ``argmax/token_argmax.py --action export``); this step only compiles and
    then validates the compiled HMM against boundary cases.  One HMM is
    produced per requested ``seq_len`` (typically ``[1]`` for a plain decode,
    or ``[1, 5]`` for MTP draft + verify).  Returns the compiled ``.hmm``
    paths.
    """
    from argmax.token_argmax import action_validate

    hmm_dir = Path(output_dir) / "token_argmax"
    hmm_dir.mkdir(parents=True, exist_ok=True)
    built: list[Path] = []
    for seq_len in seq_lens:
        name = f"{model_name}-{model_size}_token_argmax_s{seq_len}"
        onnx_path = hmm_dir / f"{name}.onnx"
        hmm_path = hmm_dir / f"{name}.hmm"

        if not onnx_path.exists():
            raise FileNotFoundError(
                f"argmax ONNX not found: {onnx_path}\n"
                "Export it first with, e.g.:\n"
                f"  python3 argmax/token_argmax.py --action export "
                f"--output-onnx {onnx_path} "
                f"--vocab-size {vocab_size} --block-size {block_size} "
                f"--seq-len {seq_len}"
            )

        validate_args = argparse.Namespace(
            argmax_onnx=str(onnx_path),
            argmax_hmm=str(hmm_path),
            hmm_name=name,
            ncore=ncore,
            target=target,
            output_dir=str(hmm_dir),
            work_dir=None,
            llm_opt=True,
            parallel_jobs=j,
            vocab_size=vocab_size,
            block_size=block_size,
            seed=0,
            batch_size=1,
            seq_len=seq_len,
            output_root=str(hmm_dir),
            timestamp="",
            device_id=0,
            input_name="logits",
            inv_block_output="token_inv_block",
            inv_offset_output="token_inv_offset",
            compile=True,
            compile_only=False,
        )
        print(f"\n===> {name} compile + validate start...")
        result = action_validate(validate_args)
        if not result["passed"]:
            raise RuntimeError(
                f"{name} token-argmax validation failed: "
                f"{json.dumps(result['cases'], ensure_ascii=False)}"
            )
        built.append(hmm_path)
    return built


def build_fused(
    *,
    fused_onnx: list[str],
    output_dir: str,
    model_name: str,
    model_size: str,
    ncore: int,
    j: int,
    context_length: int,
    flash_attention: int,
    llm_opt: bool,
    ndevice: int = 1,
) -> list[Path]:
    """Compile pre-composed fused (Scheme A) ONNX graphs into HMMs.

    Each ``fused_onnx`` entry is ``onnx_path`` or ``onnx_path=hmm_name``.  The
    fused ONNX must already be produced by ``argmax/token_argmax.py
    --action compose`` (this step only compiles).  Returns the compiled
    ``.hmm`` paths.
    """
    if not fused_onnx:
        return []
    built: list[Path] = []
    for entry in fused_onnx:
        if "=" in entry:
            onnx_path, hmm_name = entry.rsplit("=", 1)
        else:
            onnx_path = entry
            hmm_name = os.path.splitext(os.path.basename(entry))[0]
        onnx_path = Path(onnx_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(
                f"fused ONNX not found: {onnx_path}\n"
                "Produce it first with, e.g.:\n"
                "  python3 argmax/token_argmax.py --action compose "
                "--base-onnx <decode.onnx> --argmax-onnx <argmax.onnx> "
                f"--output-onnx {onnx_path} --output-prefix <prefix>"
            )
        fused_dir = Path(output_dir) / "fused"
        fused_dir.mkdir(parents=True, exist_ok=True)
        hmm_path = fused_dir / f"{hmm_name}.hmm"
        print(f"\n===> {hmm_name} fused compile start...")
        Xh2Exec.build_from_hmonnx(
            output=str(fused_dir),
            ncore=ncore,
            parallel_jobs=j,
            hmonnx=str(onnx_path),
            hmm_name=hmm_name,
            flash_attn=flash_attention,
            context_length=context_length,
            ndevice=ndevice,
            llm_opt=llm_opt,
        )
        built.append(hmm_path)
    return built


def run_build_stage(args: argparse.Namespace) -> ModelDirs | None:
    """Build the selected main, visual, draft, and auxiliary model graphs."""
    model_dir = args.model_dir
    model_name = args.model_name
    model_size = args.model_size
    output_dir = args.output_dir
    ncore = args.ncore
    ndevice = args.ndevice
    j = args.j
    llm_flash_attention, vit_flash_attention = args.flash_attention
    model_dirs = None
    assert (
        get_platform() == "x86_64"
    ), "Only supported for compilation on the x86_64 platform."

    def run_build() -> ModelDirs:
        # LoRA calls this function once per activated adapter. Standard builds
        # call it once with the model-level prefill and decode directories.
        current_model_dirs = (
            discover_lora_model_dirs(model_dir)
            if args.lora
            # MTP drafts are compiled once after the main/LoRA graphs.
            else discover_model_dirs(
                model_dir, include_mtp=False, include_dflash=args.dflash
            )
        )
        build_tasks = create_main_build_tasks(
            current_model_dirs,
            model_name,
            model_size,
            args,
            llm_flash_attention,
        )
        if args.lora:
            enable_lora_build_params(build_tasks)
        if args.dflash and not args.lora:
            build_tasks.extend(
                create_dflash_build_tasks(
                    current_model_dirs,
                    model_name,
                    model_size,
                    llm_flash_attention,
                    ndevice,
                    args.context_length,
                )
            )
        execute_build_tasks(build_tasks, output_dir, ncore, j)
        return current_model_dirs

    if not args.argmax_only:
        # Visual graphs are adapter-independent and therefore compile only once.
        visual_tasks = create_visual_build_tasks(
            model_dir, model_name, model_size, vit_flash_attention
        )
        execute_build_tasks(visual_tasks, output_dir, ncore, j)

        if args.lora:
            # The LoRA helper owns adapter isolation, per-adapter compilation,
            # input archival, and restoration of the original directory tree.
            lora_build_dirs, lora_backup_dirs = prepare_lora_build_dirs(model_dir)
            model_dirs = build_lora_adapters(
                lora_build_dirs,
                lora_backup_dirs,
                model_dir,
                output_dir,
                model_name,
                model_size,
                run_build,
            )
        else:
            model_dirs = run_build()

        if args.mtp:
            # MTP draft graphs are also adapter-independent and compile after
            # the main graphs, even when the main graphs use LoRA.
            draft_model_dirs = discover_model_dirs(model_dir, include_mtp=True)
            draft_tasks = create_mtp_build_tasks(
                draft_model_dirs,
                model_name,
                model_size,
                llm_flash_attention,
                ndevice,
                args.context_length,
            )
            execute_build_tasks(draft_tasks, output_dir, ncore, j)

    if args.argmax:
        build_argmax(
            output_dir=output_dir,
            model_name=model_name,
            model_size=model_size,
            ncore=ncore,
            j=j,
            vocab_size=args.argmax_vocab_size,
            block_size=args.argmax_block_size,
            seq_lens=args.argmax_seq_lens or ([1, 5] if args.mtp else [1]),
        )

    if args.fused_onnx:
        build_fused(
            fused_onnx=args.fused_onnx,
            output_dir=output_dir,
            model_name=model_name,
            model_size=model_size,
            ncore=ncore,
            j=j,
            context_length=args.context_length,
            flash_attention=llm_flash_attention,
            llm_opt=args.fused_llm_opt,
            ndevice=ndevice,
        )

    return model_dirs


def run_test_stage(args: argparse.Namespace, model_dirs: ModelDirs | None) -> None:
    """Run golden-data validation for the main and visual compiled models."""
    if model_dirs is None:
        model_dirs = (
            discover_lora_model_dirs(args.model_dir)
            if args.lora
            else discover_model_dirs(
                args.model_dir, include_mtp=args.mtp, include_dflash=args.dflash
            )
        )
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
