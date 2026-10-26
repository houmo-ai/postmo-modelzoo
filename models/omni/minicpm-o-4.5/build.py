#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: build.py
# Description:
#   Compile MiniCPM-o-4.5 offline or stream HMONNX components and compare them with goldens.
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
import argparse
import multiprocessing
import shutil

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
assert HOUMO_TARGET == "xh2", "Only supported xh2!"
HOUMO_CORE_NUM = int(os.getenv("HOUMO_CORE_NUM", 2))
GOLDEN_THRESH = 0.98
# LLM prefill chunk per export mode when --prefill_length is not given. The
# full-duplex stream prefills a few tokens per 1 s unit, so a small chunk wastes
# less padding; config.yaml ``prefill_length`` is the offline value.
DEFAULT_STREAM_PREFILL_LENGTH = 64
# TTS KV cache capacity per export mode. Offline speaks the whole reply in one
# pass (condition + every code); the stream TTS restarts its cache mid-turn,
# so the smaller capacity is faster per step.
TTS_CONTEXT_LENGTH = {"offline": 4096, "stream": 2048}
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.yaml")


def sanitize_name(name: str):
    return name.replace(":", "_").replace("/", "_")


def find_model_onnx(model_dir: str, pattern: str = "*.onnx", graph_name: str = None):
    """Find the only ONNX graph exported for a model component."""
    onnx_files = find_hmonnx_file(model_dir, pattern=pattern, return_type="list")
    if graph_name is not None:
        # Match the graph token after "_stream_", not the component prefix:
        # "flow_frontend" would also match "...flow_frontend_stream_flow_prompt...".
        token = f"_stream_{graph_name}_"
        onnx_files = [path for path in onnx_files if token in os.path.basename(path)]
    if len(onnx_files) != 1:
        raise RuntimeError(
            f"Expected exactly one ONNX file in {model_dir} with pattern {pattern}, "
            f"found {len(onnx_files)}: {onnx_files}"
        )
    return onnx_files[0]


def build_component(component: str, model_dir: str, model_name: str, model_size: str, options: dict, mode: str):
    """Build one component; HiFT and the stream Token2Wav Flow components export two graphs each."""
    component_dir = os.path.join(model_dir, component)
    if component == "token2wav_hift":
        for part in ("part1", "part2"):
            Xh2Exec.build_from_hmonnx(
                hmonnx=find_model_onnx(component_dir, pattern=f"*_{part}_*.onnx"),
                hmm_name=f"{model_name}-{model_size}_{component}_{part}",
                **options,
            )
        return
    if mode == "stream" and component in ("token2wav_flow_frontend", "token2wav_flow_decoder"):
        graph_names = {
            "token2wav_flow_frontend": ("flow_frontend", "flow_prompt"),
            "token2wav_flow_decoder": ("flow_estimator_step", "flow_prompt"),
        }[component]
        output_names = {
            "flow_frontend": "frontend",
            "flow_estimator_step": "estimator",
            "flow_prompt": "prompt",
        }
        for graph_name in graph_names:
            Xh2Exec.build_from_hmonnx(
                hmonnx=find_model_onnx(component_dir, graph_name=graph_name),
                hmm_name=f"{model_name}-{model_size}_{component}_{output_names[graph_name]}",
                **options,
            )
        return
    Xh2Exec.build_from_hmonnx(
        hmonnx=find_model_onnx(component_dir),
        hmm_name=f"{model_name}-{model_size}_{component}",
        **options,
    )


def copy_embeddings(model_dir: str, output_dir: str) -> None:
    """Copy the exported embedding tables next to the HMMs, as the release package lays them out."""
    target = os.path.join(output_dir, "hmquant")
    if os.path.realpath(target) == os.path.realpath(model_dir):
        return
    os.makedirs(target, exist_ok=True)
    for name in ("quant_embedding.pt", "tts_text_embedding.pt", "tts_code_embedding.pt"):
        source = os.path.join(model_dir, name)
        if os.path.isfile(source):
            shutil.copy2(source, os.path.join(target, name))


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
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", dest="mode", type=str, default="offline", choices=["offline", "stream"], help="export mode of the HMONNX to build")
    parser.add_argument("--config", dest="config_path", type=str, default=DEFAULT_CONFIG_PATH, help="path to config.yaml")
    parser.add_argument("--model_dir", dest="model_dir", type=str, default=os.path.join("output", HOUMO_TARGET, "hmquant"), help="path to the HMONNX dir")
    parser.add_argument("--model_name", dest="model_name", type=str, default=None, help="output houmo model name")
    parser.add_argument("--batch", dest="batch", type=int, default=None, help="batch size")
    parser.add_argument("--ncore", dest="ncore", type=int, default=None, help="core number")
    parser.add_argument("--context_length", dest="context_length", type=int, default=None, help="context_length")
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, choices=[0, 1, 2], help="device number")
    parser.add_argument("--model_size", dest="model_size", type=str, default=None, help="model size")
    parser.add_argument("--j", dest="j", type=int, default=int(multiprocessing.cpu_count()*0.7), help="build parallel jobs")
    parser.add_argument("--stage", dest="stage", type=str, default="build", choices=["build", "test", "all"], help="build stage")
    parser.add_argument("--output_dir", dest="output_dir", type=str, default=os.path.join("output", HOUMO_TARGET), help="build output dir")
    parser.add_argument("--prefill_length", dest="prefill_length", type=int, default=None, help=f"prefill_length (default: {DEFAULT_STREAM_PREFILL_LENGTH} for stream, config.yaml prefill_length or 256 for offline)")
    parser.add_argument("--enable_xh2_stable_output", dest="enable_xh2_stable_output", action="store_true", help="enable xh2 stable output")
    parser.add_argument("--flash_attention", dest="flash_attention", nargs=2, type=int, default=(2, 0), help="FlashAttention modes for LLM and non-LLM; both support 0/1/2")
    # fmt: on

    args = parser.parse_args()
    default_model_size, default_model_name, model_configs = get_model_configs(args.config_path)
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    args.ncore = first_not_none(args.ncore, model_config.get("ncore", HOUMO_CORE_NUM))
    args.batch = first_not_none(args.batch, model_config.get("batch", 1))
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 0))
    if args.prefill_length is None:
        args.prefill_length = (
            DEFAULT_STREAM_PREFILL_LENGTH if args.mode == "stream" else model_config.get("prefill_length", 256)
        )
    if args.context_length is None:
        args.context_length = parse_context_length(model_config.get("context_length", "4k"))
    if args.context_length < 2048:
        _, others_flash_attention = args.flash_attention
        args.flash_attention = (0, others_flash_attention)
    return args


def test(model_name, model_dir, output_dir, profile, batch=1, prefix=None, ndevice=1, golden_graph=None):
    import tcim_lite

    print(f"\n===> {model_name} test start...")
    # load model
    model_path = os.path.join(output_dir, f"{model_name}.hmm")
    start = time.time()
    if ndevice == 2 and model_name in ["minicpm-o-4.5_prefill", "minicpm-o-4.5_decode"]:
        llm_dev_manager = tcim_lite.runtime.DevManager([0, 1], "Xh2HalBackend")
        option = tcim_lite.runtime.Option(llm_dev_manager)
        model_path = os.path.join(output_dir, f"{model_name}.hmms")
        print(model_path)
        module = tcim_lite.runtime.load(model_path, option=option)
    else:
        print(model_path)
        module = tcim_lite.runtime.load(model_path)
    profile["load"] = time.time() - start
    print(f'{model_name} load completed in {profile["load"]:.3f} s.', flush=True)

    # set input
    profile["set_input"] = 0
    if prefix is None:
        prefix = model_name
    if golden_graph is not None:
        prefix = os.path.splitext(os.path.basename(find_model_onnx(model_dir, graph_name=golden_graph)))[0]
    input_num = module.get_num_inputs()
    for id in range(input_num):
        input_name = module.get_input_name(id)
        input_info = module.get_input_info(input_name)
        print(
            f"input_info[{input_name}] shape = {input_info.shape}, dtype = {input_info.dtype}, format = {input_info.format.name}"
        )
        input_data_path = os.path.join(model_dir, f"hmquant_{prefix}_{sanitize_name(input_name)}_input.npy")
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
    for id in range(output_num):
        output_name = module.get_output_name(id)
        output_info = module.get_output_info(output_name)
        print(
            f"output_info[{output_name}] shape = {output_info.shape}, dtype = {output_info.dtype}, format = {output_info.format.name}"
        )
        start = time.time()
        output_data = module.get_output(output_name).numpy()
        profile["get_output"] += time.time() - start
        print(f"output[{output_name}] shape = {output_data.shape}, dtype = {output_data.dtype}")
        output_data_path = os.path.join(model_dir, f"hmquant_{prefix}_{sanitize_name(output_name)}_output.npy")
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
    print(f'{model_name} get {output_num} ouputs completed in {profile["get_output"]*1000:.3f} ms.')
    if not result_check:
        print("[error] result check failed.")
        exit(-1)
    print(f"<=== {model_name} test success.")


def get_component_model_dir(component: str) -> str:
    if component.startswith("token2wav_hift_part"):
        return "token2wav_hift"
    if component.startswith("token2wav_flow_decoder_"):
        return "token2wav_flow_decoder"
    if component.startswith("token2wav_flow_frontend_"):
        return "token2wav_flow_frontend"
    return component


if __name__ == "__main__":
    args = get_args()
    print(args)
    curdir = os.getcwd()
    model_dir = args.model_dir
    model_name = args.model_name
    output_dir = args.output_dir
    ncore = args.ncore
    batch = args.batch
    ndevice = args.ndevice
    context_length = args.context_length
    model_size = args.model_size
    j = args.j
    tso = args.enable_xh2_stable_output
    llm_flash_attention, other_flash_attention = args.flash_attention

    profile = {}

    with ProcessMemoryMonitor(interval=2, quiet=True) as monitor:
        # build model
        if args.stage == "build" or args.stage == "all":
            assert get_platform() == "x86_64", "Only supported for compilation on the x86_64 platform."

            common_options = {
                "output": output_dir,
                "ncore": ncore,
                "enable_xh2_stable_output": tso,
                "parallel_jobs": j,
            }
            component_options = {
                "prefill": {
                    "is_prefill": True,
                    "llm_opt": True,
                    "flash_attn": llm_flash_attention,
                    "context_length": context_length,
                    "prefill_length": args.prefill_length,
                    "ndevice": ndevice if ndevice else 1,
                },
                "decode": {
                    "llm_opt": True,
                    "llm_batch": batch,
                    "flash_attn": llm_flash_attention,
                    "context_length": context_length,
                    "ndevice": ndevice if ndevice else 1,
                },
                "tts_prefill": {
                    "is_prefill": True,
                    "llm_opt": True,
                    "context_length": TTS_CONTEXT_LENGTH[args.mode],
                    "ndevice": ndevice if ndevice else 1,
                },
                "tts_decode": {
                    "llm_opt": True,
                    "context_length": TTS_CONTEXT_LENGTH[args.mode],
                    "ndevice": ndevice if ndevice else 1,
                },
                "audio_prefill": {
                    "is_prefill": True,
                    "flash_attn": other_flash_attention,
                },
                "audio_decode": {"flash_attn": other_flash_attention},
                "visual": {"flash_attn": other_flash_attention},
                "audio": {"flash_attn": other_flash_attention},
            }
            components = [
                "prefill",
                "decode",
                "tts_prefill",
                "tts_decode",
                "visual",
                "speaker",
                "speech2tokenizer",
                "token2wav_flow_decoder",
                "token2wav_flow_frontend",
                "token2wav_hift",
            ]
            components.insert(5, "audio" if args.mode == "offline" else "audio_prefill")
            if args.mode == "stream":
                components.insert(6, "audio_decode")
            for component in components:
                options = {**common_options, **component_options.get(component, {})}
                build_component(component, model_dir, model_name, model_size, options, args.mode)
            copy_embeddings(model_dir, output_dir)

        # test model
        if args.stage == "test" or args.stage == "all":
            test_components = [
                "prefill",
                "decode",
                "tts_prefill",
                "tts_decode",
                "visual",
                "speaker",
                "speech2tokenizer",
                "token2wav_hift_part1",
                "token2wav_hift_part2",
            ]
            if args.mode == "stream":
                test_components[7:7] = [
                    "token2wav_flow_decoder_estimator",
                    "token2wav_flow_decoder_prompt",
                    "token2wav_flow_frontend_frontend",
                    "token2wav_flow_frontend_prompt",
                ]
            else:
                test_components[7:7] = ["token2wav_flow_decoder", "token2wav_flow_frontend"]
            test_components.insert(5, "audio" if args.mode == "offline" else "audio_prefill")
            if args.mode == "stream":
                test_components.insert(6, "audio_decode")
            for component in test_components:
                component_model_dir = get_component_model_dir(component)
                golden_graphs = {
                    "token2wav_flow_decoder_estimator": "flow_estimator_step",
                    "token2wav_flow_decoder_prompt": "flow_prompt",
                    "token2wav_flow_frontend_frontend": "flow_frontend",
                    "token2wav_flow_frontend_prompt": "flow_prompt",
                }
                test(
                    f"{model_name}-{model_size}_{component}",
                    os.path.join(model_dir, component_model_dir),
                    output_dir,
                    profile,
                    prefix=model_name,
                    batch=batch if component == "decode" else 1,
                    ndevice=ndevice if component in ("prefill", "decode") and ndevice else 1,
                    golden_graph=golden_graphs.get(component),
                )

    print(f"\n=== All builds completed. Peak memory: {monitor.peak_memory_mb:.2f} MB ===")
