# Copyright (c) 2026 HOUMO AI
#
# File: build.py
# Description:
#   Compile and validate Xing4.0 Prefill and Decode XH2 HMM models.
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

"""Compile Xing4.0 HMONNX graphs and validate their XH2 HMM outputs."""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import shutil
from pathlib import Path

import numpy as np


MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = str(MODEL_DIR / "config.yaml")
GOLDEN_THRESH = 0.98


def find_export(model_dir: Path) -> Path:
    root = model_dir.expanduser().resolve()
    candidates = ([root] if (root / "golden_meta_info.json").is_file() else [])
    candidates.extend(path.parent for path in root.glob("hmquant*/golden_meta_info.json"))
    if len(candidates) != 1:
        raise ValueError(f"expected one Xing export under {root}, found {len(candidates)}")
    return candidates[0]


def build_plan(args: argparse.Namespace) -> list[dict]:
    export_dir = find_export(Path(args.model_dir))
    metadata = json.loads((export_dir / "golden_meta_info.json").read_text(encoding="utf-8"))
    config = metadata.get("model_config", {})
    if config.get("model_type") != "Xing4_0ForCausalLM":
        raise ValueError("model_dir does not contain a Xing4.0 export")
    capacity = int(config["context_max_length"])
    context_length = capacity if args.context_length is None else args.context_length
    max_context_length = int(config.get("max_pe_length", capacity))
    prefill_length = int(config["prefill_chunk_length"]) if args.prefill_length is None else args.prefill_length
    if not 0 < prefill_length <= context_length <= max_context_length:
        raise ValueError(
            f"require 0 < prefill_length <= context_length <= {max_context_length}; "
            f"got prefill_length={prefill_length}, context_length={context_length}"
        )
    for name in ("ncore", "ndevice", "j"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if not args.model_name or not args.model_size or any(
        separator in value
        for value in (args.model_name, args.model_size)
        for separator in ("/", "\\")
    ):
        raise ValueError("model_name and model_size must be non-empty filename components")
    tasks = []
    for stage in ("prefill", "decode"):
        graph = (export_dir / metadata[f"{stage}_hmonnx"]).resolve()
        if not graph.is_relative_to(export_dir) or not graph.is_file():
            raise ValueError(f"invalid {stage} HMONNX path: {graph}")
        task = {
            "hmonnx": str(graph),
            "output": str(Path(args.output_dir).expanduser().resolve()),
            "hmm_name": f"{args.model_name}-{args.model_size}_{stage}",
            "ncore": args.ncore,
            "ndevice": args.ndevice,
            "parallel_jobs": args.j,
            "flash_attn": args.flash_attention if context_length >= 2048 else 0,
            "context_length": context_length,
            "llm_opt": True,
            "enable_common_subgraph": args.enable_common_subgraph,
            "enable_xh2_stable_output": args.enable_xh2_stable_output,
        }
        if stage == "prefill":
            task.update(is_prefill=True, prefill_length=prefill_length)
        else:
            task["llm_batch"] = 1
        tasks.append(task)
    return tasks


def _copy_runtime_resources(export_dir: Path, output_dir: Path) -> None:
    hf_config = export_dir / "hf_config"
    embedding = export_dir / "quant_embedding.pt"
    if not hf_config.is_dir():
        raise FileNotFoundError(f"export is missing tokenizer resources: {hf_config}")
    if not embedding.is_file():
        raise FileNotFoundError(f"export is missing token embedding: {embedding}")
    destination = output_dir / "hmquant"
    destination.mkdir(parents=True, exist_ok=True)
    target_config = destination / "hf_config"
    if hf_config.resolve() != target_config.resolve():
        shutil.copytree(hf_config, target_config, dirs_exist_ok=True)
    target_embedding = destination / "quant_embedding.pt"
    if embedding.resolve() != target_embedding.resolve():
        shutil.copy2(embedding, target_embedding)


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", type=str, default=DEFAULT_CONFIG_PATH, help="path to config.yaml")
    parser.add_argument("--model_dir", default=str(MODEL_DIR / "output" / "xh2" / "hmquant"), help="export directory")
    parser.add_argument("--output_dir", default=None, help="HMM output directory")
    parser.add_argument(
        "--golden_dir", default=None,
        help="Golden .npy root containing prefill/ and decode/; defaults to the export directory",
    )
    parser.add_argument("--model_name", default=None, help="output model name")
    parser.add_argument("--model_size", default=None, help="output model size")
    parser.add_argument("--context_length", type=int, default=None, help="compiled context length")
    parser.add_argument("--prefill_length", type=int, default=None, help="compiled Prefill chunk length")
    parser.add_argument("--ncore", type=int, default=None)
    parser.add_argument("--ndevice", type=int, default=None)
    parser.add_argument("--j", type=int, default=max(1, int(multiprocessing.cpu_count() * 0.7)))
    parser.add_argument("--stage", choices=("build", "test", "all"), default="build", help="build, validate, or both")
    parser.add_argument("--flash_attention", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--enable_common_subgraph", action="store_true", default=False, help="enable common subgraph optimization")
    parser.add_argument("--enable_xh2_stable_output", action="store_true", default=False, help="enable stable output")
    return resolve_config(parser.parse_args())


def _golden_file(stage_dir: Path, tensor_name: str) -> Path:
    safe_name = tensor_name.replace(":", "_").replace("/", "_")
    for directory in (stage_dir / "step_0", stage_dir):
        path = directory / f"{safe_name}.npy"
        if path.is_file():
            return path
    matches = sorted(stage_dir.rglob(f"hmquant_*_{safe_name}_*.npy"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one Golden .npy for {tensor_name!r} under {stage_dir}, "
            f"found {len(matches)}"
        )
    return matches[0]


def _cosine_similarity(reference: np.ndarray, actual: np.ndarray) -> float:
    reference_flat = reference.astype(np.float64, copy=False).ravel()
    actual_flat = actual.astype(np.float64, copy=False).ravel()
    reference_norm = np.linalg.norm(reference_flat)
    actual_norm = np.linalg.norm(actual_flat)
    if reference_norm == 0 or actual_norm == 0:
        return 0.0
    return float(np.dot(reference_flat, actual_flat) / (reference_norm * actual_norm))


def test_model(model_name: str, stage_dir: Path, output_dir: Path, ndevice: int) -> None:
    import tcim_lite

    if not any(stage_dir.rglob("*.npy")):
        raise FileNotFoundError(f"Golden .npy files are missing under {stage_dir}")
    extension = ".hmms" if ndevice > 1 else ".hmm"
    model_path = output_dir / f"{model_name}{extension}"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    print(f"Testing {model_name}: {model_path}", flush=True)
    runtime = tcim_lite.runtime
    metadata = json.loads(runtime.load_model_info(str(model_path)))
    def tensor_info(item):
        return item.get("info", item)

    inputs = {tensor_info(item)["name"]: tensor_info(item) for item in metadata["input"]}
    outputs = {tensor_info(item)["name"]: tensor_info(item) for item in metadata["output"]}
    cache_outputs = {
        name: name.removesuffix("_output") + "_input"
        for name in outputs
        if name.endswith(("_kcache_output", "_vcache_output"))
        and name.removesuffix("_output") + "_input" in inputs
    }
    manager = runtime.WeightManager(0) if ndevice == 1 else runtime.WeightManager(
        runtime.DevManager(list(range(ndevice)), "Xh2HalBackend")
    )
    option = runtime.Option(manager)
    module = runtime.load(str(model_path), option=option)

    def layout(info):
        # Include per-device layouts for compound TP tensors.
        return json.dumps({key: value for key, value in info.items() if key != "name"}, sort_keys=True)

    scratch_buffers = {}
    for output_name, input_name in cache_outputs.items():
        if layout(outputs[output_name]) == layout(inputs[input_name]):
            buffer = module.get_dev_input(input_name)
        else:
            key = layout(outputs[output_name])
            if key not in scratch_buffers:
                scratch_buffers[key] = module.get_dev_output(output_name)
            buffer = scratch_buffers[key]
        module.set_dev_output(output_name, buffer)
    print(
        f"Cache validation uses in-place inputs; {len(cache_outputs)} cache outputs "
        f"reuse inputs or {len(scratch_buffers)} scratch buffer(s).",
        flush=True,
    )
    for index in range(module.get_num_inputs()):
        name = module.get_input_name(index)
        info = module.get_input_info(name)
        golden_path = _golden_file(stage_dir, name)
        golden = np.load(golden_path).astype(info.dtype, copy=False)
        if tuple(golden.shape) != tuple(info.shape):
            raise ValueError(
                f"input {name!r} shape mismatch: Golden {golden.shape}, HMM {info.shape}"
            )
        module.set_input(name, golden)

    module.run()
    module.sync()

    failures = []
    for index in range(module.get_num_outputs()):
        name = module.get_output_name(index)
        if name in cache_outputs:
            # The scratch output is overwritten by later layers. KVCache
            # updates the persistent input in place, retaining each layer.
            actual = module.get_dev_input(cache_outputs[name]).to_host(True).numpy()
        else:
            actual = module.get_output(name).numpy()
        reference = np.load(_golden_file(stage_dir, name))
        if reference.shape != actual.shape:
            raise ValueError(
                f"output {name!r} shape mismatch: Golden {reference.shape}, HMM {actual.shape}"
            )
        exact = np.array_equal(reference, actual)
        similarity = 1.0 if exact else _cosine_similarity(reference, actual)
        print(f"  {name}: exact={exact}, cosine_similarity={similarity:.6f}", flush=True)
        if not exact and (not np.isfinite(similarity) or similarity < GOLDEN_THRESH):
            failures.append(f"output {name!r} similarity {similarity:.6f} is below {GOLDEN_THRESH}")
    if failures:
        raise ValueError("Golden comparisons failed:\n" + "\n".join(failures))
    print(f"{model_name} test passed", flush=True)


def resolve_config(args: argparse.Namespace) -> argparse.Namespace:
    import yaml

    config_path = Path(args.config_path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    model_config = config.get("model_configs", {}).get(args.model_name, {}).get(args.model_size)
    if model_config is None:
        raise ValueError(f"unsupported model {args.model_name}-{args.model_size} in {config_path}")

    if args.ncore is None:
        configured_ncore = model_config.get("ncore")
        args.ncore = int(configured_ncore if configured_ncore is not None else os.getenv("HOUMO_CORE_NUM", "2"))
    if args.ncore <= 0:
        raise ValueError("ncore must be positive")

    for name, fallback in (
        ("ndevice", 1),
        ("prefill_length", None),
        ("context_length", None),
    ):
        if getattr(args, name) is None:
            setattr(args, name, model_config.get(name, fallback))
    if args.context_length is not None:
        value = str(args.context_length).strip().lower()
        args.context_length = int(float(value[:-1]) * 1024) if value.endswith("k") else int(value)
    if args.flash_attention not in (0, 1, 2):
        raise ValueError("flash_attention must be 0, 1 or 2")
    for name, fallback in (
        ("output_dir", "output/xh2"),
    ):
        if getattr(args, name) is None:
            path = Path(model_config.get(name, fallback)).expanduser()
            if not path.is_absolute():
                path = config_path.parent / path
            setattr(args, name, str(path.resolve()))
    args.config_path = str(config_path)
    return args


def main() -> None:
    args = get_args()
    if os.getenv("HOUMO_TARGET") != "xh2":
        raise RuntimeError("Xing4.0 build/test requires HOUMO_TARGET=xh2; source env.sh first")
    output_dir = Path(args.output_dir).expanduser().resolve()

    if args.stage in ("build", "all"):
        tasks = build_plan(args)
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("Xing4.0 XH2 compilation requires Linux x86_64")
        from hmatc.exec.xh2_exec import Xh2Exec

        output_dir.mkdir(parents=True, exist_ok=True)
        for task in tasks:
            print(
                f"Compiling {task['hmm_name']}: context_length={task['context_length']}, "
                f"ncore={task['ncore']}, ndevice={task['ndevice']}, jobs={task['parallel_jobs']}",
                flush=True,
            )
            Xh2Exec.build_from_hmonnx(**task)
            artifacts = [output_dir / f"{task['hmm_name']}{suffix}" for suffix in (".hmm", ".hmms")]
            if not any(path.is_file() for path in artifacts):
                raise FileNotFoundError(f"compiler produced no HMM for {task['hmm_name']} under {output_dir}")
        _copy_runtime_resources(find_export(Path(args.model_dir)), output_dir)
        print(f"HMM artifacts: {output_dir}")

    if args.stage in ("test", "all"):
        golden_dir = (
            Path(args.golden_dir).expanduser().resolve()
            if args.golden_dir else find_export(Path(args.model_dir))
        )
        failed_stages = []
        for stage in ("prefill", "decode"):
            worker = multiprocessing.get_context("spawn").Process(target=test_model, args=(
                f"{args.model_name}-{args.model_size}_{stage}",
                golden_dir / stage,
                output_dir,
                args.ndevice,
            ))
            worker.start()
            worker.join()
            if worker.exitcode != 0:
                failed_stages.append(f"{stage} (exit code {worker.exitcode})")
        if failed_stages:
            raise RuntimeError("Golden test failed: " + ", ".join(failed_stages))


if __name__ == "__main__":
    main()
