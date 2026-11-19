# Copyright (c) 2026 HOUMO AI
#
# File: build.py
# Description:
#   Compile and validate Qwen3.8-Flash-Next Visual, Prefill and Decode XH2 HMM models.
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

"""Compile Qwen3.8-Flash-Next HMONNX graphs and validate their XH2 HMM outputs."""

from __future__ import annotations

import argparse
import copy
import re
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
    def has_components(path):
        return any((path / stage).is_dir() for stage in ("prefill", "decode")) or any(path.glob("visual_m*"))
    if has_components(root):
        return root
    candidates = [path for path in root.glob("hmquant*") if path.is_dir() and has_components(path)]
    if len(candidates) != 1:
        raise ValueError(f"Expected one Qwen4 export with prefill/decode/visual_m* under {root}, found {candidates}")
    return candidates[0].resolve()


def find_hmonnx(directory: Path, *, components: bool = False) -> Path | list[Path]:
    """Find a single graph, or the ordered ABI2 Visual component chain."""
    if components:
        blocks = sorted(directory.glob('block_*.onnx'), key=lambda p: p.name)
        if not blocks and not (directory / 'stem.onnx').exists() and not (directory / 'merger.onnx').exists():
            return [find_hmonnx(directory)]
        numbered = []
        for path in blocks:
            match = re.fullmatch(r'block_(\d+)\.onnx', path.name)
            if match is None:
                raise ValueError(f'Invalid Visual block name: {path}')
            numbered.append((int(match[1]), path))
        numbered.sort()
        if not numbered or [index for index, _ in numbered] != list(range(len(numbered))):
            raise ValueError(f'Visual blocks must be contiguous from block_00: {directory}')
        paths = [directory / 'stem.onnx', *(path for _, path in numbered), directory / 'merger.onnx']
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
        return paths
    candidates = sorted(directory.glob("*_with_act.onnx"))
    candidates = candidates or sorted(directory.glob("hmquant_*.onnx")) or sorted(directory.glob("*.onnx"))
    if len(candidates) != 1:
        raise ValueError(f"Expected one HMONNX in {directory}, found {candidates}")
    return candidates[0].resolve()


def fuse_visual_components(paths: list[Path], destination: Path) -> Path:
    import onnx
    from onnx import compose, helper

    destination.parent.mkdir(parents=True, exist_ok=True)
    models = [onnx.load(str(path), load_external_data=False) for path in paths]
    nodes, initializers, values = [], [], []
    external_inputs, available, opsets = {}, {}, {}
    output = None
    copied = {}
    for index, (path, model) in enumerate(zip(paths, models)):
        if model.functions or model.graph.sparse_initializer:
            raise ValueError(f'Unsupported Visual local functions/sparse initializers: {path}')
        if any(attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
               for node in model.graph.node for attr in node.attribute):
            raise ValueError(f'Unsupported Visual control flow: {path}')
        for opset in model.opset_import:
            if opset.domain in opsets and opsets[opset.domain] != opset.version:
                raise ValueError(f'Visual component opset mismatch: {path}: {opset.domain}')
            opsets[opset.domain] = opset.version
        prefix = f'component_{index}/'
        prefixed = compose.add_prefix(model, prefix)
        aliases = {}
        for original, renamed in zip(model.graph.input, prefixed.graph.input):
            name = original.name
            signature = original.type.SerializeToString()
            if name in available:
                upstream, expected = available[name]
                if signature != expected:
                    raise ValueError(f'Visual component tensor contract mismatch: {path}: {name}')
                aliases[renamed.name] = upstream
            else:
                if name not in ('pixel_values', 'position_ids', 'position_weights', 'rotary_position_ids', 'attention_mask'):
                    raise ValueError(f'Unconnected Visual component input: {path}: {name}')
                aliases[renamed.name] = name
                external_inputs[name] = copy.deepcopy(original)
                available[name] = (name, signature)
        for node_index, node in enumerate(prefixed.graph.node):
            node.name = f"{prefix}node_{node_index}_{node.op_type}"
            for i, name in enumerate(node.input):
                node.input[i] = aliases.get(name, name)
        for value in prefixed.graph.value_info:
            value.name = aliases.get(value.name, value.name)
        # Constant tensors can carry external storage too.
        tensors = list(prefixed.graph.initializer)
        tensors.extend(attr.t for node in prefixed.graph.node for attr in node.attribute
                       if attr.type == onnx.AttributeProto.TENSOR)
        for tensor in tensors:
            if tensor.data_location != onnx.TensorProto.EXTERNAL:
                continue
            entry = next(item for item in tensor.external_data if item.key == 'location')
            source = (path.parent / entry.value).resolve()
            if source not in copied:
                target = destination.parent / 'weights' / f'{len(copied)}.bin'
                target.parent.mkdir(exist_ok=True)
                shutil.copy2(source, target)
                copied[source] = target.relative_to(destination.parent).as_posix()
            entry.value = copied[source]
        nodes.extend(prefixed.graph.node)
        initializers.extend(prefixed.graph.initializer)
        values.extend(prefixed.graph.value_info)
        for original, renamed in zip(model.graph.output, prefixed.graph.output):
            target_name = 'hidden_states' if original.name == 'hidden_states_out' else original.name
            available[target_name] = (renamed.name, original.type.SerializeToString())
            output = copy.deepcopy(renamed)
    if set(external_inputs) != {'pixel_values', 'position_ids', 'position_weights', 'rotary_position_ids', 'attention_mask'}:
        raise ValueError('Visual components must expose the five fused Demo inputs')
    if len(models[-1].graph.output) != 1 or models[-1].graph.output[0].name != 'image_embeds':
        raise ValueError('Visual merger must produce image_embeds')
    nodes.append(helper.make_node('Identity', [output.name], ['image_embeds'], name='fused_image_embeds'))
    output.name = 'image_embeds'
    graph = helper.make_graph(nodes, 'qwen4_visual', list(external_inputs.values()), [output], initializers,
                              value_info=values)
    fused = helper.make_model(graph, opset_imports=[helper.make_opsetid(k, v) for k, v in opsets.items()])
    fused.ir_version = max(model.ir_version for model in models)
    versions = {entry.value for model in models for entry in model.metadata_props
                if entry.key == "hmquant_version"}
    if len(versions) > 1:
        raise ValueError("Visual components use different hmquant versions")
    if versions:
        helper.set_model_props(fused, {"hmquant_version": versions.pop()})
    onnx.save_model(fused, str(destination))
    onnx.checker.check_model(str(destination), check_custom_domain=False)
    return destination


def graph_input_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    import onnx
    model = onnx.load(str(path), load_external_data=False)
    return {item.name: tuple(dim.dim_value for dim in item.type.tensor_type.shape.dim)
            for item in model.graph.input}


def create_visual_build_tasks(model_dir, model_name, model_size, vit_flash_attention):
    """Compile static ViT gears in numeric order, on one device per model."""
    tasks = []
    directories = []
    for path in Path(model_dir).glob("visual_m*"):
        match = re.fullmatch(r"visual_m(\d+)", path.name)
        if path.is_dir() and match:
            directories.append((int(match.group(1)), path))
    for gear, directory in sorted(directories):
        components = find_hmonnx(directory, components=True)
        visual_build_config = {
            "hmonnx": str(components[0]),
            "hmm_name": f"{model_name}-{model_size}_visual_m{gear}",
            "ndevice": 1,
            "flash_attn": vit_flash_attention,
            "llm_opt": False,
            "enable_common_subgraph": True,
        }
        if len(components) > 1:
            visual_build_config["visual_components"] = [str(path) for path in components]
        tasks.append(visual_build_config)
    if not tasks:
        raise FileNotFoundError(f"No visual_m<gear> HMONNX directories under {model_dir}")
    return tasks


def build_plan(args: argparse.Namespace) -> list[dict]:
    export_dir = find_export(Path(args.model_dir))
    for name in ("ncore", "ndevice", "j"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    tasks = []
    if args.component in ("all", "visual"):
        tasks.extend(create_visual_build_tasks(export_dir, args.model_name, args.model_size, args.flash_attention[1]))
    if args.component in ("all", "prefill", "decode"):
        for stage in ("prefill", "decode"):
            if args.component not in ("all", stage):
                continue
            graph = find_hmonnx(export_dir / stage)
            shapes = graph_input_shapes(graph)
            context_length = args.context_length
            if context_length is None:
                cache_lengths = {
                    shape[2]
                    for name, shape in shapes.items()
                    if name.startswith("past_key_cache_") and len(shape) == 4
                }
                if len(cache_lengths) != 1 or min(cache_lengths) <= 0:
                    raise ValueError(f"Cannot determine a unique static context capacity from {graph}")
                context_length = cache_lengths.pop()
            prefill_length = shapes["inputs_embeds"][1]
            if not 0 < prefill_length <= context_length:
                raise ValueError(f"Require 0 < sequence length <= context_length: {graph}")
            llm_build_config = {
                "hmonnx": str(graph),
                "hmm_name": f"{args.model_name}-{args.model_size}_{stage}",
                "ndevice": args.ndevice,
                "flash_attn": args.flash_attention[0] if context_length >= 512 else 0,
                "llm_opt": True,
                "enable_common_subgraph": args.enable_common_subgraph,
                "enable_xh2_stable_output": args.enable_xh2_stable_output,
            }
            # if getattr(args, "modify_llm", None) is not None:
            #     llm_build_config["modify_llm"] = dict(args.modify_llm)
            if stage == "prefill":
                llm_build_config["is_prefill"] = True
            else:
                llm_build_config["llm_batch"] = 1
            tasks.append(llm_build_config)
    return tasks


def _copy_ple_resource(source: Path, destination: Path) -> None:
    """Publish an independent copy, replacing any earlier hard-linked file."""
    if destination.is_symlink():
        raise ValueError(f"Refusing to overwrite linked runtime resource: {destination}")
    if source.resolve() == destination.resolve():
        raise ValueError(f"PLE source and destination must differ: {source}")
    if destination.exists():
        destination.unlink()
    shutil.copy2(source, destination)


def find_ple_resources(export_dir: Path) -> tuple[Path, Path]:
    """Find one complete pair by filename, without reading export manifests."""
    for directory in (export_dir / "ple", export_dir / "prefill", export_dir / "decode"):
        packed_files = sorted(directory.glob("*.packed.bin"))
        if not packed_files:
            continue
        pairs = [(path, path.with_name(path.name.removesuffix(".packed.bin") + ".exponent.bin"))
                 for path in packed_files]
        if len(pairs) != 1 or not pairs[0][1].is_file():
            raise ValueError(f"Expected one complete packed/exponent PLE pair in {directory}: {pairs}")
        return pairs[0]
    raise FileNotFoundError(f"No packed/exponent PLE pair under {export_dir}/ple, prefill or decode")


def _copy_runtime_resources(export_dir: Path, output_dir: Path) -> None:
    from types import SimpleNamespace
    from qwen4_ple import qwen4_ple_specs

    hf_config = export_dir / "hf_config"
    embedding = export_dir / "quant_embedding.pt"
    if not hf_config.is_dir() or not embedding.is_file():
        raise FileNotFoundError("Export must contain hf_config/ and quant_embedding.pt")
    # Recover the expected storage dimensions from HF settings and graph input
    # shapes, just like the Demo, rather than reading PLE/export manifests.
    stage = "prefill" if (export_dir / "prefill").is_dir() else "decode"
    shapes = graph_input_shapes(find_hmonnx(export_dir / stage))
    inputs = {name: SimpleNamespace(shape=shape, dtype=np.dtype(np.float16))
              for name, shape in shapes.items() if name.startswith("ple_embeddings_")}
    specs = qwen4_ple_specs(hf_config / "config.json", inputs)
    if len(specs) != 1:
        raise ValueError("The Qwen3.8-Flash-Next demo requires exactly one PLE table")
    sources = find_ple_resources(export_dir)
    for key, source in zip(("packed", "exponent"), sources):
        resource = specs[0][key]
        expected = int(np.prod(resource["shape"], dtype=object)) * np.dtype(resource["dtype"]).itemsize
        if source.stat().st_size != expected:
            raise ValueError(f"PLE resource byte length mismatch: {source}; expected {expected}")
    destination = output_dir / "hmquant"
    destination.mkdir(parents=True, exist_ok=True)
    if hf_config.resolve() != (destination / "hf_config").resolve():
        shutil.copytree(hf_config, destination / "hf_config", dirs_exist_ok=True)
    if embedding.resolve() != (destination / "quant_embedding.pt").resolve():
        shutil.copy2(embedding, destination / "quant_embedding.pt")
    prefix = output_dir / "qwen3.8-flash-next_text.ple1"
    for key, source in zip(("packed", "exponent"), sources):
        _copy_ple_resource(source, Path(f"{prefix}.{key}.bin"))


# def parse_modify_llm(value: str) -> dict:
#     try:
#         options = json.loads(value)
#     except json.JSONDecodeError as error:
#         raise argparse.ArgumentTypeError(f"modify-llm must be a JSON object: {error.msg}") from error
#     if not isinstance(options, dict):
#         raise argparse.ArgumentTypeError("modify-llm must be a JSON object")
#     return options


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", type=str, default=DEFAULT_CONFIG_PATH, help="path to config.yaml")
    parser.add_argument("--model_dir", default=str(MODEL_DIR / "output" / "xh2" / "hmquant"), help="export directory")
    parser.add_argument("--output_dir", default=None, help="HMM output directory")
    parser.add_argument(
        "--golden_dir", default=None,
        help="Golden .npy root containing prefill/ and decode/; defaults to the latest golden/request_* directory",
    )
    parser.add_argument("--model_name", default=None, help="output model name")
    parser.add_argument("--model_size", default=None, help="output model size")
    # parser.add_argument(
    #     "--modify-llm", "--modify_llm", type=parse_modify_llm, default=None,
    #     help="extra Prefill/Decode compiler options as JSON, e.g. '{\"all-logits\": true}'; "
    #          'context/fill lengths and batch from the standard build arguments take priority',
    # )
    parser.add_argument("--ncore", type=int, default=None)
    parser.add_argument("--ndevice", type=int, default=None)
    parser.add_argument("--j", type=int, default=max(1, int(multiprocessing.cpu_count() * 0.7)))
    parser.add_argument("--stage", choices=("build", "test", "all"), default="build", help="build, validate, or both")
    parser.add_argument("--flash_attention", type=int, nargs=2, default=(2, 2), help="LLM and Visual FlashAttention modes")
    parser.add_argument("--component", choices=("all", "visual", "prefill", "decode"), default="all")
    parser.add_argument("--dry-run", action="store_true", help="print tasks without compiling")
    parser.add_argument("--enable_common_subgraph", action=argparse.BooleanOptionalAction, default=True,
                        help="enable common subgraph optimization (default: enabled)")
    parser.add_argument("--enable_xh2_stable_output", action="store_true", default=False, help="enable stable output")
    return resolve_config(parser.parse_args())


def _golden_file(stage_dir: Path, tensor_name: str) -> Path:
    safe_name = tensor_name.removesuffix(".hmcc.format").replace(":", "_").replace("/", "_")
    for directory in (stage_dir / "step_0", stage_dir):
        path = directory / f"{safe_name}.npy"
        if path.is_file():
            return path
        matches = sorted(directory.rglob(f"hmquant_*_{safe_name}_*.npy"))
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Ambiguous Golden files for {tensor_name!r}: {matches}")
    raise FileNotFoundError(f"Golden .npy for {tensor_name!r} not found under {stage_dir}")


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
        if not exact and (reference.dtype.kind in "biu" or actual.dtype.kind in "biu"):
            print(f"  {name}: exact=False (integer/bool output requires exact equality)", flush=True)
            failures.append(f"output {name!r} integer/bool values differ from Golden")
            continue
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

    if args.ndevice is None:
        args.ndevice = int(model_config.get("ndevice", 4))
    args.context_length = model_config.get("context_length")
    if args.context_length is not None:
        value = str(args.context_length).strip().lower()
        args.context_length = int(float(value[:-1]) * 1024) if value.endswith("k") else int(value)
    if any(mode not in (0, 1, 2) for mode in args.flash_attention):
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


def find_golden_root(export_dir: Path, golden_dir=None) -> Path:
    if golden_dir:
        return Path(golden_dir).expanduser().resolve()
    requests = [path for path in (export_dir / "golden").glob("request_*") if path.is_dir()]
    if requests:
        return max(requests, key=lambda path: path.stat().st_mtime_ns)
    if any(export_dir.glob("*/*.npy")):
        return export_dir
    raise FileNotFoundError(f"No golden/request_* under {export_dir}; generate Golden or pass --golden_dir")


def golden_stage_dir(root: Path, component: str, graph_path: Path) -> Path:
    directory = root / component
    if component.startswith("visual_m") and not any(directory.rglob("*.npy")):
        directory = root / "visual"
    if not any(directory.rglob("*.npy")):
        raise FileNotFoundError(f"Golden .npy files missing for {component}: {directory}")
    if component.startswith("visual_m"):
        pixels = _golden_file(directory, "pixel_values")
        actual_shape = np.load(pixels, mmap_mode="r").shape
        expected_shape = graph_input_shapes(graph_path)["pixel_values"]
        if actual_shape != expected_shape:
            raise ValueError(f"Golden for {component} needs pixel_values {expected_shape}, got {actual_shape} in {directory}. "
                             "Capture Golden for this gear in its own visual_m<gear> directory, "
                             "or validate only --component prefill/decode.")
    return directory


def execute_build_tasks(tasks, output_dir, ncore, parallel_jobs):
    from hmatc.exec.xh2_exec import Xh2Exec

    output_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        print(f"===> {task['hmm_name']} build start...", flush=True)
        task = dict(task)
        components = task.pop("visual_components", None)
        if components:
            fused = output_dir / "fused" / task["hmm_name"] / "visual_fused.onnx"
            task["hmonnx"] = str(fuse_visual_components([Path(path) for path in components], fused))
        work_dir = output_dir / "tcim" / task["hmm_name"]
        Xh2Exec.build_from_hmonnx(output=str(output_dir), work_dir=str(work_dir),
                                 ncore=ncore, parallel_jobs=parallel_jobs, **task)
        suffix = ".hmms" if task["ndevice"] > 1 else ".hmm"
        path = output_dir / f"{task['hmm_name']}{suffix}"
        if not path.is_file():
            raise FileNotFoundError(f"Compiler produced no HMM: {path}")


def main() -> None:
    args = get_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    tasks = build_plan(args)
    if args.dry_run:
        print(json.dumps(dict(output=str(output_dir), ncore=args.ncore, parallel_jobs=args.j, tasks=tasks), indent=2))
        return
    if os.getenv("HOUMO_TARGET") != "xh2":
        raise RuntimeError("Qwen4 build/test requires HOUMO_TARGET=xh2; source env.sh first")
    golden_tasks = []
    if args.stage in ("test", "all"):
        root = find_golden_root(find_export(Path(args.model_dir)), args.golden_dir)
        for task in tasks:
            component = task["hmm_name"].removeprefix(f"{args.model_name}-{args.model_size}_")
            golden_tasks.append((task, golden_stage_dir(root, component, Path(task["hmonnx"]))))
    if args.stage in ("build", "all"):
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("XH2 compilation requires Linux x86_64")
        execute_build_tasks(tasks, output_dir, args.ncore, args.j)
        if args.component != "visual":
            _copy_runtime_resources(find_export(Path(args.model_dir)), output_dir)
    if args.stage in ("test", "all"):
        failures = []
        for task, stage_dir in golden_tasks:
            component = task["hmm_name"].removeprefix(f"{args.model_name}-{args.model_size}_")
            worker = multiprocessing.get_context("spawn").Process(target=test_model, args=(
                task["hmm_name"], stage_dir, output_dir, task["ndevice"]))
            worker.start()
            worker.join()
            if worker.exitcode != 0:
                failures.append(f"{component} (exit code {worker.exitcode})")
        if failures:
            raise RuntimeError("Golden test failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()
