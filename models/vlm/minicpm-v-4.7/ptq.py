# Copyright (c) 2026 HOUMO AI
#
# File: ptq.py
# Description:
#   MiniCPM-V 4.7 model post-training quantization tool.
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

"""Quantize and export MiniCPM-V 4.7 artifacts for Houmo devices."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
from datetime import date
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"


def get_model_configs(config_path: str):
    with open(config_path, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return (
        config.get("default_model_size"),
        config.get("default_model_name"),
        config.get("model_configs", {}),
    )


def resolve_model_config(config_path: str, model_name: str, model_size: str) -> dict:
    _, _, model_configs = get_model_configs(config_path)
    try:
        return model_configs[model_name][model_size]
    except KeyError as error:
        supported = [f"{name}-{size}" for name, sizes in model_configs.items() for size in sizes]
        raise ValueError(
            f"Unsupported model combination '{model_name}-{model_size}'. " f"Supported models: {', '.join(supported)}"
        ) from error


def resolve_model_dir(model_dir: str | None, model_config: dict) -> str:
    if model_dir:
        return model_dir

    repo_ids = model_config.get("modelscope_repo", [])
    if not repo_ids:
        raise ValueError("modelscope_repo is required when --model-dir is not specified")
    return repo_ids[0].rsplit("/", maxsplit=1)[-1]


def register_minicpmv47_auto_classes() -> None:
    """Register the local MiniCPM-V 4.7 implementation with Transformers Auto APIs."""
    from transformers import AutoConfig, AutoModelForImageTextToText

    from configuration_minicpmv4_7 import MiniCPMV4_7Config
    from modeling_minicpmv4_7 import MiniCPMV4_7ForConditionalGeneration

    AutoConfig.register(
        MiniCPMV4_7Config.model_type,
        MiniCPMV4_7Config,
        exist_ok=True,
    )
    AutoModelForImageTextToText.register(
        MiniCPMV4_7Config,
        MiniCPMV4_7ForConditionalGeneration,
        exist_ok=True,
    )


def find_configs_merak_dir() -> Path:
    spec = importlib.util.find_spec("xhmodel_merak")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError("Python package xhmodel_merak not found")

    xhmodel_merak_dir = Path(next(iter(spec.submodule_search_locations)))
    configs_merak_dir = xhmodel_merak_dir.parent / "configs_merak"
    if not configs_merak_dir.is_dir():
        raise FileNotFoundError(f"configs_merak directory not found next to xhmodel_merak: {configs_merak_dir}")
    return configs_merak_dir


def get_workflow_config_path(config_path: str, model_name: str, model_size: str, dspark: bool = False) -> Path:
    model_config = resolve_model_config(config_path, model_name, model_size)
    workflow_config = model_config.get("workflow_config")
    if dspark:
        dspark_config = model_config.get("dspark") or {}
        workflow_config = dspark_config.get("workflow_config")
        if not workflow_config:
            raise ValueError(f"{model_name}/{model_size} has no dspark workflow_config in {config_path}")
    if not workflow_config:
        raise ValueError(f"workflow_config not found for {model_name}/{model_size} in {config_path}")

    workflow_config_path = find_configs_merak_dir() / workflow_config
    if not workflow_config_path.is_file():
        raise FileNotFoundError(f"Workflow config not found: {workflow_config_path}")
    return workflow_config_path


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=4)
        file.write("\n")


def _remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _move_to_output(source: Path, output_dir: Path) -> Path:
    destination = output_dir / source.name
    _remove_path(destination)
    shutil.move(str(source), str(destination))
    return destination


def _flatten_artifact_path(path: str, artifact_dir: str) -> str:
    prefix = f"{artifact_dir.strip('/')}/"
    if path.startswith(prefix):
        return path[len(prefix) :]
    return path


def _flatten_metadata_paths(value: object, artifact_dir: str) -> object:
    if isinstance(value, str):
        return _flatten_artifact_path(value, artifact_dir)
    if isinstance(value, list):
        return [_flatten_metadata_paths(item, artifact_dir) for item in value]
    if isinstance(value, dict):
        return {key: _flatten_metadata_paths(item, artifact_dir) for key, item in value.items()}
    return value


def _move_llm_stages(llm_artifact_dir: Path, output_dir: Path) -> None:
    for source_dir in sorted(path for path in llm_artifact_dir.iterdir() if path.is_dir()):
        if _component_token(source_dir.name) is None:
            continue
        _move_to_output(source_dir, output_dir)


def _remove_empty_artifact_dirs(llm_artifact_dir: Path, output_dir: Path) -> None:
    artifact_parent = llm_artifact_dir.parent
    llm_artifact_dir.rmdir()
    if artifact_parent != output_dir:
        artifact_parent.rmdir()


def _move_vision_hmonnx_to_parent(output_dir: Path) -> None:
    for vision_dir in list(output_dir.iterdir()):
        if not vision_dir.is_dir():
            continue
        if not (vision_dir.name.startswith("visual") or vision_dir.name.startswith("vision")):
            continue
        hmonnx_dir = vision_dir / "hmonnx"
        if not hmonnx_dir.is_dir():
            continue

        for source in list(hmonnx_dir.iterdir()):
            _move_to_output(source, vision_dir)
        hmonnx_dir.rmdir()


def move_llm_artifacts_to_output_root(meta_path: Path) -> None:
    meta_info = _read_json(meta_path)

    output_dir = meta_path.parent
    llm_info = meta_info.get("llm")
    if not isinstance(llm_info, dict):
        raise ValueError(f"LLM export metadata not found in {meta_path}")

    artifact_dir = llm_info.get("artifact_dir")
    if not artifact_dir:
        raise ValueError(f"LLM artifact_dir not found in {meta_path}")

    llm_artifact_dir = output_dir / artifact_dir
    llm_metadata_path = output_dir / llm_info.get("metadata", Path(artifact_dir) / "golden_meta_info.json")
    if not llm_metadata_path.is_file():
        raise FileNotFoundError(f"LLM metadata not found: {llm_metadata_path}")
    llm_metadata = _flatten_metadata_paths(_read_json(llm_metadata_path), artifact_dir)
    llm_info = _flatten_metadata_paths(llm_info, artifact_dir)

    _move_llm_stages(llm_artifact_dir, output_dir)

    for source in list(llm_artifact_dir.iterdir()):
        _move_to_output(source, output_dir)
    _remove_empty_artifact_dirs(llm_artifact_dir, output_dir)
    _move_vision_hmonnx_to_parent(output_dir)

    moved_metadata_path = output_dir / llm_metadata_path.name
    _write_json(moved_metadata_path, llm_metadata)

    llm_info["artifact_dir"] = "."
    llm_info["metadata"] = moved_metadata_path.name
    meta_info["llm"] = llm_info
    _write_json(meta_path, meta_info)


def _modelscope_name(model_dir: str, model_config: dict) -> str:
    repos = model_config.get("modelscope_repo") or []
    if repos:
        return str(repos[0]).rsplit("/", maxsplit=1)[-1].lower()
    return Path(model_dir).name.lower()


def _context_label(length: int) -> str:
    if length > 0 and length % 1024 == 0:
        return f"{length // 1024}k"
    return str(length)


def _short_quant(quant_type: str) -> str:
    match = re.search(r"w\d+a\d+", quant_type.lower())
    return match.group(0) if match else quant_type.lower()


def _collect_quant_types(value: object, found: list[str]) -> None:
    if isinstance(value, dict):
        quant_type = value.get("quant_type")
        if isinstance(quant_type, str):
            found.append(_short_quant(quant_type))
        for child in value.values():
            _collect_quant_types(child, found)
    elif isinstance(value, list):
        for child in value:
            _collect_quant_types(child, found)


def _bitwidth_label(meta: dict) -> str:
    found: list[str] = []
    _collect_quant_types(meta.get("llm"), found)
    _collect_quant_types(meta.get("vision"), found)
    unique = list(dict.fromkeys(found))
    if len(unique) == 1:
        return unique[0]
    return "wmix_amix"


def release_prefix(meta: dict, modelscope_name: str, image_size: str | None = None) -> str:
    llm = meta.get("llm") if isinstance(meta.get("llm"), dict) else {}
    prefill = llm.get("prefill_chunk_length", 256)
    context = int(llm.get("context_max_length", 8192))
    parts = [
        "hmquant",
        HOUMO_TARGET,
        modelscope_name.lower(),
        _bitwidth_label(meta),
        str(prefill),
        _context_label(context),
    ]
    if image_size:
        parts.append(image_size.lower())
    parts.append(f"{date.today():%Y%m%d}")
    return "_".join(parts)


def _component_token(name: str) -> str | None:
    if name in {"prefill", "decode"}:
        return name
    if name.startswith("visual") or name.startswith("vision"):
        return "visual"
    if name.startswith(("mtp_", "dflash_")):
        return name.split("_", maxsplit=1)[1]
    return None


def _is_release_entry(path: Path) -> bool:
    name = path.name
    if name in {
        "prefill",
        "decode",
        "hf_config",
        "golden_meta_info.json",
        "export_meta_info.json",
        "quant_embedding.pt",
        "token_embedding.pt",
        "embedding.pt",
    }:
        return True
    if name.startswith(("visual", "vision", "mtp_", "dflash_")):
        return True
    if name.endswith("_gears.json"):
        return True
    return path.is_file() and "hmonnx" in name and path.suffix in {".py", ".log"}


def _external_locations(onnx_path: Path) -> set[str]:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    return {item.value for tensor in model.graph.initializer for item in tensor.external_data if item.key == "location"}


def _rewrite_onnx_location(onnx_path: Path, onnx_target: Path, external_name: str) -> None:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    for tensor in model.graph.initializer:
        for item in tensor.external_data:
            if item.key == "location":
                item.value = external_name
    tmp_path = onnx_target.with_name(f".{onnx_target.name}.tmp")
    onnx.save(model, str(tmp_path))
    tmp_path.replace(onnx_target)
    if onnx_path.resolve() != onnx_target.resolve() and onnx_path.exists():
        onnx_path.unlink()


def _rename_component_files(component_dir: Path, prefix: str, token: str) -> dict[str, str]:
    hmonnx_dir = component_dir / "hmonnx"
    lifted = [path.name for path in hmonnx_dir.iterdir()] if hmonnx_dir.is_dir() else []
    if hmonnx_dir.is_dir():
        for source in list(hmonnx_dir.iterdir()):
            _move_to_output(source, component_dir)
        hmonnx_dir.rmdir()

    onnx_files = sorted(path for path in component_dir.glob("*.onnx") if path.is_file())
    if len(onnx_files) != 1:
        raise RuntimeError(f"Expected one ONNX file in {component_dir}, found {onnx_files}")
    onnx_path = onnx_files[0]
    onnx_target = component_dir / f"{prefix}_{token}_with_act.onnx"
    external_name = f"{prefix}_{token}_external_data"
    locations = _external_locations(onnx_path)
    if len(locations) > 1:
        raise RuntimeError(f"Expected one external-data location in {onnx_path}, found {locations}")
    if locations:
        external_path = onnx_path.parent / next(iter(locations))
        if not external_path.is_file():
            raise FileNotFoundError(f"External data referenced by {onnx_path} not found: {external_path}")
    else:
        external_path = None

    old_onnx_names = {onnx_path.name, *(name for name in lifted if name.endswith(".onnx"))}
    _rewrite_onnx_location(onnx_path, onnx_target, external_name)
    if external_path is not None:
        external_target = component_dir / external_name
        if external_path.resolve() != external_target.resolve():
            _remove_path(external_target)
            external_path.rename(external_target)

    _rename_golden_files(component_dir, prefix, token)
    new_rel = f"{component_dir.name}/{onnx_target.name}"
    replacements = {f"{component_dir.name}/{name}": new_rel for name in old_onnx_names}
    replacements.update({f"{component_dir.name}/hmonnx/{name}": new_rel for name in old_onnx_names})
    return replacements


def _rename_golden_files(component_dir: Path, prefix: str, token: str) -> None:
    step_dir = component_dir / "step_0"
    golden_dir = component_dir / "golden"
    if golden_dir.is_dir():
        step_dir.mkdir(exist_ok=True)
        golden_step = golden_dir / "step_0"
        source_dir = golden_step if golden_step.is_dir() else golden_dir
        for path in list(source_dir.iterdir()):
            destination = step_dir / path.name
            _remove_path(destination)
            shutil.move(str(path), str(destination))
        if golden_step.is_dir() and not any(golden_step.iterdir()):
            golden_step.rmdir()
        if golden_dir.is_dir() and not any(golden_dir.iterdir()):
            golden_dir.rmdir()
    if not step_dir.is_dir():
        return

    for path in sorted(step_dir.iterdir()):
        if not path.is_file() or path.suffix != ".npy" or path.name.startswith(f"{prefix}_"):
            continue
        marker = f"{token}_"
        suffix = path.name.split(marker, maxsplit=1)[-1] if marker in path.name else path.name
        path.rename(step_dir / f"{prefix}_{token}_{suffix}")

    for name in (f"{prefix}_{token}_with_act.onnx", f"{prefix}_{token}_external_data"):
        target = component_dir / name
        if not target.exists():
            continue
        link = step_dir / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / name)


def _replace_release_paths(value: object, replacements: dict[str, str]) -> object:
    if isinstance(value, str):
        if value in replacements:
            return replacements[value]
        for old, new in replacements.items():
            marker = f"/{old}"
            if value.endswith(marker):
                return value[: -len(old)] + new
        return value
    if isinstance(value, list):
        return [_replace_release_paths(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _replace_release_paths(item, replacements) for key, item in value.items()}
    return value


def _rewrite_metadata_paths(output_dir: Path, replacements: dict[str, str], prefix: str) -> None:
    for path in output_dir.rglob("*.json"):
        if path.is_symlink() or not path.is_file():
            continue
        data = _read_json(path)
        updated = _replace_release_paths(data, replacements)
        if path.name == "export_meta_info.json" and isinstance(updated, dict):
            updated["release_prefix"] = prefix
        if updated != data:
            _write_json(path, updated)


def _rename_root_files(output_dir: Path, prefix: str) -> None:
    for legacy in ("token_embedding.pt", "embedding.pt"):
        source = output_dir / legacy
        target = output_dir / "quant_embedding.pt"
        if source.is_file() and not target.exists():
            source.rename(target)
    suffixes = {
        "hmonnx.py": f"{prefix}_hmonnx.py",
        "hmonnx_debug.log": f"{prefix}_hmonnx_debug.log",
        "hmonnx_debug_xhquant.log": f"{prefix}_hmonnx_debug_xhquant.log",
    }
    for path in list(output_dir.iterdir()):
        if not path.is_file():
            continue
        for suffix, target_name in suffixes.items():
            if path.name.endswith(suffix) and path.name != target_name:
                _remove_path(output_dir / target_name)
                path.rename(output_dir / target_name)
                break


def rename_release_artifacts(
    source_dir: Path,
    output_dir: Path,
    modelscope_name: str,
    image_size: str | None = None,
    overwrite: bool = False,
) -> Path:
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    meta_path = source_dir / "export_meta_info.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"export_meta_info.json not found: {meta_path}")
    prefix = release_prefix(_read_json(meta_path), modelscope_name, image_size)

    if output_dir != source_dir:
        if output_dir.is_relative_to(source_dir):
            raise ValueError(f"--output-dir must not be inside the export work dir: {output_dir}")
        if output_dir.exists():
            if not overwrite:
                raise FileExistsError(f"Output dir exists: {output_dir}; rerun with --overwrite")
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        for source in list(source_dir.iterdir()):
            if _is_release_entry(source):
                shutil.move(str(source), str(output_dir / source.name))

    _rename_root_files(output_dir, prefix)
    replacements: dict[str, str] = {}
    for component_dir in sorted(path for path in output_dir.iterdir() if path.is_dir()):
        token = _component_token(component_dir.name)
        if token is None:
            continue
        replacements.update(_rename_component_files(component_dir, prefix, token))
    _rewrite_metadata_paths(output_dir, replacements, prefix)
    print(f"release_dir: {output_dir} ({prefix})")
    return output_dir / "export_meta_info.json"


def _remove_work_dir(work_dir: Path, output_dir: Path) -> None:
    work_dir = work_dir.resolve()
    output_dir = output_dir.resolve()
    if work_dir == output_dir or output_dir.is_relative_to(work_dir) or work_dir.is_relative_to(output_dir):
        return
    if work_dir.exists():
        shutil.rmtree(work_dir)
        print(f"removed work_dir: {work_dir}")


def fast_quant_config(workflow_config_path: Path) -> Path:
    """Write a smoke-test copy: backbone RTN, one head round, tiny calibration."""
    with workflow_config_path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    quant = data.get("quant")
    if not isinstance(quant, dict):
        return workflow_config_path
    if "iters" in quant:
        quant["iters"] = 0
    head = quant.get("head")
    if isinstance(head, dict):
        head["iters"] = 1
    calibration = quant.get("calibration")
    if isinstance(calibration, dict):
        calibration["nsamples"] = 2
        calibration["seqlen"] = 64
    runtime = quant.get("runtime")
    if isinstance(runtime, dict):
        runtime["batch_size"] = 1
    path = workflow_config_path.with_name(f".{workflow_config_path.stem}.skip_quant.yaml")
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)
    return path


def build_overrides(args: argparse.Namespace) -> dict[str, object]:
    result: dict[str, object] = {}
    if args.token_capacity is not None:
        result["export.vision.token_capacity"] = args.token_capacity
    if args.context_length is not None:
        result["export.model.context_max_length"] = args.context_length
    if args.prefill_length is not None:
        result["export.model.prefill_chunk_length"] = args.prefill_length
    if args.quant_type is not None:
        for component in ("vision_4x", "vision_16x", "llm"):
            result[f"export.components.{component}.quant_type"] = args.quant_type
    if args.dspark:
        result["export.model.spec_decode_mode"] = "dspark"
        result["export.model.dspark_config.hf_model"] = args.dspark_model_dir
        result["export.model.num_draft_tokens"] = args.num_draft_tokens
    return result


def export_hmonnx(
    model_dir: str,
    config_path: str,
    work_dir: str,
    output_dir: str,
    modelscope_name: str,
    device: str = "cuda",
    overwrite: bool = False,
    dump_golden: bool = False,
    quanted_model_dir: str | None = None,
    config_overrides: dict[str, object] | None = None,
    golden_image: str | None = None,
    golden_prompt: str = "请描述这张图片。",
    image_size: str | None = None,
) -> Path:
    # register_minicpmv47_auto_classes()

    from xhmodel_merak.workflows import AutoWorkflow
    from xhmodel_merak.xh_llm.workflows.result import QuantResult

    work_path = Path(work_dir)
    export_path = work_path / "export"
    quant_path = work_path / "quant"
    if overwrite and export_path.exists():
        shutil.rmtree(export_path)
    export_path.mkdir(parents=True, exist_ok=True)

    workflow = AutoWorkflow.from_config(
        model_dir=model_dir,
        config_path=config_path,
    )
    if quanted_model_dir:
        quant_result = QuantResult(raw_model_dir=model_dir, quanted_model_dir=quanted_model_dir)
    else:
        if overwrite and quant_path.exists():
            shutil.rmtree(quant_path)
        quant_result = workflow.quant(
            output_dir=str(quant_path),
            device=device,
            config_overrides=config_overrides,
        )
    export_result = workflow.export(
        quant_result=quant_result,
        output_dir=str(export_path),
        device=device,
        config_overrides=config_overrides,
    )
    if dump_golden:
        input_messages = {"text": golden_prompt}
        if golden_image:
            input_messages["image"] = golden_image
        golden_dir = workflow.dump_golden(
            export_result=export_result,
            device="cpu",
            input_messages=input_messages,
        )
        print(f"golden_dir: {golden_dir}")
    meta_path = Path(export_result.work_dir) / "export_meta_info.json"
    move_llm_artifacts_to_output_root(meta_path)
    release_meta = rename_release_artifacts(
        meta_path.parent,
        Path(output_dir),
        modelscope_name,
        image_size=image_size,
        overwrite=overwrite,
    )
    _remove_work_dir(work_path, Path(output_dir))
    return release_meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the minicpm-v-4.7 Merak export workflow.")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="raw model directory; defaults to the selected ModelScope repository name",
    )
    parser.add_argument("--model-name", default="minicpm-v-4.7")
    parser.add_argument("--model-size", default=None)
    parser.add_argument("--config-path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument(
        "--work-dir",
        "--work_dir",
        dest="work_dir",
        default="work_dirs",
        help="quant checkpoint and raw export directory",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        default=os.path.join("output", HOUMO_TARGET, "hmquant"),
        help="renamed release directory",
    )
    parser.add_argument(
        "--image-size",
        default=None,
        help="optional release image size, such as 448x448; omitted for dynamic ViT gears",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--token-capacity", type=int, default=None)
    parser.add_argument("--context-length", type=int, default=None)
    parser.add_argument("--prefill-length", type=int, default=None)
    parser.add_argument("--quant-type", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--skip-quant",
        action="store_true",
        help="smoke-test quant via a temp config: backbone iters=0, head iters=1, 2x64 samples",
    )
    parser.add_argument(
        "--quanted-model-dir",
        default=None,
        help="reuse a calibrated MiniCPM QDQ or W5-head checkpoint and skip workflow.quant",
    )
    parser.add_argument(
        "--dump-golden",
        action="store_true",
        help="Dump official PyTorch golden data after HMONNX export.",
    )
    parser.add_argument("--golden-image", default=None)
    parser.add_argument("--golden-prompt", default="请描述这张图片。")
    parser.add_argument(
        "--dspark",
        action="store_true",
        help="export DSpark draft graphs together with the target model",
    )
    parser.add_argument(
        "--dspark-model-dir",
        "--dflash-model-dir",
        dest="dspark_model_dir",
        default="MiniCPM-V-4.7-35B-A3B-DSpark",
        help="paired DSpark checkpoint directory; required with --dspark",
    )
    parser.add_argument(
        "--rename-only",
        action="store_true",
        help="rename an existing export dir from --work-dir to --output-dir and skip quant/export",
    )
    return parser


def _existing_export_dir(work_dir: str) -> Path:
    root = Path(work_dir)
    if (root / "export_meta_info.json").is_file():
        return root
    nested = root / "export"
    if (nested / "export_meta_info.json").is_file():
        return nested
    raise FileNotFoundError(f"export_meta_info.json not found under {root}")


def prepare_rename_only_export(source_dir: Path, output_dir: Path, overwrite: bool) -> None:
    """Flatten nested Merak exports before renaming; leave already flat exports alone."""
    metadata = _read_json(source_dir / "export_meta_info.json")
    artifact_dir = metadata.get("llm", {}).get("artifact_dir")
    if not artifact_dir or artifact_dir == ".":
        return
    source_dir = source_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir != source_dir and output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output dir exists: {output_dir}; rerun with --overwrite")
    move_llm_artifacts_to_output_root(source_dir / "export_meta_info.json")


def main() -> None:
    args = build_parser().parse_args()
    default_size, default_name, _ = get_model_configs(args.config_path)
    args.model_name = args.model_name or default_name
    args.model_size = args.model_size or default_size
    model_config = resolve_model_config(args.config_path, args.model_name, args.model_size)
    model_dir = resolve_model_dir(args.model_dir, model_config)
    if args.dspark:
        dspark_config = model_config.get("dspark")
        if args.model_size != "35b-a3b" or not dspark_config:
            raise ValueError(
                f"--dspark only supports {args.model_name}-35b-a3b, got {args.model_name}-{args.model_size}"
            )
        args.num_draft_tokens = dspark_config.get("num_draft_tokens", 3)
        if not args.rename_only:
            if not args.dspark_model_dir:
                raise ValueError("--dspark-model-dir is required with --dspark")
            if not Path(args.dspark_model_dir).is_dir():
                raise FileNotFoundError(f"DSpark checkpoint not found: {args.dspark_model_dir}")
        if args.work_dir == "work_dirs":
            args.work_dir = "work_dirs_dspark"
    if args.rename_only:
        source_dir = _existing_export_dir(args.work_dir)
        prepare_rename_only_export(source_dir, Path(args.output_dir), args.overwrite)
        meta_path = rename_release_artifacts(
            source_dir,
            Path(args.output_dir),
            _modelscope_name(model_dir, model_config),
            image_size=args.image_size,
            overwrite=args.overwrite,
        )
        _remove_work_dir(Path(args.work_dir), Path(args.output_dir))
        print(meta_path)
        return
    workflow_config_path = get_workflow_config_path(
        args.config_path, args.model_name, args.model_size, dspark=args.dspark
    )
    if args.skip_quant:
        workflow_config_path = fast_quant_config(workflow_config_path)
        print(f"skip_quant config: {workflow_config_path}")
    print(
        f"model={args.model_name}-{args.model_size} "
        f"dspark={args.dspark} "
        f"quant_type={model_config['quant_type']} "
        f"model_dir={model_dir}"
    )
    meta_path = export_hmonnx(
        model_dir=model_dir,
        config_path=str(workflow_config_path),
        work_dir=args.work_dir,
        output_dir=args.output_dir,
        modelscope_name=_modelscope_name(model_dir, model_config),
        device=args.device,
        overwrite=args.overwrite,
        dump_golden=args.dump_golden,
        quanted_model_dir=args.quanted_model_dir,
        config_overrides=build_overrides(args),
        golden_image=args.golden_image,
        golden_prompt=args.golden_prompt,
        image_size=args.image_size,
    )
    print(meta_path)


if __name__ == "__main__":
    main()
