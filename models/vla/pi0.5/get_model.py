#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: get_model.py
# Description: Download PI0.5 raw checkpoints or released HMM artifacts.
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

"""Download PI0.5 source checkpoints or released HMM artifacts."""

import argparse
import json
import os
from pathlib import Path

import yaml

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_SPECS_PATH = MODEL_ROOT / "model_specs.yml"
POLICY_FILES = (
    "config.json",
    "configuration.json",
    "model.safetensors",
    "policy_preprocessor.json",
    "policy_postprocessor.json",
    "policy_preprocessor_step_2_normalizer_processor.safetensors",
    "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
)
TOKENIZER_FILES = (
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download PI0.5 ModelScope resources.")
    parser.add_argument(
        "--model_specs", "--model-specs", default=str(DEFAULT_MODEL_SPECS_PATH)
    )
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_size", default=None)
    parser.add_argument(
        "--type", dest="file_type", choices=("raw", "hmm"), default="raw"
    )
    parser.add_argument("--download_dir", default=None)
    parser.add_argument("--extract_dir", default=None)
    parser.add_argument("--source_type", choices=("jfrog", "modelscope"), default=None)
    parser.add_argument(
        "--force_download",
        "--force-download",
        action="store_true",
        help="refresh snapshots even when local resources pass validation",
    )
    parser.add_argument(
        "--with_libero_assets",
        "--with-libero-assets",
        action="store_true",
        help="also download offline LIBERO simulation assets for --type hmm",
    )
    return parser.parse_args(argv)


def _load_model_spec(
    path: str, model_name: str | None, model_size: str | None
) -> tuple[Path, str, str, dict]:
    specs_path = Path(path).expanduser().resolve()
    with specs_path.open(encoding="utf-8") as stream:
        specs = yaml.safe_load(stream) or {}
    if not isinstance(specs, dict):
        raise ValueError("model_specs must be a mapping")

    model_configs = specs.get("model_configs")
    if not isinstance(model_configs, dict) or not model_configs:
        raise ValueError("model_specs.model_configs must be a non-empty mapping")
    selected_name = model_name or specs.get("default_model_name")
    selected_size = model_size or specs.get("default_model_size")
    size_configs = model_configs.get(selected_name)
    if not isinstance(size_configs, dict):
        raise ValueError(f"unsupported model name: {selected_name!r}")
    model_spec = size_configs.get(selected_size)
    if not isinstance(model_spec, dict):
        raise ValueError(
            f"unsupported model specification: {selected_name}-{selected_size}"
        )
    if model_spec.get("model_name", selected_name) != selected_name or str(
        model_spec.get("model_size", selected_size)
    ) != str(selected_size):
        raise ValueError("model_specs entry identity does not match its keys")
    return specs_path, str(selected_name), str(selected_size), model_spec


def _resolve_downloads(
    specs_path: Path, model_spec: dict, download_dir: str | None
) -> list[tuple[str, Path]]:
    entries = model_spec.get("modelscope_repo")
    if not isinstance(entries, list) or not entries:
        raise ValueError("modelscope_repo must be a non-empty list")

    root = Path(download_dir).expanduser().resolve() if download_dir else None
    downloads = []
    for index, entry in enumerate(entries):
        field = f"modelscope_repo[{index}]"
        if not isinstance(entry, dict) or set(entry) != {"repo_id", "local_dir"}:
            raise ValueError(f"{field} must contain exactly repo_id and local_dir")
        repo_id = entry["repo_id"]
        local_dir = entry["local_dir"]
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ValueError(f"{field}.repo_id must be a non-empty string")
        if not isinstance(local_dir, str) or not local_dir.strip():
            raise ValueError(f"{field}.local_dir must be a non-empty path string")
        configured_path = Path(local_dir).expanduser()
        target = (
            root / configured_path.name if root else specs_path.parent / configured_path
        )
        downloads.append((repo_id.strip(), target.resolve()))

    if len({repo_id for repo_id, _ in downloads}) != len(downloads):
        raise ValueError("ModelScope repo_id values must be unique")
    if len({path for _, path in downloads}) != len(downloads):
        raise ValueError("ModelScope local_dir values must be unique")
    return downloads


def _require_files(path: Path, required: tuple[str, ...], resource: str) -> None:
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"incomplete {resource} at {path}; missing: {missing}")


def _validate_policy(path: Path) -> None:
    _require_files(path, POLICY_FILES, "PI0.5 policy snapshot")
    with (path / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    policy = config.get("policy", config)
    if policy.get("type") != "pi05":
        raise RuntimeError(f"unexpected PI0.5 policy type: {policy.get('type')!r}")
    if policy.get("chunk_size") != 50:
        raise RuntimeError(f"unexpected PI0.5 chunk_size: {policy.get('chunk_size')!r}")
    action_feature = config.get("output_features", {}).get("action", {})
    if action_feature.get("shape") != [7]:
        raise RuntimeError(
            f"unexpected PI0.5 action shape: {action_feature.get('shape')!r}"
        )


def _validate_downloads(downloads: list[tuple[str, Path]]) -> None:
    if len(downloads) != 2:
        raise RuntimeError(
            "PI0.5 requires exactly one policy and one tokenizer snapshot"
        )
    policy_paths = [path for repo_id, path in downloads if "pi05" in repo_id.lower()]
    tokenizer_paths = [
        path for repo_id, path in downloads if "paligemma" in repo_id.lower()
    ]
    if len(policy_paths) != 1 or len(tokenizer_paths) != 1:
        raise RuntimeError(
            "cannot identify unique PI0.5 policy and PaliGemma tokenizer"
        )
    _validate_policy(policy_paths[0])
    _require_files(tokenizer_paths[0], TOKENIZER_FILES, "PaliGemma tokenizer snapshot")


def _download(downloads: list[tuple[str, Path]]) -> None:
    from modelscope import snapshot_download

    for repo_id, local_dir in downloads:
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        # tokenizer 只用 tokenizer.model 和 JSON；跳过仓库内的模型权重。
        ignore_patterns = ["*.safetensors"] if "paligemma" in repo_id.lower() else None
        print(f"Download ModelScope repository: {repo_id} -> {local_dir}", flush=True)
        snapshot_download(
            repo_id, local_dir=str(local_dir), ignore_patterns=ignore_patterns
        )


def _download_hmm(
    model_name: str,
    model_size: str,
    model_spec: dict,
    download_dir: str | None,
    extract_dir: str | None,
    source_type: str | None,
    with_libero_assets: bool,
) -> None:
    if source_type not in {None, "jfrog"}:
        raise ValueError(
            "released PI0.5 HMM artifacts can only be downloaded from JFrog"
        )
    if os.getenv("HOUMO_TARGET") != "xh2":
        raise RuntimeError(
            f"Unsupported HOUMO_TARGET: {os.getenv('HOUMO_TARGET')!r}; expected 'xh2'"
        )

    from hmatc.utils.utils import get_houmo_version, hmatc_get_file

    model_cfgs = {
        "target": "xh2",
        "version": get_houmo_version(),
        "model_type": "llm",
        "model_name": model_name,
        "model_info": {
            "model_size": model_size,
            "ncore": model_spec["ncore"],
            "ndevice": model_spec["ndevice"],
            "context_len": model_spec["context_len"],
            "prefill_len": model_spec["prefill_len"],
            "batch": model_spec["batch"],
            "quant_type": model_spec["quant_type"],
        },
    }
    hmm_path = model_spec.get("hmm_path")
    if not isinstance(hmm_path, str) or not hmm_path.strip():
        raise ValueError("model_specs hmm_path must be a non-empty JFrog path")
    model_cfgs["hmm_files"] = {
        "hmm_path": hmm_path.strip(),
    }
    if with_libero_assets:
        assets_path = model_spec.get("libero_assets_path")
        if not isinstance(assets_path, str) or not assets_path.strip():
            raise ValueError(
                "model_specs libero_assets_path must be a non-empty JFrog path"
            )
        # The archive has a libero_assets/ root and is extracted beside the
        # compiled files. Simulation demos can then run without Hub access.
        model_cfgs["hmm_files"]["other_files"] = [assets_path.strip()]
    runtime_dir = extract_dir or "./output/xh2"
    _, result = hmatc_get_file(
        model_cfgs,
        "hmm",
        download_dir or "./models",
        runtime_dir,
        "jfrog",
    )
    if not result.get("ret", False):
        raise RuntimeError(f"failed to download {model_name}-{model_size}: {result}")


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.with_libero_assets and args.file_type != "hmm":
        raise ValueError("--with-libero-assets is only valid with --type hmm")
    specs_path, model_name, model_size, model_spec = _load_model_spec(
        args.model_specs, args.model_name, args.model_size
    )
    if args.file_type == "hmm":
        _download_hmm(
            model_name,
            model_size,
            model_spec,
            args.download_dir,
            args.extract_dir,
            args.source_type,
            args.with_libero_assets,
        )
        return

    if args.source_type not in {None, "modelscope"}:
        raise ValueError("raw PI0.5 resources can only be downloaded from ModelScope")
    downloads = _resolve_downloads(specs_path, model_spec, args.download_dir)
    if not args.force_download:
        try:
            _validate_downloads(downloads)
        except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
            print(f"Local PI0.5 resources are incomplete: {error}", flush=True)
        else:
            print(
                f"Reuse complete local resources for {model_name}-{model_size}.",
                flush=True,
            )
            return
    _download(downloads)
    _validate_downloads(downloads)
    print(f"PI0.5 resources are ready for {model_name}-{model_size}.")


if __name__ == "__main__":
    main()
