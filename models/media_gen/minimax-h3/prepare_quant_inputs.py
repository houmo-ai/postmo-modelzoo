# Copyright (c) 2026 HOUMO AI
#
# File: prepare_quant_inputs.py
# Description:
#   Prepare and validate the Sol-H3 source inventory after raw-model download.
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
#
# Sol-H3 licensing:
# This file's Apache-2.0 license covers the HOUMO integration code only.
# Model weights and separately downloaded author sources retain their own terms.
# See models/media_gen/minimax-h3/README.MD, repository-root NOTICE and
# THIRD_PARTY_NOTICES, under "MiniMax Sol-H3", for sources and conditions.
#
# Weight terms: MiniMax-H3 / Turbo / FastH3 LoRA: MiniMax H3 Community License;
# LTX-2.5: LTX-2.x Community License; LBH H3 upscaler: Apache-2.0.
# The H3-to-LTX adapter model card does not assign a separate weight license.

"""Prepare Sol-H3 quantization inputs without loading model weights or using CUDA."""

import argparse
import json
import os
import pickle
from pathlib import Path
import shutil
import tempfile

import yaml

MODEL_ROOT = Path(__file__).resolve().parent
# Published repository layouts; never choose a checkpoint by fuzzy filename.
WEIGHTS = {
    "dense_lora": (
        "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA",
        "dense-datafree/adapter_model.safetensors",
    ),
    "ref2va_lora": (
        "lightx2v/Minimax-h3-Turbo",
        "minimax_h3_ref2v_turbo_4step_v0.1_bf16.safetensors",
    ),
    "transformer": (
        "Lightricks/LTX-2.5",
        "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
    ),
    "refiner_lora": (
        "Lightricks/LTX-2.5",
        "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
    ),
    "output_video_vae": (
        "Lightricks/LTX-2.5",
        "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    ),
    "audio_vae": ("Lightricks/LTX-2.5", "vae/ltx-2.5-audio-vae-bf16.safetensors"),
    "h3_upscaler_checkpoint": (
        "LBH-123-AI/Minimax_h3_latent_Upscaler",
        "minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
    ),
}
SOURCES = {
    "sana_source": "reproduction/Sana",
    "ltx_source": "reproduction/LTX-2",
    "upscaler_source": "reproduction/upscaler-source.py",
    "refiner_prompt_cache": "reproduction/fixed-prompt-int8-a100.pt",
}
AUTHOR_SOURCES = ("sana_source", "ltx_source", "upscaler_source")
INPUT_PROMPT_CACHE = "fixed-prompt-int8-a100.pt"
PROFILES = {
    f"all-dense-384p-768p{orientation}-{seconds}s": (seconds, size)
    for orientation, size in (("", (768, 1344)), ("-portrait", (1344, 768)))
    for seconds in (5, 15)
}


def _json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _file(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty file: {path}")
    with path.open("rb") as stream:
        if stream.read(128).startswith(b"version https://git-lfs.github.com/spec"):
            raise ValueError(f"Unresolved Git LFS pointer: {path}")
    return path


def _checkpoint(directory):
    _json(_file(directory / "config.json"))
    indices = list(directory.glob("*.safetensors.index.json")) + list(
        directory.glob("pytorch_model*.bin.index.json")
    )
    if indices:
        for index in indices:
            mapping = _json(index).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError(f"Invalid weight_map: {index}")
            for name in set(mapping.values()):
                shard = (directory / name).resolve()
                _file(shard)
    else:
        weights = list(directory.glob("*.safetensors")) + list(
            directory.glob("pytorch_model*.bin")
        )
        if not weights:
            raise ValueError(f"No checkpoint weights: {directory}")
        for path in weights:
            _file(path)


def _calibration(path, config):
    import torch

    rows = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            f"Calibration requires a nonempty list of native presentations: {path}"
        )
    maximum = config["text_config"]["max_position_embeddings"]
    for index, row in enumerate(rows):
        ids = row.get("input_ids") if isinstance(row, dict) else None
        if (
            not isinstance(ids, torch.Tensor)
            or ids.ndim != 2
            or ids.shape[0] != 1
            or not 0 < ids.shape[1] <= maximum
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(f"Invalid calibration input_ids at row {index}")
        mask = row.get("attention_mask")
        if (
            not isinstance(mask, torch.Tensor)
            or mask.shape != ids.shape
            or not bool(mask.bool().all())
        ):
            raise ValueError(
                f"Calibration row {index} must contain complete, unpadded native presentations"
            )
        for value in row.values():
            if not isinstance(value, torch.Tensor):
                raise ValueError(f"Calibration row {index} must contain tensors only")
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                raise ValueError(f"Non-finite calibration tensor at row {index}")
    return len(rows)


def _prompt_cache(path):
    import torch

    cache = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(cache, dict)
        or cache.get("schema_version") != 1
        or not cache.get("fingerprint")
        or not cache.get("prompt")
    ):
        raise ValueError(f"Invalid fixed-prompt cache: {path}")
    contexts = cache.get("contexts", {})
    if not isinstance(contexts, dict):
        raise ValueError(f"Invalid fixed-prompt contexts: {path}")
    for role, channels in (("video", 4096), ("audio", 2048)):
        value = contexts.get(role)
        if (
            not isinstance(value, torch.Tensor)
            or value.shape != (1, 1024, channels)
            or value.dtype != torch.bfloat16
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"Invalid fixed-prompt {role} context: {path}")


def _media(root, size):
    from PIL import Image, ImageOps

    modes = _json(_file(root / "calibration_inputs.json"))
    for mode in ("i2va", "l2va", "fl2va", "ref2va"):
        entry = modes.get(mode)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing {mode} calibration media")
        for key in {
            "i2va": ("image",),
            "l2va": ("last_image",),
            "fl2va": ("image", "last_image"),
            "ref2va": (),
        }[mode]:
            path = _file(root / entry[key])
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                if image.height < size[0] or image.width < size[1]:
                    raise ValueError(
                        f"{mode} {key}: native image {image.width}x{image.height} is smaller than required {size[1]}x{size[0]}: {path}"
                    )
        if mode == "ref2va":
            references = entry.get("references")
            if not isinstance(references, list) or not references:
                raise ValueError("Ref2VA requires calibration references")
            for reference in references:
                if (
                    not isinstance(reference, dict)
                    or set(reference) != {"kind", "path"}
                    or reference["kind"] not in ("image", "video", "audio")
                ):
                    raise ValueError("Invalid Ref2VA calibration reference")
                path = _file(root / reference["path"])
                if reference["kind"] == "image":
                    with Image.open(path) as image:
                        image.verify()


def _replace(path, content):
    """Publish only validated small metadata files; retain large weights in place."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def quant_assets_dir(model_dir):
    """Keep downloaded author code outside the fingerprinted input inventory."""
    root = Path(model_dir).expanduser().resolve()
    return root.with_name(root.name + "-assets")


def _asset_root(model_dir, assets_dir):
    root = Path(model_dir).expanduser().resolve()
    assets = Path(assets_dir).expanduser().resolve()
    if assets == root or assets.is_relative_to(root) or root.is_relative_to(assets):
        raise ValueError("Quantization inputs and downloaded assets must be separate directories")
    return root, assets


def stage_quant_assets(model_dir, assets_dir, *, calibration_assets=None):
    """Copy calibration data only; author libraries remain in the asset cache."""
    root, assets = _asset_root(model_dir, assets_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("calibration.pt", "calibration_inputs.json"):
        shutil.copy2(assets / name, root / name)
    shutil.copy2(assets / SOURCES["refiner_prompt_cache"], root / INPUT_PROMPT_CACHE)
    shutil.copytree(assets / "media", root / "media", dirs_exist_ok=True)
    if calibration_assets is not None:
        shutil.copytree(calibration_assets, root, dirs_exist_ok=True)
        print(f"[Sol-H3] Supplement calibration assets: {calibration_assets} -> {root}", flush=True)


def prepare_quant_inputs(
    config_path, repositories, *, base_dir=MODEL_ROOT, model_dir=None, assets_dir=None
):
    """Validate local inputs before replacing the source-index metadata.

    repositories maps ModelScope repository IDs to their actual download paths.
    model_dir overrides the source inventory directory without changing the YAML.
    assets_dir contains the separately extracted author libraries and prompt cache.
    No model weights are loaded, copied, or quantized; tensor checks run on CPU.
    """
    config = yaml.safe_load(Path(config_path).expanduser().read_text())
    if (
        not isinstance(config, dict)
        or config.get("version") != 2
        or config.get("model", {}).get("model_id") != "sol-h3"
    ):
        raise ValueError("Expected an HMATC v2 Sol-H3 config")
    profile = config.get("quant", {}).get("profile")
    if profile not in PROFILES:
        raise ValueError(f"Unsupported Sol-H3 profile: {profile}")
    root = (
        Path(model_dir).expanduser().resolve()
        if model_dir is not None
        else (Path(base_dir) / Path(config["model"]["model_dir"]).expanduser()).resolve()
    )
    _, assets = _asset_root(
        root, assets_dir if assets_dir is not None else quant_assets_dir(root)
    )
    repositories = {
        key: Path(value).expanduser().resolve() for key, value in repositories.items()
    }
    errors = []

    def check(label, operation):
        try:
            return operation()
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            EOFError,
            pickle.UnpicklingError,
        ) as error:
            errors.append(f"{label}: {error}")
            return None

    paths = {}

    def repository(repo):
        if repo not in repositories:
            raise ValueError(f"No download directory registered for {repo}")
        return repositories[repo]

    for key, (repo, relative) in WEIGHTS.items():

        def resolve(repo=repo, relative=relative, key=key):
            path = repository(repo) / relative
            # Both published upscaler snapshot layouts are supported explicitly.
            if key == "h3_upscaler_checkpoint":
                candidates = [
                    p
                    for p in (path, repository(repo) / Path(relative).name)
                    if p.is_file()
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"Expected one upscaler checkpoint among {path} and {repository(repo) / Path(relative).name}"
                    )
                path = candidates[0]
            return _file(path)

        paths[key] = check(key, resolve)
    h3 = check("h3_model", lambda: repository("MiniMax/MiniMax-H3"))
    adapter = check(
        "adapter_dir",
        lambda: repository("Efficient-Large-Model/H3-to-LTX-Latent-Adapter"),
    )
    paths.update(h3_model=h3, adapter_dir=adapter)
    if h3 is not None:
        for part in (
            "transformer",
            "transformer_ref",
            "text_encoder",
            "vae",
            "audio_vae",
        ):
            check(f"H3 {part}", lambda part=part: _checkpoint(h3 / part))
        for name in (
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "processor/preprocessor_config.json",
        ):
            check(name, lambda name=name: _json(_file(h3 / name)))
    if adapter is not None:
        check("adapter checkpoint", lambda: _checkpoint(adapter))
    previous = (
        check(
            "existing checkpoint-paths.json",
            lambda: _json(root / "checkpoint-paths.json"),
        )
        if (root / "checkpoint-paths.json").exists()
        else {}
    )
    for key, default in SOURCES.items():
        value = (previous or {}).get(key)

        def source_path(key=key, default=default, value=value):
            standard = (
                root / INPUT_PROMPT_CACHE if key == "refiner_prompt_cache" else assets / default
            )
            path = (root / Path(value).expanduser()).resolve() if value else standard
            # Old inventories point into root/reproduction. Redirect their
            # standard entries before archiving the legacy author directory.
            if path == (root / default).resolve():
                path = standard
            path = path.resolve(strict=True)
            if key in AUTHOR_SOURCES and path.is_relative_to(root):
                raise ValueError(f"{key} must be outside the quantization input directory: {path}")
            return path

        path = check(
            key,
            source_path,
        )
        paths[key] = path
    for key in ("upscaler_source", "refiner_prompt_cache"):
        if paths[key] is not None:
            check(key, lambda key=key: _file(paths[key]))
    if paths["sana_source"] is not None:
        directory = paths["sana_source"] / "models/minimax_h3/Sol-H3-Spark"
        if not directory.is_dir():
            errors.append(f"Missing author source: {directory}")
    if paths["ltx_source"] is not None:
        for package in ("ltx-core", "ltx-pipelines"):
            directory = paths["ltx_source"] / "packages" / package / "src"
            if not directory.is_dir():
                errors.append(f"Missing author source: {directory}")
    text_config = (
        check("Qwen config", lambda: _json(h3 / "text_encoder/config.json"))
        if h3 is not None
        else None
    )
    if text_config is not None:
        if (
            text_config.get("model_type") != "qwen3_vl"
            or text_config.get("text_config", {}).get("num_hidden_layers", 0) <= 50
        ):
            errors.append("Qwen source must be dense qwen3_vl with more than 50 layers")
        samples = check(
            "calibration.pt",
            lambda: _calibration(_file(root / "calibration.pt"), text_config),
        )
    else:
        samples = None
        check("calibration.pt", lambda: _file(root / "calibration.pt"))
    check("calibration media", lambda: _media(root, PROFILES[profile][1]))
    if paths["refiner_prompt_cache"] is not None:
        check(
            "fixed-prompt cache", lambda: _prompt_cache(paths["refiner_prompt_cache"])
        )
    for key, path in paths.items():
        if path is not None and path.is_relative_to(root / "reproduction"):
            errors.append(f"Move custom {key} outside legacy reproduction before preparation: {path}")
    if errors:
        raise ValueError(
            "Sol-H3 quantization inputs are incomplete:\n- " + "\n- ".join(errors)
        )
    # Relative paths keep author sources/cache portable; downloaded weights are referenced in place.
    manifest = {key: os.path.relpath(value, root) for key, value in paths.items()}
    _replace(root / "config.json", (h3 / "text_encoder/config.json").read_bytes())
    _replace(
        root / "checkpoint-paths.json", (json.dumps(manifest, indent=2) + "\n").encode()
    )
    legacy = root / "reproduction"
    if legacy.exists():
        # Preserve existing author files and caches rather than deleting them.
        # This runs only after external sources and all inputs have validated.
        backup = Path(tempfile.mkdtemp(prefix=root.name + "-legacy-", dir=root.parent))
        legacy.rename(backup / "reproduction")
        print(f"[Sol-H3] Archived legacy input sources: {backup / 'reproduction'}", flush=True)
    print(
        f"[Sol-H3] Quantization inputs ready: {root}; profile={profile}; samples={samples}",
        flush=True,
    )
    return root


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=MODEL_ROOT / "configs/sol-h3-landscape-5s-1344x768.yml",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODEL_ROOT,
        help="Download root; repository directory names follow model_specs.yml defaults",
    )
    parser.add_argument(
        "--assets-dir", type=Path,
        help="Separately extracted asset package; copy its calibration data before validation",
    )
    parser.add_argument(
        "--calibration-assets", type=Path,
        help="Optional native calibration overlay, such as portrait keyframes",
    )
    args = parser.parse_args(argv)
    repos = {
        repo: args.models_dir / repo.rsplit("/", 1)[-1]
        for repo in {entry[0] for entry in WEIGHTS.values()}
        | {"MiniMax/MiniMax-H3", "Efficient-Large-Model/H3-to-LTX-Latent-Adapter"}
    }
    try:
        if args.assets_dir is not None or args.calibration_assets is not None:
            config = yaml.safe_load(args.config.read_text())
            root = (MODEL_ROOT / Path(config["model"]["model_dir"]).expanduser()).resolve()
            assets = args.assets_dir if args.assets_dir is not None else quant_assets_dir(root)
            stage_quant_assets(root, assets, calibration_assets=args.calibration_assets)
        prepare_quant_inputs(args.config, repos, assets_dir=args.assets_dir)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
