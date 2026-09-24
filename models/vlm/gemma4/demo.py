# Copyright 2025 HOUMO AI
#
# File: demo.py
# Description:
#   Gemma4 Inference Demo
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
import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from loguru import logger

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
HOUMO_EXAMPLES_PATH = os.getenv("HOUMO_EXAMPLES_PATH", ".")
assert HOUMO_TARGET == "xh2", "Only support HOUMO_TARGET: xh2"


@dataclass(frozen=True)
class ModelFiles:
    prefill: Path
    decode: Path
    embedding: Path
    tokenizer: Path
    visual: Path | None
    audio: Path | None
    assistant: Path | None
    ple: Path | None


def get_args(argv=None):
    # fmt: off
    parser = argparse.ArgumentParser()
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument("--model", help="compiled model directory")
    model_source.add_argument("-c", "--config", help="HMATC configuration used to locate the compiled model")
    parser.add_argument(
        "-d",
        "--device",
        default="0",
        help="comma-separated device IDs; supports 1 to 4 devices, e.g. 0 or 0,1",
    )
    parser.add_argument("--question", default=None, help="question to ask")
    parser.add_argument("--system_prompt", default=None, help="system prompt to control assistant behavior")
    parser.add_argument("--image", default="data/pic/beach.jpeg", help="image path")
    parser.add_argument("--audio", default="data/audio/0.wav", help="audio path")
    parser.add_argument("--max-new-tokens", type=int, default=2048, help="maximum number of new tokens to generate")
    parser.add_argument("--enable-thinking", action="store_true", help="enable thinking process")
    # fmt: on
    args = parser.parse_args(argv)
    try:
        args.devices = [int(value.strip()) for value in args.device.split(",")]
    except ValueError:
        parser.error("--device must be a comma-separated list of integer device IDs")
    if not 1 <= len(args.devices) <= 4:
        parser.error("--device must select between 1 and 4 devices")
    if any(device < 0 for device in args.devices):
        parser.error("--device IDs must be non-negative")
    if len(set(args.devices)) != len(args.devices):
        parser.error("--device IDs must not contain duplicates")
    return args


def resolve_model_dir(model=None, config=None):
    if model:
        return Path(model)
    if not config:
        return Path("output/e2b") / HOUMO_TARGET

    config_path = Path(config)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as stream:
        config_data = yaml.safe_load(stream)
    if not isinstance(config_data, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")

    target = config_data.get("target") or os.getenv("HOUMO_TARGET", "xh2")
    save_dir = os.getenv("HMATC_SAVE_DIR") or config_data.get("save_dir") or "./output"
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a non-empty string")
    if not isinstance(save_dir, str) or not save_dir.strip():
        raise ValueError("save_dir must be a non-empty string")
    return Path(save_dir) / target


def find_model(model_dir, component, required=False):
    def matches_component(path):
        model_prefix, separator, name = path.stem.partition("_")
        return bool(model_prefix and separator and name == component)

    matches = sorted(
        path
        for suffix in (".hmm", ".hmms")
        for path in model_dir.glob(f"*{suffix}")
        if matches_component(path)
    )
    if len(matches) > 1:
        raise ValueError(
            f"Multiple {component} models found: "
            + ", ".join(str(path) for path in matches)
        )
    if required and not matches:
        raise FileNotFoundError(f"{component} model not found in {model_dir}")
    return matches[0] if matches else None


def require_path(path, description):
    if not path.exists():
        raise FileNotFoundError(f"{description} not found: {path}")
    return path


def resolve_model_files(model_dir):
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise NotADirectoryError(f"Model directory not found: {model_dir}")

    hmquant_dir = model_dir / "hmquant"
    audio = find_model(model_dir, "audio")
    # 只有 E 模型导出 PLE，存在该文件时才按 Gemma4E 加载。
    ple_path = hmquant_dir / "per_layer_input_embedding.pt"
    ple = ple_path if ple_path.is_file() else None

    return ModelFiles(
        prefill=find_model(model_dir, "prefill", required=True),
        decode=find_model(model_dir, "decode", required=True),
        embedding=require_path(hmquant_dir / "quant_embedding.pt", "Embedding"),
        tokenizer=require_path(hmquant_dir / "hf_config", "Tokenizer directory"),
        visual=find_model(model_dir, "visual"),
        audio=audio,
        assistant=(
            find_model(model_dir, "mtp_draft_decode")
            or find_model(model_dir, "assistant")
        ),
        ple=ple,
    )


def create_model(files, args):
    from gemma4 import Gemma4, Gemma4E

    model_args = {
        "prefill_path": str(files.prefill),
        "decode_path": str(files.decode),
        "embedding_path": str(files.embedding),
        "tokenizer_dir": str(files.tokenizer),
        "vit_path": str(files.visual) if files.visual else None,
        "assistant_path": str(files.assistant) if files.assistant else None,
        "max_new_tokens": args.max_new_tokens,
        "devices": args.devices,
    }
    if files.ple:
        return Gemma4E(
            **model_args,
            PLE_path=str(files.ple),
            audio_path=str(files.audio) if files.audio else None,
        )
    return Gemma4(**model_args)


def resolve_input(path, input_name):
    if not path:
        return None

    resolved = Path(path)
    if not resolved.is_file():
        resolved = Path(HOUMO_EXAMPLES_PATH) / path
    if not resolved.is_file():
        logger.warning(f"{input_name} not found: {resolved}, ignoring input")
        return None
    return str(resolved)


def main():
    args = get_args()
    model_dir = resolve_model_dir(args.model, args.config)
    files = resolve_model_files(model_dir)
    model = create_model(files, args)

    image = resolve_input(args.image, "Image")
    if image and not files.visual:
        logger.warning("Image provided but visual model not found, ignoring image")
        image = None

    audio = resolve_input(args.audio, "Audio")
    if audio and not files.audio:
        logger.warning("Audio provided but audio model not found, ignoring audio")
        audio = None

    model.chat(
        args.question,
        image,
        audio,
        enable_thinking=args.enable_thinking,
        system_prompt=args.system_prompt,
    )


if __name__ == "__main__":
    main()
