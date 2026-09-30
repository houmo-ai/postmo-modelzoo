#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo_prefix_caching.py
# Description:
#   Qwen3.5 Prefix Caching inference demo using PostMo Engine.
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

"""Run Qwen3.5 generation with the model-local PostMo Prefix Cache."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
import sys

MODEL_DIR = Path(__file__).resolve().parents[1]
IMODELZOO_ROOT = MODEL_DIR.parents[2]
sys.path.insert(0, str(IMODELZOO_ROOT / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))

HOUMO_TARGET = os.environ.get("HOUMO_TARGET", "xh2")
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "output" / HOUMO_TARGET
VISION_GEARS = (96, 196, 384, 704, 1536)
DEFAULT_IMAGE_PATHS = [str(IMODELZOO_ROOT / "data" / "pic" / "beach.jpeg")]
DEFAULT_QUESTIONS = [
    "描述这张图片中的主要内容。",
    "这张图片中有哪些主要主体？",
    "描述图片中的环境和细节。",
]
DEFAULT_TEXT_QUESTIONS = [
    "存算一体技术最主要的优势是什么？",
    "存算一体技术最典型的应用是什么？",
    "存算一体技术最主要的挑战是什么？",
]


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def _infer_vision_gear(path: str) -> int | None:
    for part in (Path(path).stem, *[parent.name for parent in Path(path).parents[:2]]):
        match = re.search(r"(?:^|[_-])m(\d+)(?:$|[_-])", part, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _resolve_vision_paths(path_args, model_prefix: str) -> dict[int, str]:
    if path_args is None:
        result = {}
        for path in sorted(DEFAULT_OUTPUT_DIR.glob(f"**/{model_prefix}_visual_m*.hmm")):
            gear = _infer_vision_gear(str(path))
            if gear in VISION_GEARS:
                if gear in result:
                    raise ValueError(f"duplicate vision gear m{gear}")
                result[gear] = str(path)
        if result:
            return result
        static = sorted(DEFAULT_OUTPUT_DIR.glob(f"**/{model_prefix}_visual_*.hmm"))
        if len(static) == 1:
            return {VISION_GEARS[-1]: str(static[0])}
        fallback = DEFAULT_OUTPUT_DIR / f"{model_prefix}_visual.hmm"
        if fallback.is_file():
            return {VISION_GEARS[-1]: str(fallback)}
        raise FileNotFoundError(f"no vision HMM found for {model_prefix}")

    specs = [item for group in path_args for value in group for item in value.split(",") if item]
    result = {}
    for spec in specs:
        match = re.match(r"^m?(\d+)[=:](.+)$", spec, re.IGNORECASE)
        if match:
            candidates = [(int(match.group(1)), match.group(2).strip())]
        elif Path(spec).is_dir():
            candidates = [
                (_infer_vision_gear(str(path)), str(path))
                for path in sorted(Path(spec).rglob(f"{model_prefix}_visual_m*.hmm"))
            ]
            if not candidates:
                static = [
                    path
                    for path in sorted(Path(spec).rglob(f"{model_prefix}_visual_*.hmm"))
                    if _infer_vision_gear(str(path)) is None
                ]
                if not static:
                    static = sorted(Path(spec).rglob(f"{model_prefix}_visual.hmm"))
                candidates = [(VISION_GEARS[-1], str(path)) for path in static]
        else:
            candidates = [(_infer_vision_gear(spec), spec)]
        for gear, path in candidates:
            if gear not in VISION_GEARS:
                raise ValueError(f"vision path must identify one of gears {VISION_GEARS}: {spec}")
            if gear in result:
                raise ValueError(f"duplicate vision gear m{gear}")
            result[gear] = path
    if not result:
        raise FileNotFoundError(f"no vision HMM found for {model_prefix} under {specs}")
    return dict(sorted(result.items()))


class HmQwen35PrefixCaching:
    def __init__(self, *, args: argparse.Namespace):
        from postmo_engine.sampling import SamplingParams
        from qwen_prefix import HmQwen35PrefixCachingEngine

        self._request_sequence = 0
        self.engine = HmQwen35PrefixCachingEngine.from_model_dir(
            args.model_dir,
            model_name=args.model_name,
            model_size=args.model_size,
            ndevice=args.ndevice,
            batch=args.batch,
            prefill_path=args.prefill_path,
            decode_path=args.decode_path,
            tokenizer_path=args.tokenizer_dir,
            embedding_path=args.embedding_path,
            vision_paths=args.vision_paths,
            vision_min_pixels=args.vision_min_pixels,
            num_position_embeddings=args.num_position_embeddings,
            visual_rope_cache_length=args.visual_rope_cache_length,
            patch_size=args.patch_size,
            sampling_params=SamplingParams(
                do_argmax=args.do_argmax,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                presence_penalty=args.presence_penalty,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
            ),
            enable_prefix_cache=args.enable_prefix_cache,
            perf=args.perf,
            checkpoint_dir=args.checkpoint_preprocess_dir,
        )

    def generate(self, prompt: str, *, images, max_new_tokens: int | None):
        from qwen_shared import HmQwen35Request

        request_id = "qwen3.5-prefix-demo"
        if self.engine.checkpoint_writer is not None:
            request_id = f"{request_id}-{self._request_sequence:06d}"
            self._request_sequence += 1
        yield from self.engine.generate(
            HmQwen35Request(
                request_id=request_id,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                images=tuple(images or ()),
                system_prompt="" if images else "You are a helpful assistant.",
                image_after=False,
            )
        )

    def print_perf(self) -> None:
        self.engine.perf.print_summary()


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", dest="config_path", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--model_name", dest="model_name", type=str, default=None)
    parser.add_argument("--model_size", dest="model_size", type=str, default=None)
    parser.add_argument("--question", dest="questions", type=str, action="append", default=None)
    parser.add_argument("--prefill_path", dest="prefill_path", type=str, default=None)
    parser.add_argument("--decode_path", dest="decode_path", type=str, default=None)
    parser.add_argument("--embedding_path", dest="embedding_path", type=str, default=None)
    parser.add_argument("--vision_path", dest="vision_path", nargs="+", action="append", default=None)
    parser.add_argument("--tokenizer_dir", dest="tokenizer_dir", type=str, default=None)
    parser.add_argument("--image_path", dest="image_path", nargs="+", action="extend", default=None)
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None)
    parser.add_argument("--batch", dest="batch", type=int, default=1)
    parser.add_argument("--vision_min_pixels", dest="vision_min_pixels", type=int, default=65536)
    parser.add_argument("--num_position_embeddings", dest="num_position_embeddings", type=int, default=2304)
    parser.add_argument("--visual_rope_cache_length", dest="visual_rope_cache_length", type=int, default=3072)
    parser.add_argument("--patch_size", dest="patch_size", type=int, default=16)
    parser.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=None)
    parser.add_argument("--do-argmax", dest="do_argmax", type=_parse_bool, default=False, nargs="?", const=True)
    parser.add_argument("--seed", dest="seed", type=int, default=42)
    parser.add_argument("--temperature", dest="temperature", type=float, default=1.0)
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=20)
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=0.95)
    parser.add_argument("--presence-penalty", dest="presence_penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", dest="repetition_penalty", type=float, default=1.0)
    parser.add_argument(
        "--prefix-cache", dest="enable_prefix_cache", type=_parse_bool, default=True, nargs="?", const=True
    )
    parser.add_argument("--perf", dest="perf", type=_parse_bool, default=True, nargs="?", const=True)
    parser.add_argument(
        "--checkpoint-preprocess-dir",
        dest="checkpoint_preprocess_dir",
        type=str,
        default=None,
        help="export request, preprocess, Prefix Cache, and Prefill Runtime data",
    )
    return parser


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    import yaml

    with Path(args.config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    model_config = config["model_configs"][args.model_name][args.model_size]
    args.ndevice = args.ndevice or int(model_config.get("ndevice", 1))
    prefix = f"{args.model_name}-{args.model_size}"
    suffix = "hmms" if args.ndevice > 1 else "hmm"
    args.model_dir = DEFAULT_OUTPUT_DIR
    args.prefill_path = args.prefill_path or str(args.model_dir / f"{prefix}_prefill.{suffix}")
    args.decode_path = args.decode_path or str(args.model_dir / f"{prefix}_decode.{suffix}")
    args.embedding_path = args.embedding_path or str(args.model_dir / "hmquant" / "quant_embedding.pt")
    if args.tokenizer_dir is None:
        repos = model_config.get("modelscope_repo", [])
        name = repos[0].rsplit("/", 1)[-1] if repos else prefix
        args.tokenizer_dir = str(MODEL_DIR / name)
    args.vision_paths = _resolve_vision_paths(args.vision_path, prefix)
    if args.image_path is None:
        args.image_path = DEFAULT_IMAGE_PATHS
    else:
        args.image_path = [value for value in args.image_path if value.lower() not in {"none", "null"}]
    args.questions = args.questions or (DEFAULT_QUESTIONS if args.image_path else DEFAULT_TEXT_QUESTIONS)
    return args


def main() -> None:
    args = _resolve_args(get_args().parse_args())
    model = HmQwen35PrefixCaching(args=args)
    for question in args.questions:
        print(f"\033[1;95m\nQ: {question}\nA: ", end="", flush=True)
        for chunk in model.generate(question, images=args.image_path, max_new_tokens=args.max_new_tokens):
            if chunk.text_delta:
                print(chunk.text_delta, end="", flush=True)
        print("\033[0m")
        if args.perf:
            model.print_perf()


if __name__ == "__main__":
    main()
