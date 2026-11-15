#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   Qwen3.5 Text/Vision inference demo using the model-local PostMo Engine.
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

"""Run Qwen3.5 Text/Vision generation through the local PostMo Engine."""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path
import sys

MODEL_DIR = Path(__file__).resolve().parents[1]
IMODELZOO_ROOT = MODEL_DIR.parents[2]
HOUMO_EXAMPLES_PATH = Path(os.environ.get("HOUMO_EXAMPLES_PATH", str(IMODELZOO_ROOT)))
sys.path.insert(0, str(IMODELZOO_ROOT / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))

HOUMO_TARGET = os.environ.get("HOUMO_TARGET", "xh2")
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "output" / HOUMO_TARGET
DEFAULT_HMONNX_DIR = DEFAULT_OUTPUT_DIR / "hmquant"
DEFAULT_IMAGE_PATHS = [str(HOUMO_EXAMPLES_PATH / "data" / "pic" / "beach.jpeg")]
VISION_GEARS = (96, 196, 384, 704, 1536)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def _infer_vision_gear(path: str) -> int | None:
    parts = [Path(path).stem, *[parent.name for parent in Path(path).parents[:2]]]
    for part in parts:
        match = re.search(r"(?:^|[_-])m(\d+)(?:$|[_-])", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _find_hmonnx_model(directory: Path, role: str) -> str:
    paths = sorted(directory.glob("hmquant_*.onnx")) or sorted(directory.glob("*.onnx"))
    if len(paths) != 1:
        raise ValueError(f"{role} directory must contain one HMONNX model: {directory}")
    return str(paths[0])


def _discover_hmonnx_path(role: str) -> str:
    directories = [DEFAULT_HMONNX_DIR / "prefill"] if role == "prefill" else sorted(
        path
        for path in DEFAULT_HMONNX_DIR.glob("decode*")
        if path.is_dir() and not any(key in path.name for key in ("mtp", "draft"))
    )
    if len(directories) != 1 or not directories[0].is_dir():
        raise ValueError(f"hmquant directory must contain one {role} directory: {DEFAULT_HMONNX_DIR}")
    return _find_hmonnx_model(directories[0], role)


def _discover_vision_paths(model_prefix: str, backend: str) -> dict[int, str]:
    paths: dict[int, str] = {}
    if backend == "hmonnx":
        candidates = sorted(DEFAULT_HMONNX_DIR.glob("vis*/**/*.onnx"))
    else:
        candidates = sorted(DEFAULT_OUTPUT_DIR.glob(f"**/{model_prefix}_visual_m*.hmm"))
    for path in candidates:
        gear = _infer_vision_gear(str(path))
        if gear in VISION_GEARS:
            if gear in paths:
                raise ValueError(f"duplicate vision gear m{gear}")
            paths[gear] = str(path)
    if paths:
        return dict(sorted(paths.items()))
    if backend == "hmonnx":
        if len(candidates) == 1:
            return {VISION_GEARS[-1]: str(candidates[0])}
        raise FileNotFoundError(f"no vision HMONNX found under {DEFAULT_HMONNX_DIR}")
    static = sorted(
        path
        for path in DEFAULT_OUTPUT_DIR.glob(f"**/{model_prefix}_visual_*.hmm")
        if _infer_vision_gear(str(path)) is None
    )
    if len(static) == 1:
        return {VISION_GEARS[-1]: str(static[0])}
    fallback = DEFAULT_OUTPUT_DIR / f"{model_prefix}_visual.hmm"
    if fallback.is_file():
        return {VISION_GEARS[-1]: str(fallback)}
    raise FileNotFoundError(f"no vision HMM found for {model_prefix} under {DEFAULT_OUTPUT_DIR}")


def _resolve_vision_paths(path_args, model_prefix: str, backend: str) -> dict[int, str]:
    if path_args is None:
        return _discover_vision_paths(model_prefix, backend)
    specs = [item for group in path_args for value in group for item in value.split(",") if item]
    expanded: list[tuple[int | None, str]] = []
    for spec in specs:
        explicit = re.match(r"^m?(\d+)[=:](.+)$", spec, flags=re.IGNORECASE)
        if explicit:
            expanded.append((int(explicit.group(1)), explicit.group(2).strip()))
        elif Path(spec).is_dir():
            pattern = "*.onnx" if backend == "hmonnx" else f"{model_prefix}_visual_m*.hmm"
            directory_paths = [
                (_infer_vision_gear(str(path)), str(path))
                for path in sorted(Path(spec).rglob(pattern))
            ]
            if not directory_paths and backend == "hmm":
                static_paths = [
                    path
                    for path in sorted(Path(spec).rglob(f"{model_prefix}_visual_*.hmm"))
                    if _infer_vision_gear(str(path)) is None
                ]
                if not static_paths:
                    static_paths = sorted(Path(spec).rglob(f"{model_prefix}_visual.hmm"))
                directory_paths = [(VISION_GEARS[-1], str(path)) for path in static_paths]
            expanded.extend(directory_paths)
        else:
            expanded.append((_infer_vision_gear(spec), spec))
    if not expanded:
        raise FileNotFoundError(f"no vision HMM found for {model_prefix} under {specs}")
    if any(gear is None for gear, _ in expanded):
        raise ValueError("cannot infer vision gear; use <gear>=<path>")
    result: dict[int, str] = {}
    for gear, path in expanded:
        assert gear is not None
        if gear not in VISION_GEARS:
            raise ValueError(f"unsupported vision gear m{gear}")
        if gear in result:
            raise ValueError(f"duplicate vision gear m{gear}")
        result[gear] = path
    return dict(sorted(result.items()))


def _discover_lora_path(
    model_name: str | None, model_size: str | None, prefill_path: str | Path
) -> Path | None:
    """Select one adapter LoRA input directory beside the compiled prefill HMM.

    The compiler also writes ``<prefix>_prefill_lora_input`` as a reference.
    Runtime inputs are the adapter-named directories, so the unnamed directory
    is not a fallback.
    """
    if model_name is None or model_size is None:
        return None
    model_prefix = f"{model_name}-{model_size}"
    model_dir = Path(prefill_path).expanduser().resolve().parent
    candidates = sorted(
        path for path in model_dir.glob(f"{model_prefix}_*_prefill_lora_input") if path.is_dir()
    )
    logger.info(
        "Found %d LoRA input directories for %s under %s", len(candidates), model_prefix, model_dir
    )
    if not candidates:
        return None
    lora_path = candidates[0].resolve()
    logger.info("Selected LoRA input directory: %s", lora_path)
    return lora_path


class HmQwen35:
    """User-facing wrapper around one model-local PostMo Engine."""

    def __init__(self, *, args: argparse.Namespace):
        from qwen import HmQwen35Engine
        from postmo_engine.sampling import SamplingParams

        self._request_sequence = 0
        backend = None
        if args.backend == "hmonnx":
            from postmo_engine.backend import RuntimeBackend, hmonnx_runtime
            from postmo_engine.perf import PerfTracker

            tracker = PerfTracker.create(enabled=args.perf, aggregate_parents=False)
            backend = RuntimeBackend(perf=tracker, runtime=hmonnx_runtime)
        self.engine = HmQwen35Engine.from_model_dir(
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
            lora_path=args.lora_path,
            sampling_params=SamplingParams(
                do_argmax=args.do_argmax,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                presence_penalty=args.presence_penalty,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
            ),
            token_argmax_single=args.token_argmax_single,
            perf=args.perf,
            aggregate_parents=False,
            backend=backend,
            checkpoint_dir=args.checkpoint_preprocess_dir,
        )

    def generate(
        self,
        prompt: str,
        *,
        images,
        max_new_tokens,
        keep_history,
        system_prompt,
        user_content=None,
        enable_thinking=False,
        image_after=False,
    ):
        from qwen_shared import HmQwen35Request

        request_id = "qwen3.5-demo"
        if self.engine.checkpoint_writer is not None:
            request_id = f"{request_id}-{self._request_sequence:06d}"
            self._request_sequence += 1
        request = HmQwen35Request(
            request_id=request_id,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            images=tuple(images or ()),
            keep_history=keep_history,
            system_prompt=system_prompt,
            user_content=None if user_content is None else tuple(user_content),
            enable_thinking=enable_thinking,
            image_after=image_after,
        )
        for chunk in self.engine.generate(request):
            if chunk.text_delta:
                yield chunk.text_delta

    def reset_lora(self, lora_path: str | Path | None) -> None:
        self.engine.module.reset_lora(lora_path)

    def print_perf(self) -> None:
        self.engine.perf.print_summary()


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", dest="config_path", type=str, default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml"
    )
    parser.add_argument("--model_name", dest="model_name", type=str, default=None, help="model name")
    parser.add_argument("--model_size", dest="model_size", type=str, default=None, help="model size")
    parser.add_argument(
        "--backend",
        choices=("hmm", "hmonnx"),
        default="hmm",
        help="runtime backend (default: hmm)",
    )
    parser.add_argument("--question", dest="question", type=str, default="描述这些图片", help="question or instruction")
    parser.add_argument("--system_prompt", dest="system_prompt", type=str, default=None, help="system prompt")
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="enable thinking mode",
    )
    parser.add_argument("--prefill_path", dest="prefill_path", type=str, default=None, help="prefill HMM path")
    parser.add_argument("--decode_path", dest="decode_path", type=str, default=None, help="decode HMM path")
    parser.add_argument("--embedding_path", dest="embedding_path", type=str, default=None, help="embedding path")
    parser.add_argument(
        "--vision_path", dest="vision_path", nargs="+", action="append", default=None, help="vision HMM paths"
    )
    parser.add_argument("--tokenizer_dir", dest="tokenizer_dir", type=str, default=None, help="tokenizer directory")
    parser.add_argument(
        "--image_path", dest="image_path", nargs="+", action="extend", default=None,
        help="one or more image paths, in input order; repeatable; defaults to data/pic/beach.jpeg",
    )
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, help="number of devices")
    parser.add_argument("--batch", dest="batch", type=int, default=1, help="inference batch size")
    parser.add_argument(
        "--vision_min_pixels", dest="vision_min_pixels", type=int, default=65536, help="minimum image pixels"
    )
    parser.add_argument(
        "--num_position_embeddings",
        dest="num_position_embeddings",
        type=int,
        default=2304,
        help="visual position embeddings",
    )
    parser.add_argument(
        "--visual_rope_cache_length",
        dest="visual_rope_cache_length",
        type=int,
        default=3072,
        help="visual RoPE cache length",
    )
    parser.add_argument("--patch_size", dest="patch_size", type=int, default=16, help="vision patch size")
    parser.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        help="maximum generated tokens; omit to generate until EOS or context capacity",
    )
    parser.add_argument(
        "--do-argmax",
        dest="do_argmax",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="use deterministic argmax instead of sampling",
    )
    parser.add_argument("--seed", dest="seed", type=int, default=42, help="random sampling seed")
    parser.add_argument("--temperature", dest="temperature", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=20, help="top-k filtering")
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=0.95, help="top-p filtering")
    parser.add_argument("--presence-penalty", dest="presence_penalty", type=float, default=0.0, help="presence penalty")
    parser.add_argument(
        "--repetition-penalty", dest="repetition_penalty", type=float, default=1.0, help="repetition penalty"
    )
    parser.add_argument("--lora", dest="lora", action="store_true", default=False, help="enable LoRA")
    parser.add_argument(
        "--perf",
        dest="perf",
        type=_parse_bool,
        default=True,
        nargs="?",
        const=True,
        help="enable performance reporting",
    )
    parser.add_argument(
        "--it", dest="it", type=_parse_bool, default=False, nargs="?", const=True, help="interactive mode"
    )
    parser.add_argument(
        "--history",
        dest="history",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="retain history in interactive mode",
    )
    parser.add_argument(
        "--checkpoint-preprocess-dir",
        dest="checkpoint_preprocess_dir",
        type=str,
        default=None,
        help="export request, preprocess, and Prefill Runtime data under this directory",
    )
    parser.add_argument(
        "--token-argmax-single",
        dest="token_argmax_single",
        type=str,
        default=None,
        help="standalone token-argmax HMM for decode logits [1,1,V]; default off",
    )
    return parser


def _load_model_config(args: argparse.Namespace):
    import yaml

    with Path(args.config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    try:
        return config["model_configs"][args.model_name][args.model_size]
    except KeyError as error:
        raise ValueError(f"unsupported model configuration: {args.model_name}-{args.model_size}") from error


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    model_config = _load_model_config(args)
    args.ndevice = args.ndevice or int(model_config.get("ndevice", 1))
    args.model_dir = DEFAULT_OUTPUT_DIR
    prefix = f"{args.model_name}-{args.model_size}"
    if args.backend == "hmonnx":
        args.prefill_path = args.prefill_path or _discover_hmonnx_path("prefill")
        args.decode_path = args.decode_path or _discover_hmonnx_path("decode")
    else:
        suffix = "hmms" if args.ndevice > 1 else "hmm"
        args.prefill_path = args.prefill_path or str(args.model_dir / f"{prefix}_prefill.{suffix}")
        args.decode_path = args.decode_path or str(args.model_dir / f"{prefix}_decode.{suffix}")
    args.embedding_path = args.embedding_path or str(args.model_dir / "hmquant" / "quant_embedding.pt")
    if args.tokenizer_dir is None:
        repos = model_config.get("modelscope_repo", [])
        name = repos[0].rsplit("/", 1)[-1] if repos else prefix
        args.tokenizer_dir = str(MODEL_DIR / name)
    args.vision_paths = _resolve_vision_paths(args.vision_path, prefix, args.backend)
    if args.lora and not (args.model_name == "qwen3.6" and args.model_size == "35b-a3b"):
        raise ValueError("LoRA mode is only provided for qwen3.6-35b-a3b")
    args.lora_path = None
    if args.lora:
        args.lora_path = _discover_lora_path(args.model_name, args.model_size, args.prefill_path)
        if args.lora_path is None:
            raise FileNotFoundError(
                f"LoRA mode requested, but no LoRA input directory was found beside {args.prefill_path}"
            )
    return args


def _read_question():
    try:
        return input("Input your instruction here: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _read_images():
    """Read optional image paths. Enter keeps the request text-only."""
    try:
        value = input("Image paths (comma-separated, Enter for text only): ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if not value:
        return None
    return [path.strip() for path in value.split(",") if path.strip()]


def _switch_lora(model: HmQwen35) -> None:
    if not model.engine.module.lora_input_names:
        logger.warning("This model does not support LoRA import")
        return
    while True:
        try:
            value = input("Please input LoRA path (or 'base'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not value:
            return
        if value.lower() == "base":
            model.reset_lora(None)
            logger.info("Successfully switched LoRA: base")
            return
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            logger.warning("LoRA path does not exist, please input again: %s", path)
            continue
        model.reset_lora(path)
        logger.info("Successfully switched LoRA: %s", path)
        return


def _run_once(model: HmQwen35, args: argparse.Namespace, question: str, *, images, keep_history: bool) -> None:
    print(f"\033[1;95m\nQ: {question}\nA: ", end="", flush=True)
    for chunk in model.generate(
        question,
        images=images,
        max_new_tokens=args.max_new_tokens,
        keep_history=keep_history,
        system_prompt=args.system_prompt,
        enable_thinking=args.enable_thinking,
    ):
        print(f"\033[1;95m{chunk}", end="", flush=True)
    print("\033[0m")
    if args.perf:
        model.print_perf()


def main() -> None:
    args = _resolve_args(get_args().parse_args())
    model = HmQwen35(args=args)
    supports_vision = bool(args.vision_paths)
    if not args.it:
        _run_once(
            model,
            args,
            args.question,
            images=args.image_path or (DEFAULT_IMAGE_PATHS if supports_vision else None),
            keep_history=False,
        )
        return
    keep_history = False
    while True:
        question = _read_question()
        if question is None or question.lower() in {"", "stop", "exit", "quit"}:
            break
        if question.lower() == "switch lora":
            _switch_lora(model)
            continue
        images = _read_images() if supports_vision else None
        _run_once(model, args, question, images=images, keep_history=keep_history)
        keep_history = bool(args.history)


if __name__ == "__main__":
    main()
