#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   Run Qwen3.8-Flash-Next image or text inference on HMM artifacts.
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

"""Qwen3.8-Flash-Next demo with Host PLE and the HMM Runtime backend."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_CONFIG_PATH = HERE / "config.yaml"
DEFAULT_OUTPUT_DIR = HERE / "output" / "xh2"
HOUMO_EXAMPLES_PATH = Path(os.environ.get("HOUMO_EXAMPLES_PATH", "").strip() or str(REPO_ROOT)).expanduser()
_default_image = HOUMO_EXAMPLES_PATH / "data" / "pic" / "beach.jpeg"
if not _default_image.is_file():
    _default_image = REPO_ROOT / "data" / "pic" / "beach.jpeg"
DEFAULT_IMAGE_PATHS = [str(_default_image.resolve())]
for candidate in (REPO_ROOT / "utils/python", REPO_ROOT / "hmodel/xh2"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from postmo_engine.core import EngineRequest
from postmo_engine.sampling import SamplingParams

from qwen4 import create_qwen4_engine
from qwen4_vision import VISION_GEARS


def _parse_device_ids(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError("device IDs must be comma-separated integers") from error
    if not result or min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("device IDs must be non-negative and unique")
    return result


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def _load_config(config_path: Path, model_name: str | None, model_size: str | None) -> tuple[str, str, dict]:
    import yaml

    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    name = model_name or payload["default_model_name"]
    size = model_size or payload["default_model_size"]
    try:
        return name, size, payload["model_configs"][name][size]
    except KeyError as error:
        raise ValueError(f"unsupported model configuration: {name}-{size} in {config_path}") from error


def _find_graph(model_dir: Path, role: str, model_prefix: str) -> Path:
    expected_stems = {
        f"{prefix}_{role}".lower()
        for prefix in {model_prefix, model_prefix.replace("-", "_")}
    }
    candidates = [
        path
        for suffix in (".hmms", ".hmm")
        for path in model_dir.rglob(f"*{suffix}")
        if path.stem.lower() in expected_stems
    ]
    unique = sorted(set(path.resolve() for path in candidates))
    if len(unique) != 1:
        paths = ", ".join(str(path) for path in unique) or "none"
        raise FileNotFoundError(
            f"Expected exactly one HMM {role} graph under {model_dir}, found {len(unique)}: {paths}. "
            f"Pass --{role}-path explicitly."
        )
    return unique[0]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", dest="config_path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--model_name", "--model-name", dest="model_name", default=None)
    parser.add_argument("--model_size", "--model-size", dest="model_size", default=None)
    parser.add_argument("--model_dir", "--model-dir", dest="model_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--backend", choices=("hmm",), default="hmm")
    parser.add_argument("--mode", choices=("image", "text"), default="image", help="default: image")
    parser.add_argument("--image-path", "--image_path", nargs="+", default=DEFAULT_IMAGE_PATHS)
    parser.add_argument("--vision-path", "--vision_path", nargs="+", type=Path, default=None,
                        help="Vision HMM gear paths; default: discover available gears")
    parser.add_argument(
        "--prefill_path", "--prefill-path", dest="prefill_path", type=Path, default=None,
        help="Prefill HMM path (default: discover under output/xh2)",
    )
    parser.add_argument(
        "--decode_path", "--decode-path", dest="decode_path", type=Path, default=None,
        help="Decode HMM path (default: discover under output/xh2)",
    )
    parser.add_argument(
        "--tokenizer_dir", "--tokenizer-dir", dest="tokenizer_dir", type=Path, default=None,
        help="tokenizer directory (default: output/xh2/hmquant/hf_config)",
    )
    parser.add_argument(
        "--embedding_path", "--embedding-path", dest="embedding_path", type=Path, default=None,
        help="quantized embedding path (default: output/xh2/hmquant/quant_embedding.pt)",
    )
    parser.add_argument(
        "--ple_path", "--ple-path", dest="ple_path", type=Path,
        default=None,
        help="PLE table file prefix; packed/exponent suffixes are appended (default: <model_dir>/qwen3.8-flash-next_text.ple1)",
    )
    parser.add_argument("--ndevice", type=int, default=None, help="number of inference devices")
    parser.add_argument("--device_ids", "--device-ids", dest="device_ids", type=_parse_device_ids, default=None)
    parser.add_argument("--question", type=str, default="请描述这张图片。", help="image description instruction or text prompt")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="maximum generated tokens (default: generate until EOS or context capacity)",
    )
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--do-argmax", type=_parse_bool, nargs="?", const=True, default=False,
        help="use deterministic argmax instead of sampling",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=20)
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--perf", nargs="?", const=True, default=True, type=_parse_bool)
    return parser


def _run(engine, prompt: str, args: argparse.Namespace, request_index: int) -> None:
    request = EngineRequest(
        request_id=f"qwen3.8-{request_index:04d}",
        prompt=prompt,
        # EngineRequest requires an integer limit. With no CLI limit, use the
        # model's full context as a ceiling; generation stops earlier when the
        # prompt plus generated tokens exhaust the context.
        max_new_tokens=(
            args.max_new_tokens
            if args.max_new_tokens is not None
            else engine.module.context_max_length
        ),
    )
    print(f"Q: {prompt}\nA: ", end="", flush=True)
    start = time.perf_counter()
    for chunk in engine.generate(request, enable_thinking=args.enable_thinking,
                                 images=args.image_path if args.mode == "image" else ()):
        if chunk.text_delta:
            print(chunk.text_delta, end="", flush=True)
    elapsed_ms = (time.perf_counter() - start) * 1000
    print(f"\n[e2e] {elapsed_ms:.2f} ms")


def _run_session(engine, args: argparse.Namespace) -> None:
    if args.question is not None:
        _run(engine, args.question, args, 0)
    else:
        index = 0
        while True:
            try:
                prompt = input("User (/quit to exit): ").strip()
            except EOFError:
                break
            if prompt == "/quit":
                break
            if not prompt:
                continue
            _run(engine, prompt, args, index)
            index += 1
    if args.perf:
        engine.perf.print_summary()


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    args.model_name, args.model_size, model_config = _load_config(
        args.config_path.expanduser().resolve(), args.model_name, args.model_size
    )
    model_dir = args.model_dir.expanduser().resolve()
    vision_paths = ()
    if args.mode == "image":
        args.image_path = [str(Path(path).expanduser().resolve()) for path in args.image_path]
        for path in args.image_path:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Image does not exist: {path}")
        if args.vision_path:
            vision_paths = tuple(path.expanduser().resolve() for path in args.vision_path)
        else:
            prefix = f"{args.model_name}-{args.model_size}"
            vision_paths = tuple(path for gear in VISION_GEARS
                                 for path in [model_dir / f"{prefix}_visual_m{gear}.hmm"] if path.is_file())
        if not vision_paths:
            raise FileNotFoundError(f"No Vision HMM gears found under {model_dir}; pass --vision-path")
        for path in vision_paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    if args.ndevice is None:
        args.ndevice = int(model_config.get("ndevice", 1))
    if args.ndevice <= 0:
        raise SystemExit("--ndevice must be positive")
    device_ids = args.device_ids or tuple(range(args.ndevice))
    if len(device_ids) != args.ndevice:
        raise SystemExit(f"--device_ids provides {len(device_ids)} IDs but --ndevice is {args.ndevice}")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        raise SystemExit("--max-new-tokens must be positive")
    if args.temperature <= 0 or not 0 < args.top_p <= 1:
        raise SystemExit("temperature must be positive and top-p must be in (0, 1]")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")
    model_artifacts = model_dir / "hmquant" if (model_dir / "hmquant").is_dir() else model_dir
    ple_path = (args.ple_path.expanduser().resolve() if args.ple_path
                else model_dir / "qwen3.8-flash-next_text.ple1")
    model_prefix = f"{args.model_name}-{args.model_size}"
    prefill = args.prefill_path.expanduser().resolve() if args.prefill_path else _find_graph(
        model_dir, "prefill", model_prefix
    )
    decode = args.decode_path.expanduser().resolve() if args.decode_path else _find_graph(
        model_dir, "decode", model_prefix
    )
    if not prefill.is_file() or not decode.is_file():
        raise FileNotFoundError(f"Prefill/Decode graph is missing: {prefill}, {decode}")
    print(f"[load] model={model_prefix} backend=hmm devices={device_ids}")
    print(f"[load] prefill={prefill}")
    print(f"[load] decode={decode}")
    print(f"[load] HMM Host PLE resources={prefill.parent}")
    print(f"[load] PLE table prefix={ple_path}")
    print(f"[load] model metadata/tokenizer resources={model_artifacts}")
    params = SamplingParams(
        do_argmax=args.do_argmax,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
    )
    os.environ.setdefault("HDPL_PLATFORM", "ASIC")
    os.environ["HM_PLATFORM"] = "2"
    start = time.perf_counter()
    print("[load] initializing model runtime; large HMMS files may take time to load", flush=True)
    engine = create_qwen4_engine(
        prefill_path=prefill,
        decode_path=decode,
        model_dir=model_dir,
        tokenizer_dir=args.tokenizer_dir.expanduser().resolve() if args.tokenizer_dir else None,
        embedding_path=args.embedding_path.expanduser().resolve() if args.embedding_path else None,
        ple_path=ple_path,
        device_ids=device_ids,
        perf_enabled=args.perf,
        sampling_params=params,
        vision_paths=vision_paths,
    )
    print(f"[load] model, embedding, tokenizer, and PLE tables ready ({time.perf_counter() - start:.2f}s)")
    print(
        f"[load] runtime capacity context={engine.module.context_max_length} "
        f"prefill_chunk={engine.module.prefill_length}"
    )
    _run_session(engine, args)


if __name__ == "__main__":
    main()
