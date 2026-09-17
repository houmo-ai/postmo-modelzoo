# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   Qwen3.5 continuous-batching multimodal generation demo.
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

"""Run Qwen3.5 requests through the model-local continuous-batching engine."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import unicodedata

MODEL_DIR = Path(__file__).resolve().parent
IMODELZOO_ROOT = MODEL_DIR.parents[3]
sys.path.insert(0, str(IMODELZOO_ROOT / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))

DEFAULT_MODEL_DIR = MODEL_DIR / "output" / os.environ.get("HOUMO_TARGET", "xh2")
DEFAULT_IMAGE_PATH = IMODELZOO_ROOT / "data" / "pic" / "beach.jpeg"


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


DEFAULT_PROMPTS = (
    "描述这些图片",
    "你好，介绍下你自己。",
    "1+1=？",
    "介绍下存算一体的技术优势。",
    "如何评价这个图片的风格",
    "你相比qwen3有什么优点？",
    "3x2000+2026-9x7=?",
    "今天天气怎么样？",
)


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Qwen3.5 continuous batching with four active slots")
    parser.add_argument(
        "--model-dir",
        dest="model_dir",
        type=str,
        default=str(DEFAULT_MODEL_DIR),
        help="directory containing the HMM files and hmquant/",
    )
    parser.add_argument("--prefill-path", dest="prefill_path", type=str, default=None, help="Prefill HMM path")
    parser.add_argument("--decode-path", dest="decode_path", type=str, default=None, help="Decode HMM path")
    parser.add_argument("--tokenizer-dir", dest="tokenizer_path", type=str, default=None, help="Tokenizer directory")
    parser.add_argument(
        "--embedding-path", dest="embedding_path", type=str, default=None, help="Quantized embedding path"
    )
    parser.add_argument(
        "--vision-path",
        dest="vision_paths",
        action="append",
        default=None,
        help="dynamic Vision HMM path; repeat for multiple gears",
    )
    parser.add_argument(
        "--image-path",
        dest="image_path",
        type=str,
        default=str(DEFAULT_IMAGE_PATH),
        help="image for the default vision request",
    )
    parser.add_argument(
        "--request",
        dest="request_count",
        type=int,
        default=8,
        help="total request count; at most four requests decode concurrently",
    )
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=1, help="number of devices")
    parser.add_argument("--device", dest="device", type=int, default=0, help="device index")
    parser.add_argument(
        "--max-new-tokens", dest="max_new_tokens", type=int, default=1024, help="maximum generated tokens per request"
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
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=None, help="top-k filtering")
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=1.0, help="top-p filtering")
    parser.add_argument("--presence-penalty", dest="presence_penalty", type=float, default=0.0, help="presence penalty")
    parser.add_argument(
        "--repetition-penalty", dest="repetition_penalty", type=float, default=1.0, help="repetition penalty"
    )
    parser.add_argument("--perf", dest="perf", type=bool, default=True, help="print PostMo performance summary")
    parser.add_argument(
        "--no-refresh",
        dest="no_refresh",
        action="store_true",
        help="disable ANSI in-place refresh and append streaming output",
    )
    parser.add_argument(
        "--prompt", dest="prompts", action="append", help="override one default prompt; repeat up to request count"
    )
    return parser


def main() -> None:
    args = get_args().parse_args()
    if args.request_count <= 0:
        raise ValueError("--request must be greater than zero")
    prompts = list(args.prompts or DEFAULT_PROMPTS[: args.request_count])
    if len(prompts) < args.request_count:
        prompts.extend(
            DEFAULT_PROMPTS[index % len(DEFAULT_PROMPTS)] for index in range(len(prompts), args.request_count)
        )
    prompts = prompts[: args.request_count]
    from qwen35_multibatch_engine import Qwen35MultiBatchEngine
    from qwen35_multibatch_types import Qwen35BatchRequest
    from postmo_engine.sampling import SamplingParams

    vision_paths = None
    if args.vision_paths:
        vision_paths = {}
        for path in args.vision_paths:
            import re

            match = re.search(r"_visual_m(\d+)\.hmm$", Path(path).name)
            if match is None:
                raise ValueError(f"cannot infer dynamic Vision gear from: {path}")
            vision_paths[int(match.group(1))] = path
    engine = Qwen35MultiBatchEngine.from_model_dir(
        args.model_dir,
        batch=4,
        ndevice=args.ndevice,
        device=args.device,
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        tokenizer_path=args.tokenizer_path,
        embedding_path=args.embedding_path,
        vision_paths=vision_paths,
        sampling_params=SamplingParams(
            do_argmax=args.do_argmax,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            seed=args.seed,
        ),
        perf=args.perf,
    )
    requests = [
        Qwen35BatchRequest(
            f"qwen3.5-batch-{index}",
            prompt,
            args.max_new_tokens,
            (args.image_path,) if index in (0, 4) and prompt == DEFAULT_PROMPTS[index] else (),
        )
        for index, prompt in enumerate(prompts)
    ]
    answers = {request.request_id: "" for request in requests}
    finished = set()
    previews = {request.request_id: "" for request in requests}
    interactive = not args.no_refresh
    latest_request_id = None
    terminal_columns = max(40, shutil.get_terminal_size(fallback=(120, 24)).columns - 1)

    def display_width(value: str) -> int:
        return sum(2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1 for char in value)

    def fit_line(value: str, width: int) -> str:
        if display_width(value) <= width:
            return value
        result = []
        used = 0
        target = max(0, width - 3)
        for char in value:
            char_width = 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
            if used + char_width > target:
                break
            result.append(char)
            used += char_width
        return "".join(result) + "..."

    def one_line(value: str, limit: int = 100) -> str:
        value = " ".join(value.split())
        return value if len(value) <= limit else "..." + value[-(limit - 3) :]

    def render_status() -> None:
        done_count = len(finished)
        latest = previews[latest_request_id] if latest_request_id is not None else ""
        latest_index = next(
            (index for index, request in enumerate(requests) if request.request_id == latest_request_id),
            None,
        )
        line = f"progress {done_count}/{len(requests)} done"
        if latest:
            line += f" | batch{latest_index}: {one_line(latest, 120)}"
        line = fit_line(line, terminal_columns)
        if interactive:
            # Keep the streaming display to exactly one physical terminal line.
            sys.stdout.write("\r\033[2K" + line)
        else:
            sys.stdout.write("\r" + line)
        sys.stdout.flush()

    render_status()
    for chunk in engine.generate(requests):
        if chunk.text_delta:
            answers[chunk.request_id] += chunk.text_delta
            previews[chunk.request_id] = answers[chunk.request_id]
            latest_request_id = chunk.request_id
        if chunk.is_final:
            finished.add(chunk.request_id)
        render_status()

    sys.stdout.write("\n")
    sys.stdout.flush()

    print("\n=== Final Answers ===")
    for index, request in enumerate(requests):
        print(f"\nQuestion {index}: {request.prompt}")
        print(f"Answer {index}:")
        print(answers[request.request_id])
    if args.perf:
        engine.perf.print_summary()


if __name__ == "__main__":
    main()
