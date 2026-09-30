#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   Qwen3.8 Pipeline two-device PostMo inference demo.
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

"""Run the two-stage Qwen3.8 pipeline through the model-local PostMo Engine."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
IMODELZOO_ROOT = Path(__file__).resolve().parents[4]
HOUMO_EXAMPLES_PATH = Path(os.environ.get("HOUMO_EXAMPLES_PATH", str(IMODELZOO_ROOT)))
DEFAULT_IMAGE_PATHS = [str(HOUMO_EXAMPLES_PATH / "data" / "pic" / "beach.jpeg")]
VISION_GEARS = (96, 196, 384, 704, 1536)
sys.path.insert(0, str(IMODELZOO_ROOT / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    if value.lower() in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def _vision_paths(model_path: str, model_prefix: str) -> dict[int, str]:
    result = {}
    for path in sorted(Path(model_path).glob(f"{model_prefix}_visual_m*.hmm")):
        match = re.search(r"_m(\d+)\.hmm$", path.name)
        if match and int(match.group(1)) in VISION_GEARS:
            result[int(match.group(1))] = str(path)
    if not result:
        raise FileNotFoundError(f"no visual HMM found for {model_prefix} under {model_path}")
    return result


class HmQwen35Pipeline:
    def __init__(self, args: argparse.Namespace):
        from postmo_engine.sampling import SamplingParams
        from qwen_pipeline import HmQwen35PipelineEngine

        self.engine = HmQwen35PipelineEngine.from_model_dir(
            args.model_path,
            model_prefix=f"{args.model_name}-{args.model_size}",
            tokenizer_path=args.tokenizer_dir,
            embedding_path=args.embedding_path,
            vision_paths=args.vision_paths,
            vision_min_pixels=args.vision_min_pixels,
            num_position_embeddings=args.num_position_embeddings,
            visual_rope_cache_length=args.visual_rope_cache_length,
            patch_size=args.patch_size,
            ndevice=args.ndevice,
            batch=args.batch,
            sampling_params=SamplingParams(
                do_argmax=args.do_argmax,
                temperature=args.temperature,
                top_k=args.topk,
                top_p=args.topp,
                presence_penalty=args.presence_penalty,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
            ),
            perf=args.perf,
        )

    def generate(
        self, prompt: str, *, images, max_new_tokens: int | None, system_prompt: str | None, image_after: bool = False
    ):
        from qwen_pipeline import HmQwen35PipelineEngineRequest

        request = HmQwen35PipelineEngineRequest(
            "qwen3.8-pipeline-demo",
            prompt,
            (self.engine.module.context_max_length if max_new_tokens is None else max_new_tokens),
            images=tuple(images or ()),
            system_prompt=system_prompt,
            image_after=image_after,
        )
        yield from self.engine.generate(request)

    def print_perf(self) -> None:
        self.engine.perf.print_summary()
        _print_pipeline_backend_details(self.engine.worker_perf_reports())


def _print_pipeline_backend_details(reports) -> None:
    """Print worker Backend facts separately from the standard PostMo report."""
    print("\nPipeline Backend Details")
    print("Stage   Scope       Count  Total(ms)   Avg(ms)   Min(ms)   Max(ms)")
    print("------  ----------  -----  ---------  --------  --------  --------")
    operations = ("set_input", "run", "get_output")
    for stage, report in enumerate(reports):
        for model_stage in ("vision", "prefill", "decode"):
            for operation in operations:
                matching = [
                    stats
                    for path, stats in report.scopes.items()
                    if path.startswith(f"llm.{model_stage}") and path.endswith(f".{operation}")
                ]
                if not matching:
                    continue
                count = sum(stats.count or 0 for stats in matching)
                total = sum(stats.total_ms for stats in matching)
                minimum = min(stats.min_ms for stats in matching if stats.min_ms is not None)
                maximum = max(stats.max_ms for stats in matching if stats.max_ms is not None)
                average = total / count if count else 0.0
                print(
                    f"stage{stage:<1}  {model_stage}.{operation:<10}  {count:>5}  "
                    f"{total:>9.3f}  {average:>8.3f}  {minimum:>8.3f}  {maximum:>8.3f}"
                )


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", dest="model_name", type=str, default="qwen3.8-pipeline", help="model name")
    parser.add_argument("--model_size", dest="model_size", type=str, default="27b", help="model size")
    parser.add_argument(
        "--model_path",
        dest="model_path",
        type=str,
        default=str(MODEL_DIR / "output" / "xh2"),
        help="pipeline HMM directory",
    )
    parser.add_argument(
        "--tokenizer_dir",
        dest="tokenizer_dir",
        type=str,
        default=str(MODEL_DIR / "Qwen3.8-27B"),
        help="tokenizer directory",
    )
    parser.add_argument(
        "--embedding_path",
        dest="embedding_path",
        type=str,
        default=str(MODEL_DIR / "output" / "xh2" / "hmquant" / "quant_embedding.pt"),
        help="embedding weight path",
    )
    parser.add_argument(
        "--ndevice", dest="ndevice", type=int, choices=[2], default=2, help="pipeline devices, fixed to 2"
    )
    parser.add_argument("--batch", dest="batch", type=int, choices=[1], default=1, help="batch size, fixed to 1")
    parser.add_argument("--question", dest="question", type=str, default="描述这些图片", help="question")
    parser.add_argument("--system_prompt", dest="system_prompt", type=str, default=None, help="system prompt")
    parser.add_argument("--image_path", dest="image_path", nargs="+", action="extend", default=None, help="image paths")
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
        help="maximum generated tokens; defaults to no limit before EOS or context capacity",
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
    parser.add_argument("--topk", dest="topk", type=int, default=20, help="top-k filtering")
    parser.add_argument("--topp", dest="topp", type=float, default=0.95, help="top-p filtering")
    parser.add_argument(
        "--presence-penalty", dest="presence_penalty", type=float, default=0.0, help="presence penalty"
    )
    parser.add_argument(
        "--repetition-penalty", dest="repetition_penalty", type=float, default=1.0, help="repetition penalty"
    )
    parser.add_argument(
        "--perf", dest="perf", type=_parse_bool, nargs="?", const=True, default=True, help="enable performance report"
    )
    return parser


def main() -> None:
    args = get_args().parse_args()
    args.vision_paths = _vision_paths(
        args.model_path,
        f"{args.model_name}-{args.model_size}",
    )
    model = HmQwen35Pipeline(args)
    print(f"\033[1;95m\nQ: {args.question}\nA: ", end="", flush=True)
    for chunk in model.generate(
        args.question,
        images=args.image_path or DEFAULT_IMAGE_PATHS,
        max_new_tokens=args.max_new_tokens,
        system_prompt=args.system_prompt,
    ):
        if chunk.text_delta:
            print(chunk.text_delta, end="", flush=True)
    print("\033[0m")
    if args.perf:
        model.print_perf()


if __name__ == "__main__":
    main()
