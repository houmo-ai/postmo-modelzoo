#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo_dflash.py
# Description:
#   Run Qwen3.8-27B DFlash2 speculative decoding through the PostMo Engine.
#   Inference on HOUMO AI device.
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

"""Run the Qwen3.8-27B DFlash2 demo (text and image) on HOUMO AI device."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[1]
IMODELZOO_ROOT = Path(__file__).resolve().parents[4]
HOUMO_EXAMPLES_PATH = Path(os.getenv("HOUMO_EXAMPLES_PATH", str(IMODELZOO_ROOT)))
ENGINE_SRC = HOUMO_EXAMPLES_PATH / "utils" / "python"
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, str(ENGINE_SRC))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "output" / HOUMO_TARGET
DEFAULT_IMAGE_PATHS = [str(HOUMO_EXAMPLES_PATH / "data" / "pic" / "beach.jpeg")]
VISION_GEARS = (96, 196, 384, 704, 1536)


class HmQwen35Dflash:
    """User-facing Qwen3.8-27B DFlash2 wrapper around one HmQwen35DflashEngine."""

    def __init__(
        self,
        *,
        prefill_path,
        decode_path,
        draft_context_path,
        draft_context_decode_path,
        draft_decode_path,
        embedding_path,
        tokenizer_path,
        model_name: str | None = None,
        model_size: str | None = None,
        ndevice: int = 1,
        device_id: int = 0,
        perf: bool = False,
        vision_paths: dict[int, str] | None = None,
    ):
        from qwen_dflash import HmQwen35DflashEngine

        self.engine = HmQwen35DflashEngine(
            prefill_path,
            decode_path,
            draft_context_path,
            draft_context_decode_path,
            draft_decode_path,
            embedding_path,
            tokenizer_path,
            ndevice=ndevice,
            device_id=device_id,
            perf=perf,
            vision_paths=vision_paths,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        images=None,
    ):
        yield from self.engine.generate(
            prompt, max_new_tokens=max_new_tokens, images=images
        )

    def print_perf(self) -> None:
        _print_dflash_perf(self.engine)


def _infer_vision_gear(path: str) -> int | None:
    parts = [Path(path).stem, *[parent.name for parent in Path(path).parents[:2]]]
    for part in parts:
        match = re.search(r"(?:^|[_-])m(\d+)(?:$|[_-])", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


_LLM_ROLES = (
    "prefill",
    "decode",
    "dflash_draft_context",
    "dflash_draft_context_decode",
    "dflash_draft_decode",
)
_ROLE_TO_ARG = {
    "prefill": "prefill_path",
    "decode": "decode_path",
    "dflash_draft_context": "draft_context_path",
    "dflash_draft_context_decode": "draft_context_decode_path",
    "dflash_draft_decode": "draft_decode_path",
}


def _device_count(compile_dir: Path) -> int:
    devices = {
        match.group(1)
        for path in compile_dir.rglob("*")
        for match in [re.search(r"device(\d+)", path.name)]
        if match
    }
    return len(devices)


def _detect_ndevice(model_dir: Path, model_prefix: str) -> int:
    suffixes = set()
    for role in _LLM_ROLES:
        for suffix in ("hmm", "hmms"):
            if (model_dir / f"{model_prefix}_{role}.{suffix}").is_file():
                suffixes.add(suffix)
    if not suffixes:
        raise FileNotFoundError(
            f"no DFlash2 LLM graphs found for {model_prefix} under {model_dir}"
        )
    if suffixes == {"hmm"}:
        return 1
    if "hmm" in suffixes:
        raise ValueError(
            f"{model_dir} mixes .hmm and .hmms DFlash2 graphs; pass --ndevice explicitly"
        )
    counts = set()
    for role in _LLM_ROLES:
        compile_dir = model_dir / "tcim" / f"{model_prefix}_{role}"
        if compile_dir.is_dir():
            count = _device_count(compile_dir)
            if count:
                counts.add(count)
    if len(counts) != 1:
        raise ValueError(f"cannot infer ndevice from {model_dir}; pass --ndevice 2 or 4")
    ndevice = counts.pop()
    if ndevice not in (2, 4):
        raise ValueError(f"unsupported DFlash2 ndevice={ndevice} under {model_dir}")
    return ndevice


def _discover_vision_paths(model_prefix: str, model_dir: Path) -> dict[int, str]:
    paths: dict[int, str] = {}
    candidates = sorted(model_dir.glob(f"{model_prefix}_visual_m*.hmm"))
    for path in candidates:
        gear = _infer_vision_gear(str(path))
        if gear in VISION_GEARS:
            paths.setdefault(gear, str(path))
    if paths:
        return dict(sorted(paths.items()))
    static = sorted(
        path
        for path in model_dir.glob(f"{model_prefix}_visual_*.hmm")
        if _infer_vision_gear(str(path)) is None
    )
    if len(static) == 1:
        return {VISION_GEARS[-1]: str(static[0])}
    fallback = model_dir / f"{model_prefix}_visual.hmm"
    if fallback.is_file():
        return {VISION_GEARS[-1]: str(fallback)}
    return {}


def _read_question():
    try:
        return input("Input your instruction here: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="path to config.yaml",
    )
    parser.add_argument(
        "--model_name",
        dest="model_name",
        type=str,
        default=None,
        help="model name",
    )
    parser.add_argument(
        "--model_size",
        dest="model_size",
        type=str,
        default=None,
        help="model size",
    )
    parser.add_argument(
        "--question",
        dest="question",
        type=str,
        default="请介绍一下存算一体技术的优势",
        help="question or instruction sent to the model",
    )
    parser.add_argument(
        "--prefill_path",
        dest="prefill_path",
        type=str,
        default=None,
        help="path to the main prefill HMM model",
    )
    parser.add_argument(
        "--decode_path",
        dest="decode_path",
        type=str,
        default=None,
        help="path to the decode HMM model",
    )
    parser.add_argument(
        "--draft_context_path",
        dest="draft_context_path",
        type=str,
        default=None,
        help="path to the DFlash2 draft_context HMM model",
    )
    parser.add_argument(
        "--draft_context_decode_path",
        dest="draft_context_decode_path",
        type=str,
        default=None,
        help="path to the DFlash2 draft_context_decode HMM model",
    )
    parser.add_argument(
        "--draft_decode_path",
        dest="draft_decode_path",
        type=str,
        default=None,
        help="path to the DFlash2 draft_decode HMM model",
    )
    parser.add_argument(
        "--embedding_path",
        dest="embedding_path",
        type=str,
        default=None,
        help="path to the embedding weights",
    )
    parser.add_argument(
        "--tokenizer_dir",
        dest="tokenizer_dir",
        type=str,
        default=None,
        help="path to the tokenizer configuration",
    )
    parser.add_argument(
        "--image_path",
        dest="image_path",
        nargs="+",
        action="extend",
        default=None,
        help="image paths",
    )
    parser.add_argument(
        "--model_path",
        "--model-path",
        dest="model_path",
        type=str,
        default=None,
        help="directory containing the compiled DFlash2 graphs; "
        "single-device .hmm and multi-device .hmms are detected automatically",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        choices=(1, 2, 4),
        default=None,
        help="number of Houmo devices used for inference: 1, 2, or 4; "
        "inferred from --model_path when omitted",
    )
    parser.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        help="maximum generated tokens including the prefill token",
    )
    parser.add_argument(
        "--enable-thinking",
        dest="enable_thinking",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="enable thinking mode",
    )
    parser.add_argument(
        "--reasoning-effort",
        dest="reasoning_effort",
        choices=("xhigh", "medium", "low"),
        default=None,
        help="thinking effort; used only when --enable-thinking is set",
    )
    parser.add_argument("--temperature", dest="temperature", type=float, default=1.0)
    parser.add_argument(
        "--draft-sample-method",
        dest="draft_sample_method",
        choices=["greedy", "probabilistic"],
        default="greedy",
        help="DFlash2 draft selector: 'greedy' (argmax, deterministic) or "
        "'probabilistic' (sampled, paired with standard rejection sampling)",
    )
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=None)
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=None)
    parser.add_argument("--seed", dest="seed", type=int, default=None)
    parser.add_argument("--num-draft-tokens", dest="num_draft_tokens", type=int, default=7)
    parser.add_argument(
        "--context_length",
        dest="context_length",
        type=str,
        default=None,
        help="context length of the DFlash2 resource, such as 128k or 256k; "
        "informational only. Defaults to 128k for 1 device and 256k for 2 or 4 devices",
    )
    parser.add_argument(
        "--perf",
        dest="perf",
        type=_parse_bool,
        default=True,
        help="enable performance reporting",
        nargs="?",
        const=True,
    )
    parser.add_argument(
        "--it",
        type=_parse_bool,
        default=False,
        help="enable interactive mode",
        nargs="?",
        const=True,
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


def _resolve_model_paths(args: argparse.Namespace, model_config) -> None:
    model_prefix = f"{args.model_name}-{args.model_size}"
    model_dir = Path(args.model_path).expanduser().resolve() if args.model_path else DEFAULT_OUTPUT_DIR
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model path does not exist: {model_dir}")
    if args.ndevice is None and args.model_path:
        args.ndevice = _detect_ndevice(model_dir, model_prefix)
    args.ndevice = args.ndevice or int(model_config.get("ndevice", 1))
    if args.ndevice not in (1, 2, 4):
        raise ValueError("DFlash2 only supports ndevice=1, 2, or 4")
    suffix = "hmms" if args.ndevice > 1 else "hmm"
    quant_dir = model_dir / "hmquant"
    if not quant_dir.is_dir():
        quant_dir = DEFAULT_OUTPUT_DIR / "hmquant"
    for role, arg_name in _ROLE_TO_ARG.items():
        if getattr(args, arg_name) is None:
            setattr(args, arg_name, str(model_dir / f"{model_prefix}_{role}.{suffix}"))
    if args.embedding_path is None:
        args.embedding_path = str(quant_dir / "quant_embedding.pt")
    if args.tokenizer_dir is None:
        tokenizer_candidates = [
            quant_dir / "hf_config",
            model_dir / "tokenizer",
            model_dir / "hf_config",
            DEFAULT_OUTPUT_DIR / "hmquant" / "hf_config",
            DEFAULT_OUTPUT_DIR / "tokenizer",
        ]
        tokenizer_dir = next((d for d in tokenizer_candidates if d.is_dir()), None)
        if tokenizer_dir is not None:
            args.tokenizer_dir = str(tokenizer_dir)
        else:
            repo_ids = model_config.get("modelscope_repo", [])
            tokenizer_name = repo_ids[0].rsplit("/", maxsplit=1)[-1] if repo_ids else model_prefix
            args.tokenizer_dir = str(MODEL_DIR / tokenizer_name)
    if args.image_path:
        args.vision_paths = _discover_vision_paths(model_prefix, model_dir)
        if not args.vision_paths:
            raise FileNotFoundError(f"no vision HMM found for {model_prefix}")
    else:
        args.vision_paths = {}
    if args.context_length is None:
        args.context_length = "256k" if args.ndevice > 1 else "128k"
    logger.info(
        "DFlash2 model_dir=%s ndevice=%s suffix=.%s context_length=%s",
        model_dir,
        args.ndevice,
        suffix,
        args.context_length,
    )


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    model_config = _load_model_config(args)
    _resolve_model_paths(args, model_config)
    return args


def _perf_metrics(report) -> dict:
    for path, metrics in getattr(report, "metrics", {}).items():
        if path == "llm_dflash":
            return metrics
    return {}


def _scope_speed(
    display: str, metrics: dict, total_ms: float
) -> tuple[float | None, str]:
    parts = display.split(".")
    stage = parts[0]
    if total_ms <= 0 or len(parts) > 1:
        return None, ""
    if stage == "prefill":
        tokens = metrics.get("input_tokens")
        unit = "tokens/s"
    elif stage == "draft":
        tokens = metrics.get("draft_tokens")
        unit = "proposals/s"
    elif stage == "verify":
        tokens = metrics.get("verify_tokens")
        unit = "positions/s"
    elif stage == "vision":
        tokens = metrics.get("num_images")
        unit = "images/s"
    else:
        return None, ""
    if tokens is None or tokens <= 0:
        return None, ""
    return float(tokens) * 1000.0 / total_ms, unit


def _print_dflash_perf(engine) -> None:
    report = engine.perf.summary()
    metrics = _perf_metrics(report)
    stats = engine.stats()

    root = "llm_dflash"
    scopes = sorted(
        (path for path in report.scopes if path.startswith(root + ".")),
        key=lambda p: (p.count("."), p),
    )
    speed_cols = []
    for path in scopes:
        display = path[len(root) + 1 :]
        speed, unit = _scope_speed(display, metrics, report.scopes[path].total_ms)
        if speed is not None:
            speed_cols.append((f"{speed:.2f} {unit}", unit))
        else:
            speed_cols.append(("", ""))

    print("Performance Summary: llm_dflash\n")
    print("Timing")
    header = f"{'Scope':<33}{'Count':>6}{'Total(ms)':>12}{'Avg(ms)':>11}{'Min(ms)':>10}{'Max(ms)':>10}  Speed"
    print(header)
    print("-" * len(header))
    for idx, path in enumerate(scopes):
        s = report.scopes[path]
        display = path[len(root) + 1 :]
        avg = s.avg_ms if s.count else 0.0
        speed_text = f"{speed_cols[idx][0]:<20}" if speed_cols[idx][0] else "-"
        print(
            f"{display:<33}{s.count or 0:>6}{s.total_ms:>12.3f}{avg:>11.3f}"
            f"{s.min_ms or 0:>10.3f}{s.max_ms or 0:>10.3f}  {speed_text}"
        )

    output_tokens = int(metrics.get("output_tokens", 0))
    input_tokens = int(metrics.get("input_tokens", 0))
    decode_tokens = int(metrics.get("decode_tokens", 0))
    draft_tokens = int(metrics.get("draft_tokens", 0))

    e2e_ms = report.scopes.get(f"{root}.e2e")
    ttft_ms = report.scopes.get(f"{root}.ttft")
    e2e_val = e2e_ms.total_ms if e2e_ms else None
    ttft_val = ttft_ms.total_ms if ttft_ms else None
    e2e_tps = (output_tokens * 1000 / e2e_val) if (e2e_val and output_tokens) else None

    print("\nOverall Performance Metrics")
    print(f"Input Tokens: {input_tokens}")
    print(f"Output Tokens: {output_tokens}")
    print(f"Decode Tokens: {decode_tokens}")
    print(f"Proposed Tokens: {draft_tokens}")
    if ttft_val is not None:
        print(f"TTFT (Time To First Token): {ttft_val:.3f} ms")
    if e2e_val is not None:
        print(f"E2E Latency (End-to-End): {e2e_val:.3f} ms")
    if e2e_tps is not None:
        print(f"E2E TPS (Throughput): {e2e_tps:.2f} tokens/s")
    print(f"DFlash2 Acceptance Rate: {stats['acceptance_rate']:.2f}%")
    print(
        "DFlash2 Accepted Draft Tokens Per Round: "
        f"{stats['accepted_per_round']:.2f} tokens/round"
    )
    print(
        "DFlash2 Emitted Tokens Per Round: "
        f"{stats['emitted_per_round']:.2f} tokens/round"
    )


def _run_once(model: HmQwen35Dflash, args: argparse.Namespace, question: str) -> None:
    print(f"\033[1;95m\nQ: {question}\nA: ", end="", flush=True)
    for delta in model.generate(
        question,
        max_new_tokens=args.max_new_tokens,
        images=args.image_path,
    ):
        print(f"\033[1;95m{delta}", end="", flush=True)
    print("\033[0m")
    if args.perf:
        model.print_perf()


def _run_interactive(model: HmQwen35Dflash, args: argparse.Namespace) -> None:
    while True:
        question = _read_question()
        if question is None or question.lower() in {"", "stop", "exit", "quit"}:
            break
        _run_once(model, args, question)


def main():
    args = _resolve_args(get_args().parse_args())
    model = HmQwen35Dflash(
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        draft_context_path=args.draft_context_path,
        draft_context_decode_path=args.draft_context_decode_path,
        draft_decode_path=args.draft_decode_path,
        embedding_path=args.embedding_path,
        tokenizer_path=args.tokenizer_dir,
        model_name=args.model_name,
        model_size=args.model_size,
        ndevice=args.ndevice,
        device_id=getattr(args, "device_id", 0),
        perf=args.perf,
        vision_paths=args.vision_paths,
    )
    from postmo_engine.sampling import SamplingContext, SamplingParams

    probabilistic = args.draft_sample_method == "probabilistic"
    if probabilistic and (args.top_k is not None or args.top_p is not None):
        raise ValueError(
            "probabilistic DFlash2 rejection sampling cannot apply top-k/top-p; "
            "omit --topk/--topp or use --draft-sample-method greedy"
        )
    model.engine.sampling = SamplingContext.create(
        SamplingParams(
            temperature=args.temperature,
            top_k=None if probabilistic else (20 if args.top_k is None else args.top_k),
            top_p=1.0 if probabilistic else (0.95 if args.top_p is None else args.top_p),
            seed=args.seed,
            do_argmax=not probabilistic,
        )
    )
    model.engine.enable_thinking = args.enable_thinking
    model.engine.reasoning_effort = args.reasoning_effort
    model.engine.module.num_draft_tokens = args.num_draft_tokens
    model.engine.draft_sample_method = args.draft_sample_method

    if args.it:
        _run_interactive(model, args)
    else:
        _run_once(model, args, args.question)


if __name__ == "__main__":
    main()
