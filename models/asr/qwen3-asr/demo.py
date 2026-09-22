#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   Unified Qwen3-ASR and Qwen3 ForcedAligner PostMo demo entry.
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

"""Unified Qwen3-ASR and Qwen3 ForcedAligner PostMo demo."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
IMODELZOO_ROOT = MODEL_DIR.parents[2]
HOUMO_EXAMPLES_PATH = Path(os.getenv("HOUMO_EXAMPLES_PATH", str(IMODELZOO_ROOT)))
sys.path.insert(0, str(HOUMO_EXAMPLES_PATH / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))

HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = MODEL_DIR / "output" / HOUMO_TARGET
DEFAULT_ASR_AUDIO = HOUMO_EXAMPLES_PATH / "data" / "audio" / "audio.mp3"
DEFAULT_ALIGNER_AUDIO = HOUMO_EXAMPLES_PATH / "data" / "audio" / "61-70968-0000.wav"
DEFAULT_ALIGNER_TEXT = (
    "HE BEGAN A CONFUSED COMPLAINT AGAINST THE WIZARD WHO HAD VANISHED " "BEHIND THE CURTAIN ON THE LEFT"
)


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
    parser = argparse.ArgumentParser(description="Run Qwen3-ASR transcription or Qwen3 ForcedAligner.")
    parser.add_argument(
        "--config", dest="config_path", type=str, default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml"
    )
    parser.add_argument(
        "--model_name",
        dest="model_name",
        type=str,
        default=None,
        choices=("qwen3-asr", "qwen3-forcedaligner"),
        help="model name; defaults to config.yaml",
    )
    parser.add_argument(
        "--model_size", dest="model_size", type=str, default=None, help="model size; defaults to config.yaml"
    )
    parser.add_argument(
        "--backend",
        choices=("hmm", "hmonnx"),
        default="hmm",
        help="runtime backend (default: hmm)",
    )
    parser.add_argument(
        "--audio", dest="audio", type=str, default=None, help="input audio; default depends on model_name"
    )
    parser.add_argument(
        "--processor_dir", dest="processor_dir", type=str, default=None, help="processor configuration path"
    )
    parser.add_argument(
        "--encode_path", dest="encode_path", type=str, default=None, help="encode HMM/HMMS or HMONNX path"
    )
    parser.add_argument(
        "--prefill_path", dest="prefill_path", type=str, default=None, help="prefill HMM/HMMS or HMONNX path"
    )
    parser.add_argument(
        "--decode_path", dest="decode_path", type=str, default=None, help="ASR decode HMM/HMMS or HMONNX path"
    )
    parser.add_argument("--embedding_path", dest="embedding_path", type=str, default=None, help="embedding weight path")
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, help="number of Houmo devices")
    parser.add_argument("--batch", dest="batch", type=int, default=1, help="inference batch size; currently only 1")
    parser.add_argument(
        "--perf",
        dest="perf",
        type=_parse_bool,
        default=True,
        nargs="?",
        const=True,
        help="enable performance reporting",
    )
    parser.add_argument("--system_prompt", dest="system_prompt", type=str, default=None, help="ASR system prompt")
    parser.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        help="ASR maximum generated tokens per audio chunk",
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
    parser.add_argument("--seed", dest="seed", type=int, default=None, help="random sampling seed")
    parser.add_argument("--temperature", dest="temperature", type=float, default=1.0, help="ASR sampling temperature")
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=None, help="ASR top-k logits filtering")
    parser.add_argument(
        "--topp", "--top-p", dest="top_p", type=float, default=1.0, help="ASR top-p probability filtering"
    )
    parser.add_argument(
        "--presence-penalty", dest="presence_penalty", type=float, default=0.0, help="ASR presence penalty"
    )
    parser.add_argument(
        "--repetition-penalty", dest="repetition_penalty", type=float, default=1.0, help="ASR repetition penalty"
    )
    parser.add_argument(
        "--text", dest="text", type=str, default=DEFAULT_ALIGNER_TEXT, help="ForcedAligner reference text"
    )
    parser.add_argument("--language", dest="language", type=str, default="Chinese", help="ForcedAligner text language")
    return parser


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    import yaml

    with Path(args.config_path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config.get("default_model_name", "qwen3-asr")
    model_configs = config["model_configs"]
    sizes = model_configs.get(args.model_name, {})
    if args.model_size is None:
        args.model_size = (
            config.get("default_model_size")
            if args.model_name == config.get("default_model_name")
            else next(iter(sizes), None)
        )
    try:
        model_config = sizes[args.model_size]
    except KeyError as error:
        raise ValueError(f"unsupported model configuration: {args.model_name}-{args.model_size}") from error

    args.ndevice = int(model_config.get("ndevice", 1)) if args.ndevice is None else args.ndevice
    args.model_dir = str(DEFAULT_OUTPUT_DIR)
    model_prefix = f"{args.model_name}-{args.model_size}"
    if args.model_name == "qwen3-asr":
        args.audio = args.audio or str(DEFAULT_ASR_AUDIO)
    else:
        aligner_audio = DEFAULT_ALIGNER_AUDIO if DEFAULT_ALIGNER_AUDIO.exists() else DEFAULT_ASR_AUDIO
        args.audio = args.audio or str(aligner_audio)
    if args.processor_dir is None:
        repo_ids = model_config.get("modelscope_repo", [])
        processor_name = repo_ids[0].rsplit("/", maxsplit=1)[-1] if repo_ids else model_prefix
        args.processor_dir = str(MODEL_DIR / processor_name)
    return args


def _create_backend(args: argparse.Namespace):
    if args.backend != "hmonnx":
        return None
    from postmo_engine.backend import RuntimeBackend, hmonnx_runtime
    from postmo_engine.perf import PerfTracker

    tracker = PerfTracker.create(enabled=args.perf)
    return RuntimeBackend(perf=tracker, runtime=hmonnx_runtime)


def _run_asr(args: argparse.Namespace) -> None:
    from postmo_engine.sampling import SamplingParams
    from qwen3_asr_engine import Qwen3AsrEngine
    from qwen3_asr_types import Qwen3AsrRequest

    sampling = SamplingParams(
        do_argmax=args.do_argmax,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    engine = Qwen3AsrEngine.from_model_dir(
        args.model_dir,
        model_name=args.model_name,
        model_size=args.model_size,
        encode_path=args.encode_path,
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        embedding_path=args.embedding_path,
        processor_path=args.processor_dir,
        ndevice=args.ndevice,
        batch=args.batch,
        sampling_params=sampling,
        perf=args.perf,
        backend=_create_backend(args),
    )
    request = Qwen3AsrRequest(
        request_id="qwen3-asr-demo",
        audio=args.audio,
        max_new_tokens=args.max_new_tokens,
        system_prompt=args.system_prompt,
    )
    print(f"\033[1;95m\nQ: {args.audio}\nA: ", end="", flush=True)
    stream = engine.generate(request)
    try:
        for chunk in stream:
            if chunk.text_delta:
                print(f"\033[1;95m{chunk.text_delta}", end="", flush=True)
    finally:
        stream.close()
    print("\033[0m")
    if args.perf:
        engine.perf.print_summary()


def _run_forcedaligner(args: argparse.Namespace) -> None:
    from qwen3_forcedaligner_engine import Qwen3ForcedAlignerEngine
    from qwen3_forcedaligner_types import Qwen3ForceAlignRequest

    engine = Qwen3ForcedAlignerEngine.from_model_dir(
        args.model_dir,
        model_name=args.model_name,
        model_size=args.model_size,
        encode_path=args.encode_path,
        prefill_path=args.prefill_path,
        embedding_path=args.embedding_path,
        processor_path=args.processor_dir,
        ndevice=args.ndevice,
        batch=args.batch,
        perf=args.perf,
        backend=_create_backend(args),
    )
    request = Qwen3ForceAlignRequest(
        request_id="qwen3-forcedaligner-demo",
        audio=args.audio,
        text=args.text,
        language=args.language,
    )
    print(f"{'Text':20s} {'Start':>10s} {'End':>10s}")
    print("-" * 42)
    for chunk in engine.generate(request):
        if chunk.word is not None:
            word = chunk.word
            print(f"{word.text:20s} {word.start_time:10.3f} {word.end_time:10.3f}")
    if args.perf:
        engine.perf.print_summary()


def main() -> None:
    args = _resolve_args(get_args().parse_args())
    if args.model_name == "qwen3-asr":
        _run_asr(args)
    else:
        _run_forcedaligner(args)


if __name__ == "__main__":
    main()
