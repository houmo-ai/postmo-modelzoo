#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   MOSS-Transcribe-Diarize PostMo demo entry.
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

"""MOSS-Transcribe-Diarize PostMo demo."""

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
DEFAULT_AUDIO = HOUMO_EXAMPLES_PATH / "data" / "audio" / "audio.mp3"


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
    parser = argparse.ArgumentParser(
        description="Run MOSS-Transcribe-Diarize transcription."
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="path to config.yaml",
    )
    parser.add_argument("--model_name", dest="model_name", type=str, default=None)
    parser.add_argument("--model_size", dest="model_size", type=str, default=None)
    parser.add_argument(
        "--backend",
        choices=("hmm", "hmonnx"),
        default="hmm",
        help="runtime backend (default: hmm)",
    )
    parser.add_argument(
        "--processor_path",
        dest="processor_path",
        type=str,
        default=None,
        help="Processor/config path or Hub ID",
    )
    parser.add_argument("--encode_path", dest="encode_path", type=str, default=None)
    parser.add_argument("--prefill_path", dest="prefill_path", type=str, default=None)
    parser.add_argument("--decode_path", dest="decode_path", type=str, default=None)
    parser.add_argument("--embedding_path", dest="embedding_path", type=str, default=None)
    parser.add_argument("--lm_head_path", dest="lm_head_path", type=str, default=None)
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None)
    parser.add_argument("--batch", dest="batch", type=int, default=1)
    parser.add_argument("--audio", dest="audio", type=str, default=str(DEFAULT_AUDIO))
    parser.add_argument("--prompt", dest="prompt", type=str, default=None)
    parser.add_argument("--max_new_tokens", "--max-new-tokens", dest="max_new_tokens", type=int, default=None)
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
        "--do-argmax",
        dest="do_argmax",
        type=_parse_bool,
        default=False,
        nargs="?",
        const=True,
        help="use deterministic argmax instead of sampling",
    )
    parser.add_argument("--seed", dest="seed", type=int, default=None)
    parser.add_argument("--temperature", dest="temperature", type=float, default=1.0)
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=None)
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=1.0)
    parser.add_argument("--presence-penalty", dest="presence_penalty", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", dest="repetition_penalty", type=float, default=1.0)
    return parser


def _default_processor_dir(model_config: dict) -> str:
    repo_ids = model_config.get("modelscope_repo", [])
    if repo_ids:
        return str(MODEL_DIR / repo_ids[0].rsplit("/", maxsplit=1)[-1])
    model_name = model_config.get("model_name", "moss-transcribe-diarize")
    model_size = model_config.get("model_size", "0.9b")
    return str(MODEL_DIR / f"{model_name}-{model_size}")


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    from hmatc.utils.utils import first_not_none, get_model_configs

    default_model_size, default_model_name, model_configs = get_model_configs(args.config_path)
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    if not model_config:
        raise ValueError(f"unsupported model configuration: {args.model_name}-{args.model_size}")
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    args.model_dir = str(DEFAULT_OUTPUT_DIR)
    if args.processor_path is None:
        args.processor_path = _default_processor_dir(model_config)
    return args


def main() -> None:
    args = _resolve_args(get_args().parse_args())
    from postmo_engine.sampling import SamplingParams
    from moss_transcribe_diarize_engine import MossTranscribeDiarizeEngine
    from moss_transcribe_diarize_types import MossTranscribeDiarizeRequest

    backend = None
    if args.backend == "hmonnx":
        from postmo_engine.backend import RuntimeBackend, hmonnx_runtime
        from postmo_engine.perf import PerfTracker

        tracker = PerfTracker.create(enabled=args.perf)
        backend = RuntimeBackend(perf=tracker, runtime=hmonnx_runtime)
    sampling = SamplingParams(
        do_argmax=args.do_argmax,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
    )
    engine = MossTranscribeDiarizeEngine.from_model_dir(
        args.model_dir,
        model_name=args.model_name,
        model_size=args.model_size,
        encode_path=args.encode_path,
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        embedding_path=args.embedding_path,
        processor_path=args.processor_path,
        lm_head_path=args.lm_head_path,
        ndevice=args.ndevice,
        batch=args.batch,
        sampling_params=sampling,
        perf=args.perf,
        backend=backend,
    )
    request = MossTranscribeDiarizeRequest(
        request_id="moss-transcribe-diarize-demo",
        audio=args.audio,
        max_new_tokens=args.max_new_tokens,
        prompt=args.prompt,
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


if __name__ == "__main__":
    main()
