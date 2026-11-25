# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description: Xing4.0 text generation demo using the local PostMo Engine.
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

"""Run Xing4.0 HMM or HMONNX inference through its model-local PostMo Engine."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

MODEL_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
HOUMO_TARGET = os.environ.get("HOUMO_TARGET", "xh2")
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
sys.path.insert(0, str(REPO_ROOT / "utils" / "python"))
sys.path.insert(0, str(MODEL_DIR))


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


class HmXing4_0:
    """User-facing wrapper around the model-local Xing PostMo Engine."""

    def __init__(self, *, args: argparse.Namespace):
        from postmo_engine.sampling import SamplingParams
        from xing import XingEngine

        backend = None
        if args.backend == "hmonnx":
            from postmo_engine.backend import RuntimeBackend, hmonnx_runtime
            from postmo_engine.perf import PerfTracker

            tracker = PerfTracker.create(enabled=args.perf, aggregate_parents=False)
            backend = RuntimeBackend(perf=tracker, runtime=hmonnx_runtime)
        self.engine = XingEngine.from_model_dir(
            args.model_dir,
            model_format=args.backend,
            model_name=args.model_name,
            model_size=args.model_size,
            prefill_path=args.prefill_path,
            decode_path=args.decode_path,
            tokenizer_path=args.tokenizer_dir,
            embedding_path=args.embedding_path,
            ndevice=args.ndevice,
            ncore=args.ncore,
            perf=args.perf,
            backend=backend,
        )
        # The reference forces greedy generation but otherwise inherits the
        # artifact's GenerationConfig. Explicit CLI options take precedence.
        generation = self.engine.process.generation_config
        greedy = args.do_argmax
        self.engine.sampling_params = SamplingParams(
            do_argmax=greedy,
            temperature=args.temperature if args.temperature is not None else generation.get("temperature", 1.0),
            top_k=None if greedy else (args.top_k if args.top_k is not None else generation.get("top_k", 50)) or None,
            top_p=1.0 if greedy else (args.top_p if args.top_p is not None else generation.get("top_p", 1.0)),
            presence_penalty=args.presence_penalty,
            repetition_penalty=(args.repetition_penalty if args.repetition_penalty is not None
                                else generation.get("repetition_penalty", 1.0)),
            seed=args.seed,
        )

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None,
        keep_history: bool,
        system_prompt: str | None,
        enable_thinking: bool,
    ):
        from xing import XingRequest

        request = XingRequest(
            request_id="xing4_0-demo",
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            keep_history=keep_history,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
        )
        for chunk in self.engine.generate(request):
            if chunk.text_delta:
                yield chunk.text_delta

    def print_perf(self) -> None:
        self.engine.perf.print_summary()

    def close(self) -> None:
        self.engine.clear_session()


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", dest="config_path", type=str, default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--model_name", dest="model_name", type=str, default=None, help="model name")
    parser.add_argument("--model_size", dest="model_size", type=str, default=None, help="model size")
    parser.add_argument("--backend", choices=("hmm", "hmonnx"), default="hmm", help="runtime backend (default: hmm)")
    parser.add_argument("--question", dest="question", type=str, default="请介绍一下存算一体技术的优势。", help="question or instruction")
    parser.add_argument("--system_prompt", dest="system_prompt", type=str, default=None, help="system prompt")
    parser.add_argument(
        "--enable-thinking", dest="enable_thinking", type=_parse_bool, default=True,
        nargs="?", const=True, help="enable thinking mode when supported by the tokenizer",
    )
    parser.add_argument("--model_dir", dest="model_dir", type=str, default=None, help="model artifact directory")
    parser.add_argument("--prefill_path", dest="prefill_path", type=str, default=None, help="Prefill model path")
    parser.add_argument("--decode_path", dest="decode_path", type=str, default=None, help="Decode model path")
    parser.add_argument("--embedding_path", dest="embedding_path", type=str, default=None, help="embedding path")
    parser.add_argument("--tokenizer_dir", dest="tokenizer_dir", type=str, default=None, help="tokenizer directory")
    parser.add_argument("--ncore", type=int, default=None, help="expected compiled HMM core count; does not change execution cores")
    parser.add_argument("--ndevice", dest="ndevice", type=int, default=None, help="number of devices")
    parser.add_argument("--batch", dest="batch", type=int, default=1, help="inference batch size (Xing supports 1)")
    parser.add_argument(
        "--max-new-tokens", dest="max_new_tokens", type=int, default=None,
        help="maximum generated tokens; omit to generate until EOS or model context capacity",
    )
    parser.add_argument(
        "--do-argmax", dest="do_argmax", type=_parse_bool, default=True,
        nargs="?", const=True, help="use deterministic argmax instead of sampling",
    )
    parser.add_argument("--seed", dest="seed", type=int, default=42, help="random sampling seed")
    parser.add_argument("--temperature", dest="temperature", type=float, default=None, help="sampling temperature")
    parser.add_argument("--topk", "--top-k", dest="top_k", type=int, default=None, help="top-k filtering")
    parser.add_argument("--topp", "--top-p", dest="top_p", type=float, default=None, help="top-p filtering")
    parser.add_argument("--presence-penalty", dest="presence_penalty", type=float, default=0.0, help="presence penalty")
    parser.add_argument("--repetition-penalty", dest="repetition_penalty", type=float, default=None, help="repetition penalty")
    parser.add_argument("--perf", dest="perf", type=_parse_bool, default=True, nargs="?", const=True, help="enable performance reporting")
    parser.add_argument("--it", dest="it", type=_parse_bool, default=False, nargs="?", const=True, help="interactive mode")
    parser.add_argument("--history", dest="history", type=_parse_bool, default=False, nargs="?", const=True, help="retain history in interactive mode")
    return parser


def _load_model_config(args: argparse.Namespace) -> dict:
    import yaml

    config_path = Path(args.config_path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    try:
        return config["model_configs"][args.model_name][args.model_size]
    except KeyError as error:
        raise ValueError(f"unsupported model configuration: {args.model_name}-{args.model_size}") from error


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    model_config = _load_model_config(args)
    if args.ncore is None:
        configured_ncore = model_config.get("ncore")
        args.ncore = int(configured_ncore if configured_ncore is not None else os.getenv("HOUMO_CORE_NUM", "2"))
    if args.ncore <= 0:
        raise ValueError("ncore must be positive")
    args.ndevice = args.ndevice if args.ndevice is not None else int(model_config.get("ndevice", 1))
    if args.ndevice <= 0:
        raise ValueError("ndevice must be positive")
    if args.batch != 1:
        raise ValueError("Xing currently supports batch=1")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if args.model_dir is None:
        output_dir = Path(model_config.get("output_dir", f"output/{HOUMO_TARGET}"))
        args.model_dir = str((Path(args.config_path).expanduser().resolve().parent / output_dir).resolve())
        if args.backend == "hmonnx" and not Path(args.model_dir).is_dir():
            candidates = [
                path for path in sorted(MODEL_DIR.glob("hmquant_*"))
                if (path / "prefill").is_dir() and (path / "decode").is_dir()
                and (path / "hf_config").is_dir() and (path / "quant_embedding.pt").is_file()
            ]
            if len(candidates) != 1:
                raise ValueError(
                    f"expected one HMONNX package under {MODEL_DIR}, found {len(candidates)}; "
                    "specify --model_dir"
                )
            args.model_dir = str(candidates[0].resolve())
    return args


def _read_question() -> str | None:
    try:
        return input("Input your instruction here: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _run_once(model: HmXing4_0, args: argparse.Namespace, question: str, *, keep_history: bool) -> None:
    print(f"\033[1;95m\nQ: {question}\nA: ", end="", flush=True)
    for chunk in model.generate(
        question,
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
    model = HmXing4_0(args=args)
    try:
        if not args.it:
            _run_once(model, args, args.question, keep_history=False)
            return
        keep_history = False
        while True:
            question = _read_question()
            if question is None or question.lower() in {"", "stop", "exit", "quit"}:
                break
            _run_once(model, args, question, keep_history=keep_history)
            keep_history = bool(args.history)
    finally:
        model.close()


if __name__ == "__main__":
    main()
