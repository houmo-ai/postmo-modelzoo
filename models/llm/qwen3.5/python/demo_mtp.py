#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 HOUMO AI
#
# File: demo_mtp.py
# Description:
#   Run Qwen3.5 MTP speculative generation through the PostMo Engine.
# Inference on HOUMO AI device.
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
import logging
import os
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


class HmQwen35Mtp:
    """User-facing Qwen3.5 MTP wrapper around one HmQwen35MtpEngine."""

    def __init__(
        self,
        *,
        prefill_path,
        prefill_mtp_path,
        decode_mtp_path,
        decode_verify_path,
        embedding_path,
        tokenizer_path,
        lora: bool = False,
        model_name: str | None = None,
        model_size: str | None = None,
        ndevice: int = 1,
        batch: int = 1,
        perf: bool = False,
        debug: bool = False,
        token_argmax_single=None,
        token_argmax_sequence=None,
    ):
        from qwen_mtp import HmQwen35MtpEngine

        lora_path = None
        if lora:
            lora_path = self._discover_lora_path(model_name, model_size, prefill_path)
            if lora_path is None:
                raise FileNotFoundError(
                    f"LoRA mode requested, but no LoRA input directory was found beside {prefill_path}"
                )
        self.engine = HmQwen35MtpEngine(
            prefill_path,
            prefill_mtp_path,
            decode_mtp_path,
            decode_verify_path,
            embedding_path,
            tokenizer_path,
            lora_path=lora_path,
            token_argmax_single=token_argmax_single,
            token_argmax_sequence=token_argmax_sequence,
            ndevice=ndevice,
            batch=batch,
            perf=perf,
            debug=debug,
        )

    @staticmethod
    def _discover_lora_path(
        model_name: str | None, model_size: str | None, prefill_path: str | Path
    ) -> Path | None:
        if model_name is None or model_size is None:
            return None
        model_prefix = f"{model_name}-{model_size}"
        model_dir = Path(prefill_path).expanduser().resolve().parent
        candidates = sorted(
            path for path in model_dir.glob(f"{model_prefix}_*_prefill_lora_input") if path.is_dir()
        )
        if not candidates:
            candidates = sorted(
                path for path in model_dir.glob(f"{model_prefix}_prefill_lora_input") if path.is_dir()
            )
        logger.info("Found %d LoRA input directories for %s under %s", len(candidates), model_prefix, model_dir)
        if not candidates:
            return None
        lora_path = candidates[0].resolve()
        logger.info("Selected LoRA input directory: %s", lora_path)
        return lora_path

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        keep_history: bool = False,
        system_prompt: str | None = None,
    ):
        yield from self.engine.generate(
            prompt, max_new_tokens=max_new_tokens, keep_history=keep_history, system_prompt=system_prompt
        )

    def print_perf(self) -> None:
        self.engine.perf.print_summary()


def _read_question():
    try:
        return input("Input your instruction here: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _switch_lora(model: HmQwen35Mtp) -> None:
    if not model.engine.module.lora_input_names:
        logger.warning("This model does not support LoRA import")
        return
    while True:
        try:
            lora_path = input("Please input LoRA path (or 'base'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not lora_path:
            return
        if lora_path.lower() == "base":
            model.engine.module.reset_lora(None)
            logger.info("Successfully switched LoRA: base")
            return
        lora_path = Path(lora_path).expanduser().resolve()
        if not lora_path.is_dir():
            logger.warning("LoRA path does not exist, please input again: %s", lora_path)
            continue
        model.engine.module.reset_lora(lora_path)
        logger.info("Successfully switched LoRA: %s", lora_path)
        return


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
        "--system_prompt",
        dest="system_prompt",
        type=str,
        default=None,
        help="system prompt; uses the engine default when omitted",
    )
    parser.add_argument(
        "--prefill_path",
        dest="prefill_path",
        type=str,
        default=None,
        help="path to the main prefill HMM model",
    )
    parser.add_argument(
        "--prefill_mtp_path",
        dest="prefill_mtp_path",
        type=str,
        default=None,
        help="path to the MTP prefill HMM model",
    )
    parser.add_argument(
        "--decode_mtp_path",
        dest="decode_mtp_path",
        type=str,
        default=None,
        help="path to the MTP draft HMM model",
    )
    parser.add_argument(
        "--decode_verify_path",
        dest="decode_verify_path",
        type=str,
        default=None,
        help="path to the target verify HMM model",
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
        "--lora",
        dest="lora",
        action="store_true",
        default=False,
        help="enable LoRA mode and auto-discover LoRA weights",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        default=None,
        help="number of Houmo devices used for inference",
    )
    parser.add_argument(
        "--batch",
        dest="batch",
        type=int,
        default=1,
        help="inference batch size; Qwen3.5 MTP currently supports 1",
    )
    parser.add_argument(
        "--max-new-tokens",
        dest="max_new_tokens",
        type=int,
        default=None,
        help="maximum generated tokens including the prefill token",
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
        "--debug",
        dest="debug",
        type=_parse_bool,
        default=False,
        help="enable runtime diagnostic logs",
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
    parser.add_argument(
        "--token-argmax-single",
        dest="token_argmax_single",
        type=str,
        default=None,
        help="standalone token-argmax HMM for MTP draft logits [1,1,V]; default off",
    )
    parser.add_argument(
        "--token-argmax-sequence",
        dest="token_argmax_sequence",
        type=str,
        default=None,
        help="standalone token-argmax HMM for MTP verify logits [1,S,V]; default off",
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
    args.ndevice = args.ndevice or int(model_config.get("ndevice", 1))
    model_prefix = f"{args.model_name}-{args.model_size}"
    if args.prefill_path is None:
        args.prefill_path = str(DEFAULT_OUTPUT_DIR / f"{model_prefix}_prefill.hmm")
    if args.prefill_mtp_path is None:
        args.prefill_mtp_path = str(DEFAULT_OUTPUT_DIR / f"{model_prefix}_prefill_mtp.hmm")
    if args.decode_mtp_path is None:
        args.decode_mtp_path = str(DEFAULT_OUTPUT_DIR / f"{model_prefix}_decode_mtp.hmm")
    if args.decode_verify_path is None:
        args.decode_verify_path = str(DEFAULT_OUTPUT_DIR / f"{model_prefix}_decode.hmm")
    if args.embedding_path is None:
        args.embedding_path = str(DEFAULT_OUTPUT_DIR / "hmquant" / "quant_embedding.pt")
    if args.tokenizer_dir is None:
        repo_ids = model_config.get("modelscope_repo", [])
        tokenizer_name = repo_ids[0].rsplit("/", maxsplit=1)[-1] if repo_ids else model_prefix
        args.tokenizer_dir = str(MODEL_DIR / tokenizer_name)
    if args.ndevice > 1:
        for name in (
            "prefill_path",
            "prefill_mtp_path",
            "decode_mtp_path",
            "decode_verify_path",
        ):
            value = getattr(args, name)
            if value.endswith(".hmm"):
                setattr(args, name, value.replace(".hmm", ".hmms"))


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    model_config = _load_model_config(args)
    _resolve_model_paths(args, model_config)
    return args


def _run_once(model: HmQwen35Mtp, args: argparse.Namespace, question: str) -> None:
    print(f"\033[1;95m\nQ: {question}\nA: ", end="", flush=True)
    for chunk in model.generate(
        question,
        max_new_tokens=args.max_new_tokens,
        keep_history=False,
        system_prompt=args.system_prompt,
    ):
        print(f"\033[1;95m{chunk}", end="", flush=True)
    print()
    if args.perf:
        model.print_perf()


def _run_interactive(model: HmQwen35Mtp, args: argparse.Namespace) -> None:
    while True:
        question = _read_question()
        if question is None or question.lower() in {"", "stop", "exit", "quit"}:
            break
        if question.lower() == "switch lora":
            _switch_lora(model)
            continue
        _run_once(model, args, question)


def main():
    args = _resolve_args(get_args().parse_args())
    model = HmQwen35Mtp(
        prefill_path=args.prefill_path,
        prefill_mtp_path=args.prefill_mtp_path,
        decode_mtp_path=args.decode_mtp_path,
        decode_verify_path=args.decode_verify_path,
        embedding_path=args.embedding_path,
        tokenizer_path=args.tokenizer_dir,
        lora=args.lora,
        model_name=args.model_name,
        model_size=args.model_size,
        ndevice=args.ndevice,
        batch=args.batch,
        perf=args.perf,
        debug=args.debug,
        token_argmax_single=args.token_argmax_single,
        token_argmax_sequence=args.token_argmax_sequence,
    )

    if args.it:
        _run_interactive(model, args)
    else:
        _run_once(model, args, args.question)


if __name__ == "__main__":
    main()
