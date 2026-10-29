# Copyright (c) 2026 HOUMO AI
#
# File: cli_help.py
# Description:
#   Lightweight target CLI help, without importing the engine or benchmark.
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
"""Lightweight target CLI help, without importing the engine or benchmark."""

from __future__ import annotations

import argparse

from postmo_bench.datasets import DATASET_NAMES


def _model(group: argparse._ArgumentGroup) -> None:
    group.add_argument("--mode", choices=("dense", "mtp", "dflash"),
                       required=True,
                       help="Engine variant: dense, mtp, or dflash; no auto mode.")
    group.add_argument("--model-dir", required=True, metavar="DIR",
                       help="Extracted model root containing role graphs and hmquant/.")
    group.add_argument("--model-name", metavar="NAME",
                       help="Model name; infer from graph prefix when unambiguous.")
    group.add_argument("--model-size", metavar="SIZE",
                       help="Model size; infer from graph prefix when unambiguous.")
    group.add_argument("--tokenizer-dir", metavar="DIR",
                       help="Engine tokenizer (default: MODEL_DIR/hmquant/hf_config).")
    group.add_argument("--devices", metavar="IDS",
                       help="Single device ID, e.g. 0 or 1; ID lists not yet supported.")


def _dataset(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("dataset", "Prompt source and generation budget.")
    group.add_argument("--dataset", dest="dataset_name", required=True,
                       choices=DATASET_NAMES,
                       help="Named dataset (required); datasets use their own "
                            "prompt construction, random synthesizes. gsm8k, "
                            "mmlu-pro and mrcr responses are scored post-run.")
    group.add_argument("--dataset-path", metavar="PATH",
                       help="Local data path; defaults to datasets/<dir> for "
                            "named datasets.")
    group.add_argument("--num-samples", type=int, default=1000, metavar="N",
                       help="Measured requests; warmups are separate (default: 1000).")
    group.add_argument("--num-shots", type=int, default=5, metavar="N",
                       help="gsm8k/mmlu-pro few-shot exemplars in "
                            "scorer-parity prompts (default: 5).")
    group.add_argument("--needles", type=int, nargs="+", default=[2, 4, 8],
                       choices=(2, 4, 8), metavar="N",
                       help="mrcr needle-count buckets; samples split evenly "
                            "(default: 2 4 8).")
    group.add_argument("--max-prompt-tokens", type=int, metavar="TOKENS",
                       help="mrcr prompt cap; default derives from server "
                            "max_model_len or local engine context minus "
                            "generation reserve.")
    group.add_argument("--input-len", type=int, metavar="TOKENS",
                       help="Random prompt length (default: 1024); ignored for real datasets.")
    group.add_argument("--output-len", type=int, metavar="TOKENS",
                       help="Per-request generation budget; named datasets run "
                            "to EOS when omitted, random defaults to 128.")
    group.add_argument("--hf-name", metavar="NAME",
                       help="HF parser override for future hf-backed datasets.")
    group.add_argument("--hf-subset", metavar="NAME",
                       help="HF configuration/subset override.")
    group.add_argument("--hf-split", metavar="NAME",
                       help="HF split override, e.g. test or validation.")


def _output(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("output", "Benchmark results; serve writes none.")
    group.add_argument("--label", metavar="NAME", help="Result filename/YAML label.")
    group.add_argument("--save-result", action="store_true",
                       help="Write aggregate and per-request metrics as detailed YAML.")
    group.add_argument("--result-dir", metavar="DIR",
                       help="Result directory (default: current directory).")


def _run(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("run")
    group.add_argument("--num-warmups", type=int, default=0, metavar="N",
                       help="Requests before timing; excluded from results.")
    group.add_argument("--disable-tqdm", action="store_true",
                       help="Hide progress bars (useful for CI).")


def _engine_flags(group: argparse._ArgumentGroup) -> None:
    group.add_argument("--start-local-server", action="store_true",
                       help="Start PostMo server on loopback, run, then stop.")
    group.add_argument("--mode", choices=("dense", "mtp", "dflash"),
                       help="Required with --start-local-server: engine variant.")
    group.add_argument("--model-dir", metavar="DIR",
                       help="Required with --start-local-server: local model root.")
    group.add_argument("--tokenizer-dir", metavar="DIR",
                       help="Temporary server engine tokenizer directory.")
    group.add_argument("--devices", metavar="IDS",
                       help="Temporary server single device ID (no ID lists yet).")
    group.add_argument("--model-name", metavar="NAME",
                       help="Temporary server model name (infer if omitted).")
    group.add_argument("--model-size", metavar="SIZE",
                       help="Temporary server model size (infer if omitted).")


def make_parser(mode: str) -> argparse.ArgumentParser:
    descriptions = {
        "local": "Benchmark the PostMo engine in-process; no HTTP server or network.",
        "serve": "Start a persistent PostMo OpenAI-compatible HTTP inference server.",
        "bench": "Benchmark an existing OpenAI-compatible HTTP endpoint.",
    }
    parser = argparse.ArgumentParser(
        prog=f"python -m postmo_bench llm {mode}",
        description=descriptions[mode],
        epilog="See CLI_PARAMS_DRAFT.md for protocol scope and current limits.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    if mode in {"local", "serve"}:
        _model(parser.add_argument_group("engine", "One model, batch=1, argmax decoding."))
    if mode == "serve":
        group = parser.add_argument_group("listen", "Only bind publicly on trusted networks.")
        group.add_argument("--host", default="127.0.0.1", metavar="ADDR",
                           help="Bind address (default: 127.0.0.1); use 0.0.0.0 for other machines.")
        group.add_argument("--port", type=int, default=8000, metavar="PORT",
                           help="HTTP listen port (default: 8000).")
        return parser

    if mode == "bench":
        target = parser.add_argument_group("target", "HTTP destination; no inference in client.")
        target.add_argument("--base-url", metavar="URL",
                            help="Server URL (default: http://127.0.0.1:8000).")
        target.add_argument("--backend", default="openai-chat", metavar="TYPE",
                            help="Request protocol; openai-chat for PostMo server.")
        target.add_argument("--endpoint", default="/v1/chat/completions", metavar="PATH",
                            help="Path matching backend; other servers may differ.")
        target.add_argument("--header", action="append", metavar="KEY=VALUE",
                            help="Additional HTTP header; repeat for multiple headers.")
        target.add_argument("--model", metavar="ID",
                            help="Server model ID (default: first from /v1/models).")
        target.add_argument("--tokenizer", metavar="PATH_OR_ID",
                            help="Client tokenizer for dataset sampling/token metrics.")
        target.add_argument("--skip-chat-template", action="store_true",
                            help="Do not template sampled prompts before chat requests.")
        target.add_argument("--skip-tokenizer-init", action="store_true",
                            help="Skip client tokenizer; token metrics cannot be compared.")
        target.add_argument("--trust-remote-code", action="store_true",
                            help="Allow custom code in remote HF tokenizer.")
        target.add_argument("--insecure", action="store_true",
                            help="Disable HTTPS certificate verification.")
        target.add_argument("--ready-check-timeout-sec", type=float, default=0,
                            metavar="SEC", help="Endpoint readiness wait; 0 skips check.")
        traffic = parser.add_argument_group("traffic", "Request arrival and concurrency.")
        traffic.add_argument("--request-rate", type=float, default=float("inf"),
                             metavar="RPS", help="Arrival rate; inf sends all immediately.")
        traffic.add_argument("--burstiness", type=float, default=1.0,
                             help="Gamma arrival shape at finite rate; 1=Poisson.")
        traffic.add_argument("--max-concurrency", type=int, metavar="N",
                             help="Maximum in-flight HTTP requests (default: unlimited).")
        group = parser.add_argument_group("temporary local server",
                                          "One-command loopback HTTP benchmark.")
        _engine_flags(group)
    _dataset(parser)
    _run(parser)
    if mode == "bench":
        group = parser.add_argument_group("request")
        group.add_argument("--ignore-eos", action="store_true",
                           help="Ask server to generate to output budget (PostMo extension).")
        group.add_argument("--extra-body", metavar="JSON",
                           help="Additional request JSON; target must support its fields.")
    else:
        parser.add_argument("--ignore-eos", action="store_true",
                            help="Generate to output budget; restore stop tokens afterward.")
    _output(parser)
    return parser
