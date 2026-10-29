# Copyright (c) 2026 HOUMO AI
#
# File: cli.py
# Description:
#   CLI adapters for in-process, HTTP server and HTTP client paths.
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
"""CLI adapters for in-process, HTTP server and HTTP client paths."""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
from pathlib import Path
from typing import Any

from postmo_bench.datasets import (
    DATASETS,
    _POSTMO_SAMPLER_FUNCS,
    resolve_prompt_source,
)

# CLI --mode names onto internal engine_variant identifiers.
_MODE_TO_VARIANT = {"dense": "standard", "mtp": "mtp", "dflash": "dflash"}


def _add_postmo_args(parser: Any) -> None:
    group = parser.add_argument_group(
        "postmo local backend (in-process PostMo engine)"
    )
    group.add_argument(
        "--engine-variant",
        choices=("auto", "standard", "mtp", "dflash"),
        default="auto",
        help="local engine variant; 'auto' infers from model files",
    )
    group.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="extracted model artifact directory (postmo backend)",
    )
    group.add_argument("--model-name", type=str, default=None)
    group.add_argument("--model-size", type=str, default=None)
    group.add_argument(
        "--ndevice",
        type=int,
        default=None,
        help="devices per engine; default 1 (dflash auto-detects .hmms)",
    )
    group.add_argument(
        "--device-id",
        type=int,
        default=0,
        help="XH2 device index for single-device engines",
    )
    group.add_argument("--prefill-path", type=str, default=None)
    group.add_argument("--decode-path", type=str, default=None)
    group.add_argument("--prefill-mtp-path", type=str, default=None)
    group.add_argument("--decode-mtp-path", type=str, default=None)
    group.add_argument("--decode-verify-path", type=str, default=None)
    group.add_argument("--embedding-path", type=str, default=None)
    group.add_argument("--tokenizer-dir", type=str, default=None)
    group.add_argument(
        "--num-draft-tokens", type=int, default=7, help="DFlash2 draft tokens"
    )
    group.add_argument(
        "--verify-length", type=int, default=8, help="DFlash2 verify length"
    )
    group.add_argument(
        "--do-argmax",
        action="store_true",
        help="deterministic argmax sampling for the local engine",
    )


def _full_parser() -> Any:
    """The complete vendored parser (upstream flags + postmo flags)."""
    from postmo_bench._compat import FlexibleArgumentParser
    from postmo_bench.local_backend import register
    from postmo_bench.vendor.vllm import serve as _serve

    register()  # must precede add_cli_args: --backend choices come from it.
    parser = FlexibleArgumentParser()
    _serve.add_cli_args(parser)
    _add_postmo_args(parser)
    return parser


def _local_spec_metrics(fetch_type: str):
    """Build a fetch_*_metrics replacement reading the local adapter."""

    async def _fetch(base_url: str, session: Any):
        from postmo_bench.local_backend import get_adapter
        from postmo_bench.vendor.vllm import serve as _serve

        adapter = get_adapter()
        if adapter is None or fetch_type != "spec":
            return None
        totals = adapter.spec_totals()
        if totals is None:
            return None
        return _serve.SpecDecodeMetrics(
            num_drafts=totals.get("num_drafts", 0),
            num_draft_tokens=totals.get("num_draft_tokens", 0),
            num_accepted_tokens=totals.get("num_accepted_tokens", 0),
            accepted_per_pos={},
        )

    return _fetch


def _setup_postmo(args: Any) -> None:
    """Wire the local postmo backend: adapter, backend registry, metric and
    dataset hooks, and CLI defaults that only make sense locally."""
    from postmo_bench import local_backend
    from postmo_bench.engines import create_adapter, infer_variant
    from postmo_bench.vendor.vllm import datasets as _datasets
    from postmo_bench.vendor.vllm import serve as _serve
    from postmo_bench.local_datasets import local_load_dataset

    if args.model_dir is None:
        raise ValueError("llm local requires --model-dir")
    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"--model-dir does not exist: {model_dir}")

    # Flags that exist for HTTP backends but cannot be honored by a local
    # engine — fail loudly instead of silently misreporting.
    unsupported = []
    if getattr(args, "use_beam_search", False):
        unsupported.append("--use-beam-search")
    if getattr(args, "logprobs", None) is not None:
        unsupported.append("--logprobs")
    if getattr(args, "lora_modules", None):
        unsupported.append("--lora-modules")
    if unsupported:
        raise ValueError(
            "postmo backend does not support: " + ", ".join(unsupported)
        )
    if getattr(args, "profile", False):
        print("WARNING: --profile is a server-side torch flag; ignored.")
    if getattr(args, "no_stream", False):
        print("WARNING: --no-stream has no effect on the local engine.")

    variant = args.engine_variant
    if variant == "auto":
        variant = infer_variant(model_dir)
    args.engine_variant = variant
    _resolve_model_identity(args, model_dir)

    if variant != "standard" and (
        args.temperature is not None
        or args.top_k is not None
        or args.top_p is not None
        or args.presence_penalty is not None
        or args.repetition_penalty is not None
    ):
        print(
            f"WARNING: sampling flags have no effect on the {variant} "
            "variant (engine-internal argmax decoding)."
        )

    # Sampling params for the local engine (standard variant only uses them).
    sampling_params = None
    if variant == "standard" and (
        args.do_argmax
        or args.temperature is not None
        or args.top_k is not None
        or args.top_p is not None
    ):
        from postmo_bench.engine.sampler import SamplingParams

        sampling_params = SamplingParams(
            do_argmax=bool(args.do_argmax),
            temperature=args.temperature if args.temperature is not None else 1.0,
            top_k=args.top_k,
            top_p=args.top_p if args.top_p is not None else 1.0,
            presence_penalty=args.presence_penalty or 0.0,
            repetition_penalty=args.repetition_penalty or 1.0,
            seed=args.seed,
        )
    args.postmo_sampling_params = sampling_params

    adapter = create_adapter(variant, args)
    local_backend.set_adapter(adapter)
    local_backend.register()
    # Context limit for dataset samplers (e.g. mrcr prompt-cap derivation).
    args.postmo_context_max_length = getattr(
        getattr(adapter, "engine", None), "context_max_length", None
    )

    # Local spec-decode metrics hook (benchmark() fetches it twice and diffs).
    _serve.fetch_spec_decode_metrics = _local_spec_metrics("spec")
    _serve.fetch_diffusion_metrics = _local_spec_metrics("diffusion")

    # Route HF dataset loading through local arrow/parquet resolution.
    _datasets.load_dataset = local_load_dataset

    # Let random-mm datasets flow to the local engine (it consumes image
    # refs from multi_modal_content directly).
    _orig_get_samples = _serve.get_samples

    def _get_samples_with_postmo(args, tokenizer, *a, **kw):
        kw.setdefault(
            "multimodal_backends", ("openai-chat", "openai-audio", "postmo")
        )
        return _orig_get_samples(args, tokenizer, *a, **kw)

    _serve.get_samples = _get_samples_with_postmo

    # Defaults that only make sense locally.
    if args.model is None:
        args.model = f"{args.model_name}-{args.model_size}"
    if args.tokenizer is None:
        default_tok = model_dir / "hmquant" / "hf_config"
        if default_tok.is_dir():
            args.tokenizer = str(default_tok)
    if args.max_concurrency is None:
        args.max_concurrency = 1
    elif args.max_concurrency != 1:
        print(
            "WARNING: --max-concurrency is forced to 1 for the postmo backend "
            "(batch=1 single-session engine)."
        )
        args.max_concurrency = 1
    if args.base_url is None:
        args.base_url = ""


def _resolve_model_identity(args: Any, model_dir: Path) -> None:
    """Infer an unambiguous model prefix before initializing NPU runtime."""
    roles = {
        "standard": ("prefill", "decode"),
        "mtp": ("prefill", "prefill_mtp", "decode_mtp", "decode"),
        "dflash": (
            "prefill", "decode", "dflash_draft_context",
            "dflash_draft_context_decode", "dflash_draft_decode",
        ),
    }[args.engine_variant]
    graphs = [p for p in model_dir.iterdir() if p.suffix in {".hmm", ".hmms"}]
    prefixes = {
        p.stem[: -len("_prefill")]
        for p in graphs
        if p.stem.endswith("_prefill") and not p.stem.startswith("visual_")
    }
    if args.model_name and args.model_size:
        prefix = f"{args.model_name}-{args.model_size}"
    elif len(prefixes) == 1:
        prefix = prefixes.pop()
    else:
        raise ValueError(
            "cannot infer model graph prefix; specify both --model-name and "
            "--model-size (or ensure a unique *_prefill.hmm/.hmms)"
        )
    if "-" not in prefix:
        raise ValueError("cannot infer --model-size from graph prefix; specify it")
    inferred_name, inferred_size = prefix.split("-", 1)
    args.model_name = args.model_name or inferred_name
    args.model_size = args.model_size or inferred_size
    prefix = f"{args.model_name}-{args.model_size}"
    missing = [
        role for role in roles
        if not any(p.stem == f"{prefix}_{role}" for p in graphs)
    ]
    if missing:
        raise ValueError(f"missing {args.engine_variant} graph roles: {', '.join(missing)}")


def _server_runner(args: Any):
    root = Path(args.model_dir)
    if not root.is_dir():
        raise ValueError(f"--model-dir does not exist: {root}")
    args.engine_variant = _MODE_TO_VARIANT[args.mode]
    _resolve_model_identity(args, root)
    devices = args.devices or "0"
    if not devices.isdecimal():
        raise ValueError("--devices currently supports one non-negative device ID")
    args.device_id = int(devices)
    args.ndevice = 1
    from postmo_bench.engine.sampler import SamplingParams
    from postmo_bench.engines import create_adapter
    from postmo_bench.engines.execution import EngineRunner

    args.postmo_sampling_params = SamplingParams(do_argmax=True)
    if args.tokenizer_dir is None:
        args.tokenizer_dir = str(root / "hmquant" / "hf_config")
    return EngineRunner(create_adapter(args.engine_variant, args))


def run_server(argv: list[str]) -> None:
    from aiohttp import web
    from postmo_bench.cli_help import make_parser
    from postmo_bench.http_server import create_app

    parser = make_parser("serve")
    parsed = parser.parse_args(argv)
    merged = vars(_full_parser().parse_args([]))
    merged.update(vars(parsed))
    args = argparse.Namespace(**merged)
    runner = _server_runner(args)
    web.run_app(
        create_app(runner, f"{args.model_name}-{args.model_size}"),
        host=args.host, port=args.port,
    )


async def _bench_with_server(args: Any) -> dict[str, Any]:
    from aiohttp import web
    from postmo_bench.http_server import create_app
    from postmo_bench.vendor.vllm import serve as _serve

    runner = _server_runner(args)
    # Synchronous HTTP calls to this loopback server would deadlock the
    # shared event loop; expose the engine context limit for samplers.
    args.postmo_context_max_length = getattr(
        getattr(runner.adapter, "engine", None), "context_max_length", None
    )
    site_runner = web.AppRunner(create_app(runner, f"{args.model_name}-{args.model_size}"))
    await site_runner.setup()
    try:
        site = web.TCPSite(site_runner, host="127.0.0.1", port=0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        args.base_url = f"http://127.0.0.1:{port}"
        args.model = f"{args.model_name}-{args.model_size}"
        args.tokenizer = args.tokenizer or args.tokenizer_dir
        return await _serve.main_async(args)
    finally:
        await site_runner.cleanup()


def run_llm(mode: str, argv: list[str]) -> dict[str, Any]:
    """Execute the approved CLI through the vendored benchmark loop."""
    from postmo_bench.cli_help import make_parser
    from postmo_bench.vendor.vllm import serve as _serve

    full = _full_parser()
    parser = make_parser(mode)
    if "--num-prompts" in argv or any(
        arg.startswith("--num-prompts=") for arg in argv
    ):
        parser.error("--num-prompts was renamed to --num-samples")
    if "--dataset-name" in argv or any(
        arg.startswith("--dataset-name=") for arg in argv
    ):
        parser.error("--dataset-name was renamed to --dataset")
    if "--engine-variant" in argv or any(
        arg.startswith("--engine-variant=") for arg in argv
    ):
        parser.error("--engine-variant was replaced by --mode {dense,mtp,dflash}")
    merged = vars(full.parse_args([]))
    parsed = parser.parse_args(argv)
    if parsed.num_samples <= 0:
        parser.error("--num-samples must be a positive integer")
    if parsed.num_shots < 0:
        parser.error("--num-shots must be non-negative")
    if parsed.output_len is not None and parsed.output_len < 0:
        parser.error("--output-len must be non-negative")
    if parsed.max_prompt_tokens is not None and parsed.max_prompt_tokens <= 0:
        parser.error("--max-prompt-tokens must be a positive integer")
    if mode == "bench" and parsed.start_local_server and parsed.base_url is not None:
        parser.error("--start-local-server cannot be combined with --base-url")
    if mode == "bench" and parsed.start_local_server and parsed.model is not None:
        parser.error("--start-local-server determines the server model; omit --model")
    if mode == "bench" and parsed.start_local_server and (
        parsed.mode is None or parsed.model_dir is None
    ):
        parser.error("--start-local-server requires --mode and --model-dir")
    if mode == "bench" and not parsed.start_local_server and any(
        getattr(parsed, key) is not None
        for key in ("mode", "model_dir", "tokenizer_dir", "devices", "model_name", "model_size")
    ):
        parser.error("engine flags require --start-local-server")
    args_dataset_name = resolve_prompt_source(parsed, parser)
    merged.update(vars(parsed))
    args = argparse.Namespace(**merged)
    args.dataset_name = args_dataset_name
    args.num_prompts = parsed.num_samples
    if parsed.dataset_name != "random" and parsed.output_len is None:
        # Named datasets default to EOS-bounded generation; only an explicit
        # --output-len caps output. random keeps its fixed-length workload.
        args.custom_output_len = 0
    args.save_detailed = parsed.save_result
    args.percentile_metrics = "ttft,tpot,itl,e2el"
    def annotate_result(result: dict[str, Any]) -> None:
        if parsed.dataset_name == "random":
            budget = args.random_output_len
        elif DATASETS[parsed.dataset_name].loader in _POSTMO_SAMPLER_FUNCS:
            budget = args.output_len or args.hf_output_len or 0
        else:
            budget = args.custom_output_len
        dataset = {
            "name": parsed.dataset_name,
            "path": parsed.dataset_path,
            "requested_samples": parsed.num_samples,
            "output_len": budget,
            "skip_chat_template": args.skip_chat_template,
        }
        if DATASETS[parsed.dataset_name].uses_num_shots:
            dataset["num_shots"] = parsed.num_shots
        result.setdefault("postmo", {})["dataset"] = dataset
        if DATASETS[parsed.dataset_name].score_bench:
            from postmo_bench.evals import attach_bench_eval

            attach_bench_eval(parsed.dataset_name, args, result)

    args.post_result_hook = annotate_result
    if mode == "bench":
        from postmo_bench.vendor.vllm.endpoint_request_func import ASYNC_REQUEST_FUNCS

        if DATASETS[parsed.dataset_name].score_bench and parsed.backend != "openai-chat":
            parser.error("scored datasets require the openai-chat backend")
        if parsed.backend not in ASYNC_REQUEST_FUNCS or parsed.backend == "postmo":
            parser.error(f"unsupported HTTP backend: {parsed.backend}")
        if parsed.backend == "openai-chat" and not parsed.endpoint.endswith("/chat/completions"):
            parser.error("openai-chat requires a /chat/completions endpoint")
        try:
            args.extra_body = json.loads(parsed.extra_body) if parsed.extra_body else None
        except json.JSONDecodeError as exc:
            parser.error(f"--extra-body must be JSON: {exc}")
        if args.extra_body is not None and not isinstance(args.extra_body, dict):
            parser.error("--extra-body must be a JSON object")
        if DATASETS[parsed.dataset_name].score_bench and args.extra_body:
            protected = {
                "model", "messages", "prompt", "max_tokens",
                "max_completion_tokens", "stream", "stream_options",
            }
            overridden = sorted(protected.intersection(args.extra_body))
            if overridden:
                parser.error(
                    "scored datasets cannot override request fields via "
                    f"--extra-body: {', '.join(overridden)}"
                )
        args.backend = parsed.backend
        if parsed.start_local_server:
            if parsed.backend != "openai-chat" or parsed.endpoint != "/v1/chat/completions":
                parser.error("--start-local-server requires openai-chat and /v1/chat/completions")
            result = asyncio.run(_bench_with_server(args))
        else:
            result = _serve.main(args)
    else:
        if "," in (parsed.devices or ""):
            parser.error("multi-device ID lists are not supported by this engine yet")
        try:
            args.device_id = int(parsed.devices or "0")
        except ValueError:
            parser.error("--devices must be a single non-negative device ID")
        if args.device_id < 0:
            parser.error("--devices must be a single non-negative device ID")
        args.ndevice = 1
        args.engine_variant = _MODE_TO_VARIANT[parsed.mode]
        args.do_argmax = True
        args.backend = "postmo"
        _setup_postmo(args)
        result = _serve.main(args)

    return result
