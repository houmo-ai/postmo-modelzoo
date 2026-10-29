# Copyright (c) 2026 HOUMO AI
#
# File: datasets.py
# Description:
#   Named dataset registry. Each entry declares how a dataset is consumed by
#   the three client layers: - ``loader``: which vendored sampler produces
#   standard ``SampleRequest`` objects for ``llm local``/``llm bench``
#   (``None`` = not a prompt source). - ``has_scorer``: whether a vendored
#   accuracy scorer exists under ``vendor/vllm/evals/`` (reused by
#   ``evals.py`` post-run adapters). - ``score_bench``: whether ``llm
#   bench`` automatically scores responses into ``result["postmo"]["eval"]``
#   after the run. Adding a dataset is a registry entry here plus, when it
#   needs new prompt parsing, a dataset class in ``vendor/vllm/datasets.py``
#   or a scorer in ``vendor/vllm/evals/`` — no per-command branching.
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
"""Named dataset registry.

Each entry declares how a dataset is consumed by the three client layers:

- ``loader``: which vendored sampler produces standard ``SampleRequest``
  objects for ``llm local``/``llm bench`` (``None`` = not a prompt source).
- ``has_scorer``: whether a vendored accuracy scorer exists under
  ``vendor/vllm/evals/`` (reused by ``evals.py`` post-run adapters).
- ``score_bench``: whether ``llm bench`` automatically scores responses
  into ``result["postmo"]["eval"]`` after the run.

Adding a dataset is a registry entry here plus, when it needs new prompt
parsing, a dataset class in ``vendor/vllm/datasets.py`` or a scorer in
``vendor/vllm/evals/`` — no per-command branching.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    """Prompt-source loading and scorer wiring for one named dataset."""

    name: str
    # Loader identity consumed by vendored get_samples: "random" | "hf" |
    # "custom" | a project sampler key registered in _POSTMO_SAMPLERS;
    # None = not supported as a bench/local prompt source in v1.
    loader: str | None
    # Conventional local cache directory (datasets/<org___name>).
    default_dir: str | None = None
    # loader="custom": jsonl filename resolved inside dataset directories.
    jsonl_file: str | None = None
    # loader="hf": parser options auto-filled unless the user overrides.
    hf_name: str | None = None
    hf_subset: str | None = None
    hf_split: str | None = None
    # Whether an eval scorer exists (runner keyed by name in evals.py).
    has_scorer: bool = False
    # Whether bench/local responses are scored after the run (requires the
    # sampler to emit scorer-parity prompts). TODO: extend to the remaining
    # three datasets once their scorers land.
    score_bench: bool = False
    # Whether the dataset consumes --num-shots (scorer-parity few-shot
    # exemplars); recorded into postmo.dataset for reporting.
    uses_num_shots: bool = False


DATASETS: dict[str, DatasetSpec] = {
    "random": DatasetSpec(name="random", loader="random"),
    "gsm8k": DatasetSpec(
        name="gsm8k",
        loader="gsm8k-eval",
        default_dir="datasets/openai___gsm8k",
        has_scorer=True,
        score_bench=True,
        uses_num_shots=True,
    ),
    "mrcr": DatasetSpec(
        name="mrcr",
        loader="mrcr-eval",
        default_dir="datasets/openai___mrcr",
        has_scorer=True,
        score_bench=True,
    ),
    "mmlu-pro": DatasetSpec(
        name="mmlu-pro",
        loader="mmlu-pro-eval",
        default_dir="datasets/TIGER-Lab___mmlu-pro",
        has_scorer=True,
        score_bench=True,
        uses_num_shots=True,
    ),
    "ifeval": DatasetSpec(
        name="ifeval",
        loader="custom",
        default_dir="datasets/google___ifeval",
        jsonl_file="ifeval_input_data.jsonl",
    ),
    "humanevalplus": DatasetSpec(
        name="humanevalplus",
        loader="custom",
        default_dir="datasets/evalplus___humanevalplus",
        jsonl_file="test.jsonl",
    ),
    "bfcl_v4": DatasetSpec(
        name="bfcl_v4",
        loader=None,
        default_dir="datasets/gorilla-llm___bfcl_v4",
    ),
}

DATASET_NAMES: tuple[str, ...] = tuple(DATASETS)


def prompt_source_names() -> list[str]:
    return sorted(n for n, s in DATASETS.items() if s.loader is not None)


def scorer_names() -> list[str]:
    return sorted(n for n, s in DATASETS.items() if s.has_scorer)


def score_bench_names() -> list[str]:
    return sorted(n for n, s in DATASETS.items() if s.score_bench)


def default_dataset_path(name: str) -> str | None:
    spec = DATASETS[name]
    if spec.default_dir is None:
        return None
    path = Path(spec.default_dir)
    return str(path) if path.is_dir() else None


def _sample_gsm8k_eval(args: argparse.Namespace, tokenizer) -> list:
    """Scorer-parity GSM8K requests: the same few-shot user messages the
    eval scorer sends, so bench responses can be scored directly."""
    from postmo_bench.vendor.vllm.datasets import SampleRequest
    from postmo_bench.vendor.vllm.evals.gsm8k_eval import _build_gsm8k_prompts

    prompts, _ = _build_gsm8k_prompts(
        num_questions=args.num_prompts,
        num_shots=getattr(args, "num_shots", 5),
        dataset_path=args.dataset_path,
    )
    if len(prompts) != args.num_prompts:
        raise ValueError(
            f"--dataset gsm8k: requested {args.num_prompts} samples but only "
            f"{len(prompts)} questions are available"
        )
    # 0 = no cap: the request runs until EOS (or the context limit).
    out_len = args.output_len or args.hf_output_len or 0
    return [
        SampleRequest(
            prompt=text,
            prompt_len=(
                len(tokenizer(text).input_ids) if tokenizer is not None else 0
            ),
            expected_output_len=out_len,
            request_id=f"{getattr(args, 'request_id_prefix', '')}{i}",
        )
        for i, text in enumerate(prompts)
    ]


def _sample_mmlu_pro_eval(args: argparse.Namespace, tokenizer) -> list:
    """Scorer-parity MMLU-Pro requests: the official CoT few-shot prompts
    (validation-split exemplars from the same category) so bench/local
    responses can be scored directly."""
    from postmo_bench.mmlu_pro_eval import _build_mmlu_pro_prompts
    from postmo_bench.vendor.vllm.datasets import SampleRequest

    prompts, _ = _build_mmlu_pro_prompts(
        num_questions=args.num_prompts,
        num_shots=getattr(args, "num_shots", 5),
        dataset_path=args.dataset_path,
    )
    if len(prompts) != args.num_prompts:
        raise ValueError(
            f"--dataset mmlu-pro: requested {args.num_prompts} samples but "
            f"only {len(prompts)} questions are available"
        )
    # 0 = no cap: the request runs until EOS (or the context limit).
    out_len = args.output_len or args.hf_output_len or 0
    return [
        SampleRequest(
            prompt=text,
            prompt_len=(
                len(tokenizer(text).input_ids) if tokenizer is not None else 0
            ),
            expected_output_len=out_len,
            request_id=f"{getattr(args, 'request_id_prefix', '')}{i}",
        )
        for i, text in enumerate(prompts)
    ]


# Reserved generation room when deriving the MRCR prompt cap from a context
# limit without an explicit --output-len (mirrors upstream max_tokens=2048).
_MRCR_GENERATION_RESERVE = 2048


def _sample_mrcr_eval(args: argparse.Namespace, tokenizer) -> list:
    """Scorer-parity MRCR requests: multi-turn transcripts collapsed to one
    user message, selected token-verified per needle bucket by the vendored
    loader. The selected samples are stashed on args so the post-run scorer
    aligns without re-tokenizing."""
    from postmo_bench._compat import join_host_port
    from postmo_bench.vendor.vllm.datasets import SampleRequest
    from postmo_bench.vendor.vllm.evals.mrcr_eval import (
        PROMPT_SAFETY_BUFFER,
        _load_mrcr_samples,
        discover_server_model,
    )

    needles = list(getattr(args, "needles", None) or [2, 4, 8])
    seed = getattr(args, "seed", 0) or 0
    count_tokens_fn = None
    max_len = None
    model_name = getattr(args, "model", None) or ""
    base_url = getattr(args, "base_url", None) or ""
    in_process_engine = (
        getattr(args, "backend", None) == "postmo"
        or getattr(args, "start_local_server", False)
    )
    if in_process_engine:
        # The engine lives in this process (in-process run or a temporary
        # loopback server sharing the event loop — synchronous HTTP would
        # deadlock it). Count with the benchmark tokenizer instead; it is
        # the same tokenizer /tokenize uses (raw content concat, specials
        # on), so the count semantics are identical.
        if tokenizer is None:
            raise ValueError(
                "--dataset mrcr requires a tokenizer for prompt-length checks"
            )

        def count_tokens_fn(messages: list[dict]) -> int:
            text = "".join(
                m["content"]
                if isinstance(m["content"], str)
                else "".join(part["text"] for part in m["content"])
                for m in messages
            )
            return len(tokenizer(text).input_ids)

        max_len = getattr(args, "postmo_context_max_length", None)
    else:
        if not base_url:
            host = getattr(args, "host", "127.0.0.1")
            port = getattr(args, "port", 8000)
            base_url = f"http://{join_host_port(host, port)}"
        discovered, server_max_len = discover_server_model(base_url)
        if not model_name:
            model_name = discovered
        max_len = server_max_len
    cap = getattr(args, "max_prompt_tokens", None)
    if cap is None:
        if max_len is None:
            raise ValueError(
                "--dataset mrcr: cannot derive the prompt cap (server did "
                "not advertise max_model_len / engine context unavailable); "
                "pass --max-prompt-tokens"
            )
        reserve = args.output_len or args.hf_output_len or _MRCR_GENERATION_RESERVE
        cap = max(512, max_len - reserve - PROMPT_SAFETY_BUFFER)
    samples = _load_mrcr_samples(
        needles=needles,
        max_prompt_tokens=cap,
        num_samples=args.num_prompts,
        seed=seed,
        base_url=base_url,
        model_name=model_name,
        dataset_path=args.dataset_path,
        count_tokens_fn=count_tokens_fn,
    )
    args.postmo_mrcr_state = {
        "samples": samples,
        "needles": needles,
        "max_prompt_tokens": cap,
        "seed": seed,
    }
    # 0 = no cap: the request runs until EOS (or the context limit).
    out_len = args.output_len or args.hf_output_len or 0
    return [
        SampleRequest(
            prompt=sample["messages"][0]["content"],
            prompt_len=sample["n_tokens"],
            expected_output_len=out_len,
            request_id=f"{getattr(args, 'request_id_prefix', '')}{i}",
            chat_messages=sample["messages"],
        )
        for i, sample in enumerate(samples)
    ]


# Project-owned samplers, keyed by DatasetSpec.loader; registered into the
# vendored get_samples dispatch lazily (keeps --help free of heavy imports).
_POSTMO_SAMPLER_FUNCS = {
    "gsm8k-eval": _sample_gsm8k_eval,
    "mmlu-pro-eval": _sample_mmlu_pro_eval,
    "mrcr-eval": _sample_mrcr_eval,
}


def _register_samplers() -> None:
    from postmo_bench.vendor.vllm import datasets as vendored_datasets

    vendored_datasets._POSTMO_SAMPLERS.update(_POSTMO_SAMPLER_FUNCS)


def resolve_prompt_source(
    parsed: argparse.Namespace, parser: argparse.ArgumentParser
) -> str:
    """Map the named ``--dataset`` onto the vendored loader identity.

    Fills hf options and conventional dataset paths for named datasets and
    rejects datasets that cannot feed local/bench prompts.
    """
    name = parsed.dataset_name
    spec = DATASETS[name]
    if spec.loader is None:
        parser.error(
            f"--dataset {name}: no bench/local prompt source in v1 "
            f"(supported: {', '.join(prompt_source_names())})"
        )
    if spec.loader in _POSTMO_SAMPLER_FUNCS:
        if parsed.dataset_path is None:
            parsed.dataset_path = default_dataset_path(name)
        if parsed.dataset_path is None:
            parser.error(
                f"--dataset {name}: dataset not found under its default "
                "directory; pass --dataset-path"
            )
        _register_samplers()
        return spec.loader
    if spec.loader == "hf":
        parsed.hf_name = parsed.hf_name or spec.hf_name
        parsed.hf_subset = parsed.hf_subset or spec.hf_subset
        parsed.hf_split = parsed.hf_split or spec.hf_split
        if parsed.dataset_path is None:
            parsed.dataset_path = default_dataset_path(name)
    elif spec.loader == "custom":
        # The HTTP server and local engine each apply their own chat template.
        parsed.skip_chat_template = True
        path = Path(parsed.dataset_path or spec.default_dir or "")
        if path.is_dir() and spec.jsonl_file:
            path = path / spec.jsonl_file
        if not path.is_file():
            parser.error(
                f"--dataset {name}: jsonl not found at {path}; "
                "download the dataset or pass --dataset-path"
            )
        parsed.dataset_path = str(path)
    return spec.loader
