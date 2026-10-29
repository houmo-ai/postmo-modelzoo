# Copyright (c) 2026 HOUMO AI
#
# File: evals.py
# Description:
#   Post-run accuracy scoring for scorer-parity bench datasets. Datasets
#   whose ``DatasetSpec.score_bench`` is set emit the same prompts their
#   scorer uses, so the responses collected by the benchmark loop can be
#   scored directly — one request stream yields both metrics and accuracy.
#   The result block lands under ``result["postmo"]["eval"]``.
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
"""Post-run accuracy scoring for scorer-parity bench datasets.

Datasets whose ``DatasetSpec.score_bench`` is set emit the same prompts
their scorer uses, so the responses collected by the benchmark loop can
be scored directly — one request stream yields both metrics and
accuracy. The result block lands under ``result["postmo"]["eval"]``.
"""

from __future__ import annotations

from typing import Any


def _attach_gsm8k(args: Any, result: dict[str, Any]) -> None:
    """Score bench/local generated_texts with the GSM8K answer extractor.

    Requests were built by the scorer-parity sampler, so labels rebuild
    deterministically and align index-for-index with generated_texts
    (failed requests contribute empty strings → INVALID).
    """
    from postmo_bench.vendor.vllm.evals.gsm8k_eval import (
        INVALID,
        _build_gsm8k_prompts,
        get_answer_value,
        load_gsm8k_data,
    )

    texts = result.get("generated_texts") or []
    n = len(texts)
    if n == 0:
        return
    _, labels = _build_gsm8k_prompts(
        num_questions=n,
        num_shots=args.num_shots,
        dataset_path=args.dataset_path,
    )
    _, test_rows = load_gsm8k_data(args.dataset_path)
    expected_responses = [row["answer"] for row in test_rows[:n]]
    if len(labels) != n or len(expected_responses) != n:
        raise ValueError("GSM8K scoring data no longer matches benchmark requests")
    if [get_answer_value(answer) for answer in expected_responses] != labels:
        raise ValueError("GSM8K answers changed during benchmark; refusing to score")
    preds = [get_answer_value(text or "") for text in texts]
    correct = sum(int(p == label) for p, label in zip(preds, labels))
    invalid = sum(int(p == INVALID) for p in preds)
    output_lens = result.get("output_lens") or []
    result.setdefault("postmo", {})["eval"] = {
        "scorer": "gsm8k",
        "num_shots": args.num_shots,
        "num_questions": n,
        "accuracy": correct / n,
        "invalid_rate": invalid / n,
        "samples": [
            {
                "index": i,
                "label": labels[i],
                "extracted": preds[i],
                "response": texts[i] or "",
                "expected_response": expected_responses[i],
                "output_tokens": (
                    output_lens[i] if i < len(output_lens) else None
                ),
            }
            for i in range(n)
        ],
    }
    print(
        f"\nGSM8K accuracy (bench-scored): {correct / n:.3f} "
        f"(invalid {invalid / n:.3f}, n={n})"
    )


def _attach_mmlu_pro(args: Any, result: dict[str, Any]) -> None:
    """Score bench/local generated_texts with the MMLU-Pro letter extractor.

    Same index-for-index alignment contract as the GSM8K adapter: requests
    were built by the scorer-parity sampler, so test rows and labels rebuild
    deterministically. Unextracted responses score as wrong (invalid_rate);
    upstream's random-guess fallback is not applied.
    """
    from postmo_bench.mmlu_pro_eval import (
        CHOICES,
        _build_mmlu_pro_prompts,
        extract_mmlu_pro_answer,
        load_mmlu_pro_data,
    )

    texts = result.get("generated_texts") or []
    n = len(texts)
    if n == 0:
        return
    _, labels = _build_mmlu_pro_prompts(
        num_questions=n,
        num_shots=args.num_shots,
        dataset_path=args.dataset_path,
    )
    test_rows, _ = load_mmlu_pro_data(args.dataset_path)
    rows = test_rows[:n]
    if len(labels) != n or len(rows) != n:
        raise ValueError(
            "MMLU-Pro scoring data no longer matches benchmark requests"
        )
    if [row["answer"] for row in rows] != labels:
        raise ValueError(
            "MMLU-Pro answers changed during benchmark; refusing to score"
        )
    preds = [extract_mmlu_pro_answer(text or "") for text in texts]
    correct = sum(int(p == label) for p, label in zip(preds, labels))
    invalid = sum(int(p is None) for p in preds)
    output_lens = result.get("output_lens") or []

    def expected_response(row: dict[str, Any]) -> str:
        label = row["answer"]
        idx = row.get("answer_index")
        if (
            isinstance(idx, int)
            and 0 <= idx < len(row["options"])
            and CHOICES[idx] == label
        ):
            return f"{label}. {row['options'][idx]}"
        return label

    result.setdefault("postmo", {})["eval"] = {
        "scorer": "mmlu-pro",
        "num_shots": args.num_shots,
        "num_questions": n,
        "accuracy": correct / n,
        "invalid_rate": invalid / n,
        "samples": [
            {
                "index": i,
                "category": rows[i]["category"],
                "question": rows[i]["question"],
                "label": labels[i],
                "extracted": preds[i],
                "response": texts[i] or "",
                "expected_response": expected_response(rows[i]),
                "output_tokens": (
                    output_lens[i] if i < len(output_lens) else None
                ),
            }
            for i in range(n)
        ],
    }
    print(
        f"\nMMLU-Pro accuracy (bench-scored): {correct / n:.3f} "
        f"(invalid {invalid / n:.3f}, n={n})"
    )


def _attach_mrcr(args: Any, result: dict[str, Any]) -> None:
    """Score bench/local generated_texts with the MRCR match ratio.

    The sampler stashes the exact token-verified samples on
    ``args.postmo_mrcr_state`` — no reload or re-tokenize here — so each
    response scores against the same row it was generated from (failed
    requests contribute empty strings → prefix_hit false, score 0).
    """
    from postmo_bench.vendor.vllm.evals.mrcr_eval import score_mrcr

    texts = result.get("generated_texts") or []
    n = len(texts)
    if n == 0:
        return
    state = getattr(args, "postmo_mrcr_state", None) or {}
    samples = state.get("samples") or []
    if len(samples) < n:
        raise ValueError("MRCR sampler state missing; cannot score")
    samples = samples[:n]
    scores = [
        score_mrcr(text or "", s["answer"], s["random_string_to_prepend"])
        for text, s in zip(texts, samples)
    ]
    prefix_hits = [
        (text or "").startswith(s["random_string_to_prepend"])
        for text, s in zip(texts, samples)
    ]
    per_needle = {
        f"match_ratio_n{nk}": (
            sum(sc for sc, s in zip(scores, samples) if s["n_needles"] == nk)
            / sum(1 for s in samples if s["n_needles"] == nk)
        )
        for nk in state.get("needles") or []
        if any(s["n_needles"] == nk for s in samples)
    }
    output_lens = result.get("output_lens") or []
    result.setdefault("postmo", {})["eval"] = {
        "scorer": "mrcr",
        "needles": state.get("needles"),
        "max_prompt_tokens": state.get("max_prompt_tokens"),
        "num_questions": n,
        "match_ratio": sum(scores) / n,
        "prefix_hit_rate": sum(prefix_hits) / n,
        "per_needle": per_needle,
        "samples": [
            {
                "index": i,
                "n_needles": samples[i]["n_needles"],
                "n_tokens": samples[i]["n_tokens"],
                "score": scores[i],
                "prefix_hit": bool(prefix_hits[i]),
                "response": texts[i] or "",
                "expected_response": samples[i]["answer"],
                "random_prefix": samples[i]["random_string_to_prepend"],
                "output_tokens": (
                    output_lens[i] if i < len(output_lens) else None
                ),
            }
            for i in range(n)
        ],
    }
    print(
        f"\nMRCR match ratio (bench-scored): {sum(scores) / n:.4f} "
        f"(prefix_hit {sum(prefix_hits) / n:.3f}, n={n})"
    )


# Post-run scoring adapters for scorer-parity samplers, keyed by
# --dataset; one entry per DatasetSpec(score_bench=True).
_BENCH_EVAL_ADAPTERS = {
    "gsm8k": _attach_gsm8k,
    "mmlu-pro": _attach_mmlu_pro,
    "mrcr": _attach_mrcr,
}


def attach_bench_eval(name: str, args: Any, result: dict[str, Any]) -> None:
    adapter = _BENCH_EVAL_ADAPTERS.get(name)
    if adapter is not None:
        adapter(args, result)
