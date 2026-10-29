# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_mtp.py
# Description:
#   Adapter for the from-scratch Qwen3.5 MTP speculative engine.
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
"""Adapter for the from-scratch Qwen3.5 MTP speculative engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from postmo_bench.engines.base import BenchEvent, RequestStats, scope_totals


def _perf_metrics(engine: Any, scope: str) -> dict[str, Any]:
    metrics = getattr(getattr(engine, "perf", None), "metrics", None)
    if isinstance(metrics, dict):
        return dict(metrics.get(scope) or {})
    return {}


class Qwen35MtpAdapter:
    name = "qwen35-mtp"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_name: str | None = None,
        model_size: str | None = None,
        ndevice: int = 1,
        device_id: int = 0,
        prefill_path: str | None = None,
        prefill_mtp_path: str | None = None,
        decode_mtp_path: str | None = None,
        decode_verify_path: str | None = None,
        embedding_path: str | None = None,
        tokenizer_path: str | None = None,
        perf: bool = True,
    ) -> None:
        from postmo_bench.engine.mtp import from_model_dir
        from postmo_bench.engine.perf import Perf

        self.engine = from_model_dir(
            model_dir,
            model_name=model_name,
            model_size=model_size,
            ndevice=ndevice,
            device_id=device_id,
            prefill_path=prefill_path,
            prefill_mtp_path=prefill_mtp_path,
            decode_mtp_path=decode_mtp_path,
            decode_verify_path=decode_verify_path,
            embedding_path=embedding_path,
            tokenizer_path=tokenizer_path,
            perf=Perf(enabled=bool(perf)),
        )
        self._stats = RequestStats()
        self._spec = {"num_drafts": 0, "num_draft_tokens": 0, "num_accepted_tokens": 0}

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None,
        system_prompt: str | None = None,
        images: Any = None,
    ) -> Iterator[BenchEvent]:
        if images:
            raise NotImplementedError("MTP engine does not support image input")
        for chunk in self.engine.generate(
            prompt, max_new_tokens=max_new_tokens, system_prompt=system_prompt
        ):
            yield BenchEvent(text_delta=chunk.text_delta, token_ids=tuple(chunk.token_ids))
        self._collect_stats()

    def _collect_stats(self) -> None:
        metrics = _perf_metrics(self.engine, "llm_mtp")
        stats = RequestStats(
            engine_prompt_len=_as_int(metrics.get("input_tokens")),
            output_tokens=_as_int(metrics.get("output_tokens")),
            spec_drafts=_as_int(metrics.get("speculative_rounds")),
            spec_draft_tokens=_as_int(metrics.get("draft_tokens")),
            spec_accepted_tokens=_as_int(metrics.get("accepted_draft_tokens")),
            # generate() resets perf per request — take absolute totals.
            stage_times_ms={
                p: round(v, 3) for p, v in scope_totals(self.engine).items()
            },
        )
        self._stats = stats
        self._spec["num_drafts"] += stats.spec_drafts or 0
        self._spec["num_draft_tokens"] += stats.spec_draft_tokens or 0
        self._spec["num_accepted_tokens"] += stats.spec_accepted_tokens or 0

    def request_stats(self) -> RequestStats:
        return self._stats

    def spec_totals(self) -> dict[str, int] | None:
        return dict(self._spec)


def _as_int(value: Any) -> int | None:
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None
