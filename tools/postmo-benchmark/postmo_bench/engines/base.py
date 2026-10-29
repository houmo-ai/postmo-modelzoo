# Copyright (c) 2026 HOUMO AI
#
# File: base.py
# Description:
#   Engine adapter contract for the local `postmo` benchmark backend.
#   Adapters are the only place benchmark code touches vendored engines.
#   Each adapter turns one engine generate() call into a uniform event
#   stream plus per-request stats for the request func.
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
"""Engine adapter contract for the local `postmo` benchmark backend.

Adapters are the only place benchmark code touches vendored engines. Each
adapter turns one engine generate() call into a uniform event stream plus
per-request stats for the request func.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol


@dataclass(frozen=True)
class BenchEvent:
    """One streamed emission from a local engine."""

    text_delta: str
    token_ids: tuple[int, ...] = ()
    is_final: bool = False


@dataclass
class RequestStats:
    """Engine-side counters for the last completed request."""

    engine_prompt_len: int | None = None
    output_tokens: int | None = None
    spec_drafts: int | None = None
    spec_draft_tokens: int | None = None
    spec_accepted_tokens: int | None = None
    # Per-scope wall time attributed to this request (prefill/decode/ttft/...),
    # in milliseconds. Closest analog to vllm's server-side metrics.
    stage_times_ms: dict[str, float] | None = None


def scope_totals(engine: Any) -> dict[str, float]:
    """path -> total_ms snapshot from the engine's perf tracker."""
    perf = getattr(engine, "perf", None)
    if perf is None:
        return {}
    totals = getattr(perf, "totals", None)
    if callable(totals):  # postmo_bench.engine.perf.Perf
        try:
            return dict(totals())
        except Exception:
            return {}
    try:  # legacy PerfTracker.summary() shape
        report = perf.summary()
        return {path: stats.total_ms for path, stats in report.scopes.items()}
    except Exception:
        return {}


def diff_scopes(
    after: dict[str, float], before: dict[str, float]
) -> dict[str, float]:
    """Positive per-scope ms deltas between two snapshots."""
    return {
        path: round(after[path] - before.get(path, 0.0), 3)
        for path in after
        if after[path] - before.get(path, 0.0) > 1e-6
    }


class EngineAdapter(Protocol):
    """Local PostMo engine wrapper used by the `postmo` request func."""

    name: str

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None,
        system_prompt: str | None = None,
        images: Any = None,
    ) -> Iterator[BenchEvent]:
        """Yield events for one request; must be safe to call serially."""
        ...

    def request_stats(self) -> RequestStats:
        """Stats for the most recently finished stream() call."""
        ...

    def spec_totals(self) -> dict[str, int] | None:
        """Cumulative spec-decode counters across all requests, or None.

        Keys mirror vllm's SpecDecodeMetrics: num_drafts, num_draft_tokens,
        num_accepted_tokens.
        """
        ...
