# Copyright (c) 2026 HOUMO AI
#
# File: perf.py
# Description:
#   Minimal scope-based perf tracker. Replaces postmo_engine.perf for the
#   benchmark: records wall time per hierarchical scope path plus flat
#   metrics, and produces the per-request ``stage_times_ms`` payloads
#   consumed by the adapter layer.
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
"""Minimal scope-based perf tracker.

Replaces postmo_engine.perf for the benchmark: records wall time per
hierarchical scope path plus flat metrics, and produces the per-request
``stage_times_ms`` payloads consumed by the adapter layer.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Any, Iterator


class ScopeTimer:
    """Start/end wall-clock timing for a named scope path."""

    def __init__(self, tracker: "Perf", path: str) -> None:
        self._tracker = tracker
        self._path = path
        self._start = 0.0

    def __enter__(self) -> "ScopeTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._tracker._record(self._path, (time.perf_counter() - self._start) * 1000.0)


class Perf:
    """Free-path scope tracker; disabled instances are near-free no-ops."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.scopes_ms: dict[str, float] = {}
        self.scope_counts: dict[str, int] = {}
        self.metrics: dict[str, dict[str, Any]] = {}
        self._open: list[tuple[str, float]] = []

    def start(self, path: str) -> None:
        if self.enabled:
            self._open.append((path, time.perf_counter()))

    def end(self, path: str) -> None:
        if not self.enabled:
            return
        # Match the most recent open scope with the same path.
        for index in range(len(self._open) - 1, -1, -1):
            if self._open[index][0] == path:
                _, start = self._open.pop(index)
                self._record(path, (time.perf_counter() - start) * 1000.0)
                return

    def scope(self, path: str) -> ScopeTimer:
        return ScopeTimer(self, path)

    def start_span(self, path: str) -> "Span":
        span = Span(self, path)
        span.start()
        return span

    def _record(self, path: str, ms: float) -> None:
        self.scopes_ms[path] = self.scopes_ms.get(path, 0.0) + ms
        self.scope_counts[path] = self.scope_counts.get(path, 0) + 1

    def set_metrics(self, scope: str, **metrics: Any) -> None:
        if self.enabled:
            self.metrics[scope] = dict(metrics)

    def reset(self, preserve_prefixes: tuple[str, ...] = ()) -> None:
        self.scopes_ms = {
            k: v for k, v in self.scopes_ms.items()
            if any(k.startswith(p) for p in preserve_prefixes)
        }
        self.scope_counts = {
            k: v for k, v in self.scope_counts.items()
            if any(k.startswith(p) for p in preserve_prefixes)
        }
        self.metrics = {
            k: v for k, v in self.metrics.items()
            if any(k.startswith(p) for p in preserve_prefixes)
        }
        self._open.clear()

    def totals(self) -> dict[str, float]:
        return dict(self.scopes_ms)


class Span:
    """Manual span with explicit end (mirrors perf.start_span usage)."""

    def __init__(self, tracker: Perf, path: str) -> None:
        self._tracker = tracker
        self._path = path
        self._start = 0.0
        self._closed = False

    def start(self) -> None:
        self._start = time.perf_counter()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._tracker._record(self._path, (time.perf_counter() - self._start) * 1000.0)

    def __enter__(self) -> "Span":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


@contextmanager
def timed(perf: Perf, path: str) -> Iterator[None]:
    """Scope timer helper: ``with timed(perf, "llm.prefill"):``."""
    if not perf.enabled:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        perf._record(path, (time.perf_counter() - start) * 1000.0)
