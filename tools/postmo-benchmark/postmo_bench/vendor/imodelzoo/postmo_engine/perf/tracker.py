# Copyright (c) 2026 HOUMO AI
#
# File: tracker.py
# Description:
#   Performance scope and metric tracking implementation.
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

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from loguru import logger

from .formatter import format_report
from .metrics import derive_metrics, derive_speeds
from .stats import PerfReport, ScopeStats


@dataclass(eq=False)
class PerfSpan:
    """Opaque handle for one lifecycle timing sample."""

    path: str
    started_ns: int
    elapsed_ns: int = 0
    paused: bool = False


class PerfTracker:
    def __init__(
        self,
        enabled: bool = True,
        aggregate_parents: bool = False,
        time_unit: str = "ms",
    ):
        self.enabled = enabled
        self.aggregate_parents = aggregate_parents
        if time_unit not in {"ms", "s", "min", "h"}:
            raise ValueError(
                f"unsupported time unit: {time_unit!r}; "
                "expected one of ('ms', 's', 'min', 'h')"
            )
        self.time_unit = time_unit
        self._scopes: dict[str, ScopeStats] = {}
        self._metrics: dict[str, dict[str, Any]] = {}
        self._spans: set[PerfSpan] = set()

    @classmethod
    def create(
        cls,
        enabled: bool = False,
        aggregate_parents: bool = False,
        time_unit: str = "ms",
    ) -> "PerfTracker":
        return cls(
            enabled=enabled,
            aggregate_parents=aggregate_parents,
            time_unit=time_unit,
        )

    @staticmethod
    def _validate_path(path: str) -> None:
        if not isinstance(path, str) or not path:
            raise ValueError("perf path must be a non-empty string")
        if path.startswith(".") or path.endswith(".") or ".." in path:
            raise ValueError(f"invalid perf path: {path!r}")

    def _record(self, path: str, elapsed_ms: float) -> None:
        stats = self._scopes.get(path)
        if stats is None:
            stats = ScopeStats(path=path)
            self._scopes[path] = stats
        stats.add(elapsed_ms)

    def _check_unfinished(self) -> None:
        if not self._spans:
            return
        paths = ", ".join(sorted(repr(span.path) for span in self._spans))
        raise RuntimeError(f"perf paths were started but not ended: {paths}")

    def _resolve_span(self, target: str | PerfSpan) -> PerfSpan:
        if isinstance(target, PerfSpan):
            if target not in self._spans:
                raise RuntimeError("perf span is not active")
            return target
        self._validate_path(target)
        matches = [span for span in self._spans if span.path == target]
        if not matches:
            raise RuntimeError(f"perf path was not started: {target!r}")
        if len(matches) > 1:
            raise RuntimeError(f"perf path has multiple active spans: {target!r}")
        return matches[0]

    @contextmanager
    def scope(self, path: str):
        if not self.enabled:
            yield
            return
        self._validate_path(path)
        started_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
            self._record(path, elapsed_ms)

    def start(self, path: str) -> PerfSpan | None:
        if not self.enabled:
            return None
        self._validate_path(path)
        if any(span.path == path for span in self._spans):
            raise RuntimeError(f"perf path is already started: {path!r}")
        return self.start_span(path)

    def start_span(self, path: str) -> PerfSpan | None:
        """Start a handle-based lifecycle span that may share a scope path."""
        if not self.enabled:
            return None
        self._validate_path(path)
        span = PerfSpan(path=path, started_ns=time.perf_counter_ns())
        self._spans.add(span)
        return span

    def pause(self, target: str | PerfSpan | None) -> None:
        """Pause one active lifecycle timing without committing a sample."""
        if not self.enabled:
            return
        span = self._resolve_span(target)
        if span.paused:
            raise RuntimeError(f"perf span is already paused: {span.path!r}")
        span.elapsed_ns += time.perf_counter_ns() - span.started_ns
        span.paused = True

    def resume(self, target: str | PerfSpan | None) -> None:
        """Resume one paused lifecycle timing."""
        if not self.enabled:
            return
        span = self._resolve_span(target)
        if not span.paused:
            raise RuntimeError(f"perf span is not paused: {span.path!r}")
        span.started_ns = time.perf_counter_ns()
        span.paused = False

    def cancel(self, target: str | PerfSpan | None) -> None:
        """Discard an unfinished lifecycle timing without recording a sample."""
        if not self.enabled:
            return
        self._spans.remove(self._resolve_span(target))

    def end(self, target: str | PerfSpan | None) -> None:
        if not self.enabled:
            return
        span = self._resolve_span(target)
        if not span.paused:
            span.elapsed_ns += time.perf_counter_ns() - span.started_ns
        self._spans.remove(span)
        self._record(span.path, span.elapsed_ns / 1_000_000)

    def set_audio_length(self, seconds: float) -> None:
        if not self.enabled:
            return
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise TypeError("audio length must be a number")
        if seconds <= 0:
            raise ValueError("audio length must be greater than zero")
        self.set_metrics("asr", audio_length_s=float(seconds))

    def set_metrics(self, path: str, **metrics: Any) -> None:
        if not self.enabled:
            return
        self._validate_path(path)
        self._metrics.setdefault(path, {}).update(metrics)

    def summary(self) -> PerfReport:
        self._check_unfinished()
        scopes = {path: stats.copy() for path, stats in self._scopes.items()}
        if self.aggregate_parents:
            aggregate_parent_scopes(scopes)
        report = PerfReport(
            scopes=scopes,
            metrics={path: dict(values) for path, values in self._metrics.items()},
        )
        report.derived = derive_metrics(report)
        report.speeds = derive_speeds(report)
        return report

    def print_summary(self, *, time_unit: str | None = None) -> None:
        if not self.enabled:
            return
        selected_time_unit = self.time_unit if time_unit is None else time_unit
        sys.stdout.flush()
        logger.opt(raw=True, colors=True).success(
            "<green>{}</green>\n",
            format_report(self.summary(), time_unit=selected_time_unit),
        )

    def reset(self, preserve_prefixes: tuple[str, ...] = ()) -> None:
        self._check_unfinished()
        for prefix in preserve_prefixes:
            self._validate_path(prefix)
        self._scopes = {
            path: stats
            for path, stats in self._scopes.items()
            if any(path == prefix or path.startswith(f"{prefix}.") for prefix in preserve_prefixes)
        }
        self._metrics = {
            path: metrics
            for path, metrics in self._metrics.items()
            if any(path == prefix or path.startswith(f"{prefix}.") for prefix in preserve_prefixes)
        }


def aggregate_parent_scopes(scopes: dict[str, ScopeStats]) -> None:
    """Add missing multi-level parents using direct-child total time only."""
    paths = sorted(scopes, key=lambda path: (path.count("."), path), reverse=True)
    for path in paths:
        parts = path.split(".")
        for length in range(len(parts) - 1, 1, -1):
            parent = ".".join(parts[:length])
            if parent in scopes:
                continue
            prefix = f"{parent}."
            children = [
                stats
                for child_path, stats in scopes.items()
                if child_path.startswith(prefix)
                and "." not in child_path[len(prefix) :]
            ]
            if not children:
                continue
            scopes[parent] = ScopeStats(
                path=parent,
                count=None,
                total_ms=sum(stats.total_ms for stats in children),
                min_ms=None,
                max_ms=None,
            )
