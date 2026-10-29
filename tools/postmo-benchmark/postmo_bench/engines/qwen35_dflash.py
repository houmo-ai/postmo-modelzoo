# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_dflash.py
# Description:
#   Adapter for the from-scratch Qwen3.5 DFlash2 speculative engine.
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
"""Adapter for the from-scratch Qwen3.5 DFlash2 speculative engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from postmo_bench.engines.base import BenchEvent, RequestStats, scope_totals
from postmo_bench.engines.qwen35_mtp import _perf_metrics, _as_int

# Role -> constructor kwarg of the dflash from_model_dir; mirrors demo_dflash.py.
_DFLASH_ROLES = {
    "prefill": "prefill_path",
    "decode": "decode_path",
    "dflash_draft_context": "draft_context_path",
    "dflash_draft_context_decode": "draft_context_decode_path",
    "dflash_draft_decode": "draft_decode_path",
}


class Qwen35DflashAdapter:
    name = "qwen35-dflash"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_name: str | None = None,
        model_size: str | None = None,
        ndevice: int | None = None,
        device_id: int = 0,
        num_draft_tokens: int = 7,
        verify_length: int = 8,
        perf: bool = True,
        **paths: Any,
    ) -> None:
        from postmo_bench.engine.dflash import from_model_dir
        from postmo_bench.engine.perf import Perf

        model_dir = Path(model_dir)
        prefix = f"{model_name}-{model_size}" if model_name and model_size else ""
        resolved = self._resolve_paths(model_dir, prefix, paths)

        self.engine = from_model_dir(
            model_dir,
            model_name=model_name,
            model_size=model_size,
            ndevice=ndevice,
            device_id=device_id,
            num_draft_tokens=num_draft_tokens,
            verify_length=verify_length,
            prefill_path=resolved.get("prefill"),
            decode_path=resolved.get("decode"),
            draft_context_path=resolved.get("dflash_draft_context"),
            draft_context_decode_path=resolved.get("dflash_draft_context_decode"),
            draft_decode_path=resolved.get("dflash_draft_decode"),
            embedding_path=resolved.get("embedding"),
            tokenizer_path=resolved.get("tokenizer"),
            perf=Perf(enabled=bool(perf)),
        )
        self._stats = RequestStats()
        self._spec = {"num_drafts": 0, "num_draft_tokens": 0, "num_accepted_tokens": 0}

    @staticmethod
    def _resolve_paths(
        model_dir: Path, prefix: str, overrides: dict[str, Any]
    ) -> dict[str, str]:
        resolved: dict[str, str] = {}
        for role, _ in _DFLASH_ROLES.items():
            explicit = overrides.get(f"{role}_path") or overrides.get(
                _DFLASH_ROLES[role]
            )
            if explicit:
                resolved[role] = str(explicit)
                continue
            candidates = sorted(
                p
                for p in model_dir.rglob(f"{prefix}_{role}.hm*")
                if p.is_file()
            )
            if not candidates:
                candidates = sorted(
                    p for p in model_dir.rglob(f"*_{role}.hm*") if p.is_file()
                )
            if len(candidates) != 1:
                raise ValueError(
                    f"cannot resolve DFlash2 role '{role}' under {model_dir}: "
                    f"{candidates}"
                )
            resolved[role] = str(candidates[0])
        if overrides.get("embedding_path"):
            resolved["embedding"] = str(overrides["embedding_path"])
        if overrides.get("tokenizer_path"):
            resolved["tokenizer"] = str(overrides["tokenizer_path"])
        return resolved

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None,
        system_prompt: str | None = None,
        images: Any = None,
    ) -> Iterator[BenchEvent]:
        for chunk in self.engine.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            system_prompt=system_prompt,
            images=images,
        ):
            yield BenchEvent(text_delta=chunk.text_delta, token_ids=tuple(chunk.token_ids))
        self._collect_stats()

    def _collect_stats(self) -> None:
        metrics = _perf_metrics(self.engine, "llm_dflash")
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
