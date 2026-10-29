# Copyright (c) 2026 HOUMO AI
#
# File: qwen35.py
# Description:
#   Adapter for the from-scratch Qwen3.5 dense/MoE engine.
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
"""Adapter for the from-scratch Qwen3.5 dense/MoE engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from postmo_bench.engines.base import BenchEvent, RequestStats, diff_scopes, scope_totals


class Qwen35Adapter:
    name = "qwen35"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        model_name: str | None = None,
        model_size: str | None = None,
        ndevice: int = 1,
        device_id: int = 0,
        sampling_params: Any = None,
        prefill_path: str | None = None,
        decode_path: str | None = None,
        tokenizer_path: str | None = None,
        embedding_path: str | None = None,
        perf: bool = True,
    ) -> None:
        from postmo_bench.engine.dense import from_model_dir
        from postmo_bench.engine.perf import Perf

        self._model_dir = Path(model_dir)
        self.engine = from_model_dir(
            self._model_dir,
            model_name=model_name,
            model_size=model_size,
            ndevice=ndevice,
            device_id=device_id,
            prefill_path=prefill_path,
            decode_path=decode_path,
            tokenizer_path=tokenizer_path,
            embedding_path=embedding_path,
            sampling_params=sampling_params,
            perf=Perf(enabled=bool(perf)),
        )
        self._stats = RequestStats()

    def stream(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None,
        system_prompt: str | None = None,
        images: Any = None,
    ) -> Iterator[BenchEvent]:
        before = scope_totals(self.engine)
        for chunk in self.engine.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            system_prompt=system_prompt,
            images=images,
        ):
            yield BenchEvent(
                text_delta=chunk.text_delta,
                token_ids=tuple(chunk.token_ids),
                is_final=chunk.is_final,
            )
        self._collect_stats(before)

    def _collect_stats(self, before: dict[str, float]) -> None:
        # The dense engine's perf tracker is cumulative across requests.
        stats = RequestStats(
            stage_times_ms=diff_scopes(scope_totals(self.engine), before)
        )
        result = getattr(self.engine, "last_result", None)
        if result is not None:
            stats.engine_prompt_len = result.input_tokens
            stats.output_tokens = result.sampled_tokens
        self._stats = stats

    def request_stats(self) -> RequestStats:
        return self._stats

    def spec_totals(self) -> dict[str, int] | None:
        return None
