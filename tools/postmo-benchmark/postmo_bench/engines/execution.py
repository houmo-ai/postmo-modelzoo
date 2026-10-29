# Copyright (c) 2026 HOUMO AI
#
# File: execution.py
# Description:
#   Serialized engine execution shared by local and HTTP transports.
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
"""Serialized engine execution shared by local and HTTP transports."""

from __future__ import annotations

import threading
from typing import Any, Callable

from postmo_bench.engines.base import BenchEvent, EngineAdapter, RequestStats


class EngineRunner:
    def __init__(self, adapter: EngineAdapter):
        self.adapter = adapter
        self.lock = threading.Lock()

    def run(
        self,
        prompt: str,
        on_event: Callable[[BenchEvent], None],
        *,
        max_new_tokens: int | None,
        system_prompt: str | None = None,
        images: Any = None,
        ignore_eos: bool = False,
        stop: threading.Event | None = None,
    ) -> RequestStats:
        with self.lock:
            proc = getattr(getattr(self.adapter, "engine", None), "process", None)
            saved = {}
            if ignore_eos and proc is not None:
                for attr, empty in (("eos_token_ids", frozenset()), ("stop_token_ids", set())):
                    if hasattr(proc, attr):
                        saved[attr] = getattr(proc, attr)
                        setattr(proc, attr, empty)
            stream = None
            try:
                stream = self.adapter.stream(
                    prompt, max_new_tokens=max_new_tokens,
                    system_prompt=system_prompt, images=images,
                )
                for event in stream:
                    if stop is not None and stop.is_set():
                        raise InterruptedError("client disconnected during generation")
                    on_event(event)
                return self.adapter.request_stats()
            finally:
                try:
                    if stream is not None and hasattr(stream, "close"):
                        stream.close()
                    if stop is not None and stop.is_set():
                        engine = getattr(self.adapter, "engine", None)
                        if engine is not None:
                            engine.clear_session()
                finally:
                    for attr, value in saved.items():
                        setattr(proc, attr, value)
