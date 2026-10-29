# Copyright (c) 2026 HOUMO AI
#
# File: local_backend.py
# Description:
#   Local `postmo` backend for the vendored vllm bench-serve loop. Registers
#   an in-process request func into the vendored ASYNC_REQUEST_FUNCS
#   registry so the same scheduling/metrics code drives a PostMo
#   EngineAdapter without any HTTP server. Local engines are batch=1
#   single-session, so calls are serialized through a single asyncio lock.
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
"""Local `postmo` backend for the vendored vllm bench-serve loop.

Registers an in-process request func into the vendored ASYNC_REQUEST_FUNCS
registry so the same scheduling/metrics code drives a PostMo EngineAdapter
without any HTTP server. Local engines are batch=1 single-session, so calls
are serialized through a single asyncio lock.
"""

from __future__ import annotations

import asyncio
import time
import traceback
from typing import Any

from tqdm.asyncio import tqdm

from postmo_bench.engines.base import EngineAdapter
from postmo_bench.engines.execution import EngineRunner
from postmo_bench.vendor.vllm.endpoint_request_func import (
    RequestFuncInput,
    RequestFuncOutput,
)

_ADAPTER: EngineAdapter | None = None
_RUNNER: EngineRunner | None = None


def set_adapter(adapter: EngineAdapter | None) -> None:
    global _ADAPTER, _RUNNER
    _ADAPTER = adapter
    _RUNNER = EngineRunner(adapter) if adapter is not None else None


def get_adapter() -> EngineAdapter | None:
    return _ADAPTER


def get_runner() -> EngineRunner | None:
    return _RUNNER


def _mm_images(mm_content: Any) -> list[str]:
    """Extract image refs (paths / file:// / http(s):// / data:) from vllm
    multi_modal_content payloads. Raises on video: the vision graphs are
    image-only."""
    if mm_content is None:
        return []
    items = mm_content if isinstance(mm_content, list) else [mm_content]
    images: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        kind = item.get("type", "")
        if kind == "video" or "video" in item:
            raise ValueError("postmo backend does not support video input")
        if kind == "image_url" and isinstance(item.get("image_url"), dict):
            url = item["image_url"].get("url")
            if url:
                images.append(str(url))
        elif kind == "image" and item.get("image") is not None:
            images.append(item["image"])
        elif "image_url" in item and isinstance(item["image_url"], str):
            images.append(item["image_url"])
        elif "image" in item and item.get("type") not in ("text", "video"):
            images.append(item["image"])
    return images


async def async_request_postmo(
    request_func_input: RequestFuncInput,
    session: Any = None,
    pbar: tqdm | None = None,
) -> RequestFuncOutput:
    """Drive one request through the local engine adapter.

    Timing mirrors the OpenAI streaming funcs: ttft is recorded at the first
    emitted event, itl per subsequent event, latency end-to-end.
    """
    output = RequestFuncOutput()
    output.prompt_len = request_func_input.prompt_len
    runner = _RUNNER
    if runner is None:
        output.error = "postmo engine adapter is not initialized"
        return output
    if not isinstance(request_func_input.prompt, str):
        output.error = "postmo backend only supports text prompts"
        return output
    try:
        images = _mm_images(request_func_input.multi_modal_content)
    except ValueError as err:
        output.error = str(err)
        return output

    st = time.perf_counter()
    output.start_time = st
    most_recent = st
    counted_tokens = 0
    def on_event(event):
        nonlocal most_recent, counted_tokens
        now = time.perf_counter()
        if output.ttft == 0.0 and (event.text_delta or event.token_ids):
            output.ttft = now - st
        elif output.ttft != 0.0:
            output.itl.append(now - most_recent)
        most_recent = now
        if event.text_delta:
            output.generated_text += event.text_delta
        counted_tokens += len(event.token_ids)

    try:
        stats = await asyncio.to_thread(
            runner.run,
            request_func_input.prompt,
            on_event,
            max_new_tokens=request_func_input.output_len or None,
            images=images or None,
            ignore_eos=request_func_input.ignore_eos,
        )
    except Exception:
        output.error = traceback.format_exc(limit=3)
        output.latency = time.perf_counter() - st
        return output
    output.latency = time.perf_counter() - st
    # Prefer the engine count, then emitted IDs; upstream can tokenize text.
    output.output_tokens = stats.output_tokens or counted_tokens
    output.engine_prompt_len = stats.engine_prompt_len
    output.engine_stage_times = stats.stage_times_ms
    output.success = True
    if pbar is not None:
        pbar.update(1)
    return output


def register() -> None:
    """Register the postmo backend into the vendored registries (runtime
    patching; vendored files are not edited)."""
    from postmo_bench.vendor.vllm import endpoint_request_func

    endpoint_request_func.ASYNC_REQUEST_FUNCS.setdefault(
        "postmo", async_request_postmo
    )
    if "postmo" not in endpoint_request_func.OPENAI_COMPATIBLE_BACKENDS:
        endpoint_request_func.OPENAI_COMPATIBLE_BACKENDS.append("postmo")
