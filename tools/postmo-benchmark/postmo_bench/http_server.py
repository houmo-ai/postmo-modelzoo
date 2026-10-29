# Copyright (c) 2026 HOUMO AI
#
# File: http_server.py
# Description:
#   Small OpenAI chat HTTP adapter around the shared serialized engine
#   runner.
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
"""Small OpenAI chat HTTP adapter around the shared serialized engine runner."""

from __future__ import annotations

import asyncio
from concurrent.futures import TimeoutError as FutureTimeout
import json
import threading
import time
import uuid
from typing import Any

from aiohttp import web

from postmo_bench.engines.execution import EngineRunner


def _message_text(message: Any) -> str:
    """Extract text from a chat message dict (v1: text content only)."""
    if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
        raise web.HTTPBadRequest(text="expected chat message with a known role")
    content = message.get("content")
    if isinstance(content, list) and all(
        isinstance(part, dict) and set(part) == {"type", "text"}
        and part["type"] == "text" and isinstance(part["text"], str)
        for part in content
    ):
        return "".join(part["text"] for part in content)
    if not isinstance(content, str):
        raise web.HTTPBadRequest(text="only text content is supported")
    return content


def create_app(runner: EngineRunner, model_id: str) -> web.Application:
    app = web.Application()
    pending: set[asyncio.Task[Any]] = set()

    def track(task: asyncio.Task[Any]) -> asyncio.Task[Any]:
        pending.add(task)
        task.add_done_callback(pending.discard)
        return task

    async def cleanup(application: web.Application) -> None:
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    app.on_cleanup.append(cleanup)
    tokenizer = getattr(getattr(runner.adapter, "engine", None), "process", None)
    tokenizer = getattr(tokenizer, "tokenizer", None)

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def models(request: web.Request) -> web.Response:
        entry = {"id": model_id, "root": model_id, "object": "model"}
        engine = getattr(runner.adapter, "engine", None)
        max_len = getattr(engine, "context_max_length", None)
        if isinstance(max_len, int) and max_len > 0:
            # Lets benchmark clients derive prompt caps (e.g. MRCR).
            entry["max_model_len"] = max_len
        return web.json_response({"object": "list", "data": [entry]})

    async def token(request: web.Request, *, decode: bool) -> web.Response:
        if tokenizer is None:
            raise web.HTTPServiceUnavailable(text="engine tokenizer unavailable")
        body = await request.json()
        if body.get("model") != model_id:
            raise web.HTTPBadRequest(text="unknown model")
        if decode:
            ids = body.get("tokens")
            if not isinstance(ids, list) or any(type(i) is not int for i in ids):
                raise web.HTTPBadRequest(text="tokens must be integer IDs")
            def detokenize_ids() -> str:
                with runner.lock:
                    return tokenizer.decode(ids)
            return web.json_response({"prompt": await asyncio.to_thread(detokenize_ids)})
        if "messages" in body:
            messages = body["messages"]
            if not isinstance(messages, list) or not messages:
                raise web.HTTPBadRequest(text="messages must be a non-empty list")
            # vLLM renders the chat template here; the PostMo engine applies
            # its own template at generation time, so count raw content
            # tokens only (template overhead is not included).
            text = "".join(_message_text(m) for m in messages)
            add_special = body.get("add_special_tokens", True)
            if type(add_special) is not bool:
                raise web.HTTPBadRequest(text="add_special_tokens must be boolean")
            def tokenize_messages() -> list[int]:
                with runner.lock:
                    return tokenizer.encode(text, add_special_tokens=add_special)
            ids = await asyncio.to_thread(tokenize_messages)
            return web.json_response({"count": len(ids), "tokens": ids})
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise web.HTTPBadRequest(text="prompt must be text")
        if type(body.get("add_special_tokens", False)) is not bool:
            raise web.HTTPBadRequest(text="add_special_tokens must be boolean")
        def tokenize_prompt() -> list[int]:
            with runner.lock:
                return tokenizer.encode(
                    prompt, add_special_tokens=body.get("add_special_tokens", False)
                )
        ids = await asyncio.to_thread(tokenize_prompt)
        return web.json_response({"count": len(ids), "tokens": ids})

    async def tokenize(request: web.Request) -> web.Response:
        return await token(request, decode=False)

    async def detokenize(request: web.Request) -> web.Response:
        return await token(request, decode=True)

    async def metrics(request: web.Request) -> web.Response:
        def read_totals() -> dict[str, int] | None:
            with runner.lock:
                return runner.adapter.spec_totals()
        totals = await asyncio.to_thread(read_totals)
        if not totals:
            return web.Response(status=404)
        lines = [
            f"vllm:spec_decode_{key}_total {totals[key]}"
            for key in ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
        ]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def chat(request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, web.HTTPBadRequest):
            raise web.HTTPBadRequest(text="expected JSON request body")
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="expected JSON object")
        allowed = {
            "model", "messages", "max_completion_tokens", "stream",
            "stream_options", "ignore_eos",
        }
        unknown = set(body) - allowed
        if unknown:
            raise web.HTTPBadRequest(text=f"unsupported fields: {', '.join(sorted(unknown))}")
        if body.get("model") != model_id:
            raise web.HTTPBadRequest(text="unknown model")
        messages = body.get("messages")
        if not isinstance(messages, list) or len(messages) not in (1, 2):
            raise web.HTTPBadRequest(text="expected one user message and optional system")
        def text_message(message: Any, role: str) -> str:
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] != role):
                raise web.HTTPBadRequest(text=f"expected {role} message")
            content = message["content"]
            if isinstance(content, list) and all(
                isinstance(part, dict) and set(part) == {"type", "text"}
                and part["type"] == "text" and isinstance(part["text"], str)
                for part in content
            ):
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str):
                raise web.HTTPBadRequest(text="only text content is supported")
            return content

        system_prompt = text_message(messages[0], "system") if len(messages) == 2 else None
        prompt = text_message(messages[-1], "user")
        if not prompt:
            raise web.HTTPBadRequest(text="user message must be non-empty")
        budget = body.get("max_completion_tokens")
        if type(budget) is not int or budget < 0:
            raise web.HTTPBadRequest(text="max_completion_tokens must be a non-negative integer")
        # 0 = PostMo extension: generate until EOS/context, no token budget.
        budget = budget or None
        if type(body.get("stream", False)) is not bool or type(
            body.get("ignore_eos", False)
        ) is not bool:
            raise web.HTTPBadRequest(text="stream/ignore_eos must be boolean")
        options = body.get("stream_options", {})
        if (not isinstance(options, dict) or set(options) - {"include_usage"}
                or type(options.get("include_usage", False)) is not bool):
            raise web.HTTPBadRequest(text="unsupported stream_options")

        request_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        def chunk(delta: dict[str, str], finish: str | None = None) -> dict[str, Any]:
            return {
                "id": request_id, "object": "chat.completion.chunk",
                "created": created, "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }

        def usage(stats: Any, count: int) -> dict[str, int]:
            prompt_tokens = stats.engine_prompt_len or 0
            completion_tokens = stats.output_tokens if stats.output_tokens is not None else count
            return {
                "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            }

        if not body.get("stream", False):
            events = []
            stop = threading.Event()
            task = track(asyncio.create_task(asyncio.to_thread(
                runner.run, prompt, events.append, max_new_tokens=budget,
                system_prompt=system_prompt, ignore_eos=body.get("ignore_eos", False),
                stop=stop,
            )))
            try:
                stats = await asyncio.shield(task)
            finally:
                stop.set()
                await asyncio.shield(task)
            return web.json_response({
                "id": request_id, "object": "chat.completion", "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0, "message": {
                        "role": "assistant", "content": "".join(e.text_delta for e in events)
                    }, "finish_reason": "stop",
                }],
                "usage": usage(stats, sum(len(e.token_ids) for e in events)),
            })

        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=32)
        stop = threading.Event()

        def emit(event: Any) -> None:
            future = asyncio.run_coroutine_threadsafe(queue.put(event), loop)
            while True:
                try:
                    future.result(timeout=0.1)
                    return
                except FutureTimeout:
                    if stop.is_set():
                        future.cancel()
                        raise InterruptedError("client disconnected")

        def work() -> None:
            try:
                result = runner.run(
                    prompt, emit, max_new_tokens=budget,
                    system_prompt=system_prompt, ignore_eos=body.get("ignore_eos", False),
                    stop=stop,
                )
                emit(("done", result))
            except Exception as exc:
                if not stop.is_set():
                    emit(("error", str(exc)))

        task = track(asyncio.create_task(asyncio.to_thread(work)))
        count = 0
        try:
            while True:
                event = await queue.get()
                if isinstance(event, tuple):
                    if event[0] == "error":
                        raise RuntimeError(event[1])
                    stats = event[1]
                    break
                count += len(event.token_ids)
                if event.text_delta or event.token_ids:
                    data = json.dumps(chunk({"content": event.text_delta}))
                    await response.write(f"data: {data}\n\n".encode())
            await response.write(
                f"data: {json.dumps(chunk({}, 'stop'))}\n\n".encode()
            )
            if options.get("include_usage"):
                u = {
                    "id": request_id, "object": "chat.completion.chunk",
                    "created": created, "model": model_id, "choices": [],
                    "usage": usage(stats, count),
                }
                await response.write(f"data: {json.dumps(u)}\n\n".encode())
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
        finally:
            stop.set()
            await asyncio.shield(task)
        return response

    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_post("/tokenize", tokenize)
    app.router.add_post("/detokenize", detokenize)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/chat/completions", chat)
    return app
