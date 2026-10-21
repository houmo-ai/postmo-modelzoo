#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: rtc_rollout.py
# Description: Shared single-device RTC scheduler for PI0.5 LIBERO rollouts.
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

"""Run PI0.5 inference concurrently with a LIBERO action loop."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np

from libero_utils import camera_image, policy_state
from pi05_runtime import PI05Runtime


class _InferenceWorker(threading.Thread):
    def __init__(
        self,
        runtime: PI05Runtime,
        execution_horizon: int,
        max_guidance_weight: float,
        seed: int,
    ) -> None:
        super().__init__(daemon=True)
        self.runtime = runtime
        self.execution_horizon = execution_horizon
        self.max_guidance_weight = max_guidance_weight
        self.seed = seed
        self._requests: list[dict] = []
        self._condition = threading.Condition()
        self.latest: dict | None = None
        self.error: Exception | None = None
        self.stopped = False
        self.calls = 0

    def submit(self, request: dict) -> None:
        with self._condition:
            self._requests.append(request)
            self._condition.notify()

    def take(self) -> dict | None:
        with self._condition:
            result = self.latest
            self.latest = None
            return result

    def stop(self) -> None:
        with self._condition:
            self.stopped = True
            self._condition.notify()

    def run(self) -> None:
        while True:
            with self._condition:
                while not self._requests and not self.stopped:
                    self._condition.wait()
                if self.stopped:
                    return
                request = self._requests.pop(0)
            try:
                self.runtime.hmm_performance.reset()
                started = time.perf_counter()
                actions, chunk, metadata, performance = self.runtime.predict_rtc(
                    task=request["task"],
                    image=request["image"],
                    image2=request["image2"],
                    state=request["state"],
                    seed=self.seed + self.calls,
                    previous_actions=request["previous_actions"],
                    inference_delay=request["estimated_delay"],
                    execution_horizon=self.execution_horizon,
                    max_guidance_weight=self.max_guidance_weight,
                )
                wall_ms = (time.perf_counter() - started) * 1000
                result = {
                    **request,
                    "actions": actions,
                    "chunk": chunk,
                    "metadata": metadata,
                    "performance": performance,
                    "hmm_summary": self.runtime.hmm_performance.summary(),
                    "wall_ms": wall_ms,
                }
                self.calls += 1
            except Exception as error:  # noqa: BLE001
                self.error = error
                return
            with self._condition:
                self.latest = result


def validate_rtc_config(
    runtime: PI05Runtime,
    execution_horizon: int,
    inference_delay: int,
) -> None:
    if execution_horizon < 1:
        raise ValueError("execution horizon must be positive")
    if inference_delay < 0:
        raise ValueError("inference delay must be non-negative")
    if inference_delay > execution_horizon:
        raise ValueError("inference delay must not exceed execution horizon")
    if execution_horizon > runtime.horizon - inference_delay:
        raise ValueError(
            "execution horizon must leave enough old actions for one inference"
        )


def run_rtc_rollout(
    runtime: PI05Runtime,
    environment,
    observation,
    task: str,
    max_steps: int,
    seed: int,
    execution_horizon: int,
    inference_delay: int,
    max_guidance_weight: float,
    strict_timing: bool = False,
    on_step: Callable[[object, int, bool], None] | None = None,
    on_event: Callable[[dict], None] | None = None,
) -> dict:
    """Execute one asynchronous RTC rollout on one runtime/device."""
    validate_rtc_config(runtime, execution_horizon, inference_delay)
    if max_guidance_weight <= 0:
        raise ValueError("max guidance weight must be positive")

    worker = _InferenceWorker(runtime, execution_horizon, max_guidance_weight, seed)
    worker.start()
    calls: list[dict] = []
    queue = None
    normalized_queue = None
    queue_index = 0
    step = 0
    requests = 0
    merges = 0
    stale = 0
    overruns = 0
    stall_polls = 0
    stall_wall_ms = 0.0
    environment_step_ms = 0.0
    success = False
    episode_done = False
    in_flight = False
    last_request_step = 0
    delay_history = [inference_delay]

    def emit(event: dict) -> None:
        if on_event is not None:
            on_event(event)

    def submit(current_observation, previous_actions, delay: int) -> None:
        nonlocal requests, in_flight
        started = time.perf_counter()
        request = {
            "task": task,
            "state": policy_state(current_observation),
            "image": camera_image(current_observation, "image"),
            "image2": camera_image(current_observation, "image2"),
            "previous_actions": (
                None if previous_actions is None else previous_actions.copy()
            ),
            "estimated_delay": delay,
            "request_step": step,
            "observation_prepare_ms": (time.perf_counter() - started) * 1000,
        }
        worker.submit(request)
        requests += 1
        in_flight = True
        emit(
            {
                "type": "launch",
                "step": step,
                "request": requests,
                "estimated_delay": delay,
                "leftover": 0 if previous_actions is None else previous_actions.shape[1],
            }
        )

    if on_step is not None:
        on_step(observation, step, success)
    submit(observation, None, 0)
    try:
        while step < max_steps and not success and not episode_done:
            result = worker.take()
            if worker.error is not None:
                raise worker.error
            if result is not None:
                real_delay = 0 if merges == 0 else step - result["request_step"]
                result["real_delay"] = real_delay
                result["stale"] = real_delay >= runtime.horizon
                result["merged"] = False
                calls.append(result)
                in_flight = False
                if result["stale"]:
                    stale += 1
                    emit(
                        {
                            "type": "stale",
                            "step": step,
                            "real_delay": real_delay,
                            "wall_ms": result["wall_ms"],
                        }
                    )
                else:
                    if merges > 0 and real_delay > execution_horizon:
                        overruns += 1
                        if strict_timing:
                            raise RuntimeError(
                                f"real inference delay {real_delay} exceeds execution "
                                f"horizon {execution_horizon}; increase execution horizon"
                            )
                    queue = result["actions"][real_delay:]
                    normalized_queue = result["chunk"][:, real_delay:]
                    queue_index = 0
                    merges += 1
                    result["merged"] = True
                    delay_history.append(real_delay)
                    delay_history = delay_history[-10:]
                    emit(
                        {
                            "type": "merge",
                            "step": step,
                            "merge": merges,
                            "estimated_delay": result["estimated_delay"],
                            "real_delay": real_delay,
                            "wall_ms": result["wall_ms"],
                            "queue": len(queue),
                        }
                    )

            if (
                queue is not None
                and queue_index < len(queue)
                and not in_flight
                and step - last_request_step >= execution_horizon
            ):
                estimated_delay = max(delay_history)
                carried = normalized_queue[:, queue_index:].copy()
                if carried.shape[1] < estimated_delay:
                    raise RuntimeError(
                        f"only {carried.shape[1]} old actions remain for estimated "
                        f"delay {estimated_delay}"
                    )
                submit(observation, carried, estimated_delay)
                last_request_step = step

            if queue is None or queue_index >= len(queue):
                if not in_flight:
                    raise RuntimeError(
                        "action queue exhausted without an inference in flight"
                    )
                stall_started = time.perf_counter()
                time.sleep(0.001)
                stall_wall_ms += (time.perf_counter() - stall_started) * 1000
                stall_polls += 1
                continue

            action = queue[queue_index]
            step_started = time.perf_counter()
            observation, _, terminated, truncated, info = environment.step(
                np.asarray(action, dtype=np.float32)
            )
            environment_step_ms += (time.perf_counter() - step_started) * 1000
            step += 1
            queue_index += 1
            success = bool(info.get("is_success", False))
            episode_done = bool(terminated or truncated)
            if on_step is not None:
                on_step(observation, step, success)
    finally:
        worker.stop()
        worker.join()

    pending = worker.take()
    if pending is not None:
        pending["real_delay"] = step - pending["request_step"]
        pending["stale"] = pending["real_delay"] >= runtime.horizon
        pending["merged"] = False
        calls.append(pending)

    steady_calls = [call for call in calls if call["request_step"] > 0]
    return {
        "success": success,
        "episode_done": episode_done,
        "simulation_steps": step,
        "requests": requests,
        "merges": merges,
        "stale": stale,
        "overruns": overruns,
        "stall_polls": stall_polls,
        "stall_wall_ms": stall_wall_ms,
        "environment_step_ms": environment_step_ms,
        "calls": calls,
        "estimated_delays": [call["estimated_delay"] for call in steady_calls],
        "real_delays": [call["real_delay"] for call in steady_calls],
        "delay_errors": [
            call["real_delay"] - call["estimated_delay"] for call in steady_calls
        ],
    }
