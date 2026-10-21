#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo_sim_rtc.py
# Description: PI0.5 HMM LIBERO rollout with a Real-Time Chunking control loop.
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

"""在 LIBERO 仿真里用单芯异步 RTC 调度跑 PI0.5 HMM。

demo_sim.py 是同步的：推理一次，执行一段，再推理。这里执行器每个仿真步都前进，
推理在后台线程里生成下一个 chunk；新 chunk 开头对应推理期间已经执行过的步，直接
丢弃，剩余部分接管动作队列。

HMM 不能对 expert_decode 做 VJP，``PI05Runtime.predict_rtc`` 使用 identity-VJP
近似。单芯异步时序和动作索引是真实的。

阅读代码前先区分三套容易混淆的坐标：

1. ``step``：LIBERO episode 已执行的全局动作步数，只在 ``environment.step`` 后加一。
2. ``index``：当前动作队列中，下一个将要执行的动作下标；每次 merge 新 Chunk 后归零。
3. ``time/tau``：Flow Matching 的连续生成时间，不是机器人控制时间，也不是 ``step``。

假设在全局 step=10 时启动 B 推理，旧 Chunk A 还剩 A[10:50]：

``leftover/target = A[10:50]``
``B[0] <-> A[10]``
``B[1] <-> A[11]``

如果预计推理延迟 ``delay=4``，生成 B 时会强约束 B[0:4]。如果结果实际在 step=11
回来，则 ``real_delay=1``，B[0] 已经过期，执行器从 B[1] 开始执行。

运行日志字段：

- ``step``：打印这一刻的全局动作步。
- ``launch``：累计启动的推理请求编号。
- ``merge``：累计成功接入执行队列的 Chunk 编号。
- ``estimated``：生成该 Chunk 时使用的预计延迟步数。
- ``real``：结果回来后测得的实际延迟步数。
- ``infer``：后台模型推理墙钟耗时，单位毫秒。
- ``leftover``：发射请求时旧 Chunk 尚未执行的动作数。
- ``queue``：跳过过期前缀后，新执行队列包含的动作数。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from libero_utils import DEFAULT_VIDEO_DIR, create_environment, video_frame, write_video
from pi05_common import resolve_model_dir
from pi05_runtime import PI05Runtime
from rtc_rollout import run_rtc_rollout, validate_rtc_config


def parse_args(argv=None) -> argparse.Namespace:
    """定义并校验命令行参数。所有时间调度参数都使用“动作步”，不是毫秒。"""
    parser = argparse.ArgumentParser(description="PI0.5 RTC rollout in LIBERO.")
    # --model 和 --config 都能定位 HMM，但不能同时使用。
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--model", type=Path, help="compiled HMM directory (default: output/xh2)"
    )
    model_source.add_argument(
        "-c",
        "--config",
        type=Path,
        help="HMATC configuration used to locate the compiled model",
    )
    parser.add_argument(
        "-d",
        "--device",
        type=int,
        default=0,
        help="XH2 device ID; this single-chip demo uses exactly one device",
    )
    parser.add_argument(
        "--suite",
        default="libero_object",
        choices=(
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
        ),
        help="LIBERO task collection",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=0,
        help="zero-based task index inside the selected suite",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="zero-based predefined initial-state index",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="maximum number of environment action steps",
    )
    parser.add_argument(
        "--execution-horizon",
        type=int,
        default=10,
        help="action steps between inference starts; also the end of RTC prefix guidance",
    )
    parser.add_argument(
        "--inference-delay",
        type=int,
        default=4,
        help="initial estimated action steps elapsed during inference; not milliseconds",
    )
    parser.add_argument(
        "--max-guidance-weight",
        type=float,
        default=10.0,
        help="upper bound of RTC correction strength",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="environment and action-noise random seed"
    )
    parser.add_argument("--video", type=Path, default=None, help="output MP4 path")
    parser.add_argument(
        "--video-fps",
        type=int,
        default=20,
        help="saved video frame rate; does not define robot control frequency",
    )
    parser.add_argument(
        "--libero-assets",
        type=Path,
        default=None,
        help="offline LIBERO asset directory",
    )
    parser.add_argument(
        "--mujoco-gl",
        choices=("egl", "osmesa", "glfw"),
        default=os.environ.get("MUJOCO_GL", "osmesa"),
        help="MuJoCo rendering backend",
    )
    args = parser.parse_args(argv)
    # 这些参数允许 0，但不允许负数。
    for name in ("task_id", "episode_index", "seed", "device"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    # 这些参数在提供时必须至少为 1。
    for name in ("max_steps", "execution_horizon", "video_fps"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    # 初始延迟允许为 0，表示尚无历史数据时先不冻结前缀。
    if args.inference_delay < 0:
        parser.error("--inference-delay must be non-negative")
    if args.max_guidance_weight <= 0:
        parser.error("--max-guidance-weight must be positive")
    # 复用公共路径规则，将 --model 或 --config 统一解析成模型目录。
    args.model = resolve_model_dir(args.model, args.config)
    if args.libero_assets is None:
        # 默认认为离线 LIBERO assets 与已发布 HMM 位于同一个 runtime 根目录。
        args.libero_assets = args.model / "libero_assets"
    return args


def run_simulation(args: argparse.Namespace) -> dict[str, object]:
    """运行一个 LIBERO episode，并让推理与动作执行并行。"""
    runtime = PI05Runtime(args.model, args.device)
    runtime.hmm_performance.enabled = False
    validate_rtc_config(runtime, args.execution_horizon, args.inference_delay)
    environment = create_environment(args)
    max_steps = args.max_steps or int(environment._max_episode_steps)
    video_path = args.video or (
        DEFAULT_VIDEO_DIR
        / f"rtc_{args.suite}_task{args.task_id}_episode{args.episode_index}.mp4"
    )
    frames: list[np.ndarray] = []

    def record_step(observation, step: int, success: bool) -> None:
        frames.append(video_frame(observation, step, success))

    def print_event(event: dict) -> None:
        if event["type"] == "launch":
            print(
                f"step {event['step']:4d} launch {event['request']} estimated {event['estimated_delay']} leftover {event['leftover']}"
            )
        elif event["type"] == "merge":
            print(
                f"step {event['step']:4d} merge {event['merge']} estimated {event['estimated_delay']} real {event['real_delay']} infer {event['wall_ms']:.1f} ms queue {event['queue']}"
            )
        elif event["type"] == "stale":
            print(
                f"step {event['step']:4d} stale request delay {event['real_delay']} infer {event['wall_ms']:.1f} ms"
            )

    try:
        observation, _ = environment.reset(seed=args.seed)
        task = environment.task_description
        print(f"Task             : {task}")
        print(f"Suite/task       : {args.suite}/{args.task_id}")
        print(f"Execution horizon: {args.execution_horizon}")
        print(f"Initial delay    : {args.inference_delay}")
        print("RTC guidance     : identity-VJP approximation")
        result = run_rtc_rollout(
            runtime=runtime,
            environment=environment,
            observation=observation,
            task=task,
            max_steps=max_steps,
            seed=args.seed,
            execution_horizon=args.execution_horizon,
            inference_delay=args.inference_delay,
            max_guidance_weight=args.max_guidance_weight,
            strict_timing=True,
            on_step=record_step,
            on_event=print_event,
        )
    finally:
        environment.close()
    write_video(video_path, frames, args.video_fps)
    print(f"Success          : {result['success']}")
    print(f"Simulation steps : {result['simulation_steps']}")
    print(f"Requests/merges  : {result['requests']}/{result['merges']}")
    print(f"Stalls/stale     : {result['stall_polls']}/{result['stale']}")
    print(f"Video            : {video_path.expanduser().resolve()}")
    return {
        "success": result["success"],
        "steps": result["simulation_steps"],
        "requests": result["requests"],
        "merges": result["merges"],
        "stalls": result["stall_polls"],
        "stale": result["stale"],
    }


def main(argv=None) -> None:
    """命令行入口；argv 参数便于测试时注入自定义参数列表。"""
    run_simulation(parse_args(argv))


if __name__ == "__main__":
    main()
