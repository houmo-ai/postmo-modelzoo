#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: libero_utils.py
# Description: Shared LIBERO adapters for PI0.5 simulation and evaluation.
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

"""Shared LIBERO adapters for PI0.5 simulation and evaluation entrypoints."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from libero_setup import configure_libero
from pi05_common import MODEL_ROOT

DEFAULT_VIDEO_DIR = MODEL_ROOT / "output" / "simulations"
CAMERA_NAMES = "agentview_image,robot0_eye_in_hand_image"


class ActionCache:
    """缓存 PI0.5 内部归一化、padding 后的完整 action chunk。"""

    def __init__(self, horizon: int, action_dim: int) -> None:
        self.shape = (1, horizon, action_dim)
        self._actions: np.ndarray | None = None

    def update(self, actions: np.ndarray) -> None:
        value = np.asarray(actions, dtype=np.float32)
        if value.shape != self.shape:
            raise ValueError(
                f"cached actions must have shape {self.shape}, got {value.shape}"
            )
        self._actions = value.copy()

    def initial_actions(
        self,
        noise: np.ndarray,
        *,
        alpha: float,
        executed_steps: int,
    ) -> tuple[np.ndarray, float, bool]:
        """返回本轮初值、起始时间和是否实际使用了历史 action。"""
        noise = np.asarray(noise, dtype=np.float32)
        if noise.shape != self.shape:
            raise ValueError(f"noise must have shape {self.shape}, got {noise.shape}")
        if self._actions is None:
            return noise, 1.0, False

        shift = min(max(int(executed_steps), 0), self.shape[1])
        shifted = np.empty_like(self._actions)
        if shift < self.shape[1]:
            shifted[:, : self.shape[1] - shift] = self._actions[:, shift:]
        shifted[:, self.shape[1] - shift :] = self._actions[:, -1:, :]
        mixed = alpha * shifted + (1.0 - alpha) * noise
        return mixed, 1.0 - alpha, True


def _axis_angle(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float32).reshape(-1)
    if quaternion.shape != (4,):
        raise ValueError(
            f"end-effector quaternion must have shape (4,), got {quaternion.shape}"
        )
    w = float(np.clip(quaternion[3], -1.0, 1.0))
    denominator = float(np.sqrt(max(1.0 - w * w, 0.0)))
    if denominator <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    return quaternion[:3] / denominator * (2.0 * np.arccos(w))


def policy_state(observation: Mapping) -> list[float]:
    """Build the checkpoint's 8-dimensional proprioception from LIBERO."""
    state = observation.get("robot_state")
    if not isinstance(state, Mapping):
        raise ValueError("LIBERO observation is missing robot_state")
    eef = state.get("eef")
    gripper = state.get("gripper")
    if not isinstance(eef, Mapping) or not isinstance(gripper, Mapping):
        raise ValueError("LIBERO robot_state is missing eef or gripper values")
    value = np.concatenate(
        [
            np.asarray(eef["pos"], dtype=np.float32).reshape(-1),
            _axis_angle(eef["quat"]),
            np.asarray(gripper["qpos"], dtype=np.float32).reshape(-1),
        ]
    )
    if value.shape != (8,):
        raise ValueError(f"PI0.5 LIBERO state must have shape (8,), got {value.shape}")
    return value.tolist()


def camera_image(observation: Mapping, name: str) -> np.ndarray:
    """Read one HWC uint8 camera image and match checkpoint orientation."""
    pixels = observation.get("pixels")
    if not isinstance(pixels, Mapping) or name not in pixels:
        raise ValueError(f"LIBERO observation is missing pixels.{name}")
    image = np.asarray(pixels[name])
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"pixels.{name} must be an HWC uint8 RGB image, "
            f"got shape={image.shape}, dtype={image.dtype}"
        )
    return np.ascontiguousarray(image[::-1, ::-1])


def video_frame(observation: Mapping, step: int, success: bool) -> np.ndarray:
    """Render one annotated RGB rollout frame from the workspace camera."""
    frame = camera_image(observation, "image").copy()
    color = (0, 255, 0) if success else (255, 255, 255)
    label = f"step={step}  success={str(success).lower()}"
    cv2.putText(
        frame,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )
    return frame


def load_benchmark(libero_assets: Path, mujoco_gl: str):
    """Configure offline LIBERO assets and import its benchmark registry."""
    os.environ["MUJOCO_GL"] = mujoco_gl
    if mujoco_gl in {"egl", "osmesa"}:
        os.environ["PYOPENGL_PLATFORM"] = mujoco_gl
    cache_root = MODEL_ROOT / "output" / ".cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_root / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    configure_libero(libero_assets, cache_root)

    from libero.libero import benchmark

    return benchmark


def create_environment(args: argparse.Namespace):
    """Create one reproducible, relative-control LIBERO environment."""
    benchmark = load_benchmark(args.libero_assets, args.mujoco_gl)
    from lerobot.envs.libero import LiberoEnv

    suite_class = benchmark.get_benchmark_dict().get(args.suite)
    if suite_class is None:
        raise ValueError(f"unknown LIBERO suite: {args.suite}")
    suite = suite_class()
    if args.task_id >= suite.get_num_tasks():
        raise ValueError(
            f"task ID {args.task_id} is outside {args.suite} range "
            f"[0, {suite.get_num_tasks() - 1}]"
        )
    return LiberoEnv(
        task_suite=suite,
        task_id=args.task_id,
        task_suite_name=args.suite,
        episode_length=args.max_steps,
        camera_name=CAMERA_NAMES,
        obs_type="pixels_agent_pos",
        observation_width=256,
        observation_height=256,
        init_states=True,
        episode_index=args.episode_index,
        n_envs=1,
        control_mode="relative",
    )


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    """Encode in-memory RGB frames as an H.264 MP4 file."""
    from lerobot.utils.io_utils import write_video as lerobot_write_video

    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lerobot_write_video(path, frames, fps)
