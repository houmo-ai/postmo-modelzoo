#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo_sim.py
# Description: Run PI0.5 HMM inference in a LIBERO simulation and save a video.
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

"""在 LIBERO 仿真环境中运行 PI0.5 HMM 闭环控制并保存视频。

这个文件负责把三个原本独立的部分连接起来：

1. LIBERO/MuJoCo 提供机器人、场景、相机和任务是否成功的判定；
2. :class:`PI05Runtime` 把语言、双相机图像和机器人状态送入已编译 HMM，
   一次预测一段连续动作（action chunk）；
3. rollout 循环执行动作、读取新的 observation，再调用模型重新规划。

VLA 是 Vision-Language-Action 的缩写。这里的数据流可以简化为：

``语言任务 + 当前视觉 + 当前机器人状态 -> 动作序列 -> 仿真环境 -> 新 observation``

不断使用新 observation 重新推理称为“闭环控制”。如果只在初始时预测一次并一直执行，
则属于开环控制，无法根据物体移动、动作误差等环境变化及时修正。

几个容易混淆的 LIBERO 概念：

- suite：一组相关任务，例如 ``libero_object``；
- task：suite 内的一个具体语言任务，由 ``task_id`` 选择；
- episode：对同一 task 的一次完整尝试；不同 ``episode_index`` 对应不同初始状态；
- simulation step：向环境提交一个 7 维动作后，仿真前进一步；
- policy call：基于当前 observation 调用一次 PI0.5，得到一个 action chunk。

默认每次 policy call 都从高斯噪声开始执行完整去噪。启用 ``--warm-start`` 后，
首次调用仍执行完整去噪；后续调用复用上一轮未执行的 normalized action，并只做少量
refinement，以降低重复规划的推理延迟。
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import yaml

from libero_setup import configure_libero
from pi05_runtime import PI05Runtime

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODEL_ROOT / "output" / "xh2"
DEFAULT_VIDEO_DIR = MODEL_ROOT / "output" / "simulations"
DEFAULT_SUITE = "libero_object"
# 第一个相机观察整个工作台，第二个相机安装在机器人手腕附近。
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


def parse_args(argv=None) -> argparse.Namespace:
    """解析并校验命令行参数。

    ``--task-id`` 和 ``--episode-index`` 都是从 0 开始，但含义不同：前者选择
    “做什么任务”，后者选择“这个任务从哪一个预定义场景状态开始”。
    """
    parser = argparse.ArgumentParser(
        description="Run PI0.5 HMM inference in LIBERO and save the rollout as MP4."
    )
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument(
        "--model",
        type=Path,
        help="compiled HMM output directory (default: output/xh2)",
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
        help="XH2 device ID (default: 0)",
    )
    parser.add_argument(
        "--suite",
        default=DEFAULT_SUITE,
        choices=(
            "libero_spatial",
            "libero_object",
            "libero_goal",
            "libero_10",
            "libero_90",
        ),
        help="LIBERO task suite (default: libero_object)",
    )
    parser.add_argument(
        "--task-id",
        type=int,
        default=0,
        help="zero-based task index in the selected suite (default: 0)",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="initial-state index for the selected task (default: 0)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="maximum simulation steps; suite default when omitted",
    )
    parser.add_argument(
        "--action-steps",
        type=int,
        default=None,
        help="actions executed from each predicted chunk; checkpoint default when omitted",
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="reuse the shifted previous action chunk for subsequent policy calls",
    )
    parser.add_argument(
        "--warm-start-alpha",
        type=float,
        default=0.5,
        help="history weight mixed with fresh noise (default: 0.5)",
    )
    parser.add_argument(
        "--warm-start-refine-steps",
        type=int,
        default=1,
        help="denoising steps after the first warm-start policy call (default: 1)",
    )
    parser.add_argument("--seed", type=int, default=0, help="rollout seed (default: 0)")
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="output MP4 path (default: output/simulations/<suite>_task<N>_episode<N>.mp4)",
    )
    parser.add_argument(
        "--video-fps",
        type=int,
        default=20,
        help="output video frame rate (default: 20)",
    )
    parser.add_argument(
        "--libero-assets",
        type=Path,
        default=None,
        help="offline LIBERO assets directory (default: <model>/libero_assets)",
    )
    parser.add_argument(
        "--mujoco-gl",
        choices=("egl", "osmesa", "glfw"),
        default=os.environ.get("MUJOCO_GL", "osmesa"),
        help="MuJoCo rendering backend (default: MUJOCO_GL or osmesa)",
    )
    args = parser.parse_args(argv)
    for name in ("task_id", "episode_index", "seed"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    for name in ("max_steps", "action_steps"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.device < 0:
        parser.error("--device must be non-negative")
    if args.video_fps < 1:
        parser.error("--video-fps must be positive")
    if not 0.0 <= args.warm_start_alpha < 1.0:
        parser.error("--warm-start-alpha must be in [0, 1)")
    if args.warm_start_refine_steps < 1:
        parser.error("--warm-start-refine-steps must be positive")
    args.model = _resolve_model_dir(args.model, args.config)
    if args.libero_assets is None:
        args.libero_assets = args.model / "libero_assets"
    return args


def _resolve_model_dir(model: Path | None, config: Path | None) -> Path:
    """Resolve one runtime directory without importing HMATC.

    Relative ``save_dir`` follows HMATC semantics and is resolved from the
    caller's current working directory, not from the YAML file's directory.
    """
    if model is not None:
        return model
    if config is None:
        return DEFAULT_MODEL_PATH
    if not config.is_file():
        raise FileNotFoundError(f"HMATC configuration not found: {config}")

    with config.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, Mapping):
        raise ValueError(f"HMATC configuration must be a mapping: {config}")

    save_dir = os.environ.get("HMATC_SAVE_DIR") or data.get("save_dir") or "./output"
    target = data.get("target") or os.environ.get("HOUMO_TARGET") or "xh2"
    if not isinstance(save_dir, str) or not save_dir.strip():
        raise ValueError("HMATC save_dir must be a non-empty string")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("HMATC target must be a non-empty string")
    if target.strip().lower() != "xh2":
        raise ValueError(f"PI0.5 demo only supports target 'xh2', got {target!r}")
    return Path(save_dir) / target


def _axis_angle(quaternion: np.ndarray) -> np.ndarray:
    """把末端姿态四元数 ``[x, y, z, w]`` 转为 3 维 axis-angle。

    LIBERO 返回四元数，但 PI0.5 的 LIBERO checkpoint 训练时使用 axis-angle。
    axis-angle 的方向表示旋转轴，向量长度表示旋转角度（弧度）。这里必须严格匹配
    LeRobot 的训练预处理，否则相同机械臂姿态会被模型理解成不同状态。
    """
    quaternion = np.asarray(quaternion, dtype=np.float32).reshape(-1)
    if quaternion.shape != (4,):
        raise ValueError(
            f"end-effector quaternion must have shape (4,), got {quaternion.shape}"
        )
    w = float(np.clip(quaternion[3], -1.0, 1.0))
    denominator = float(np.sqrt(max(1.0 - w * w, 0.0)))
    # 接近零旋转时旋转轴没有唯一方向，直接返回零向量可避免除零。
    if denominator <= 1e-10:
        return np.zeros(3, dtype=np.float32)
    return quaternion[:3] / denominator * (2.0 * np.arccos(w))


def _policy_state(observation: Mapping) -> list[float]:
    """从 LIBERO observation 组装 checkpoint 所需的 8 维 proprioception。

    proprioception（本体感知）是机器人对自身状态的描述。本 checkpoint 的排列固定为：

    ``[末端位置 xyz(3), 末端姿态 axis-angle(3), 两个夹爪关节位置(2)]``

    这里只负责整理原始状态；均值/方差归一化由 ``PI05Runtime.predict`` 内部完成。
    """
    state = observation.get("robot_state")
    if not isinstance(state, Mapping):
        raise ValueError("LIBERO observation is missing robot_state")
    eef = state.get("eef")
    gripper = state.get("gripper")
    if not isinstance(eef, Mapping) or not isinstance(gripper, Mapping):
        raise ValueError("LIBERO robot_state is missing eef or gripper values")
    # 字段顺序也是模型输入协议的一部分，不能按字典顺序或名称排序。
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


def _camera_image(observation: Mapping, name: str) -> np.ndarray:
    """提取一幅相机图像，并转换到 PI0.5 训练时使用的方向。

    LIBERO 给出 HWC RGB uint8，即 shape 为 ``[height, width, channel]``，像素范围
    为 0~255。这里仍保持 HWC/RGB；后续共享 runtime 使用 Pillow 执行 resize 和
    padding，再由 Torch 完成 NCHW 排列及 ``[-1, 1]`` 归一化。
    """
    pixels = observation.get("pixels")
    if not isinstance(pixels, Mapping) or name not in pixels:
        raise ValueError(f"LIBERO observation is missing pixels.{name}")
    image = np.asarray(pixels[name])
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"pixels.{name} must be an HWC uint8 RGB image, "
            f"got shape={image.shape}, dtype={image.dtype}"
        )
    # LIBERO 原始相机相对训练数据上下、左右都反向，因此两个空间维度同时翻转，
    # 等价于旋转 180 度。只翻转一个维度会造成镜像图像。
    return np.ascontiguousarray(image[::-1, ::-1])


def _video_frame(observation: Mapping, step: int, success: bool) -> np.ndarray:
    """生成一帧用于观察 rollout 的视频画面。

    视频只记录全局视角 ``image``；手腕相机 ``image2`` 仍会送给模型，但不拼进视频。
    ``copy`` 避免 OpenCV 的文字标注修改模型下一次要读取的 observation 内存。
    """
    frame = _camera_image(observation, "image").copy()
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


def _create_environment(args: argparse.Namespace):
    """创建单任务、单 episode 的 LIBERO 环境。

    MuJoCo 是物理仿真器；LIBERO 在其上定义机器人操作任务；LeRobot 的 ``LiberoEnv``
    再把原始环境包装成统一的 observation/step 接口。本 demo 一次只运行一个环境，
    所以 ``n_envs=1``，没有并行 rollout。
    """
    # OpenGL 后端必须在导入 MuJoCo 之前确定。OSMesa 适合没有显示器/GPU 图形栈的
    # 服务器；EGL 通常用于具备兼容驱动的硬件离屏渲染。
    os.environ["MUJOCO_GL"] = args.mujoco_gl
    if args.mujoco_gl in {"egl", "osmesa"}:
        os.environ["PYOPENGL_PLATFORM"] = args.mujoco_gl
    # robosuite 会使用 Numba，matplotlib 也会创建字体缓存。显式放进可写且被忽略的
    # output/.cache，避免只读 HOME 导致导入失败或每次重新生成缓存。
    cache_root = MODEL_ROOT / "output" / ".cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache_root / "numba"))
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))

    # hf-libero otherwise prompts for a path and may download assets from
    # Hugging Face. Configure its bundled BDDL/init files and released local
    # assets before importing LeRobot so CI remains fully non-interactive.
    configure_libero(args.libero_assets, cache_root)

    # 延迟导入确保上面的渲染环境变量先于 MuJoCo/OpenGL 初始化生效。
    from lerobot.envs.libero import LiberoEnv
    from libero.libero import benchmark

    # benchmark registry 将字符串 suite 名映射为具体任务集合类。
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
        # None 表示采用该 suite 的推荐 episode 上限。
        episode_length=args.max_steps,
        camera_name=CAMERA_NAMES,
        # pixels_agent_pos 同时返回双相机图像和机器人自身状态。
        obs_type="pixels_agent_pos",
        observation_width=256,
        observation_height=256,
        # 使用 benchmark 保存的标准初始状态，保证不同实现之间可以复现和比较。
        init_states=True,
        episode_index=args.episode_index,
        n_envs=1,
        # PI0.5 LIBERO 的 7 维动作表示相对位姿增量，而不是绝对世界坐标。
        control_mode="relative",
    )


def _write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    """把内存中的 RGB 帧编码成 H.264 MP4。"""
    from lerobot.utils.io_utils import write_video

    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_video(path, frames, fps)


def run_simulation(args: argparse.Namespace) -> dict[str, object]:
    """执行一次完整的闭环 episode，并返回结果摘要。

    PI0.5 不是一次只预测一个动作，而是一次输出 ``horizon`` 个动作。执行完整 chunk
    可以减少模型调用次数，但环境一旦偏离预测轨迹，后续动作无法及时纠正；少执行几步
    就重新观察和推理，控制更闭环，但推理开销更大。``action_steps`` 就是这个折中参数。
    """
    # 1. 加载六个编译产物：视觉编码、Gemma prefill、Expert decode、动作输入/输出
    # projection 和时间 MLP。PI05Runtime 使用 tcim_lite 在指定 XH2 device 上执行它们。
    runtime = PI05Runtime(args.model, args.device)

    # 2. 创建物理仿真环境。模型 runtime 与仿真环境是独立系统：前者只做张量推理，
    # 后者负责机器人动力学、相机渲染、奖励和成功条件。
    environment = _create_environment(args)

    # checkpoint 的 n_action_steps 是训练/评测时建议每次实际执行的动作数。
    # runtime.horizon 是 HMM 一次实际输出的动作总数，本模型为 50。
    action_steps = args.action_steps or int(
        runtime.policy_config.get("n_action_steps", runtime.horizon)
    )
    if action_steps > runtime.horizon:
        raise ValueError(
            f"action steps {action_steps} exceed HMM action horizon {runtime.horizon}"
        )
    # max_steps 限制整个 episode 的环境步数，与每次模型调用的 action_steps 不同。
    max_steps = args.max_steps or int(environment._max_episode_steps)
    video_path = args.video or (
        DEFAULT_VIDEO_DIR
        / (
            f"{'warm_start_' if args.warm_start else ''}{args.suite}_"
            f"task{args.task_id}_episode{args.episode_index}.mp4"
        )
    )

    # 视频帧暂存在内存中，episode 结束后统一编码。推理延迟只统计 runtime.predict，
    # 不包含 MuJoCo step、渲染和视频编码。
    frames: list[np.ndarray] = []
    inference_times: list[float] = []
    success = False
    step = 0
    policy_calls = 0
    warm_start_calls = 0
    executed_last = 0
    episode_done = False
    action_cache = ActionCache(runtime.horizon, runtime.max_action_dim)
    try:
        # 3. reset 载入 episode_index 指定的标准初始状态，并取得第一份 observation。
        observation, _ = environment.reset(seed=args.seed)
        frames.append(_video_frame(observation, step, success))
        # task_description 是自然语言指令，例如“把两个物体放进篮子”。它会与视觉、
        # state 一起进入 VLA，使同一模型能根据语言执行不同任务。
        task = environment.task_description
        print(f"Task             : {task}")
        print(f"Suite/task       : {args.suite}/{args.task_id}")
        print(f"Episode/init     : {args.episode_index}")
        print(f"Action steps     : {action_steps}")
        print(f"Maximum steps    : {max_steps}")
        print(f"Flow mode        : {'warm-start' if args.warm_start else 'full-flow'}")
        if args.warm_start:
            print(
                "Warm start       : "
                f"alpha={args.warm_start_alpha}, "
                f"refine_steps={args.warm_start_refine_steps}"
            )

        # 4. 外层循环是 policy/replanning 循环：每轮基于最新 observation 预测一个 chunk。
        while step < max_steps and not success and not episode_done:
            inference_seed = args.seed + policy_calls
            initial_actions = None
            t_start = 1.0
            inference_steps = runtime.num_inference_steps
            if args.warm_start:
                noise = np.random.default_rng(inference_seed).standard_normal(
                    (1, runtime.horizon, runtime.max_action_dim),
                    dtype=np.float32,
                )
                initial_actions, t_start, used_cache = action_cache.initial_actions(
                    noise,
                    alpha=args.warm_start_alpha,
                    executed_steps=executed_last,
                )
                if used_cache:
                    inference_steps = args.warm_start_refine_steps
                    warm_start_calls += 1

            inference_start = time.perf_counter()
            # actions 的 shape 为 [horizon, 7]。predict 还会返回前缀长度等 metadata 和
            # 分阶段性能数据；仿真控制不依赖它们，所以这里用下划线忽略。
            actions, _, _ = runtime.predict(
                task=task,
                # image 是工作台全局视角，image2 是机器人手腕视角。
                image=_camera_image(observation, "image"),
                image2=_camera_image(observation, "image2"),
                # state 提供仅靠图像难以精确获知的末端姿态和夹爪开合程度。
                state=_policy_state(observation),
                # 每次调用使用不同但可复现的扩散/流匹配初始噪声。
                seed=inference_seed,
                initial_actions=initial_actions,
                t_start=t_start,
                inference_steps=inference_steps,
            )
            inference_times.append((time.perf_counter() - inference_start) * 1000)
            policy_calls += 1
            if args.warm_start:
                if runtime.last_normalized_actions is None:
                    raise RuntimeError(
                        "runtime did not publish normalized actions for warm-start"
                    )
                action_cache.update(runtime.last_normalized_actions)

            # 5. 内层循环逐个执行 chunk 的前 action_steps 个动作。
            # 单个 LIBERO action 为 7 维：末端位置增量(3)、旋转增量(3)、夹爪命令(1)。
            executed_last = 0
            for action in actions[:action_steps]:
                if step >= max_steps:
                    break
                observation, _, terminated, truncated, info = environment.step(
                    np.asarray(action, dtype=np.float32)
                )
                step += 1
                executed_last += 1
                # success 是 LIBERO 根据场景状态计算的任务完成标志，不是模型置信度。
                success = bool(info.get("is_success", False))
                episode_done = bool(terminated or truncated)
                frames.append(_video_frame(observation, step, success))
                # terminated 表示任务/环境自然结束；truncated 表示被外部步数上限截断。
                if episode_done or success:
                    break
            print(
                f"Policy call {policy_calls}: step={step}/{max_steps}, "
                f"success={success}, inference={inference_times[-1]:.3f} ms"
            )
    finally:
        # 即使推理或视频处理抛出异常，也必须释放 MuJoCo/OpenGL 资源。
        environment.close()

    # 6. episode 完成后编码视频并生成便于自动化读取的结果摘要。
    _write_video(video_path, frames, args.video_fps)
    average_inference_ms = float(np.mean(inference_times)) if inference_times else 0.0
    result = {
        "success": success,
        "steps": step,
        "policy_calls": policy_calls,
        "warm_start": args.warm_start,
        "warm_start_calls": warm_start_calls,
        "warm_start_alpha": args.warm_start_alpha if args.warm_start else None,
        "warm_start_t_start": (
            1.0 - args.warm_start_alpha if args.warm_start else None
        ),
        "warm_start_refine_steps": (
            args.warm_start_refine_steps if args.warm_start else None
        ),
        "average_inference_ms": average_inference_ms,
        "video": str(video_path.expanduser().resolve()),
    }
    print(f"Success          : {success}")
    print(f"Simulation steps : {step}")
    print(f"Policy calls     : {policy_calls}")
    if args.warm_start:
        print(f"Warm-start calls : {warm_start_calls}")
    print(f"Average inference: {average_inference_ms:.3f} ms")
    print(f"Video            : {result['video']}")
    return result


def main(argv=None) -> None:
    run_simulation(parse_args(argv))


if __name__ == "__main__":
    main()
