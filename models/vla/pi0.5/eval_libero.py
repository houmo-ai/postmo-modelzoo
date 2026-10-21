#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: eval_libero.py
# Description: Paired full-flow, warm-start and RTC evaluation on LIBERO suites.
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

"""Evaluate full-flow, warm-start and RTC with paired LIBERO episodes.

Every case is identified by suite, task and initial-state index. All modes use
the same case and seed. Results are appended after every mode run so a long
evaluation can resume without repeating completed episodes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import numpy as np

from libero_utils import (
    ActionCache,
    camera_image,
    create_environment,
    load_benchmark,
    policy_state,
)
from pi05_common import MODEL_ROOT, resolve_model_dir
from pi05_runtime import PI05Runtime
from rtc_rollout import run_rtc_rollout, validate_rtc_config

LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
)
MODES = ("full", "warm", "rtc")
REPORT_SCHEMA_VERSION = 4
LIBERO_INITIAL_STATES_PER_TASK = 50
TASK_SEED_STRIDE = 1_000
SUITE_SEED_STRIDE = 1_000_000


def _format_duration(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "--:--:--"
    total_seconds = max(int(seconds), 0)
    days, remainder = divmod(total_seconds, 24 * 60 * 60)
    hours, remainder = divmod(remainder, 60 * 60)
    minutes, seconds = divmod(remainder, 60)
    value = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{days}d {value}" if days else value


class EvaluationProgress:
    """Render dependency-free progress, elapsed time and ETA."""

    def __init__(self, total: int, completed: int = 0, width: int = 30) -> None:
        self.total = total
        self.completed = completed
        self.initial_completed = completed
        self.width = width
        self.started = time.perf_counter()
        self.interactive = sys.stdout.isatty()
        self._last_length = 0

    def _line(self, detail: str) -> str:
        ratio = self.completed / self.total if self.total else 1.0
        filled = min(int(ratio * self.width), self.width)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.perf_counter() - self.started
        session_completed = self.completed - self.initial_completed
        eta = None
        if session_completed > 0:
            eta = elapsed / session_completed * (self.total - self.completed)
        return (
            f"Progress [{bar}] {self.completed}/{self.total} "
            f"({ratio * 100:6.2f}%) elapsed={_format_duration(elapsed)} "
            f"ETA={_format_duration(eta)} {detail}"
        )

    def show(self, detail: str) -> None:
        line = self._line(detail)
        if self.interactive:
            padding = " " * max(self._last_length - len(line), 0)
            print(f"\r{line}{padding}", end="", flush=True)
            self._last_length = len(line)
        else:
            print(line, flush=True)

    def advance(self, detail: str) -> None:
        self.completed += 1
        self.show(detail)

    def close(self) -> None:
        if self.interactive:
            print()


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired PI0.5 full-flow, warm-start and RTC LIBERO evaluation."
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
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=("all", *LIBERO_SUITES),
        default=["all"],
        help="suite list; 'all' evaluates all five registered suites",
    )
    parser.add_argument(
        "--task-ids",
        type=int,
        nargs="+",
        default=None,
        help="optional task IDs applied to every selected suite",
    )
    parser.add_argument(
        "--episodes-per-task",
        type=int,
        default=1,
        help="number of initial states per task (default: 1; use 50 for a full run)",
    )
    parser.add_argument(
        "--episode-start",
        type=int,
        default=0,
        help="first initial-state index (default: 0)",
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
        help="actions executed per policy call; checkpoint default when omitted",
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="evaluation modes to run (default: full warm rtc)",
    )
    parser.add_argument("--warm-start-alpha", type=float, default=0.5)
    parser.add_argument("--warm-start-refine-steps", type=int, default=1)
    parser.add_argument(
        "--rtc-execution-horizon",
        type=int,
        default=10,
        help="action steps between RTC inference starts (default: 10)",
    )
    parser.add_argument(
        "--rtc-inference-delay",
        type=int,
        default=4,
        help="initial RTC inference-delay estimate in action steps (default: 4)",
    )
    parser.add_argument(
        "--rtc-max-guidance-weight",
        type=float,
        default=10.0,
        help="upper bound of RTC correction strength (default: 10)",
    )
    parser.add_argument(
        "--mode-order",
        choices=("alternating", "full-first", "warm-first", "rtc-first"),
        default="alternating",
        help="paired execution order; alternating reduces order bias",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MODEL_ROOT / "output" / "libero_evaluation",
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
    )
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--resume",
        action="store_true",
        help="skip completed suite/task/episode/mode records",
    )
    output_mode.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing evaluation in output-dir",
    )
    args = parser.parse_args(argv)

    if args.device < 0 or args.seed < 0 or args.episode_start < 0:
        parser.error("--device, --seed and --episode-start must be non-negative")
    if args.episodes_per_task < 1:
        parser.error("--episodes-per-task must be positive")
    if args.episode_start + args.episodes_per_task > LIBERO_INITIAL_STATES_PER_TASK:
        parser.error(
            "episode range exceeds the 50 LIBERO initial states available per task"
        )
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.action_steps is not None and args.action_steps < 1:
        parser.error("--action-steps must be positive")
    if not 0.0 <= args.warm_start_alpha < 1.0:
        parser.error("--warm-start-alpha must be in [0, 1)")
    if args.warm_start_refine_steps < 1:
        parser.error("--warm-start-refine-steps must be positive")
    if args.rtc_execution_horizon < 1:
        parser.error("--rtc-execution-horizon must be positive")
    if args.rtc_inference_delay < 0:
        parser.error("--rtc-inference-delay must be non-negative")
    if args.rtc_inference_delay > args.rtc_execution_horizon:
        parser.error("--rtc-inference-delay must not exceed --rtc-execution-horizon")
    if args.rtc_max_guidance_weight <= 0:
        parser.error("--rtc-max-guidance-weight must be positive")
    if len(set(args.mode)) != len(args.mode):
        parser.error("--mode must not contain duplicates")
    if args.task_ids is not None and any(task_id < 0 for task_id in args.task_ids):
        parser.error("--task-ids must be non-negative")
    if len(set(args.suites)) != len(args.suites):
        parser.error("--suites must not contain duplicates")
    if args.task_ids is not None and len(set(args.task_ids)) != len(args.task_ids):
        parser.error("--task-ids must not contain duplicates")
    if "all" in args.suites and len(args.suites) != 1:
        parser.error("--suites all cannot be combined with explicit suite names")

    args.model = resolve_model_dir(args.model, args.config)
    if args.libero_assets is None:
        args.libero_assets = args.model / "libero_assets"
    return args


def _stats(values: Iterable[float]) -> dict[str, float | int]:
    samples = np.asarray(list(values), dtype=np.float64)
    if samples.size == 0:
        return {
            "count": 0,
            "total": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    result = {
        "count": int(samples.size),
        "total": round(float(samples.sum()), 3),
        "mean": round(float(samples.mean()), 3),
        "median": round(float(np.median(samples)), 3),
        "p95": round(float(np.percentile(samples, 95)), 3),
        "min": round(float(samples.min()), 3),
        "max": round(float(samples.max()), 3),
    }
    return result


def _mean(values: Iterable[float]) -> float:
    samples = list(values)
    return round(float(statistics.fmean(samples)), 3) if samples else 0.0


def _expanded_suites(args: argparse.Namespace) -> list[str]:
    return list(LIBERO_SUITES if args.suites == ["all"] else args.suites)


def _evaluation_cases(args: argparse.Namespace) -> list[dict[str, int | str]]:
    benchmark = load_benchmark(args.libero_assets, args.mujoco_gl)
    cases: list[dict[str, int | str]] = []
    for suite_name in _expanded_suites(args):
        suite_index = LIBERO_SUITES.index(suite_name)
        suite_class = benchmark.get_benchmark_dict().get(suite_name)
        if suite_class is None:
            raise ValueError(f"unknown LIBERO suite: {suite_name}")
        task_count = int(suite_class().get_num_tasks())
        task_ids = args.task_ids if args.task_ids is not None else range(task_count)
        for task_id in task_ids:
            if task_id >= task_count:
                raise ValueError(
                    f"task ID {task_id} is outside {suite_name} range "
                    f"[0, {task_count - 1}]"
                )
            for offset in range(args.episodes_per_task):
                episode_index = args.episode_start + offset
                seed = (
                    args.seed
                    + suite_index * SUITE_SEED_STRIDE
                    + task_id * TASK_SEED_STRIDE
                    + episode_index
                )
                cases.append(
                    {
                        "suite": suite_name,
                        "task_id": int(task_id),
                        "episode_index": episode_index,
                        "seed": seed,
                    }
                )
    return cases


def _mode_order(args: argparse.Namespace, case_index: int) -> tuple[str, ...]:
    modes = tuple(args.mode)
    if args.mode_order == "alternating":
        offset = case_index % len(modes)
        return modes[offset:] + modes[:offset]
    first = args.mode_order.removesuffix("-first")
    if first not in modes:
        return modes
    return (first, *(mode for mode in modes if mode != first))


def _hmm_metrics(summary: Mapping[str, Mapping]) -> tuple[dict, dict]:
    components = {}
    phase_totals = {"input": 0.0, "inference": 0.0, "output": 0.0}
    for component, values in summary.items():
        component_metrics = {"calls": int(values["calls"])}
        for phase in phase_totals:
            elapsed = float(values[phase]["total_ms"])
            component_metrics[f"{phase}_ms"] = elapsed
            phase_totals[phase] += elapsed
        component_metrics["total_ms"] = sum(
            component_metrics[f"{phase}_ms"] for phase in phase_totals
        )
        components[component] = component_metrics
    totals = {
        "hmm_input_ms": round(phase_totals["input"], 3),
        "hmm_inference_ms": round(phase_totals["inference"], 3),
        "hmm_output_ms": round(phase_totals["output"], 3),
        "hmm_io_ms": round(phase_totals["input"] + phase_totals["output"], 3),
        "hmm_total_ms": round(sum(phase_totals.values()), 3),
    }
    return totals, components


def _call_metrics(
    performance: Mapping[str, float],
    wall_ms: float,
    observation_prepare_ms: float,
    hmm_summary: Mapping[str, Mapping],
    denoise_steps: int,
) -> dict:
    hmm_totals, components = _hmm_metrics(hmm_summary)
    measured_stages = sum(
        float(performance[name])
        for name in (
            "preprocess_ms",
            "visual_ms",
            "gemma_prefill_ms",
            "denoise_ms",
            "postprocess_ms",
        )
    )
    return {
        "denoise_steps": denoise_steps,
        "observation_prepare_ms": round(observation_prepare_ms, 3),
        "policy_e2e_ms": round(wall_ms, 3),
        "runtime_inference_ms": round(float(performance["inference_ms"]), 3),
        "runtime_overhead_ms": round(
            max(float(performance["inference_ms"]) - measured_stages, 0.0), 3
        ),
        "preprocess_ms": round(float(performance["preprocess_ms"]), 3),
        "visual_ms": round(float(performance["visual_ms"]), 3),
        "gemma_prefill_ms": round(float(performance["gemma_prefill_ms"]), 3),
        "denoise_ms": round(float(performance["denoise_ms"]), 3),
        "postprocess_ms": round(float(performance["postprocess_ms"]), 3),
        **hmm_totals,
        "hmm_components": components,
    }


def _episode_metric_summary(calls: list[dict]) -> dict:
    keys = (
        "observation_prepare_ms",
        "policy_e2e_ms",
        "runtime_inference_ms",
        "runtime_overhead_ms",
        "preprocess_ms",
        "visual_ms",
        "gemma_prefill_ms",
        "denoise_ms",
        "postprocess_ms",
        "hmm_input_ms",
        "hmm_inference_ms",
        "hmm_output_ms",
        "hmm_io_ms",
        "hmm_total_ms",
    )
    return {key: _stats(call[key] for call in calls) for key in keys}


def _run_rtc_episode(
    runtime: PI05Runtime,
    args: argparse.Namespace,
    case: Mapping[str, int | str],
) -> dict:
    environment_args = argparse.Namespace(
        suite=case["suite"],
        task_id=case["task_id"],
        episode_index=case["episode_index"],
        max_steps=args.max_steps,
        mujoco_gl=args.mujoco_gl,
        libero_assets=args.libero_assets,
    )
    environment = create_environment(environment_args)
    rollout_started = time.perf_counter()
    try:
        observation, _ = environment.reset(seed=int(case["seed"]))
        task_description = environment.task_description
        max_steps = args.max_steps or int(environment._max_episode_steps)
        result = run_rtc_rollout(
            runtime=runtime,
            environment=environment,
            observation=observation,
            task=task_description,
            max_steps=max_steps,
            seed=int(case["seed"]),
            execution_horizon=args.rtc_execution_horizon,
            inference_delay=args.rtc_inference_delay,
            max_guidance_weight=args.rtc_max_guidance_weight,
        )
        rollout_wall_ms = (time.perf_counter() - rollout_started) * 1000
    finally:
        environment.close()

    calls = []
    for call in result["calls"]:
        metrics = _call_metrics(
            call["performance"],
            call["wall_ms"],
            call["observation_prepare_ms"],
            call["hmm_summary"],
            runtime.num_inference_steps,
        )
        metrics.update(
            {
                "request_step": call["request_step"],
                "estimated_delay": call["estimated_delay"],
                "real_delay": call["real_delay"],
                "merged": call["merged"],
                "stale": call["stale"],
            }
        )
        calls.append(metrics)

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "suite": case["suite"],
        "task_id": case["task_id"],
        "task_description": task_description,
        "episode_index": case["episode_index"],
        "seed": case["seed"],
        "mode": "rtc",
        "success": result["success"],
        "simulation_steps": result["simulation_steps"],
        "policy_calls": len(calls),
        "denoise_steps": len(calls) * runtime.num_inference_steps,
        "warm_start_calls": 0,
        "action_steps": args.rtc_execution_horizon,
        "rollout_wall_ms": round(rollout_wall_ms, 3),
        "environment_step_ms": round(result["environment_step_ms"], 3),
        "metrics": _episode_metric_summary(calls),
        "rtc": {
            "requests": result["requests"],
            "merges": result["merges"],
            "stale": result["stale"],
            "overruns": result["overruns"],
            "stall_polls": result["stall_polls"],
            "stall_wall_ms": round(result["stall_wall_ms"], 3),
            "estimated_delay": _stats(result["estimated_delays"]),
            "real_delay": _stats(result["real_delays"]),
            "delay_error": _stats(result["delay_errors"]),
        },
        "calls": calls,
    }


def _run_episode(
    runtime: PI05Runtime,
    args: argparse.Namespace,
    case: Mapping[str, int | str],
    mode: str,
) -> dict:
    if mode == "rtc":
        return _run_rtc_episode(runtime, args, case)

    environment_args = argparse.Namespace(
        suite=case["suite"],
        task_id=case["task_id"],
        episode_index=case["episode_index"],
        max_steps=args.max_steps,
        mujoco_gl=args.mujoco_gl,
        libero_assets=args.libero_assets,
    )
    environment = create_environment(environment_args)
    cache = ActionCache(runtime.horizon, runtime.max_action_dim)
    action_steps = args.action_steps or int(
        runtime.policy_config.get("n_action_steps", runtime.horizon)
    )
    if action_steps > runtime.horizon:
        environment.close()
        raise ValueError(
            f"action steps {action_steps} exceed HMM horizon {runtime.horizon}"
        )

    calls: list[dict] = []
    success = False
    episode_done = False
    simulation_steps = 0
    executed_last = 0
    warm_start_calls = 0
    environment_step_ms = 0.0
    rollout_started = time.perf_counter()
    rollout_wall_ms = 0.0
    try:
        observation, _ = environment.reset(seed=int(case["seed"]))
        task_description = environment.task_description
        max_steps = args.max_steps or int(environment._max_episode_steps)

        while simulation_steps < max_steps and not success and not episode_done:
            policy_index = len(calls)
            inference_seed = int(case["seed"]) + policy_index
            initial_actions = None
            t_start = 1.0
            inference_steps = runtime.num_inference_steps
            if mode == "warm":
                noise = np.random.default_rng(inference_seed).standard_normal(
                    (1, runtime.horizon, runtime.max_action_dim), dtype=np.float32
                )
                initial_actions, t_start, used_cache = cache.initial_actions(
                    noise,
                    alpha=args.warm_start_alpha,
                    executed_steps=executed_last,
                )
                if used_cache:
                    inference_steps = args.warm_start_refine_steps
                    warm_start_calls += 1

            observation_started = time.perf_counter()
            image = camera_image(observation, "image")
            image2 = camera_image(observation, "image2")
            state = policy_state(observation)
            observation_prepare_ms = (time.perf_counter() - observation_started) * 1000

            runtime.hmm_performance.reset()
            policy_started = time.perf_counter()
            actions, _, performance = runtime.predict(
                task=task_description,
                image=image,
                image2=image2,
                state=state,
                seed=inference_seed,
                initial_actions=initial_actions,
                t_start=t_start,
                inference_steps=inference_steps,
            )
            policy_wall_ms = (time.perf_counter() - policy_started) * 1000
            calls.append(
                _call_metrics(
                    performance,
                    policy_wall_ms,
                    observation_prepare_ms,
                    runtime.hmm_performance.summary(),
                    inference_steps,
                )
            )

            if mode == "warm":
                if runtime.last_normalized_actions is None:
                    raise RuntimeError(
                        "runtime did not publish normalized actions for warm-start"
                    )
                cache.update(runtime.last_normalized_actions)

            executed_last = 0
            for action in actions[:action_steps]:
                if simulation_steps >= max_steps:
                    break
                step_started = time.perf_counter()
                observation, _, terminated, truncated, info = environment.step(
                    np.asarray(action, dtype=np.float32)
                )
                environment_step_ms += (time.perf_counter() - step_started) * 1000
                simulation_steps += 1
                executed_last += 1
                success = bool(info.get("is_success", False))
                episode_done = bool(terminated or truncated)
                if success or episode_done:
                    break
        rollout_wall_ms = (time.perf_counter() - rollout_started) * 1000
    finally:
        environment.close()

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "suite": case["suite"],
        "task_id": case["task_id"],
        "task_description": task_description,
        "episode_index": case["episode_index"],
        "seed": case["seed"],
        "mode": mode,
        "success": success,
        "simulation_steps": simulation_steps,
        "policy_calls": len(calls),
        "denoise_steps": sum(int(call["denoise_steps"]) for call in calls),
        "warm_start_calls": warm_start_calls,
        "action_steps": action_steps,
        "rollout_wall_ms": round(rollout_wall_ms, 3),
        "environment_step_ms": round(environment_step_ms, 3),
        "metrics": _episode_metric_summary(calls),
        "calls": calls,
    }


def _record_key(row: Mapping) -> tuple[str, int, int, str]:
    return (
        str(row["suite"]),
        int(row["task_id"]),
        int(row["episode_index"]),
        str(row["mode"]),
    )


def _pending_runs(
    args: argparse.Namespace,
    cases: list[dict[str, int | str]],
    completed: set[tuple[str, int, int, str]],
) -> Iterator[tuple[dict[str, int | str], str, tuple[str, int, int, str]]]:
    """Yield incomplete mode runs in the configured paired execution order."""
    for case_index, case in enumerate(cases):
        for mode in _mode_order(args, case_index):
            key = (
                str(case["suite"]),
                int(case["task_id"]),
                int(case["episode_index"]),
                mode,
            )
            if key not in completed:
                yield case, mode, key


def _load_rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise RuntimeError(f"invalid JSONL at {path}:{line_number}") from error
    return rows


def _config_snapshot(args: argparse.Namespace, cases: list[dict]) -> dict:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "model": str(args.model.expanduser().resolve()),
        "device": args.device,
        "suites": _expanded_suites(args),
        "task_ids": args.task_ids,
        "episodes_per_task": args.episodes_per_task,
        "episode_start": args.episode_start,
        "case_count": len(cases),
        "modes": list(args.mode),
        "mode_runs": len(cases) * len(args.mode),
        "max_steps": args.max_steps,
        "action_steps": args.action_steps,
        "seed": args.seed,
        "warm_start_alpha": args.warm_start_alpha,
        "warm_start_t_start": 1.0 - args.warm_start_alpha,
        "warm_start_refine_steps": args.warm_start_refine_steps,
        "rtc_execution_horizon": args.rtc_execution_horizon,
        "rtc_inference_delay": args.rtc_inference_delay,
        "rtc_max_guidance_weight": args.rtc_max_guidance_weight,
        "rtc_guidance": "identity-vjp",
        "mode_order": args.mode_order,
        "libero_assets": str(args.libero_assets.expanduser().resolve()),
        "mujoco_gl": args.mujoco_gl,
    }


def _prepare_output(args: argparse.Namespace, config: dict) -> tuple[Path, list[dict]]:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "config.json"
    rows_path = output_dir / "results.jsonl"

    if rows_path.exists() and not args.resume and not args.overwrite:
        raise FileExistsError(
            f"evaluation already exists at {rows_path}; use --resume or --overwrite"
        )
    if args.resume and config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError(
                f"resume configuration differs from {config_path}; "
                "use a new --output-dir"
            )
    if args.overwrite:
        rows_path.write_text("", encoding="utf-8")

    config_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    rows = _load_rows(rows_path) if args.resume else []
    keys = [_record_key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError(f"duplicate evaluation records in {rows_path}")
    return rows_path, rows


def _aggregate(rows: list[dict]) -> dict:
    calls = [call for row in rows for call in row["calls"]]
    successful_steps = [
        float(row["simulation_steps"]) for row in rows if row["success"]
    ]
    metric_keys = (
        "observation_prepare_ms",
        "policy_e2e_ms",
        "runtime_inference_ms",
        "runtime_overhead_ms",
        "preprocess_ms",
        "visual_ms",
        "gemma_prefill_ms",
        "denoise_ms",
        "postprocess_ms",
        "hmm_input_ms",
        "hmm_inference_ms",
        "hmm_output_ms",
        "hmm_io_ms",
        "hmm_total_ms",
    )
    result = {
        "episodes": len(rows),
        "successes": sum(bool(row["success"]) for row in rows),
        "success_rate": round(
            sum(bool(row["success"]) for row in rows) / len(rows) if rows else 0.0,
            6,
        ),
        "simulation_steps": _stats(row["simulation_steps"] for row in rows),
        "successful_simulation_steps": _stats(successful_steps),
        "policy_calls": _stats(row["policy_calls"] for row in rows),
        "denoise_steps": _stats(row["denoise_steps"] for row in rows),
        "rollout_wall_ms": _stats(row["rollout_wall_ms"] for row in rows),
        "environment_step_ms": _stats(row["environment_step_ms"] for row in rows),
        "policy_call_metrics": {
            key: _stats(call[key] for call in calls) for key in metric_keys
        },
    }
    result["episode_metric_totals"] = {
        key: _stats(sum(call[key] for call in row["calls"]) for row in rows)
        for key in metric_keys
    }
    rtc_rows = [row for row in rows if row["mode"] == "rtc"]
    rtc_calls = [
        call for row in rtc_rows for call in row["calls"] if call["request_step"] > 0
    ]
    if rtc_rows:
        result["rtc"] = {
            "requests": _stats(row["rtc"]["requests"] for row in rtc_rows),
            "merges": _stats(row["rtc"]["merges"] for row in rtc_rows),
            "stale_total": sum(row["rtc"]["stale"] for row in rtc_rows),
            "overrun_total": sum(row["rtc"]["overruns"] for row in rtc_rows),
            "episodes_with_overrun": sum(
                row["rtc"]["overruns"] > 0 for row in rtc_rows
            ),
            "stall_wall_ms": _stats(row["rtc"]["stall_wall_ms"] for row in rtc_rows),
            "estimated_delay": _stats(call["estimated_delay"] for call in rtc_calls),
            "real_delay": _stats(call["real_delay"] for call in rtc_calls),
            "delay_error": _stats(
                call["real_delay"] - call["estimated_delay"] for call in rtc_calls
            ),
        }
    return result


def _component_summary(rows: list[dict]) -> dict:
    totals: dict[str, dict[str, float | int]] = {}
    for row in rows:
        for call in row["calls"]:
            for component, values in call["hmm_components"].items():
                target = totals.setdefault(
                    component,
                    {
                        "calls": 0,
                        "input_ms": 0.0,
                        "inference_ms": 0.0,
                        "output_ms": 0.0,
                        "total_ms": 0.0,
                    },
                )
                for key in target:
                    target[key] += values[key]
    for values in totals.values():
        calls = int(values["calls"])
        values["average_input_ms"] = round(float(values["input_ms"]) / calls, 3)
        values["average_inference_ms"] = round(float(values["inference_ms"]) / calls, 3)
        values["average_output_ms"] = round(float(values["output_ms"]) / calls, 3)
        values["average_total_ms"] = round(float(values["total_ms"]) / calls, 3)
        for key in ("input_ms", "inference_ms", "output_ms", "total_ms"):
            values[key] = round(float(values[key]), 3)
    return totals


def _mode_comparison(pairs: list[dict], candidate: str) -> dict:
    both_success = [
        pair for pair in pairs if pair["full"]["success"] and pair[candidate]["success"]
    ]
    full_successes = sum(pair["full"]["success"] for pair in pairs)
    candidate_successes = sum(pair[candidate]["success"] for pair in pairs)
    full_rate = full_successes / len(pairs) if pairs else 0.0
    candidate_rate = candidate_successes / len(pairs) if pairs else 0.0
    full_e2e = [
        call["policy_e2e_ms"] for pair in pairs for call in pair["full"]["calls"]
    ]
    candidate_e2e = [
        call["policy_e2e_ms"] for pair in pairs for call in pair[candidate]["calls"]
    ]
    full_policy_episode_ms = [
        sum(call["policy_e2e_ms"] for call in pair["full"]["calls"]) for pair in pairs
    ]
    candidate_policy_episode_ms = [
        sum(call["policy_e2e_ms"] for call in pair[candidate]["calls"])
        for pair in pairs
    ]
    full_only = sum(
        pair["full"]["success"] and not pair[candidate]["success"] for pair in pairs
    )
    candidate_only = sum(
        pair[candidate]["success"] and not pair["full"]["success"] for pair in pairs
    )
    candidate_policy_mean = _mean(candidate_policy_episode_ms)
    candidate_e2e_mean = _mean(candidate_e2e)
    candidate_rollout_mean = _mean(
        float(pair[candidate]["rollout_wall_ms"]) for pair in pairs
    )
    return {
        "pairs": len(pairs),
        "full_success_rate": round(full_rate, 6),
        "candidate_success_rate": round(candidate_rate, 6),
        "success_rate_delta_candidate_minus_full": round(candidate_rate - full_rate, 6),
        "success_rate_drop_full_minus_candidate": round(full_rate - candidate_rate, 6),
        "same_outcome_count": sum(
            pair["full"]["success"] == pair[candidate]["success"] for pair in pairs
        ),
        "both_success_count": len(both_success),
        "full_only_success_count": full_only,
        "candidate_only_success_count": candidate_only,
        "neither_success_count": len(pairs)
        - len(both_success)
        - full_only
        - candidate_only,
        "step_delta_candidate_minus_full": _stats(
            pair[candidate]["simulation_steps"] - pair["full"]["simulation_steps"]
            for pair in pairs
        ),
        "successful_step_delta_candidate_minus_full": _stats(
            pair[candidate]["simulation_steps"] - pair["full"]["simulation_steps"]
            for pair in both_success
        ),
        "policy_call_e2e_speedup": (
            round(_mean(full_e2e) / candidate_e2e_mean, 4)
            if candidate_e2e_mean > 0
            else 0.0
        ),
        "policy_compute_per_episode_speedup": (
            round(_mean(full_policy_episode_ms) / candidate_policy_mean, 4)
            if candidate_policy_mean > 0
            else 0.0
        ),
        "rollout_wall_speedup": (
            round(
                _mean(float(pair["full"]["rollout_wall_ms"]) for pair in pairs)
                / candidate_rollout_mean,
                4,
            )
            if candidate_rollout_mean > 0
            else 0.0
        ),
    }


def _paired_summary(rows: list[dict], modes: tuple[str, ...]) -> dict:
    grouped: dict[tuple[str, int, int], dict[str, dict]] = {}
    for row in rows:
        key = (row["suite"], row["task_id"], row["episode_index"])
        grouped.setdefault(key, {})[row["mode"]] = row
    result = {
        "complete_mode_sets": sum(
            set(values) == set(modes) for values in grouped.values()
        )
    }
    for candidate in ("warm", "rtc"):
        if "full" not in modes or candidate not in modes:
            continue
        result[f"{candidate}_vs_full"] = _mode_comparison(
            [
                values
                for values in grouped.values()
                if {"full", candidate} <= set(values)
            ],
            candidate,
        )
    return result


def _build_summary(config: dict, rows: list[dict], model_load_ms: float) -> dict:
    modes = tuple(config["modes"])
    by_mode = {
        mode: _aggregate([row for row in rows if row["mode"] == mode]) for mode in modes
    }
    by_suite = {}
    for suite in config["suites"]:
        suite_rows = [row for row in rows if row["suite"] == suite]
        by_suite[suite] = {
            **{
                mode: _aggregate([row for row in suite_rows if row["mode"] == mode])
                for mode in modes
            },
            "paired": _paired_summary(suite_rows, modes),
        }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "model_load_ms": round(model_load_ms, 3),
        "completed_mode_runs": len(rows),
        "expected_mode_runs": config["mode_runs"],
        "complete": len(rows) == config["mode_runs"],
        "overall": {
            **by_mode,
            "paired": _paired_summary(rows, modes),
            "hmm_components": {
                mode: _component_summary([row for row in rows if row["mode"] == mode])
                for mode in modes
            },
        },
        "by_suite": by_suite,
    }


def _write_episode_csv(path: Path, rows: list[dict]) -> None:
    fields = (
        "suite",
        "task_id",
        "episode_index",
        "seed",
        "mode",
        "success",
        "simulation_steps",
        "policy_calls",
        "denoise_steps",
        "warm_start_calls",
        "rollout_wall_ms",
        "environment_step_ms",
        "policy_e2e_mean_ms",
        "policy_e2e_p95_ms",
        "observation_prepare_mean_ms",
        "visual_mean_ms",
        "gemma_prefill_mean_ms",
        "denoise_mean_ms",
        "hmm_inference_mean_ms",
        "hmm_io_mean_ms",
        "preprocess_mean_ms",
        "postprocess_mean_ms",
        "rtc_requests",
        "rtc_merges",
        "rtc_stale",
        "rtc_overruns",
        "rtc_stall_wall_ms",
        "rtc_real_delay_mean",
        "rtc_real_delay_p95",
        "rtc_delay_error_mean",
    )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            metrics = row["metrics"]
            writer.writerow(
                {
                    **{key: row[key] for key in fields[:12]},
                    "policy_e2e_mean_ms": metrics["policy_e2e_ms"]["mean"],
                    "policy_e2e_p95_ms": metrics["policy_e2e_ms"]["p95"],
                    "observation_prepare_mean_ms": metrics["observation_prepare_ms"][
                        "mean"
                    ],
                    "visual_mean_ms": metrics["visual_ms"]["mean"],
                    "gemma_prefill_mean_ms": metrics["gemma_prefill_ms"]["mean"],
                    "denoise_mean_ms": metrics["denoise_ms"]["mean"],
                    "hmm_inference_mean_ms": metrics["hmm_inference_ms"]["mean"],
                    "hmm_io_mean_ms": metrics["hmm_io_ms"]["mean"],
                    "preprocess_mean_ms": metrics["preprocess_ms"]["mean"],
                    "postprocess_mean_ms": metrics["postprocess_ms"]["mean"],
                    "rtc_requests": row.get("rtc", {}).get("requests", ""),
                    "rtc_merges": row.get("rtc", {}).get("merges", ""),
                    "rtc_stale": row.get("rtc", {}).get("stale", ""),
                    "rtc_overruns": row.get("rtc", {}).get("overruns", ""),
                    "rtc_stall_wall_ms": row.get("rtc", {}).get("stall_wall_ms", ""),
                    "rtc_real_delay_mean": row.get("rtc", {})
                    .get("real_delay", {})
                    .get("mean", ""),
                    "rtc_real_delay_p95": row.get("rtc", {})
                    .get("real_delay", {})
                    .get("p95", ""),
                    "rtc_delay_error_mean": row.get("rtc", {})
                    .get("delay_error", {})
                    .get("mean", ""),
                }
            )


def _write_paired_csv(
    path: Path,
    rows: list[dict],
    modes: tuple[str, ...],
) -> None:
    grouped: dict[tuple[str, int, int], dict[str, dict]] = {}
    for row in rows:
        key = (row["suite"], row["task_id"], row["episode_index"])
        grouped.setdefault(key, {})[row["mode"]] = row
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        fields = ["suite", "task_id", "episode_index"]
        for mode in modes:
            fields.extend(
                (
                    f"{mode}_success",
                    f"{mode}_steps",
                    f"{mode}_policy_e2e_mean_ms",
                )
            )
        for mode in modes:
            if mode != "full" and "full" in modes:
                fields.extend((f"{mode}_step_delta", f"{mode}_speedup"))
        if "rtc" in modes:
            fields.extend(("rtc_real_delay_mean", "rtc_overruns"))
        writer.writerow(fields)
        for key, pair in sorted(grouped.items()):
            if not set(modes) <= set(pair):
                continue
            values = [*key]
            mode_ms = {}
            for mode in modes:
                row = pair[mode]
                mode_ms[mode] = float(row["metrics"]["policy_e2e_ms"]["mean"])
                values.extend(
                    (
                        int(row["success"]),
                        row["simulation_steps"],
                        mode_ms[mode],
                    )
                )
            for mode in modes:
                if mode == "full" or "full" not in modes:
                    continue
                values.extend(
                    (
                        pair[mode]["simulation_steps"]
                        - pair["full"]["simulation_steps"],
                        (
                            round(mode_ms["full"] / mode_ms[mode], 4)
                            if mode_ms[mode] > 0
                            else 0.0
                        ),
                    )
                )
            if "rtc" in modes:
                values.extend(
                    (
                        pair["rtc"]["rtc"]["real_delay"]["mean"],
                        pair["rtc"]["rtc"]["overruns"],
                    )
                )
            writer.writerow(values)


def _markdown_table(headers: tuple[str, ...], rows: list[tuple]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ]


def _write_markdown(path: Path, config: dict, summary: dict) -> None:
    modes = tuple(config["modes"])
    lines = [
        "# PI0.5 LIBERO Evaluation",
        "",
        f"- Completed: {summary['completed_mode_runs']}/{summary['expected_mode_runs']} mode runs",
        f"- Model load: {summary['model_load_ms']:.3f} ms",
        f"- Episodes per task: {config['episodes_per_task']}",
        f"- Action steps: {config['action_steps'] or 'checkpoint default'}",
        f"- Warm-start: alpha={config['warm_start_alpha']}, "
        f"t_start={config['warm_start_t_start']}, "
        f"refine_steps={config['warm_start_refine_steps']}",
    ]
    if "rtc" in modes:
        lines.append(
            f"- RTC: execution_horizon={config['rtc_execution_horizon']}, "
            f"initial_delay={config['rtc_inference_delay']}, "
            f"max_guidance_weight={config['rtc_max_guidance_weight']}, "
            f"guidance={config['rtc_guidance']}"
        )
    lines.extend(("", "## Overall", ""))
    overall_rows = []
    for mode in modes:
        values = summary["overall"][mode]
        call_metrics = values["policy_call_metrics"]
        overall_rows.append(
            (
                mode,
                values["episodes"],
                f"{values['success_rate'] * 100:.2f}%",
                f"{values['simulation_steps']['mean']:.2f}",
                f"{values['policy_calls']['mean']:.2f}",
                f"{values['denoise_steps']['mean']:.2f}",
                f"{values['rollout_wall_ms']['mean'] / 1000:.3f}",
                f"{call_metrics['policy_e2e_ms']['mean']:.3f}",
                f"{call_metrics['policy_e2e_ms']['p95']:.3f}",
                f"{call_metrics['hmm_inference_ms']['mean']:.3f}",
                f"{call_metrics['hmm_io_ms']['mean']:.3f}",
                f"{call_metrics['preprocess_ms']['mean']:.3f}",
                f"{call_metrics['postprocess_ms']['mean']:.3f}",
            )
        )
    lines.extend(
        _markdown_table(
            (
                "Mode",
                "Episodes",
                "Success",
                "Sim steps",
                "Policy calls",
                "Denoise steps",
                "Rollout avg s",
                "E2E avg ms",
                "E2E P95 ms",
                "HMM infer ms",
                "HMM IO ms",
                "Pre ms",
                "Post ms",
            ),
            overall_rows,
        )
    )
    lines.extend(("", "## Policy stage timing", ""))
    stage_rows = []
    for mode in modes:
        calls = summary["overall"][mode]["policy_call_metrics"]
        stage_rows.append(
            (
                mode,
                f"{calls['observation_prepare_ms']['mean']:.3f}",
                f"{calls['preprocess_ms']['mean']:.3f}",
                f"{calls['visual_ms']['mean']:.3f}",
                f"{calls['gemma_prefill_ms']['mean']:.3f}",
                f"{calls['denoise_ms']['mean']:.3f}",
                f"{calls['postprocess_ms']['mean']:.3f}",
                f"{calls['runtime_overhead_ms']['mean']:.3f}",
            )
        )
    lines.extend(
        _markdown_table(
            (
                "Mode",
                "Observation ms",
                "Pre ms",
                "Visual ms",
                "Prefill ms",
                "Denoise ms",
                "Post ms",
                "Overhead ms",
            ),
            stage_rows,
        )
    )
    paired = summary["overall"]["paired"]
    lines.extend(
        (
            "",
            "## Paired comparison",
            "",
            f"- Complete selected-mode sets: {paired['complete_mode_sets']}",
        )
    )
    for candidate, label in (("warm", "warm"), ("rtc", "RTC")):
        comparison = paired.get(f"{candidate}_vs_full")
        if comparison is None:
            continue
        lines.extend(
            (
                f"- Success-rate delta ({label} - full): "
                f"{comparison['success_rate_delta_candidate_minus_full'] * 100:.2f} pp",
                f"- Policy-call E2E speedup (full / {label}): "
                f"{comparison['policy_call_e2e_speedup']:.4f}x",
                f"- {label} outcome counts (both/full-only/{label}-only/neither): "
                f"{comparison['both_success_count']}/"
                f"{comparison['full_only_success_count']}/"
                f"{comparison['candidate_only_success_count']}/"
                f"{comparison['neither_success_count']}",
                f"- Mean simulation-step delta ({label} - full): "
                f"{comparison['step_delta_candidate_minus_full']['mean']:.3f}",
            )
        )
    lines.extend(("", "## By suite", ""))
    suite_rows = []
    for suite, values in summary["by_suite"].items():
        for mode in modes:
            mode_values = values[mode]
            calls = mode_values["policy_call_metrics"]
            suite_rows.append(
                (
                    suite,
                    mode,
                    mode_values["episodes"],
                    f"{mode_values['success_rate'] * 100:.2f}%",
                    f"{mode_values['simulation_steps']['mean']:.2f}",
                    f"{calls['policy_e2e_ms']['mean']:.3f}",
                    f"{calls['hmm_inference_ms']['mean']:.3f}",
                    f"{calls['hmm_io_ms']['mean']:.3f}",
                )
            )
    lines.extend(
        _markdown_table(
            (
                "Suite",
                "Mode",
                "Episodes",
                "Success",
                "Sim steps",
                "E2E avg ms",
                "HMM infer ms",
                "HMM IO ms",
            ),
            suite_rows,
        )
    )
    if "full" in modes and "rtc" in modes:
        lines.extend(("", "## RTC success drop by suite", ""))
        drop_rows = []
        for suite, values in summary["by_suite"].items():
            comparison = values["paired"]["rtc_vs_full"]
            drop_rows.append(
                (
                    suite,
                    comparison["pairs"],
                    f"{comparison['full_success_rate'] * 100:.2f}%",
                    f"{comparison['candidate_success_rate'] * 100:.2f}%",
                    f"{comparison['success_rate_drop_full_minus_candidate'] * 100:.2f}",
                    comparison["full_only_success_count"],
                    comparison["candidate_only_success_count"],
                )
            )
        lines.extend(
            _markdown_table(
                (
                    "Suite",
                    "Pairs",
                    "Full success",
                    "RTC success",
                    "Drop pp",
                    "Full only",
                    "RTC only",
                ),
                drop_rows,
            )
        )
    rtc_metrics = summary["overall"].get("rtc", {}).get("rtc")
    if rtc_metrics is not None:
        lines.extend(
            (
                "",
                "## RTC scheduling",
                "",
                f"- Real delay: mean={rtc_metrics['real_delay']['mean']:.3f}, "
                f"p95={rtc_metrics['real_delay']['p95']:.3f}, "
                f"max={rtc_metrics['real_delay']['max']:.3f} action steps",
                f"- Delay error (real - estimated): "
                f"mean={rtc_metrics['delay_error']['mean']:.3f}, "
                f"p95={rtc_metrics['delay_error']['p95']:.3f} action steps",
                f"- Timing overruns: {rtc_metrics['overrun_total']} across "
                f"{rtc_metrics['episodes_with_overrun']} episodes",
                f"- Stale chunks: {rtc_metrics['stale_total']}",
                f"- Stall wall time per episode: "
                f"mean={rtc_metrics['stall_wall_ms']['mean']:.3f} ms, "
                f"p95={rtc_metrics['stall_wall_ms']['p95']:.3f} ms",
            )
        )
    lines.extend(("", "## HMM components", ""))
    component_rows = []
    for mode in modes:
        for component, values in summary["overall"]["hmm_components"][mode].items():
            component_rows.append(
                (
                    mode,
                    component,
                    values["calls"],
                    f"{values['average_input_ms']:.3f}",
                    f"{values['average_inference_ms']:.3f}",
                    f"{values['average_output_ms']:.3f}",
                    f"{values['average_total_ms']:.3f}",
                )
            )
    lines.extend(
        _markdown_table(
            (
                "Mode",
                "Component",
                "Calls",
                "Input ms",
                "Infer ms",
                "Output ms",
                "Total ms",
            ),
            component_rows,
        )
    )
    lines.extend(
        (
            "",
            "## Metric boundaries",
            "",
            "- Policy E2E is the wall time of one `predict()` or `predict_rtc()` call.",
            "- HMM IO is `set_input` plus output read/copy time; HMM inference is `run + sync`.",
            "- Pre/post are host-side preprocessing and action denormalization.",
            "- Rollout wall time includes reset, policy calls and simulator steps, but excludes environment construction.",
            "- Simulation steps count actions consumed by LIBERO; denoise steps count model refinement iterations.",
            "- RTC delay is counted in actions executed while inference is in flight, not milliseconds.",
            "- RTC guidance is an identity-VJP approximation, not the exact paper VJP.",
            "",
        )
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_reports(
    output_dir: Path,
    config: dict,
    rows: list[dict],
    model_load_ms: float,
) -> dict:
    rows = sorted(
        rows,
        key=lambda row: (
            row["suite"],
            row["task_id"],
            row["episode_index"],
            row["mode"],
        ),
    )
    summary = _build_summary(config, rows, model_load_ms)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_episode_csv(output_dir / "episodes.csv", rows)
    _write_paired_csv(output_dir / "paired.csv", rows, tuple(config["modes"]))
    _write_markdown(output_dir / "report.md", config, summary)
    return summary


def run_evaluation(args: argparse.Namespace) -> dict:
    cases = _evaluation_cases(args)
    config = _config_snapshot(args, cases)
    rows_path, rows = _prepare_output(args, config)
    completed = {_record_key(row) for row in rows}

    model_load_started = time.perf_counter()
    runtime = PI05Runtime(args.model, args.device)
    if "rtc" in args.mode:
        validate_rtc_config(
            runtime, args.rtc_execution_horizon, args.rtc_inference_delay
        )
    model_load_ms = (time.perf_counter() - model_load_started) * 1000
    output_dir = rows_path.parent
    total_runs = len(cases) * len(args.mode)
    print(f"Evaluation cases : {len(cases)}")
    print(f"Mode runs        : {total_runs}")
    print(f"Already complete : {len(completed)}")
    print(f"Model load       : {model_load_ms:.3f} ms")
    progress = EvaluationProgress(total_runs, len(completed))
    progress.show("ready")

    try:
        with rows_path.open("a", encoding="utf-8") as stream:
            for case, mode, key in _pending_runs(args, cases, completed):
                progress.show(
                    f"running {case['suite']} task={case['task_id']} "
                    f"episode={case['episode_index']} mode={mode}"
                )
                row = _run_episode(runtime, args, case, mode)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                completed.add(key)
                call_metrics = row["metrics"]["policy_e2e_ms"]
                progress.advance(
                    f"{row['suite']} "
                    f"task={row['task_id']} episode={row['episode_index']} "
                    f"mode={mode} success={row['success']} "
                    f"steps={row['simulation_steps']} calls={row['policy_calls']} "
                    f"e2e={call_metrics['mean']:.3f} ms"
                )
    finally:
        progress.close()
        summary = _write_reports(output_dir, config, rows, model_load_ms)
    print(f"Report           : {output_dir / 'report.md'}")
    print(f"Summary          : {output_dir / 'summary.json'}")
    return summary


def main(argv=None) -> None:
    run_evaluation(parse_args(argv))


if __name__ == "__main__":
    main()
