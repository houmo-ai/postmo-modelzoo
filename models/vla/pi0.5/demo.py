#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description: Run one PI0.5 HMM policy inference without a simulator.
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

"""Run one PI0.5 policy inference using HMM runtime artifacts.

This is the release and CI smoke-test entrypoint. It exercises the complete
vision-language-action policy path but deliberately does not construct a
LIBERO/MuJoCo environment, so it has no OpenGL or OSMesa requirement.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import yaml

from pi05_runtime import PI05Runtime

MODEL_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = MODEL_ROOT / "output" / "xh2"
DEFAULT_TASK = "put the black bowl on the plate"


def _resolve_model_dir(model: Path | None, config: Path | None) -> Path:
    """Resolve the compiled artifact directory without importing HMATC."""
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


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one PI0.5 HMM policy inference without LIBERO/MuJoCo."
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
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="workspace-camera RGB image; a deterministic synthetic image when omitted",
    )
    parser.add_argument(
        "--image2",
        type=Path,
        default=None,
        help="wrist-camera RGB image; a deterministic synthetic image when omitted",
    )
    parser.add_argument(
        "--state",
        type=float,
        nargs=8,
        default=[0.0] * 8,
        metavar=("EEF_X", "EEF_Y", "EEF_Z", "RX", "RY", "RZ", "G0", "G1"),
        help="8 values: end-effector xyz, axis-angle rotation, and two gripper joints",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--print-actions",
        type=int,
        default=10,
        help="number of predicted actions to print (default: 10)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional JSON file containing the full action chunk and metadata",
    )
    args = parser.parse_args(argv)
    if args.device < 0 or args.seed < 0:
        parser.error("--device and --seed must be non-negative")
    if args.print_actions < 0:
        parser.error("--print-actions must be non-negative")
    for name in ("image", "image2"):
        path = getattr(args, name)
        if path is not None and not path.is_file():
            parser.error(f"--{name} does not exist: {path}")
    args.model = _resolve_model_dir(args.model, args.config)
    return args


def _synthetic_image(second_camera: bool) -> np.ndarray:
    """Create a reproducible RGB input for smoke testing the visual encoder."""
    axis = np.arange(256, dtype=np.uint8)
    horizontal = np.broadcast_to(axis[None, :], (256, 256))
    vertical = np.broadcast_to(axis[:, None], (256, 256))
    if second_camera:
        return np.stack((vertical, horizontal, np.full_like(horizontal, 96)), axis=-1)
    return np.stack((horizontal, vertical, np.full_like(horizontal, 32)), axis=-1)


def _print_hmm_performance(summary: Mapping[str, Mapping]) -> None:
    """Print per-component HMM input, inference and output timing statistics."""
    print("\nHMM performance details (ms)")
    print(
        f"{'Component':<18} {'Phase':<10} {'Count':>5} {'Total':>10} "
        f"{'Average':>10} {'Median':>10} {'P95':>10} {'Min':>10} {'Max':>10}"
    )
    print("-" * 108)
    for component, component_summary in summary.items():
        for phase in ("input", "inference", "output", "total"):
            phase_summary = component_summary[phase]
            phase_name = f"{phase}*" if phase_summary.get("skipped") else phase
            print(
                f"{component:<18} {phase_name:<10} "
                f"{phase_summary['count']:>5} "
                f"{phase_summary['total_ms']:>10.3f} "
                f"{phase_summary['average_ms']:>10.3f} "
                f"{phase_summary['median_ms']:>10.3f} "
                f"{phase_summary['p95_ms']:>10.3f} "
                f"{phase_summary['min_ms']:>10.3f} "
                f"{phase_summary['max_ms']:>10.3f}"
            )
    print("* output collection was intentionally skipped for this component")
    accumulated_ms = sum(float(item["total_ms"]) for item in summary.values())
    print(f"HMM accumulated  : {accumulated_ms:.3f} ms")


def run_inference(args: argparse.Namespace) -> dict[str, object]:
    """Execute one full-flow prediction and validate its public action contract."""
    print("Demo purpose     : functional inference smoke test only")
    print("Result scope     : does not evaluate policy quality or task success")
    print("Timing scope     : one diagnostic run, not a formal benchmark")
    load_started = time.perf_counter()
    runtime = PI05Runtime(args.model, args.device)
    model_load_ms = (time.perf_counter() - load_started) * 1000
    runtime.hmm_performance.reset()
    image = args.image if args.image is not None else _synthetic_image(False)
    image2 = args.image2 if args.image2 is not None else _synthetic_image(True)
    actions, metadata, performance = runtime.predict(
        task=args.task,
        image=image,
        image2=image2,
        state=args.state,
        seed=args.seed,
    )
    expected_shape = (runtime.horizon, runtime.action_dim)
    if actions.shape != expected_shape:
        raise RuntimeError(
            f"policy returned action shape {actions.shape}, expected {expected_shape}"
        )
    if not np.isfinite(actions).all():
        raise RuntimeError("policy returned non-finite actions")

    performance = {"model_load_ms": model_load_ms, **performance}
    hmm_performance = runtime.hmm_performance.summary()
    shown = min(args.print_actions, len(actions))
    result = {
        "task": args.task,
        "seed": args.seed,
        "action_shape": list(actions.shape),
        "actions": actions.tolist(),
        "metadata": metadata,
        "performance_ms": performance,
        "hmm_performance_ms": hmm_performance,
    }
    inference_ms = float(performance["inference_ms"])
    end2end_tps = 1000.0 / inference_ms if inference_ms > 0.0 else 0.0
    print(f"Task             : {args.task}")
    print(
        "Input images     : "
        f"{args.image or 'synthetic'}, {args.image2 or 'synthetic'}"
    )
    print(f"State            : {args.state}")
    print(f"Action shape     : {list(actions.shape)}")
    if shown:
        print(
            f"Actions [0:{shown}] : "
            + np.array2string(actions[:shown], precision=6, suppress_small=False)
        )
    print(f"Inference steps  : {metadata['num_inference_steps']}")
    print(f"Valid prefix     : {metadata['valid_prefix_length']}")
    print(f"Model load       : {model_load_ms:.3f} ms")
    print(f"Preprocess       : {performance['preprocess_ms']:.3f} ms")
    print(f"Visual           : {performance['visual_ms']:.3f} ms")
    print(f"Gemma prefill    : {performance['gemma_prefill_ms']:.3f} ms")
    print(f"Denoise          : {performance['denoise_ms']:.3f} ms")
    print(f"Denoise/step     : {performance['denoise_step_average_ms']:.3f} ms")
    print(f"Postprocess      : {performance['postprocess_ms']:.3f} ms")
    print(f"Inference        : {inference_ms:.3f} ms")
    # The repository performance flow extracts this standard key from demo logs.
    print(f"E2E TPS          : {end2end_tps:.6f}")
    _print_hmm_performance(hmm_performance)

    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
        print(f"Output           : {output}")
    return result


def main(argv=None) -> None:
    run_inference(parse_args(argv))


if __name__ == "__main__":
    main()
