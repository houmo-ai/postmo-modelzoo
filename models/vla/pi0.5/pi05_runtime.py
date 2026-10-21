#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: pi05_runtime.py
# Description: Shared compiled PI0.5 HMM runtime and preprocessing helpers.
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

"""Shared runtime for compiled PI0.5 LIBERO HMM components."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from PIL import Image
from torch import Tensor

MODEL_ROOT = Path(__file__).resolve().parent
MASK_VALUE = -65_504.0


def _latency_summary(values: list[float]) -> dict[str, float | int]:
    """Summarize one latency series in milliseconds."""
    if not values:
        return {
            "count": 0,
            "total_ms": 0.0,
            "average_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    samples = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "total_ms": round(float(samples.sum()), 3),
        "average_ms": round(float(samples.mean()), 3),
        "median_ms": round(float(np.median(samples)), 3),
        "p95_ms": round(float(np.percentile(samples, 95)), 3),
        "min_ms": round(float(samples.min()), 3),
        "max_ms": round(float(samples.max()), 3),
    }


class HMMPerformanceRecorder:
    """Collect input, inference and output latency for every HMM invocation."""

    PHASES = ("input", "inference", "output")

    def __init__(self) -> None:
        self.enabled = True
        self.reset()

    def reset(self) -> None:
        self._samples: dict[str, dict[str, list[float]]] = {}
        self._skipped: set[tuple[str, str]] = set()

    def record(
        self,
        component: str,
        phase: str,
        elapsed_ms: float,
        *,
        skipped: bool = False,
    ) -> None:
        if not self.enabled:
            return
        phases = self._samples.setdefault(
            component,
            {name: [] for name in self.PHASES},
        )
        phases[phase].append(elapsed_ms)
        if skipped:
            self._skipped.add((component, phase))

    def summary(self) -> dict[str, dict]:
        result: dict[str, dict] = {}
        for component, phases in self._samples.items():
            total_samples = [
                sum(samples)
                for samples in zip(*(phases[phase] for phase in self.PHASES))
            ]
            phase_summary = {
                phase: _latency_summary(phases[phase]) for phase in self.PHASES
            }
            for phase in self.PHASES:
                if (component, phase) in self._skipped:
                    phase_summary[phase] = {
                        **_latency_summary([]),
                        "skipped": True,
                    }
            phase_summary["total"] = _latency_summary(total_samples)
            calls = len(phases["inference"])
            total_ms = sum(sum(phases[phase]) for phase in self.PHASES)
            result[component] = {
                "calls": calls,
                "total_ms": round(total_ms, 3),
                "average_total_ms": round(total_ms / calls, 3) if calls else 0.0,
                **phase_summary,
            }
        return result


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required PI0.5 runtime file does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"JSON file must contain an object: {path}")
    return value


def _existing_file(value: str | Path, field: str) -> Path:
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{field} does not exist: {path}")
    return path


def _find_hmm(root: Path, component: str) -> Path:
    matches = sorted(
        path
        for suffix in ("hmm", "hmms")
        for path in root.glob(f"*_{component}.{suffix}")
        if path.is_file()
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"expected exactly one HMM for component {component!r} in {root}, "
            f"found {[path.name for path in matches]}"
        )
    return matches[0]


def _names(model, kind: str) -> list[str]:
    count = model.get_num_inputs() if kind == "input" else model.get_num_outputs()
    getter = model.get_input_name if kind == "input" else model.get_output_name
    return [getter(index) for index in range(count)]


def _set_input(model, name: str, value) -> None:
    if isinstance(value, Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    info = model.get_input_info(name)
    shape = tuple(int(item) for item in info.shape)
    if value.shape != shape:
        if value.size != math.prod(shape):
            raise ValueError(f"input {name!r} expects {shape}, got {value.shape}")
        value = value.reshape(shape)
    model.set_input(name, value.astype(np.dtype(info.dtype), copy=False))


def _run(
    model,
    component: str,
    inputs: Mapping[str, object],
    recorder: HMMPerformanceRecorder,
    *,
    fetch_output: bool = True,
) -> np.ndarray | None:
    phase_start = time.perf_counter()
    for name, value in inputs.items():
        _set_input(model, name, value)
    recorder.record(
        component,
        "input",
        (time.perf_counter() - phase_start) * 1000,
    )

    phase_start = time.perf_counter()
    model.run()
    model.sync()
    recorder.record(
        component,
        "inference",
        (time.perf_counter() - phase_start) * 1000,
    )

    if fetch_output:
        phase_start = time.perf_counter()
        output = model.get_output(model.get_output_name(0)).numpy().copy()
        recorder.record(
            component,
            "output",
            (time.perf_counter() - phase_start) * 1000,
        )
        return output

    recorder.record(component, "output", 0.0, skipped=True)
    return None


def _load_image(path: Path | np.ndarray, resolution: tuple[int, int]) -> np.ndarray:
    if isinstance(path, np.ndarray):
        if path.ndim != 3 or path.shape[2] != 3 or path.dtype != np.uint8:
            raise ValueError(
                "in-memory image must be an HWC uint8 RGB array, "
                f"got shape={path.shape}, dtype={path.dtype}"
            )
        image = Image.fromarray(np.ascontiguousarray(path))
    else:
        image_path = _existing_file(path, "image")
        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB")
        except (OSError, ValueError) as error:
            raise ValueError(f"Pillow failed to decode image: {image_path}") from error

    target_height, target_width = resolution
    source_width, source_height = image.size
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, int(source_width * scale))
    resized_height = max(1, int(source_height * scale))
    image = image.resize(
        (resized_width, resized_height),
        resample=Image.Resampling.BILINEAR,
    )

    # 训练预处理保持原始宽高比，并在短边两侧填充黑色；归一化后黑色对应 -1。
    padded = Image.new("RGB", (target_width, target_height))
    padded.paste(
        image,
        ((target_width - resized_width) // 2, (target_height - resized_height) // 2),
    )
    pixels = np.asarray(padded, dtype=np.uint8).copy()
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0)
    tensor = tensor.to(dtype=torch.float16).div_(127.5).sub_(1.0)
    return tensor.numpy()


def _time_embedding(timestep: float, dimension: int) -> np.ndarray:
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64)
    period = 0.004 * (4.0 / 0.004) ** fraction
    sin_input = (2 * math.pi / period)[None, :] * timestep
    embedding = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return embedding.half().numpy()


def _normalization_mode(policy_config: Mapping, feature_type: str) -> str:
    mapping = policy_config.get("normalization_mapping", {})
    value = mapping.get(feature_type) if isinstance(mapping, Mapping) else None
    mode = str(value or "QUANTILES").rsplit(".", 1)[-1].lower()
    if mode not in {"mean_std", "min_max", "quantiles", "quantile10"}:
        raise ValueError(
            f"unsupported normalization mode for {feature_type}: {value!r}"
        )
    return mode


def _load_stats(path: Path, prefix: str, mode: str) -> dict[str, Tensor | str]:
    from safetensors.torch import load_file

    values = load_file(str(path), device="cpu")
    keys = {
        "mean_std": ("mean", "std"),
        "min_max": ("min", "max"),
        "quantiles": ("q01", "q99"),
        "quantile10": ("q10", "q90"),
    }[mode]
    try:
        low, high = (values[f"{prefix}.{key}"].float() for key in keys)
    except KeyError as error:
        raise ValueError(
            f"{prefix} stats are missing values for {mode}: {keys}"
        ) from error
    return {"mode": mode, "low": low, "high": high}


def _apply_normalization(
    tensor: Tensor,
    stats: Mapping[str, Tensor | str],
    *,
    inverse: bool,
) -> Tensor:
    dimension = int(tensor.shape[-1])
    low = stats["low"]
    high = stats["high"]
    if not isinstance(low, Tensor) or not isinstance(high, Tensor):
        raise TypeError("normalization stats must be tensors")
    low = low.reshape(-1)[:dimension].to(tensor)
    high = high.reshape(-1)[:dimension].to(tensor)
    if str(stats["mode"]) == "mean_std":
        return tensor * high + low if inverse else (tensor - low) / (high + 1e-8)
    denominator = high - low
    denominator = torch.where(
        denominator == 0,
        torch.full_like(denominator, 1e-8),
        denominator,
    )
    if inverse:
        return (tensor + 1.0) * denominator / 2.0 + low
    return 2.0 * (tensor - low) / denominator - 1.0


class PI05Runtime:
    """Single-chip PI0.5 runtime with standard and RTC action prediction."""

    def __init__(self, model_dir: Path, device: int) -> None:
        import tcim_lite as tcim
        from transformers import AutoTokenizer

        self.model_dir = model_dir.expanduser().resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"compiled model directory does not exist: {self.model_dir}"
            )
        self.resource_dir = self.model_dir / "hmquant"
        metadata = _load_json(self.resource_dir / "runtime_meta_info.json")
        self.contract = metadata["compact_prefix"]
        self.policy_config = _load_json(
            self.resource_dir / "runtime" / "policy" / "config.json"
        )
        self.horizon = int(self.contract["action_horizon"])
        self.cache_length = int(self.contract["cache_length"])
        self.text_max_length = int(self.contract["text_max_length"])
        self.prefix_length = int(self.contract["prefix_sequence_length"])
        self.action_dim = int(
            self.policy_config["output_features"]["action"]["shape"][0]
        )
        self.state_dim = int(
            self.policy_config["input_features"]["observation.state"]["shape"][0]
        )
        self.max_action_dim = int(self.policy_config["max_action_dim"])
        self.num_inference_steps = int(
            self.policy_config.get("num_inference_steps", 10)
        )
        self.image_resolution = tuple(
            int(item) for item in self.policy_config["image_resolution"]
        )
        if tuple(self.contract["selected_image_indices"]) != (0, 1):
            raise ValueError("PI0.5 LIBERO requires both camera inputs in order")
        if self.horizon != 50 or self.action_dim != 7 or self.state_dim != 8:
            raise ValueError(
                "PI0.5 LIBERO dimensions do not match the expected 50x7 action "
                "and 8-value state contract"
            )

        self.manager = tcim.runtime.WeightManager(
            tcim.runtime.DevManager([device], "Xh2HalBackend")
        )
        self.visual = tcim.runtime.load(
            str(_find_hmm(self.model_dir, "visual")),
            option=tcim.runtime.Option(self.manager),
        )
        self.gemma = tcim.runtime.load(
            str(_find_hmm(self.model_dir, "gemma_prefill")),
            option=tcim.runtime.Option(self.manager),
        )
        self.cache_names = [
            name for name in _names(self.gemma, "input") if "model_layers" in name
        ]
        expert_option = tcim.runtime.Option(self.manager)
        expert_option.set_dummy_tensors(self.cache_names)
        self.expert = tcim.runtime.load(
            str(_find_hmm(self.model_dir, "expert_decode")),
            option=expert_option,
        )
        for name in self.cache_names:
            self.expert.set_dev_input(name, self.gemma.get_dev_input(name))
        self.action_in = tcim.runtime.load(
            str(_find_hmm(self.model_dir, "action_in_proj")),
            option=tcim.runtime.Option(self.manager),
        )
        self.action_out = tcim.runtime.load(
            str(_find_hmm(self.model_dir, "action_out_proj")),
            option=tcim.runtime.Option(self.manager),
        )
        self.time_mlp = tcim.runtime.load(
            str(_find_hmm(self.model_dir, "time_mlp")),
            option=tcim.runtime.Option(self.manager),
        )
        self.hmm_performance = HMMPerformanceRecorder()
        # 保留最近一次去噪后的完整 normalized action（包含 padding 维度）。
        # warm-start 需要在模型内部动作空间复用它，而不是复用已反归一化的机器人动作。
        self.last_normalized_actions: np.ndarray | None = None

        embedding_path = self.resource_dir / "Gemma2B" / "token_embedding.pt"
        saved = torch.load(embedding_path, map_location="cpu", weights_only=True)
        weight = saved["weight"] if isinstance(saved, dict) else saved.weight
        self.embedding = weight.reshape(-1, self.prefix_hidden_size).float()
        self.embedding_scale = math.sqrt(float(self.prefix_hidden_size))

        tokenizer_dir = self.resource_dir / "runtime" / "tokenizer"
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_dir,
            local_files_only=True,
        )
        if self.tokenizer.pad_token_id is None:
            raise ValueError("PI0.5 tokenizer must configure pad_token_id")
        self.tokenizer.padding_side = "right"
        self.tokenizer.model_max_length = self.text_max_length

        policy_dir = self.resource_dir / "runtime" / "policy"
        self.state_stats = _load_stats(
            policy_dir / "policy_preprocessor_step_2_normalizer_processor.safetensors",
            "observation.state",
            _normalization_mode(self.policy_config, "STATE"),
        )
        self.action_stats = _load_stats(
            policy_dir
            / "policy_postprocessor_step_0_unnormalizer_processor.safetensors",
            "action",
            _normalization_mode(self.policy_config, "ACTION"),
        )

    @property
    def prefix_hidden_size(self) -> int:
        return int(self.gemma.get_input_info("input_1").shape[-1])

    def _prompt(
        self, task: str, state: list[float]
    ) -> tuple[np.ndarray, np.ndarray, Tensor]:
        if len(state) != self.state_dim:
            raise ValueError(
                f"state has {len(state)} values, expected {self.state_dim}"
            )
        normalized = _apply_normalization(
            torch.tensor(state, dtype=torch.float32),
            self.state_stats,
            inverse=False,
        )
        bins = np.linspace(-1, 1, 257)[:-1]
        discretized = np.digitize(normalized.numpy(), bins=bins) - 1
        cleaned = task.strip().replace("_", " ").replace("\n", " ")
        prompt = f"Task: {cleaned}, State: {' '.join(map(str, discretized))};\nAction: "
        encoded = self.tokenizer(
            [prompt],
            max_length=self.text_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        token_ids = encoded["input_ids"]
        token_mask = encoded["attention_mask"].to(dtype=torch.bool)
        embeddings = (self.embedding[token_ids] * self.embedding_scale).half().numpy()
        return embeddings, token_mask.numpy(), normalized

    def predict(
        self,
        *,
        task: str,
        image: Path | np.ndarray,
        image2: Path | np.ndarray,
        state: list[float],
        seed: int,
        initial_actions: np.ndarray | None = None,
        t_start: float = 1.0,
        inference_steps: int | None = None,
    ) -> tuple[np.ndarray, dict, dict[str, float]]:
        """Predict one action chunk.

        The default arguments preserve the original full-flow path.  Optimized
        callers may provide a normalized ``initial_actions`` tensor and refine
        it from ``t_start`` to zero using fewer Euler steps.
        """
        actions, _, metadata, performance = self._predict(
            task=task,
            image=image,
            image2=image2,
            state=state,
            seed=seed,
            initial_actions=initial_actions,
            t_start=t_start,
            inference_steps=inference_steps,
            previous_actions=None,
            inference_delay=0,
            execution_horizon=0,
            max_guidance_weight=0.0,
        )
        return actions, metadata, performance

    def predict_rtc(
        self,
        *,
        task: str,
        image: Path | np.ndarray,
        image2: Path | np.ndarray,
        state: list[float],
        seed: int,
        previous_actions: np.ndarray | None,
        inference_delay: int,
        execution_horizon: int,
        max_guidance_weight: float = 10.0,
    ) -> tuple[np.ndarray, np.ndarray, dict, dict[str, float]]:
        """Predict one chunk with optional identity-VJP RTC guidance.

        ``previous_actions`` contains the normalized, padded actions that were
        still pending when this request started.  ``None`` is the cold-start
        path and performs the same full-flow denoising as :meth:`predict`.

        The compiled HMMs expose forward inference only, so the correction uses
        the output error directly instead of the exact ``J^T @ error`` VJP.
        The returned normalized chunk is the canonical value for the next RTC
        request; the robot-space chunk is ready for environment execution.
        """
        if inference_delay < 0:
            raise ValueError("inference_delay must be non-negative")
        if execution_horizon < 1 or execution_horizon > self.horizon:
            raise ValueError(f"execution_horizon must be in [1, {self.horizon}]")
        if inference_delay > execution_horizon:
            raise ValueError("inference_delay must not exceed execution_horizon")
        if max_guidance_weight <= 0:
            raise ValueError("max_guidance_weight must be positive")
        return self._predict(
            task=task,
            image=image,
            image2=image2,
            state=state,
            seed=seed,
            initial_actions=None,
            t_start=1.0,
            inference_steps=None,
            previous_actions=previous_actions,
            inference_delay=inference_delay,
            execution_horizon=execution_horizon,
            max_guidance_weight=max_guidance_weight,
        )

    @staticmethod
    def _rtc_prefix_weights(delay: int, horizon: int, total: int) -> np.ndarray:
        start = min(max(delay, 0), horizon)
        weights = np.zeros(total, dtype=np.float32)
        weights[:start] = 1.0
        span = horizon - start
        if span > 0:
            weights[start:horizon] = np.linspace(
                1.0,
                0.0,
                span + 2,
                dtype=np.float32,
            )[1:-1]
        return weights

    def _rtc_target(
        self,
        previous_actions: np.ndarray | None,
        inference_delay: int,
        execution_horizon: int,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        weights = np.zeros(self.horizon, dtype=np.float32)
        if previous_actions is None:
            return None, weights
        previous = np.asarray(previous_actions, dtype=np.float32)
        if previous.ndim != 3 or previous.shape[0] != 1:
            raise ValueError(
                "previous_actions must have shape "
                f"[1, remaining_steps, {self.max_action_dim}], got {previous.shape}"
            )
        if previous.shape[2] != self.max_action_dim:
            raise ValueError(
                "previous_actions must have shape "
                f"[1, remaining_steps, {self.max_action_dim}], got {previous.shape}"
            )
        target = np.zeros(
            (1, self.horizon, self.max_action_dim),
            dtype=np.float32,
        )
        used = min(previous.shape[1], self.horizon)
        if used > 0:
            target[:, :used] = previous[:, :used]
            weights = self._rtc_prefix_weights(
                inference_delay,
                min(execution_horizon, used),
                self.horizon,
            )
        return target, weights

    def _predict(
        self,
        *,
        task: str,
        image: Path | np.ndarray,
        image2: Path | np.ndarray,
        state: list[float],
        seed: int,
        initial_actions: np.ndarray | None,
        t_start: float,
        inference_steps: int | None,
        previous_actions: np.ndarray | None,
        inference_delay: int,
        execution_horizon: int,
        max_guidance_weight: float,
    ) -> tuple[np.ndarray, np.ndarray, dict, dict[str, float]]:
        steps = self.num_inference_steps if inference_steps is None else inference_steps
        if steps < 1:
            raise ValueError("inference_steps must be positive")
        if not 0.0 < t_start <= 1.0:
            raise ValueError("t_start must be in (0, 1]")
        inference_start = time.perf_counter()
        for name in self.cache_names:
            self.gemma.get_dev_input(name).set_zero()

        preprocess_start = time.perf_counter()
        images = [_load_image(path, self.image_resolution) for path in (image, image2)]
        language_embeddings, language_mask, normalized_state = self._prompt(task, state)
        preprocess_ms = (time.perf_counter() - preprocess_start) * 1000

        visual_start = time.perf_counter()
        image_embeddings = [
            _run(
                self.visual,
                "visual",
                {"pixel_values": image_value},
                self.hmm_performance,
            )
            for image_value in images
        ]
        visual_ms = (time.perf_counter() - visual_start) * 1000

        prefill_start = time.perf_counter()
        prefix_embeddings = np.concatenate(
            [*image_embeddings, language_embeddings],
            axis=1,
        ).astype(np.float16, copy=False)
        if prefix_embeddings.shape[1] != self.prefix_length:
            raise ValueError(
                f"prefix length is {prefix_embeddings.shape[1]}, expected {self.prefix_length}"
            )
        prefix_mask = np.concatenate(
            [np.ones((1, image_embeddings[0].shape[1] * 2), dtype=bool), language_mask],
            axis=1,
        )
        valid_prefix_length = int(prefix_mask.sum())
        if valid_prefix_length + self.horizon > self.cache_length:
            raise ValueError(
                "valid prefix and action horizon exceed the exported cache capacity"
            )
        if (
            not prefix_mask[0, :valid_prefix_length].all()
            or prefix_mask[0, valid_prefix_length:].any()
        ):
            raise ValueError("compact prefix contains a hole before language padding")

        prefix_attention = np.full(
            (1, 1, 1, self.cache_length),
            MASK_VALUE,
            dtype=np.float16,
        )
        prefix_attention[..., :valid_prefix_length] = 0
        _run(
            self.gemma,
            "gemma_prefill",
            {
                "input_1": prefix_embeddings,
                "valid_length": np.array([0], dtype=np.int32),
                "current_length": np.array([valid_prefix_length], dtype=np.int32),
                "attention_mask": prefix_attention,
            },
            self.hmm_performance,
            fetch_output=False,
        )
        prefill_ms = (time.perf_counter() - prefill_start) * 1000

        expert_attention = np.full_like(prefix_attention, MASK_VALUE)
        expert_attention[..., : valid_prefix_length + self.horizon] = 0
        expected_action_shape = (1, self.horizon, self.max_action_dim)
        if initial_actions is None:
            current = np.random.default_rng(seed).standard_normal(
                expected_action_shape,
                dtype=np.float32,
            )
        else:
            current = np.asarray(initial_actions, dtype=np.float32)
            if current.shape != expected_action_shape:
                raise ValueError(
                    f"initial_actions must have shape {expected_action_shape}, "
                    f"got {current.shape}"
                )
            current = current.copy()
        rtc_target, rtc_weights = self._rtc_target(
            previous_actions,
            inference_delay,
            execution_horizon,
        )
        time_dimension = int(self.time_mlp.get_input_info("time_emb").shape[-1])
        times = np.linspace(t_start, 0.0, steps + 1, dtype=np.float64)
        denoise_start = time.perf_counter()
        for step in range(steps):
            suffix_embeddings = _run(
                self.action_in,
                "action_in_proj",
                {"action_in": current.astype(np.float16)},
                self.hmm_performance,
            )

            condition = _run(
                self.time_mlp,
                "time_mlp",
                {
                    "time_emb": _time_embedding(
                        float(times[step]),
                        time_dimension,
                    )
                },
                self.hmm_performance,
            )

            hidden = _run(
                self.expert,
                "expert_decode",
                {
                    "input_1": suffix_embeddings,
                    "valid_length": np.array([valid_prefix_length], dtype=np.int32),
                    "current_length": np.array([self.horizon], dtype=np.int32),
                    "cond": condition,
                    "attention_mask": expert_attention,
                },
                self.hmm_performance,
            )

            velocity = _run(
                self.action_out,
                "action_out_proj",
                {"action_out": hidden},
                self.hmm_performance,
            ).astype(np.float32)
            if rtc_target is not None:
                time_value = float(times[step])
                tau = 1.0 - time_value
                predicted = current - time_value * velocity
                correction = (rtc_target - predicted) * rtc_weights[None, :, None]
                scale = ((1.0 - tau) / max(tau, 1e-6)) * (
                    ((1.0 - tau) ** 2 + tau**2) / max((1.0 - tau) ** 2, 1e-6)
                )
                velocity = velocity - min(max_guidance_weight, scale) * correction
            current += float(times[step + 1] - times[step]) * velocity
        denoise_ms = (time.perf_counter() - denoise_start) * 1000

        postprocess_start = time.perf_counter()
        self.last_normalized_actions = current.copy()
        normalized_actions = torch.from_numpy(current[0, :, : self.action_dim])
        actions = _apply_normalization(
            normalized_actions,
            self.action_stats,
            inverse=True,
        )
        postprocess_ms = (time.perf_counter() - postprocess_start) * 1000
        inference_ms = (time.perf_counter() - inference_start) * 1000
        metadata = {
            "physical_prefix_length": int(prefix_embeddings.shape[1]),
            "valid_prefix_length": valid_prefix_length,
            "valid_language_length": int(language_mask.sum()),
            "normalized_state": normalized_state.tolist(),
            "num_inference_steps": steps,
            "t_start": t_start,
        }
        if execution_horizon:
            metadata["rtc"] = {
                "guidance": "identity_vjp" if rtc_target is not None else "none",
                "inference_delay": inference_delay,
                "execution_horizon": execution_horizon,
                "previous_action_steps": (
                    0
                    if previous_actions is None
                    else int(np.asarray(previous_actions).shape[1])
                ),
            }
        performance = {
            "preprocess_ms": preprocess_ms,
            "visual_ms": visual_ms,
            "gemma_prefill_ms": prefill_ms,
            "denoise_ms": denoise_ms,
            "denoise_step_average_ms": denoise_ms / steps,
            "postprocess_ms": postprocess_ms,
            "inference_ms": inference_ms,
        }
        return actions.numpy(), current.copy(), metadata, performance
