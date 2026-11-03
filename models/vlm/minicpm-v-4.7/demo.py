#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   MiniCPM-V 4.7 inference with dynamic ViT gears. Each visual unit is routed
#   to the smallest compiled 16x (or 4x) HMM that can hold its image tokens.
#   --dspark switches text decoding to DSpark speculative decoding.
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

import argparse
import gc
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from mrope_minicpmv4_7 import get_rope_index

os.environ.setdefault("TORCHAO_FORCE_SKIP_LOADING_SO_FILES", "1")

_PERF_SCOPES = (
    "load vision",
    "load prefill",
    "load decode",
    "load draft",
    "vision",
    "prefill",
    "decode",
    "draft context",
    "draft slide",
    "draft",
    "verify",
)
_PERF_KEYS = {label: label.replace(" ", "_") for label in _PERF_SCOPES}


def _perf_speed(scope: str, seconds: float, timings: dict) -> str:
    if seconds <= 0:
        return "-"
    if scope == "prefill":
        count, unit = int(timings.get("input_tokens", 0)), "tokens/s"
    elif scope == "decode":
        count, unit = int(timings.get("output_tokens", 0)), "tokens/s"
    elif scope == "vision":
        count, unit = int(timings.get("num_images", 0)), "images/s"
    elif scope == "draft":
        count, unit = int(timings.get("proposed_tokens", 0)), "proposals/s"
    elif scope == "verify":
        count, unit = int(timings.get("verify_tokens", 0)), "positions/s"
    else:
        return "-"
    if count <= 0:
        return "-"
    return f"{count / seconds:.2f} {unit}"


def _print_perf_report(root: str, timings: dict, extra: list[str] | None = None) -> None:
    rows = []
    for label in _PERF_SCOPES:
        key = _PERF_KEYS[label]
        if key not in timings:
            continue
        total_ms = float(timings.get(key, 0.0)) * 1000
        rows.append((label, 1, total_ms, _perf_speed(key, total_ms / 1000, timings)))
    headers = ("Scope", "Count", "Total(ms)", "Avg(ms)", "Min(ms)", "Max(ms)", "Speed")
    rendered = []
    for label, count, total_ms, speed in rows:
        rendered.append(
            (label, str(count), f"{total_ms:.3f}", f"{total_ms:.3f}", f"{total_ms:.3f}", f"{total_ms:.3f}", speed)
        )
    widths = [len(header) for header in headers]
    for row in rendered:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def line(row) -> str:
        return "  ".join(
            (f"{row[0]:<{widths[0]}}",) + tuple(f"{value:>{widths[index]}}" for index, value in enumerate(row[1:], 1))
        )

    print(f"Performance Summary: {root}")
    print("\nTiming")
    print(line(headers))
    print("  ".join("-" * width for width in widths))
    for row in rendered:
        print(line(row))
    input_tokens = int(timings.get("input_tokens", 0))
    output_tokens = int(timings.get("output_tokens", 0))
    decode_s = float(timings.get("decode", 0.0))
    prefill_s = float(timings.get("prefill", 0.0))
    e2e_s = prefill_s + decode_s
    print("\nOverall Performance Metrics")
    print(f"Input Tokens: {input_tokens}")
    print(f"Output Tokens: {output_tokens}")
    if prefill_s:
        print(f"TTFT (Time To First Token): {prefill_s * 1000:.3f} ms")
    if e2e_s:
        print(f"E2E Latency (End-to-End): {e2e_s * 1000:.3f} ms")
    if e2e_s and output_tokens:
        print(f"E2E TPS (Throughput): {output_tokens / e2e_s:.2f} tokens/s")
    if decode_s and output_tokens:
        print(f"Decode TPS (Decode Throughput): {output_tokens / decode_s:.2f} tokens/s")
    for item in extra or []:
        print(item)


def _print_dspark_perf(timings: dict) -> None:
    proposed = int(timings.get("proposed_tokens", 0))
    accepted = int(timings.get("accepted_draft_tokens", 0))
    rounds = int(timings.get("rounds", 0))
    decode_tokens = max(int(timings.get("output_tokens", 0)) - 1, 0)
    _print_perf_report(
        "minicpm_v_dspark",
        timings,
        extra=[
            f"Decode Tokens: {decode_tokens}",
            f"Proposed Tokens: {proposed}",
            f"DSpark Acceptance Rate: {(accepted / proposed) if proposed else 0.0:.2%}",
            f"DSpark Accepted Draft Tokens Per Round: {accepted / rounds if rounds else 0.0:.2f} tokens/round",
            f"DSpark Emitted Tokens Per Round: {decode_tokens / rounds if rounds else 0.0:.2f} tokens/round",
        ],
    )
logging.getLogger("torchao").setLevel(logging.ERROR)

import transformers.utils as transformers_utils
import transformers.utils.import_utils as transformers_import_utils
import transformers.video_processing_utils as video_processing_utils


def _torchao_unavailable(*args, **kwargs) -> bool:
    del args, kwargs
    return False


transformers_import_utils.is_torchao_available = _torchao_unavailable
transformers_utils.is_torchao_available = _torchao_unavailable
if not hasattr(video_processing_utils, "BASE_VIDEO_PROCESSOR_DOCSTRING"):
    video_processing_utils.BASE_VIDEO_PROCESSOR_DOCSTRING = ""

import tcim_lite as tcim

MODEL_DIR = Path(__file__).resolve().parent
HOUMO_TARGET = os.getenv("HOUMO_TARGET", "xh2")
OUTPUT_DIR = MODEL_DIR / "output" / HOUMO_TARGET
DEFAULT_CONFIG_PATH = MODEL_DIR / "config.yaml"
IMAGE_TOKEN_ID = 248056
PATCH_SIZE = 14
POSITIONS_PER_SIDE = 70
STOP_TOKEN_IDS = {248044, 248046}
NOISE_TOKEN_ID = 248076
ATTN_FILL = np.float16(-65504.0)


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def _window_index(height: int, width: int, downsample_mode: str) -> np.ndarray:
    index = np.arange(height * width, dtype=np.int32).reshape(height, width)
    if downsample_mode == "4x":
        if height % 2 or width % 2:
            raise ValueError(f"4x vision requires an even patch grid, got [{height}, {width}]")
        return index.reshape(height // 2, 2, width // 2, 2).transpose(0, 2, 1, 3).reshape(-1)
    if height % 4 or width % 4:
        raise ValueError(f"16x vision requires a patch grid divisible by 4, got [{height}, {width}]")
    index = index.reshape(height // 2, 2, width // 2, 2).transpose(0, 2, 1, 3).reshape(height // 2, width // 2, 4)
    return index.reshape(height // 4, 2, width // 4, 2, 4).transpose(0, 2, 1, 3, 4).reshape(-1)


class HmMiniCPMV47:
    def __init__(
        self,
        *,
        prefill_path,
        decode_path,
        vision_path,
        embedding_path,
        tokenizer_path,
        downsample_mode: str = "16x",
        max_slice_nums: int = 36,
        ndevice: int = 0,
        do_sample: bool = False,
        temperature: float = 0.7,
        seed: int | None = None,
    ):
        self._vision_path = vision_path
        self._device_ids = list(range(ndevice))
        self._vision_manager = None
        self._vision_weight_manager = None
        if ndevice < 1:
            raise ValueError("ndevice must be >= 1")
        self.downsample_mode = downsample_mode
        self.max_slice_nums = max_slice_nums
        self.do_sample = do_sample
        self.temperature = temperature
        self.rng = np.random.default_rng(seed)
        self.timings = {}

        started = time.perf_counter()
        device_ids = list(range(ndevice))
        dev_manager = tcim.runtime.DevManager(device_ids, "Xh2HalBackend")
        weight_manager = tcim.runtime.WeightManager(dev_manager)
        self._load_graphs(
            prefill_path, decode_path, vision_path, embedding_path, tokenizer_path, weight_manager, device_ids, started
        )

    def _load_graphs(
        self,
        prefill_path,
        decode_path,
        vision_path,
        embedding_path,
        tokenizer_path,
        weight_manager,
        device_ids,
        started,
    ) -> None:
        self.prefill = tcim.runtime.load(str(prefill_path), option=tcim.runtime.Option(weight_manager))
        self.timings["load_prefill"] = time.perf_counter() - started

        started = time.perf_counter()
        decode_option = tcim.runtime.Option(weight_manager)
        decode_option.set_dummy_tensors(
            [
                self.prefill.get_input_name(index)
                for index in range(self.prefill.get_num_inputs())
                if "model_layers" in self.prefill.get_input_name(index)
            ]
        )
        self.decode = tcim.runtime.load(str(decode_path), option=decode_option)
        self.timings["load_decode"] = time.perf_counter() - started

        # Visual graphs are loaded per gear in _run_vision, after the LLM graphs.
        self.vision = None
        self.timings["load_vision"] = 0.0

        prefill_shape = self.prefill.get_input_info(self.prefill.get_input_name(0)).shape
        self.prefill_length = int(prefill_shape[1])
        self.embedding_size = int(prefill_shape[2])
        self.context_max_length = int(self.decode.get_input_info(self.decode.get_input_name(7)).shape[2])
        self._bind_caches()
        self._set_input(self.decode, self.decode.get_input_name(5), np.array([1], dtype=np.int32))
        self._load_tokenizer(embedding_path, tokenizer_path)

    def _load_tokenizer(self, embedding_path, tokenizer_path) -> None:
        import configuration_minicpmv4_7  # noqa: F401
        from image_processing_minicpmv4_7 import MiniCPMV4_7ImageProcessor
        from processing_minicpmv4_7 import MiniCPMV4_7Processor
        from transformers import AutoImageProcessor
        from video_processing_minicpmv4_7 import MiniCPMV4_7VideoProcessor
        from transformers import AutoVideoProcessor

        AutoImageProcessor.register(
            configuration_minicpmv4_7.MiniCPMV4_7Config,
            image_processor_classes={"torchvision": MiniCPMV4_7ImageProcessor},
            exist_ok=True,
        )
        AutoVideoProcessor.register(
            configuration_minicpmv4_7.MiniCPMV4_7Config,
            MiniCPMV4_7VideoProcessor,
            exist_ok=True,
        )
        self.processor = MiniCPMV4_7Processor.from_pretrained(str(tokenizer_path), trust_remote_code=True)
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.image_token_id = int(getattr(self.processor, "image_token_id", IMAGE_TOKEN_ID))
        self.pad_token_id = int(getattr(self.tokenizer, "pad_token_id", None) or 0)
        embedding = torch.load(embedding_path, map_location="cpu", weights_only=False)
        embedding = embedding["weight"] if isinstance(embedding, dict) else embedding.weight
        self.embedding_weight = embedding.reshape(-1, self.embedding_size).float()
        generation_config = self.tokenizer.init_kwargs.get("generation_config", {})
        eos = generation_config.get("eos_token_id", [])
        if isinstance(eos, int):
            eos = [eos]
        self.stop_token_ids = {int(token_id) for token_id in eos} | STOP_TOKEN_IDS

    def _input_shape(self, model, name: str):
        return tuple(int(value) for value in model.get_input_info(name).shape)

    def _set_input(self, model, name: str, value) -> None:
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        expected = self._input_shape(model, name)
        if value.shape != expected:
            if value.size != int(np.prod(expected)):
                raise ValueError(f"input {name} expects {expected}, got {value.shape}")
            value = value.reshape(expected)
        dtype = np.dtype(model.get_input_info(name).dtype)
        model.set_input(name, value.astype(dtype, copy=False))

    def _output_names(self, model) -> set[str]:
        return {model.get_output_name(index) for index in range(model.get_num_outputs())}

    def _bind_caches(self) -> None:
        prefill_outputs = self._output_names(self.prefill)
        decode_outputs = self._output_names(self.decode)
        self._local_state_buffers = {}
        self._local_state_outputs = {}
        self._local_state_active = {}

        for index in range(self.prefill.get_num_inputs()):
            name = self.prefill.get_input_name(index)
            if "model_layers" in name:
                self.decode.set_dev_input(name, self.prefill.get_dev_input(name))
                continue

            if "conv_cache" in name:
                output = name.replace("past_conv_cache_", "conv_cache_out_")
            elif "recurrent_state" in name:
                output = name.replace("past_recurrent_state_", "recurrent_state_out_")
            else:
                continue

            if output not in prefill_outputs and output not in decode_outputs:
                continue
            first = self.prefill.get_dev_input(name)
            self._local_state_buffers[name] = (first, first.clone(auto_copy=False))
            self._local_state_outputs[name] = output
            self._local_state_active[name] = 0

        self._rebind_local_states()

    def _rebind_local_states(self) -> None:
        prefill_outputs = self._output_names(self.prefill)
        decode_outputs = self._output_names(self.decode)
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            input_tensor = buffers[active]
            output_tensor = buffers[1 - active]
            output = self._local_state_outputs[name]
            self.prefill.set_dev_input(name, input_tensor)
            self.decode.set_dev_input(name, input_tensor)
            if output in prefill_outputs:
                self.prefill.set_dev_output(output, output_tensor)
            if output in decode_outputs:
                self.decode.set_dev_output(output, output_tensor)

    def _commit_local_states(self, model) -> None:
        produced = self._output_names(model)
        for name, output in self._local_state_outputs.items():
            if output in produced:
                self._local_state_active[name] = 1 - self._local_state_active[name]
        self._rebind_local_states()

    def clear_session(self) -> None:
        for name, buffers in self._local_state_buffers.items():
            for tensor in buffers:
                tensor.buffer().memset(0)
            self._local_state_active[name] = 0
        self._rebind_local_states()

    def _sample(self, logits: np.ndarray) -> int:
        scores = np.asarray(logits).reshape(-1, logits.shape[-1])[-1].astype(np.float32, copy=False)
        if not self.do_sample:
            return int(scores.argmax())
        scores = scores / self.temperature
        scores -= scores.max()
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return int(self.rng.choice(probabilities.size, p=probabilities))

    def _run(self, model):
        model.run()
        model.sync()
        if model is self.prefill or model is self.decode:
            self._commit_local_states(model)
        return model.get_output(model.get_output_name(0)).numpy()

    def _load_visual(self) -> None:
        if self.vision is not None:
            return
        if self._vision_path is None:
            raise RuntimeError("image input requires a vision model")

        started = time.perf_counter()
        self._vision_manager = tcim.runtime.DevManager(self._device_ids, "Xh2HalBackend")
        self._vision_weight_manager = tcim.runtime.WeightManager(self._vision_manager)
        self.vision = tcim.runtime.load(
            str(self._vision_path),
            option=tcim.runtime.Option(self._vision_weight_manager),
        )
        self.timings["load_vision"] = time.perf_counter() - started

    def _unload_visual(self) -> None:
        if self.vision is None:
            return
        self.vision = None
        self._vision_weight_manager = None
        self._vision_manager = None
        self._loaded_capacity = None
        gc.collect()

    def _merge_vision(self, input_ids, embeds, vision_outputs) -> None:
        features = torch.cat(
            [torch.from_numpy(output[:, :effective, :]) for output, effective in vision_outputs],
            dim=1,
        ).squeeze(0)
        mask = (input_ids == self.image_token_id).unsqueeze(-1).expand_as(embeds)
        count = int(mask[..., 0].sum().item())
        if features.shape[0] != count:
            raise ValueError(f"image token/features mismatch: {count} vs {features.shape[0]}")
        embeds.masked_scatter_(mask, features.to(embeds.dtype))
        # Free the visual model before LLM inference to make room for local-state ping-pong.
        self._unload_visual()

    def print_perf(self) -> None:
        _print_perf_report("minicpm_v", self.timings)


def _base_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniCPM-V 4.7 image inference on Houmo XH2")
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--question", default=None)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_size", default=None)
    parser.add_argument("--model-dir", dest="model_dir", default=None)
    parser.add_argument("--image-path", dest="image_path", nargs="+", default=None)
    parser.add_argument("--system-prompt", dest="system_prompt", default=None)
    parser.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--enable-thinking", dest="enable_thinking", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--max-slice-nums", dest="max_slice_nums", type=int, default=36)
    parser.add_argument("--downsample-mode", dest="downsample_mode", choices=["4x", "16x"], default="4x")
    parser.add_argument("--ndevice", type=int, default=1, help="number of Houmo devices")
    parser.add_argument("--perf", type=_parse_bool, default=True, nargs="?", const=True)
    parser.add_argument("--tokenizer-dir", dest="tokenizer_dir", default=None)
    parser.add_argument("--prefill-path", dest="prefill_path", default=None)
    parser.add_argument("--decode-path", dest="decode_path", default=None)
    parser.add_argument("--embedding-path", dest="embedding_path", default=None)
    return parser


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.image_path:
        args.image_path = [os.path.expandvars(path) for path in args.image_path]
    with Path(args.config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    args.model_name = args.model_name or config["default_model_name"]
    args.model_size = args.model_size or config["default_model_size"]
    try:
        model_config = config["model_configs"][args.model_name][args.model_size]
    except KeyError as error:
        raise ValueError(f"unsupported model configuration: {args.model_name}-{args.model_size}") from error

    suffix = "hmms" if args.ndevice > 1 else "hmm"
    artifact_dir = Path(args.model_dir) if args.model_dir else OUTPUT_DIR
    prefix = f"{args.model_name}-{args.model_size}"
    if args.prefill_path is None:
        args.prefill_path = str(artifact_dir / f"{prefix}_prefill.{suffix}")
    if args.decode_path is None:
        args.decode_path = str(artifact_dir / f"{prefix}_decode.{suffix}")
    if args.embedding_path is None:
        embedding_candidates = (
            artifact_dir / "hmquant" / "quant_embedding.pt",
            artifact_dir / "quant_embedding.pt",
            OUTPUT_DIR / "hmquant" / "quant_embedding.pt",
        )
        for candidate in embedding_candidates:
            if candidate.is_file():
                args.embedding_path = str(candidate)
                break
        else:
            args.embedding_path = str(embedding_candidates[0])
    if args.tokenizer_dir is None:
        repo_ids = model_config.get("modelscope_repo", [])
        repo_name = repo_ids[0].rsplit("/", maxsplit=1)[-1] if repo_ids else ""
        candidates = [MODEL_DIR / repo_name] if repo_name else []
        local_dir = model_config.get("local_dir")
        if local_dir:
            candidates.append(MODEL_DIR / local_dir)
        candidates.append(artifact_dir)
        for candidate in candidates:
            if (candidate / "tokenizer.json").is_file() or (candidate / "processor_config.json").is_file():
                args.tokenizer_dir = str(candidate)
                break
        else:
            raise FileNotFoundError(
                f"tokenizer not found for {args.model_name}-{args.model_size}; " "run get_model.py --type raw first"
            )
    if args.question is None:
        args.question = "介绍下这个图片?" if args.image_path else "介绍下存算一体的技术优势。"
    return args


def discover_visual_gears(artifact_dir: Path, prefix: str, downsample_mode: str) -> dict[int, Path]:
    pattern = re.compile(rf"^{re.escape(prefix)}_visual_{re.escape(downsample_mode)}_m([1-9][0-9]*)\.hmm$")
    gears = {}
    for path in artifact_dir.glob(f"{prefix}_visual_{downsample_mode}_m*.hmm"):
        match = pattern.match(path.name)
        if not match:
            continue
        capacity = int(match.group(1))
        if capacity in gears:
            raise ValueError(f"duplicate visual gear m{capacity}: {path}")
        gears[capacity] = path
    if not gears:
        raise FileNotFoundError(
            f"no {downsample_mode} visual gears matching {prefix}_visual_{downsample_mode}_m*.hmm under {artifact_dir}"
        )
    return dict(sorted(gears.items()))


def select_gear(image_tokens: int, gears: dict[int, Path]) -> int:
    for capacity in gears:
        if image_tokens <= capacity:
            return capacity
    largest = max(gears)
    raise ValueError(f"image needs {image_tokens} tokens, exceeding largest gear m{largest}")


def _patch_capacity(output_capacity: int, downsample_mode: str) -> int:
    # Gear names are post-downsample output tokens (m96 holds 96 LLM image tokens).
    return output_capacity * (4 if downsample_mode == "4x" else 16)


def build_vision_inputs(pixel_values: np.ndarray, target_size, downsample_mode: str, output_capacity: int):
    height, width = map(int, target_size)
    patch_count = height * width
    input_tokens = _patch_capacity(output_capacity, downsample_mode)
    if patch_count > input_tokens:
        raise ValueError(f"visual unit [{height}, {width}] exceeds gear capacity m{output_capacity}")
    expected = (1, 3, PATCH_SIZE, patch_count * PATCH_SIZE)
    if tuple(pixel_values.shape) != expected:
        raise ValueError(f"unexpected packed pixel shape {pixel_values.shape}, expected {expected}")
    window_index = _window_index(height, width, downsample_mode)
    patches = pixel_values.reshape(1, 3, PATCH_SIZE, patch_count, PATCH_SIZE)
    reordered = patches[:, :, :, window_index, :].reshape(1, 3, PATCH_SIZE, -1)
    padded = np.zeros((1, 3, PATCH_SIZE, input_tokens * PATCH_SIZE), dtype=np.float16)
    padded[..., : reordered.shape[-1]] = reordered.astype(np.float16)
    neg_inf = np.finfo(np.float16).min
    pre_bias = np.full((1, 1, 1, input_tokens), neg_inf, dtype=np.float16)
    pre_bias[..., :patch_count] = 0
    rows = np.floor(np.arange(height) * POSITIONS_PER_SIDE / height).astype(np.int32)
    cols = np.floor(np.arange(width) * POSITIONS_PER_SIDE / width).astype(np.int32)
    base = rows[:, None] * POSITIONS_PER_SIDE + cols[None, :]
    position_ids = np.zeros((1, input_tokens), dtype=np.int32)
    position_ids[0, : height * width] = base.reshape(-1)[window_index]
    tensors = [padded, position_ids, pre_bias]
    divisor = 4
    if downsample_mode == "16x":
        post_bias = np.full((1, 1, 1, input_tokens // 4), neg_inf, dtype=np.float16)
        post_bias[..., : patch_count // 4] = 0
        tensors.append(post_bias)
        divisor = 16
    return tensors, patch_count // divisor


def split_vision_units(
    packed_pixels: np.ndarray, target_sizes: np.ndarray, downsample_mode: str, gears: dict[int, Path]
):
    units = []
    offset = 0
    divisor = 4 if downsample_mode == "4x" else 16
    for target_size in target_sizes:
        height, width = map(int, target_size)
        packed_width = height * width * PATCH_SIZE
        image_tokens = (height * width) // divisor
        capacity = select_gear(image_tokens, gears)
        tensors, effective = build_vision_inputs(
            packed_pixels[..., offset : offset + packed_width], target_size, downsample_mode, capacity
        )
        units.append((capacity, tensors, effective))
        offset += packed_width
    if offset != packed_pixels.shape[-1]:
        raise ValueError(f"packed pixels consumed {offset}, actual width is {packed_pixels.shape[-1]}")
    return units


class HmMiniCPMV47Dynamic(HmMiniCPMV47):
    def __init__(self, *, visual_gears: dict[int, Path], ndevice: int, off_load: bool = False, **kwargs):
        self.ndevice = ndevice
        self._device_ids = list(range(ndevice))
        self.visual_gears = visual_gears
        self.off_load = off_load
        self._loaded_capacity = None
        super().__init__(vision_path=None, ndevice=ndevice, **kwargs)

    def _run_vision(self, capacity: int, tensors):
        previous = self.timings.get("load_vision", 0.0)
        if self._loaded_capacity != capacity:
            self._vision_path = self.visual_gears[capacity]
            self._unload_visual()
            started = time.perf_counter()
            self._load_visual()
            self.timings["load_vision"] = previous + time.perf_counter() - started
            self._loaded_capacity = capacity
        started = time.perf_counter()
        for index, value in enumerate(tensors):
            self._set_input(self.vision, self.vision.get_input_name(index), value)
        output = self._run(self.vision).copy()
        elapsed = time.perf_counter() - started
        if self.off_load:
            self._unload_visual()
            self._loaded_capacity = None
        return output, elapsed

    def _preprocess(self, prompt: str, images, system_prompt: str | None, enable_thinking: bool):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if images:
            content = [{"type": "image", "url": path} for path in images]
            content.append({"type": "text", "text": prompt})
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=enable_thinking,
            processor_kwargs={
                "downsample_mode": self.downsample_mode,
                "max_slice_nums": self.max_slice_nums,
            },
        )
        input_ids = inputs["input_ids"]
        embeds = torch.nn.functional.embedding(input_ids, self.embedding_weight)
        vision_units = []
        if images:
            vision_units = split_vision_units(
                inputs["pixel_values"].detach().cpu().numpy(),
                inputs["target_sizes"].detach().cpu().numpy(),
                self.downsample_mode,
                self.visual_gears,
            )
        position_ids, rope_deltas = get_rope_index(
            input_ids,
            inputs.get("attention_mask"),
            inputs.get("image_bounds", []),
            inputs.get("target_sizes_mrope", []),
            inputs.get("special_token_ids", {}),
            mrope_mode=getattr(self.processor, "mrope_mode", None) if images else None,
        )
        return input_ids, embeds, vision_units, position_ids, rope_deltas

    def generate(
        self,
        prompt: str,
        *,
        images=None,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
    ):
        if not prompt or max_new_tokens <= 0:
            raise ValueError("prompt and max_new_tokens must be non-empty / positive")
        if images is None:
            images = []
        elif isinstance(images, (str, Path)):
            images = [str(images)]
        else:
            images = [str(image) for image in images]

        self.clear_session()
        input_ids, embeds, vision_units, position_ids, rope_deltas = self._preprocess(
            prompt, images, system_prompt, enable_thinking
        )
        input_length = int(input_ids.shape[1])
        if input_length >= self.context_max_length:
            raise ValueError(f"input length {input_length} exceeds context {self.context_max_length}")

        vision_outputs = []
        vision_ms = 0.0
        for capacity, tensors, effective in vision_units:
            output, elapsed = self._run_vision(capacity, tensors)
            vision_ms += elapsed
            vision_outputs.append((output, effective))
            print(f"visual gear m{capacity}: {effective} tokens", flush=True)
        if vision_outputs:
            self._merge_vision(input_ids, embeds, vision_outputs)
        self.timings["vision"] = vision_ms
        self.timings["vision_infer"] = vision_ms
        self.timings["num_images"] = len(images)
        yield from self._generate_text(input_ids, embeds, position_ids, rope_deltas, max_new_tokens)

    def _generate_text(self, input_ids, embeds, position_ids, rope_deltas, max_new_tokens: int):
        input_length = int(input_ids.shape[1])
        logits = None
        prefill_ms = 0.0
        for start in range(0, input_length, self.prefill_length):
            end = min(start + self.prefill_length, input_length)
            current = end - start
            chunk = torch.zeros(1, self.prefill_length, self.embedding_size, dtype=embeds.dtype)
            chunk[:, :current] = embeds[:, start:end]
            positions = torch.empty((3, 1, self.prefill_length), dtype=torch.int32)
            positions[:, :, :current] = position_ids[:, :, start:end]
            if current < self.prefill_length:
                positions[:, :, current:] = positions[:, :, current - 1 : current]
            mask = np.zeros((1, self.prefill_length), dtype=np.float16)
            mask[0, :current] = 1
            tensors = (
                chunk,
                positions[0],
                positions[1],
                positions[2],
                np.array([start], dtype=np.int32),
                np.array([current], dtype=np.int32),
                mask,
            )
            started = time.perf_counter()
            for index, value in enumerate(tensors):
                self._set_input(self.prefill, self.prefill.get_input_name(index), value)
            logits = self._run(self.prefill)
            prefill_ms += time.perf_counter() - started
        token = self._sample(logits)
        self.timings["prefill"] = prefill_ms
        self.timings["prefill_infer"] = prefill_ms
        self.timings["input_tokens"] = input_length

        generated = []
        decode_ms = 0.0
        context = input_length
        rope_delta = int(rope_deltas[0, 0].item())
        for _ in range(max_new_tokens):
            if token in self.stop_token_ids:
                break
            generated.append(token)
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            if "</think>" in text:
                text = text.split("</think>", 1)[-1].lstrip("\n")
            elif "<think>" in text:
                text = ""
            text = text.replace("<|im_end|>", "")
            if text and not text.endswith("\ufffd"):
                yield text
            if len(generated) >= max_new_tokens or context >= self.context_max_length:
                break
            embedding = torch.nn.functional.embedding(torch.tensor([[token]], dtype=torch.long), self.embedding_weight)
            positions = np.array([[context + rope_delta]], dtype=np.int32)
            started = time.perf_counter()
            for index, value in enumerate(
                (embedding, positions, positions, positions, np.array([context], dtype=np.int32))
            ):
                self._set_input(self.decode, self.decode.get_input_name(index), value)
            self._set_input(self.decode, self.decode.get_input_name(6), np.ones((1, 1), dtype=np.float16))
            token = self._sample(self._run(self.decode))
            decode_ms += time.perf_counter() - started
            context += 1
        self.timings["decode"] = decode_ms
        self.timings["decode_infer"] = decode_ms
        self.timings["output_tokens"] = len(generated)


class HmMiniCPMV47DSpark(HmMiniCPMV47Dynamic):
    def __init__(
        self,
        *,
        draft_context_path,
        draft_context_decode_path,
        draft_decode_path,
        noise_token_id: int,
        **kwargs,
    ):
        self.noise_token_id = int(noise_token_id)
        self._draft_context_path = Path(draft_context_path)
        self._draft_context_decode_path = Path(draft_context_decode_path)
        self._draft_decode_path = Path(draft_decode_path)
        self.prefill_path = kwargs["prefill_path"]
        self.decode_path = kwargs["decode_path"]
        self._embedding_path = kwargs["embedding_path"]
        self._tokenizer_path = kwargs["tokenizer_path"]
        super().__init__(**kwargs)

    def _load_graphs(
        self,
        prefill_path,
        decode_path,
        vision_path,
        embedding_path,
        tokenizer_path,
        weight_manager,
        device_ids,
        started,
    ) -> None:
        del prefill_path, decode_path, vision_path, embedding_path, tokenizer_path, device_ids, started
        self._weight_manager = weight_manager
        self._load_target()

    def _load_target(self) -> None:
        import tcim_lite as tcim

        started = time.perf_counter()
        option = tcim.runtime.Option(self._weight_manager)
        self.prefill = tcim.runtime.load(self.prefill_path, option=option)
        self.timings["load_prefill"] = time.perf_counter() - started
        started = time.perf_counter()
        decode_option = tcim.runtime.Option(self._weight_manager)
        decode_option.set_dummy_tensors(
            [
                self.prefill.get_input_name(index)
                for index in range(self.prefill.get_num_inputs())
                if "model_layers" in self.prefill.get_input_name(index)
            ]
        )
        self.decode = tcim.runtime.load(self.decode_path, option=decode_option)
        self.timings["load_decode"] = time.perf_counter() - started
        self.vision = None
        self.timings["load_vision"] = 0.0
        prefill_shape = self.prefill.get_input_info(self.prefill.get_input_name(0)).shape
        self.prefill_length = int(prefill_shape[1])
        self.embedding_size = int(prefill_shape[2])
        self.context_max_length = int(self.decode.get_input_info(self.decode.get_input_name(7)).shape[2])
        self._bind_target_caches()
        self._set_input(self.decode, self.decode.get_input_name(5), np.array([1], dtype=np.int32))
        self._load_tokenizer(self._embedding_path, self._tokenizer_path)

    def _load_draft(self) -> None:
        import tcim_lite as tcim

        started = time.perf_counter()
        option = tcim.runtime.Option(self._weight_manager)
        self.draft_context = tcim.runtime.load(str(self._draft_context_path), option=option)
        cache_names = [
            self.draft_context.get_input_name(index)
            for index in range(self.draft_context.get_num_inputs())
            if self.draft_context.get_input_name(index).startswith(("past_key_cache_", "past_value_cache_"))
        ]
        decode_option = tcim.runtime.Option(self._weight_manager)
        decode_option.set_dummy_tensors(cache_names)
        self.draft_context_decode = tcim.runtime.load(str(self._draft_context_decode_path), option=decode_option)
        draft_option = tcim.runtime.Option(self._weight_manager)
        draft_option.set_dummy_tensors(cache_names)
        self.draft_decode = tcim.runtime.load(str(self._draft_decode_path), option=draft_option)
        self.timings["load_draft"] = time.perf_counter() - started

        self.draft_block = int(self._input_shape(self.draft_decode, "noise_embedding")[1])
        self.num_draft_tokens = int(self.draft_decode.get_output_info("draft_token_ids").shape[1])
        if self.num_draft_tokens + 1 != self.verify_length:
            raise ValueError(f"draft tokens {self.num_draft_tokens} do not match verify length {self.verify_length}")
        hidden_shape = self.prefill.get_output_info("target_hidden").shape
        self.hidden_size = int(hidden_shape[-1])
        self.context_chunk = int(self._input_shape(self.draft_context, "target_hidden")[1])
        self.draft_cache_length = int(self._input_shape(self.draft_decode, "attn_mask")[-1])
        # Sliding window: on overflow the draft cache is rebuilt from the newest
        # draft_window_keep target hidden states, so draft positions stay local.
        self.draft_window_keep = self.draft_cache_length // 2
        self._draft_hidden = np.zeros((self.draft_cache_length, self.hidden_size), dtype=np.float16)
        self._draft_past = 0
        self._bind_draft_caches()

    def _bind_target_caches(self) -> None:
        # Same as qwen3.5 DFlash: each local state owns 1 + verify_length buffers.
        # Prefill and every per-step verify snapshot write to their own free buffer,
        # so committing a step only switches the active index, with no device copy.
        self.verify_length = int(self._input_shape(self.decode, self.decode.get_input_name(0))[1])
        prefill_outputs = self._output_names(self.prefill)
        decode_outputs = self._output_names(self.decode)
        self._local_state_buffers = {}
        self._local_state_outputs = {}
        self._local_state_active = {}
        self._decode_step_outputs = {}
        for index in range(self.prefill.get_num_inputs()):
            name = self.prefill.get_input_name(index)
            if "model_layers" in name:
                self.decode.set_dev_input(name, self.prefill.get_dev_input(name))
                continue
            if name.startswith("past_conv_cache_"):
                stem = name.replace("past_conv_cache_", "conv_cache_out_")
            elif name.startswith("past_recurrent_state_"):
                stem = name.replace("past_recurrent_state_", "recurrent_state_out_")
            else:
                continue
            steps = tuple(f"{stem}_{step}" for step in range(self.verify_length) if f"{stem}_{step}" in decode_outputs)
            if len(steps) != self.verify_length:
                raise RuntimeError(f"{name} is missing per-step decode snapshots")
            first = self.prefill.get_dev_input(name)
            self._local_state_buffers[name] = (first, *(first.clone(auto_copy=False) for _ in steps))
            # prefill_recurrent_state_uses_cache: prefill has no recurrent_state_out_*
            # and updates the active recurrent buffer in place.
            if stem in prefill_outputs:
                self._local_state_outputs[name] = stem
            self._local_state_active[name] = 0
            self._decode_step_outputs[name] = steps
        self._prefill_state_next = {}
        self._decode_state_index = {}
        self._rebind_local_states()
        self._load_draft()

    def _rebind_local_states(self) -> None:
        for name, buffers in self._local_state_buffers.items():
            active = self._local_state_active[name]
            free = [index for index in range(len(buffers)) if index != active]
            self.prefill.set_dev_input(name, buffers[active])
            self.decode.set_dev_input(name, buffers[active])
            if name in self._local_state_outputs:
                self.prefill.set_dev_output(self._local_state_outputs[name], buffers[free[0]])
                self._prefill_state_next[name] = free[0]
            for output, index in zip(self._decode_step_outputs[name], free):
                self.decode.set_dev_output(output, buffers[index])
            self._decode_state_index[name] = dict(zip(self._decode_step_outputs[name], free))

    def _commit_local_states(self, model) -> None:
        del model
        self._local_state_active.update(self._prefill_state_next)
        self._rebind_local_states()

    def clear_session(self) -> None:
        for name, buffers in self._local_state_buffers.items():
            for tensor in buffers:
                tensor.buffer().memset(0)
            self._local_state_active[name] = 0
        self._rebind_local_states()

    def _bind_draft_caches(self) -> None:
        # Same ping-pong as qwen3.5 DFlash: past and present stay on different buffers.
        self._draft_layers = []
        self._draft_cache_buffers = {}
        self._draft_cache_active = {}
        for index in range(self.draft_context.get_num_inputs()):
            name = self.draft_context.get_input_name(index)
            if not name.startswith("past_key_cache_"):
                continue
            layer = name.removeprefix("past_key_cache_")
            value = f"past_value_cache_{layer}"
            self._draft_layers.append((name, value, f"present_key_cache_{layer}", f"present_value_cache_{layer}"))
        for past, present in (
            (past_name, present_name)
            for past_k, past_v, present_k, present_v in self._draft_layers
            for past_name, present_name in ((past_k, present_k), (past_v, present_v))
        ):
            current = self.draft_context.get_dev_input(past)
            other = self.draft_context.get_dev_output(present)
            self._draft_cache_buffers[past] = (current, other)
            self._draft_cache_active[past] = 0
        self._rebind_draft_caches()

    def _rebind_draft_caches(self) -> None:
        for past_k, past_v, present_k, present_v in self._draft_layers:
            for past, present in ((past_k, present_k), (past_v, present_v)):
                active = self._draft_cache_active[past]
                buffers = self._draft_cache_buffers[past]
                current = buffers[active]
                nxt = buffers[1 - active]
                self.draft_context.set_dev_input(past, current)
                self.draft_context.set_dev_output(present, nxt)
                self.draft_context_decode.set_dev_input(past, current)
                self.draft_context_decode.set_dev_output(present, nxt)
                self.draft_decode.set_dev_input(past, current)

    def _commit_draft_caches(self) -> None:
        # This graph updates the past KV input in place. present_* is not the
        # cumulative cache, so swapping to it drops the context the draft reads.
        return

    def _run_named(self, model, outputs: tuple[str, ...]):
        model.run()
        model.sync()
        return tuple(model.get_output(name).numpy() for name in outputs)

    def _feed_draft_context(self, model, hidden: np.ndarray, past: int, valid: int) -> None:
        capacity = int(self._input_shape(model, "target_hidden")[1])
        padded = np.zeros((1, capacity, self.hidden_size), dtype=np.float16)
        padded[:, :valid] = np.asarray(hidden, dtype=np.float16).reshape(1, valid, self.hidden_size)
        self._set_input(model, "target_hidden", padded)
        self._set_input(model, "past_seq_length", np.array([past], dtype=np.int32))
        self._set_input(model, "current_input_length", np.array([valid], dtype=np.int32))
        started = time.perf_counter()
        model.run()
        model.sync()
        self._commit_draft_caches()
        self.timings["draft_context"] = self.timings.get("draft_context", 0.0) + time.perf_counter() - started

    def _reset_draft_cache(self) -> None:
        for name, buffers in self._draft_cache_buffers.items():
            for tensor in buffers:
                tensor.buffer().memset(0)
            self._draft_cache_active[name] = 0
        self._rebind_draft_caches()
        self._draft_past = 0

    def _append_draft_context(self, model, hidden: np.ndarray) -> None:
        hidden = np.asarray(hidden, dtype=np.float16).reshape(-1, self.hidden_size)
        valid = hidden.shape[0]
        if self._draft_past + valid + self.draft_block <= self.draft_cache_length:
            self._feed_draft_context(model, hidden, self._draft_past, valid)
            self._draft_hidden[self._draft_past : self._draft_past + valid] = hidden
            self._draft_past += valid
            return
        # The draft KV is indexed by absolute slot, so slide by re-encoding the
        # newest hidden states from slot 0. RoPE is relative, so shifting every
        # position by the same offset keeps the attention pattern.
        tail = np.concatenate([self._draft_hidden[: self._draft_past], hidden])[-self.draft_window_keep :]
        started = time.perf_counter()
        self._reset_draft_cache()
        for start in range(0, tail.shape[0], self.context_chunk):
            chunk = tail[start : start + self.context_chunk]
            self._feed_draft_context(self.draft_context, chunk, start, chunk.shape[0])
        self._draft_hidden[: tail.shape[0]] = tail
        self._draft_past = tail.shape[0]
        self.timings["draft_slide"] = self.timings.get("draft_slide", 0.0) + time.perf_counter() - started
        self.timings["draft_slides"] = self.timings.get("draft_slides", 0) + 1

    def _draft_mask(self, past: int) -> np.ndarray:
        # The decode graph reads an absolute KV index, so only positions that
        # hold context are visible. _append_draft_context keeps past + block in the window.
        mask = np.full((1, self.draft_cache_length), ATTN_FILL, dtype=np.float16)
        visible = min(self.draft_cache_length, past + self.draft_block)
        mask[:, :visible] = np.float16(0)
        return mask

    def _propose(self, anchor: int, past: int) -> list[int]:
        ids = np.full((self.draft_block,), self.noise_token_id, dtype=np.int64)
        ids[0] = anchor
        noise = torch.nn.functional.embedding(torch.tensor(ids, dtype=torch.long), self.embedding_weight)
        self._set_input(self.draft_decode, "noise_embedding", noise.reshape(1, self.draft_block, -1))
        self._set_input(self.draft_decode, "past_seq_length", np.array([past], dtype=np.int32))
        self._set_input(self.draft_decode, "current_input_length", np.array([self.draft_block], dtype=np.int32))
        self._set_input(self.draft_decode, "anchor_token_id", np.array([anchor], dtype=np.int32))
        self._set_input(self.draft_decode, "attn_mask", self._draft_mask(past))
        started = time.perf_counter()
        tokens = self._run_named(self.draft_decode, ("draft_token_ids",))[0]
        self.timings["draft"] = self.timings.get("draft", 0.0) + time.perf_counter() - started
        return [int(token) for token in np.asarray(tokens).reshape(-1)[: self.num_draft_tokens]]

    def _verify(self, anchor: int, draft: list[int], past: int, position_base: int):
        tokens = [anchor, *draft]
        current = len(tokens)
        ids = np.full((self.verify_length,), self.pad_token_id, dtype=np.int64)
        ids[:current] = tokens
        embeds = torch.nn.functional.embedding(torch.tensor(ids, dtype=torch.long), self.embedding_weight)
        # Qwen3_5SpecDecodeV2Model uses raw past positions for the fixed verify block.
        # MiniCPM adds the canvas RoPE delta only to those positions.
        positions = position_base + np.arange(self.verify_length, dtype=np.int32)
        mask = np.zeros((1, self.verify_length), dtype=np.float16)
        mask[0, :current] = 1
        values = (
            embeds.reshape(1, self.verify_length, -1),
            positions,
            positions.copy(),
            positions.copy(),
            np.array([past], dtype=np.int32),
            np.array([current], dtype=np.int32),
            mask,
        )
        for index, value in enumerate(values):
            self._set_input(self.decode, self.decode.get_input_name(index), value)
        started = time.perf_counter()
        self.decode.run()
        self.decode.sync()
        self.timings["verify"] = self.timings.get("verify", 0.0) + time.perf_counter() - started
        logits = self.decode.get_output("logits").numpy()
        hidden = self.decode.get_output("target_hidden").numpy()
        predicted = [int(np.asarray(logits[0, index]).argmax()) for index in range(current)]
        return predicted, hidden

    def _commit_verify_states(self, accepted_steps: int) -> None:
        # Match Qwen3_5SpecDecodeV2Model: snapshot accepted_steps-1 becomes the
        # next decode cache. It already lives in a private buffer, so just activate it.
        step = max(accepted_steps - 1, 0)
        for name, outputs in self._decode_step_outputs.items():
            self._local_state_active[name] = self._decode_state_index[name][outputs[step]]
        self._rebind_local_states()

    def _prefill_text(self, input_ids, embeds, position_ids):
        input_length = int(input_ids.shape[1])
        logits = None
        current = 0
        prefill_ms = 0.0
        for start in range(0, input_length, self.prefill_length):
            end = min(start + self.prefill_length, input_length)
            current = end - start
            chunk = torch.zeros(1, self.prefill_length, self.embedding_size, dtype=embeds.dtype)
            chunk[:, :current] = embeds[:, start:end]
            positions = torch.zeros((3, 1, self.prefill_length), dtype=torch.int32)
            positions[:, :, :current] = position_ids[:, :, start:end]
            if current < self.prefill_length:
                positions[:, :, current:] = positions[:, :, current - 1 : current]
            mask = np.zeros((1, self.prefill_length), dtype=np.float16)
            mask[0, :current] = 1
            tensors = (
                chunk,
                positions[0],
                positions[1],
                positions[2],
                np.array([start], dtype=np.int32),
                np.array([current], dtype=np.int32),
                mask,
            )
            started = time.perf_counter()
            for index, value in enumerate(tensors):
                self._set_input(self.prefill, self.prefill.get_input_name(index), value)
            self.prefill.run()
            self.prefill.sync()
            self._commit_local_states(self.prefill)
            prefill_ms += time.perf_counter() - started
            logits = self.prefill.get_output("logits").numpy()
            hidden = self.prefill.get_output("target_hidden").numpy()[:, :current]
            self._append_draft_context(self.draft_context, hidden)
        self.timings["prefill"] = prefill_ms
        self.timings["prefill_infer"] = prefill_ms
        self.timings["input_tokens"] = input_length
        # Spec-decode prefill keeps every position. The next token is the last valid row.
        if logits.shape[1] == 1:
            row = logits[:, :1]
        else:
            row = logits[:, current - 1 : current]
        return self._sample(row)

    def _emit(self, generated: list[int]):
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        if "</think>" in text:
            text = text.split("</think>", 1)[-1].lstrip("\n")
        elif "<think>" in text:
            text = ""
        return text.replace("<|im_end|>", "")

    def generate(
        self,
        prompt: str,
        *,
        images=None,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
        enable_thinking: bool = False,
    ):
        if not prompt or max_new_tokens <= 0:
            raise ValueError("prompt and max_new_tokens must be non-empty / positive")
        if images is None:
            images = []
        elif isinstance(images, (str, Path)):
            images = [str(images)]
        else:
            images = [str(image) for image in images]

        self.clear_session()
        # clear_session only rebinds the ping-pong slot. Prefill reads the
        # active buffer, so zero it before the first chunk.
        for buffers in self._local_state_buffers.values():
            for tensor in buffers:
                tensor.buffer().memset(0)
        self._reset_draft_cache()
        self.timings["draft_context"] = 0.0
        self.timings["draft_slide"] = 0.0
        self.timings["draft_slides"] = 0
        self.timings["draft"] = 0.0
        self.timings["verify"] = 0.0
        input_ids, embeds, vision_units, position_ids, rope_deltas = self._preprocess(
            prompt, images, system_prompt, enable_thinking
        )
        input_length = int(input_ids.shape[1])
        if input_length + self.verify_length > self.context_max_length:
            raise ValueError(f"input length {input_length} exceeds context {self.context_max_length}")

        vision_outputs = []
        vision_ms = 0.0
        for capacity, tensors, effective in vision_units:
            output, elapsed = self._run_vision(capacity, tensors)
            vision_ms += elapsed
            vision_outputs.append((output, effective))
            print(f"visual gear m{capacity}: {effective} tokens", flush=True)
        if vision_outputs:
            self._merge_vision(input_ids, embeds, vision_outputs)
        self.timings["vision"] = vision_ms
        self.timings["vision_infer"] = vision_ms
        self.timings["num_images"] = len(images)

        token = self._prefill_text(input_ids, embeds, position_ids)
        generated = []
        rounds = proposed = accepted_draft = verify_tokens = 0
        context = input_length
        rope_delta = int(rope_deltas[0, 0].item())

        def emit():
            text = self._emit(generated)
            if text and not text.endswith("\ufffd"):
                yield text

        while len(generated) < max_new_tokens and context + self.verify_length <= self.context_max_length:
            if token in self.stop_token_ids:
                break
            generated.append(token)
            yield from emit()
            if len(generated) >= max_new_tokens:
                break
            draft = self._propose(token, self._draft_past)
            predicted, hidden = self._verify(token, draft, context, context + rope_delta)
            accepted = 0
            for guess, truth in zip(draft, predicted):
                if guess != truth:
                    break
                accepted += 1
            rounds += 1
            proposed += len(draft)
            accepted_draft += accepted
            verify_tokens += len(predicted)
            emitted_draft = []
            stop_in_draft = False
            for draft_token in draft[:accepted]:
                if len(generated) + len(emitted_draft) >= max_new_tokens:
                    break
                emitted_draft.append(draft_token)
                if draft_token in self.stop_token_ids:
                    stop_in_draft = True
                    break
            # Snapshots follow the verified block, including a rejected draft token
            # whose correction is the next anchor. Truncating output must not rewind that state.
            committed_steps = accepted + 1
            self._commit_verify_states(committed_steps)
            self._append_draft_context(self.draft_context_decode, hidden[:, :committed_steps])
            context += committed_steps
            generated.extend(emitted_draft)
            yield from emit()
            if stop_in_draft or len(generated) >= max_new_tokens:
                break
            bonus = predicted[len(emitted_draft)]
            if bonus in self.stop_token_ids:
                break
            token = bonus

        self.timings["decode"] = self.timings["draft"] + self.timings["verify"]
        self.timings["decode_infer"] = self.timings["decode"]
        self.timings["output_tokens"] = len(generated)
        self.timings["rounds"] = rounds
        self.timings["proposed_tokens"] = proposed
        self.timings["verify_tokens"] = verify_tokens
        self.timings["accepted_draft_tokens"] = accepted_draft

    def print_perf(self) -> None:
        _print_dspark_perf(self.timings)


def _resolve_embedding(args: argparse.Namespace, artifact_dir: Path) -> None:
    for candidate in (artifact_dir / "hmquant" / "quant_embedding.pt", artifact_dir / "quant_embedding.pt"):
        if candidate.is_file():
            args.embedding_path = str(candidate)
            return
    matches = sorted(MODEL_DIR.glob("quant_model/**/quant_embedding.pt"))
    if not matches:
        raise FileNotFoundError(f"quant_embedding.pt not found under {artifact_dir} or quant_model")
    args.embedding_path = str(matches[-1])


def get_args() -> argparse.ArgumentParser:
    parser = _base_args()
    parser.description = "MiniCPM-V 4.7 dynamic ViT inference on Houmo XH2"
    parser.set_defaults(downsample_mode="16x")
    parser.add_argument(
        "--off_load",
        action="store_true",
        help="unload the visual model after each unit; keep it loaded by default",
    )
    parser.add_argument(
        "--dspark",
        action="store_true",
        help="use DSpark speculative decoding; download with get_model.py --dspark first",
    )
    return parser


def _resolve_dspark(args: argparse.Namespace) -> dict | None:
    if not args.dspark:
        return None
    with Path(args.config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    try:
        dspark = config["model_configs"][args.model_name][args.model_size].get("dspark")
    except KeyError as error:
        raise ValueError(f"unsupported model configuration: {args.model_name}-{args.model_size}") from error
    if args.model_size != "35b-a3b" or not dspark:
        raise ValueError(f"--dspark only supports {args.model_name}-35b-a3b, got {args.model_name}-{args.model_size}")
    return dspark


def main() -> None:
    args = get_args().parse_args()
    explicit_embedding = args.embedding_path is not None
    args = _resolve_args(args)
    dspark = _resolve_dspark(args)
    artifact_dir = Path(args.model_dir) if args.model_dir else OUTPUT_DIR
    prefix = f"{args.model_name}-{args.model_size}"
    # Text-only runs (the pre-compiled package, test.sh) have no dynamic gears.
    gears = discover_visual_gears(artifact_dir, prefix, args.downsample_mode) if args.image_path else {}
    if not explicit_embedding:
        _resolve_embedding(args, artifact_dir)
    kwargs = dict(
        visual_gears=gears,
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        embedding_path=args.embedding_path,
        tokenizer_path=args.tokenizer_dir,
        downsample_mode=args.downsample_mode,
        max_slice_nums=args.max_slice_nums,
        ndevice=args.ndevice,
        off_load=args.off_load,
        do_sample=not args.greedy,
        temperature=args.temperature,
        seed=args.seed,
    )
    if dspark:
        model = HmMiniCPMV47DSpark(
            draft_context_path=artifact_dir / f"{prefix}_dflash_draft_context.hmm",
            draft_context_decode_path=artifact_dir / f"{prefix}_dflash_draft_context_decode.hmm",
            draft_decode_path=artifact_dir / f"{prefix}_dflash_draft_decode.hmm",
            noise_token_id=int(dspark.get("noise_token_id", NOISE_TOKEN_ID)),
            **kwargs,
        )
    else:
        model = HmMiniCPMV47Dynamic(**kwargs)
    if gears:
        print(f"visual gears ({args.downsample_mode}): {', '.join(f'm{capacity}' for capacity in gears)}")
    if dspark:
        print(f"dspark verify={model.verify_length} draft={model.num_draft_tokens} block={model.draft_block}")
    print(f"\033[1;95m\nQ: {args.question}\nA: ", end="", flush=True)
    emitted = ""
    for text in model.generate(
        args.question,
        images=args.image_path,
        max_new_tokens=args.max_new_tokens,
        system_prompt=args.system_prompt,
        enable_thinking=args.enable_thinking,
    ):
        print(f"\033[1;95m{text[len(emitted):]}", end="", flush=True)
        emitted = text
    print()
    if args.perf:
        model.print_perf()


if __name__ == "__main__":
    main()
