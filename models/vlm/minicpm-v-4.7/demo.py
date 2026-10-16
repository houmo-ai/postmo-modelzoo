#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   MiniCPM-V 4.7 inference demo using Houmo HMM graphs.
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
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from mrope_minicpmv4_7 import get_rope_index

os.environ.setdefault("TORCHAO_FORCE_SKIP_LOADING_SO_FILES", "1")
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
TOKEN_CAPACITY = 1536
POSITIONS_PER_SIDE = 70
STOP_TOKEN_IDS = {248044, 248046}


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


def _position_ids(height: int, width: int, window_index: np.ndarray) -> np.ndarray:
    rows = np.floor(np.arange(height) * POSITIONS_PER_SIDE / height).astype(np.int32)
    cols = np.floor(np.arange(width) * POSITIONS_PER_SIDE / width).astype(np.int32)
    base = rows[:, None] * POSITIONS_PER_SIDE + cols[None, :]
    output = np.zeros((1, TOKEN_CAPACITY), dtype=np.int32)
    output[0, : height * width] = base.reshape(-1)[window_index]
    return output


def build_vision_inputs(pixel_values: np.ndarray, target_size, downsample_mode: str):
    height, width = map(int, target_size)
    patch_count = height * width
    if patch_count > TOKEN_CAPACITY:
        raise ValueError(f"visual unit [{height}, {width}] exceeds capacity {TOKEN_CAPACITY}")
    expected = (1, 3, PATCH_SIZE, patch_count * PATCH_SIZE)
    if tuple(pixel_values.shape) != expected:
        raise ValueError(f"unexpected packed pixel shape {pixel_values.shape}, expected {expected}")
    window_index = _window_index(height, width, downsample_mode)
    patches = pixel_values.reshape(1, 3, PATCH_SIZE, patch_count, PATCH_SIZE)
    reordered = patches[:, :, :, window_index, :].reshape(1, 3, PATCH_SIZE, -1)
    padded = np.zeros((1, 3, PATCH_SIZE, TOKEN_CAPACITY * PATCH_SIZE), dtype=np.float16)
    padded[..., : reordered.shape[-1]] = reordered.astype(np.float16)
    neg_inf = np.finfo(np.float16).min
    pre_bias = np.full((1, 1, 1, TOKEN_CAPACITY), neg_inf, dtype=np.float16)
    pre_bias[..., :patch_count] = 0
    tensors = [padded, _position_ids(height, width, window_index), pre_bias]
    divisor = 4
    if downsample_mode == "16x":
        post_bias = np.full((1, 1, 1, TOKEN_CAPACITY // 4), neg_inf, dtype=np.float16)
        post_bias[..., : patch_count // 4] = 0
        tensors.append(post_bias)
        divisor = 16
    return tensors, patch_count // divisor


def split_vision_units(packed_pixels: np.ndarray, target_sizes: np.ndarray, downsample_mode: str):
    units = []
    offset = 0
    for target_size in target_sizes:
        height, width = map(int, target_size)
        packed_width = height * width * PATCH_SIZE
        tensors, effective = build_vision_inputs(
            packed_pixels[..., offset : offset + packed_width], target_size, downsample_mode
        )
        units.append((tensors, effective))
        offset += packed_width
    if offset != packed_pixels.shape[-1]:
        raise ValueError(f"packed pixels consumed {offset}, actual width is {packed_pixels.shape[-1]}")
    return units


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

        self.vision = None
        self.timings["load_vision"] = 0.0
        if vision_path is not None:
            started = time.perf_counter()
            vision_manager = tcim.runtime.DevManager(device_ids, "Xh2HalBackend")
            self.vision = tcim.runtime.load(
                str(vision_path),
                option=tcim.runtime.Option(tcim.runtime.WeightManager(vision_manager)),
            )
            self.timings["load_vision"] = time.perf_counter() - started

        prefill_shape = self.prefill.get_input_info(self.prefill.get_input_name(0)).shape
        self.prefill_length = int(prefill_shape[1])
        self.embedding_size = int(prefill_shape[2])
        self.context_max_length = int(self.decode.get_input_info(self.decode.get_input_name(7)).shape[2])
        self._bind_caches()
        self._set_input(self.decode, self.decode.get_input_name(5), np.array([1], dtype=np.int32))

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
        for index in range(self.prefill.get_num_inputs()):
            name = self.prefill.get_input_name(index)
            if "model_layers" in name:
                self.decode.set_dev_input(name, self.prefill.get_dev_input(name))
            elif "conv_cache" in name:
                output = name.replace("past_conv_cache_", "conv_cache_out_")
                cache = self.prefill.get_dev_input(name)
                if output in prefill_outputs:
                    self.prefill.set_dev_output(output, cache)
                self.decode.set_dev_input(name, cache)
                if output in decode_outputs:
                    self.decode.set_dev_output(output, cache)
            elif "recurrent_state" in name:
                output = name.replace("past_recurrent_state_", "recurrent_state_out_")
                cache = self.prefill.get_dev_input(name)
                if output in prefill_outputs:
                    self.prefill.set_dev_output(output, cache)
                self.decode.set_dev_input(name, cache)
                if output in decode_outputs:
                    self.decode.set_dev_output(output, cache)

    def clear_session(self) -> None:
        for index in range(self.prefill.get_num_inputs()):
            name = self.prefill.get_input_name(index)
            if "conv_cache" not in name and "recurrent_state" not in name:
                continue
            info = self.prefill.get_dev_input(name).info
            zeros = np.zeros(info.shape, dtype=np.float16)
            self._set_input(self.prefill, name, zeros)
            self._set_input(self.decode, name, zeros)

    def _sample(self, logits: np.ndarray) -> int:
        scores = np.asarray(logits).reshape(-1, logits.shape[-1])[-1].astype(np.float32, copy=False)
        if not self.do_sample:
            return int(scores.argmax())
        scores = scores / self.temperature
        scores -= scores.max()
        probabilities = np.exp(scores)
        probabilities /= probabilities.sum()
        return int(self.rng.choice(probabilities.size, p=probabilities))

    def _run(self, model) -> np.ndarray:
        model.run()
        model.sync()
        return model.get_output(model.get_output_name(0)).numpy()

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
        embeds = F.embedding(input_ids, self.embedding_weight)
        vision_units = []
        if images:
            vision_units = split_vision_units(
                inputs["pixel_values"].detach().cpu().numpy(),
                inputs["target_sizes"].detach().cpu().numpy(),
                self.downsample_mode,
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
        if vision_units and self.vision is None:
            raise RuntimeError("image input requires a vision model")
        for tensors, effective in vision_units:
            started = time.perf_counter()
            for index, value in enumerate(tensors):
                self._set_input(self.vision, self.vision.get_input_name(index), value)
            output = self._run(self.vision)
            vision_ms += time.perf_counter() - started
            vision_outputs.append((output, effective))
        if vision_outputs:
            self._merge_vision(input_ids, embeds, vision_outputs)
        self.timings["vision"] = vision_ms
        self.timings["vision_infer"] = vision_ms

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
            embedding = F.embedding(torch.tensor([[token]], dtype=torch.long), self.embedding_weight)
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

    def print_perf(self) -> None:
        input_tokens = max(int(self.timings.get("input_tokens", 0)), 1)
        output_tokens = max(int(self.timings.get("output_tokens", 0)), 1)

        def row(name, key):
            seconds = float(self.timings.get(key, 0.0))
            millis = seconds * 1000
            speed = ""
            if key == "prefill":
                speed = f"  {input_tokens / seconds:.2f} tps" if seconds else ""
            elif key == "decode":
                speed = f"  {output_tokens / seconds:.2f} tps" if seconds else ""
            print(f"{name:<16} {millis:10.3f} ms{speed}")

        print("\nperf")
        row("load vision", "load_vision")
        row("load prefill", "load_prefill")
        row("load decode", "load_decode")
        row("vision", "vision")
        row("prefill", "prefill")
        row("decode", "decode")


def get_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniCPM-V 4.7 image inference on Houmo XH2")
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--question", default=None)
    parser.add_argument("--model_name", default=None)
    parser.add_argument("--model_size", default=None)
    parser.add_argument("--model-dir", dest="model_dir", default=None)
    parser.add_argument("--image-path", dest="image_path", nargs="+", default=None)
    parser.add_argument("--system-prompt", dest="system_prompt", default=None)
    parser.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=50)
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
    parser.add_argument("--vit-path", dest="vision_path", default=None)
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
    if args.vision_path is None and args.image_path:
        args.vision_path = str(artifact_dir / f"{prefix}_visual_{args.downsample_mode}.hmm")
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


def main() -> None:
    args = _resolve_args(get_args().parse_args())
    model = HmMiniCPMV47(
        prefill_path=args.prefill_path,
        decode_path=args.decode_path,
        vision_path=args.vision_path if args.image_path else None,
        embedding_path=args.embedding_path,
        tokenizer_path=args.tokenizer_dir,
        downsample_mode=args.downsample_mode,
        max_slice_nums=args.max_slice_nums,
        ndevice=args.ndevice,
        do_sample=not args.greedy,
        temperature=args.temperature,
        seed=args.seed,
    )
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
