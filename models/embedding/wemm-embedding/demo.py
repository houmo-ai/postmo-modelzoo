# Copyright (c) 2026 HOUMO AI
#
# File: demo.py
# Description:
#   WeMM-Embedding inference demo on HOUMO XH2 devices with tcim_lite.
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

"""Run multimodal WeMM-Embedding retrieval on HOUMO XH2 devices.

The inference pipeline has four main stages:

1. Convert text, image, and video inputs into Qwen-compatible tensors.
2. Encode visual patches with the smallest HMM visual gear that can hold them.
3. Insert visual features into token embeddings and run the prefill HMM in chunks.
4. L2-normalize the pooled embeddings and rank documents by cosine similarity.

The visual and prefill HMMs are independent models with separate weights. The
token embedding table and Hugging Face processor remain on the host.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import tcim_lite as tcim
import torch
import torch.nn as nn
import torch.nn.functional as F
from hmatc.utils.utils import first_not_none, get_model_configs
from loguru import logger
from postmo_engine.perf import PerfTracker
from transformers import AutoProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import (
    Qwen2VLImageProcessor,
)
from wemm_visual_preprocess import (
    VISUAL_INPUT_NAMES,
    capped_video_nframes,
    configure_visual_processor,
    prepare_visual_inputs,
    select_gear,
    split_visual_patches,
    video_frame_grids,
)

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"
SCRIPT_DIR = Path(__file__).resolve().parent
IMODELZOO_ROOT = SCRIPT_DIR.parents[2]
HOUMO_EXAMPLES_PATH = Path(
    os.getenv("HOUMO_EXAMPLES_PATH", str(IMODELZOO_ROOT))
).expanduser()

DEFAULT_CONFIG_PATH = SCRIPT_DIR / "config.yaml"
PERF_ROOT = "embedding"
DEFAULT_DOCUMENT_IMAGE = HOUMO_EXAMPLES_PATH / "data" / "pic" / "beach.jpeg"
DEFAULT_DOCUMENT_VIDEO = HOUMO_EXAMPLES_PATH / "data" / "video" / "beach.mp4"
TEXT = "A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust."


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def visual_component_name(path: Path) -> str:
    """Return the performance/component name encoded in a visual HMM filename."""
    match = re.search(r"(?:^|_)visual_m(\d+)(?:_|\.|$)", path.name)
    if match is None:
        raise ValueError(f"Visual HMM filename must contain 'visual_m<gear>': {path}")
    return f"visual_m{int(match.group(1))}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run WeMM-Embedding on HOUMO XH2 devices",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # fmt: off
    parser.add_argument("--config", dest="config_path", default=str(DEFAULT_CONFIG_PATH), help="path to config.yaml")
    parser.add_argument("--model_name", default=None, help="model name")
    parser.add_argument("--model_size", choices=("2b", "4b", "9b"), default=None, help="model size")
    parser.add_argument("--prefill_path", default=None, help="Prefill HMM path")
    parser.add_argument("--visual_paths", nargs="+", default=None, help="Visual gear HMM paths")
    parser.add_argument("--embedding_path", default=None, help="Token embedding path")
    parser.add_argument("--tokenizer_dir", default=None, help="Tokenizer and HF config directory")
    parser.add_argument("--devices", nargs="+", type=int, default=[0], metavar="ID", help="HOUMO device IDs used for deployment")
    parser.add_argument("--video_nframes", type=int, default=None, help="override automatic video frame sampling")
    parser.add_argument("--query", "--text", dest="queries", nargs="+", default=["A woman playing with her dog on a beach at sunset.", "Pet owner training dog outdoors near water.", "Woman surfing on waves during a sunny day.", "City skyline view from a high-rise building at night.", "A woman high-fives her golden labrador before hugging it on the beach at sunset."], help="text queries; --text is a compatible alias")
    parser.add_argument("--document_text", nargs="*", default=[TEXT], help="index-aligned text document sources; use an empty string or null as a placeholder")
    parser.add_argument("--document_image", "--image", dest="document_images", nargs="*", default=[str(DEFAULT_DOCUMENT_IMAGE)], help="index-aligned image document paths; use an empty string or null as a placeholder")
    parser.add_argument("--document_video", "--video", dest="document_videos", nargs="*", default=[str(DEFAULT_DOCUMENT_VIDEO)], help="index-aligned video document paths; use an empty string or null as a placeholder")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--output", default="hmm_retrieval_results.json", help="write the retrieval report to a JSON file")
    # fmt: on
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    if not model_config:
        raise ValueError(
            f"No model configuration found for model_name={args.model_name!r}, "
            f"model_size={args.model_size!r} in {args.config_path}"
        )
    if not args.devices:
        raise ValueError("--devices requires at least one device ID")
    if any(device < 0 for device in args.devices):
        raise ValueError("--devices only accepts non-negative device IDs")
    if len(set(args.devices)) != len(args.devices):
        raise ValueError("--devices does not accept duplicate device IDs")

    output_dir = SCRIPT_DIR / "output" / HOUMO_TARGET
    size_specific_hmquant_dir = output_dir / f"hmquant_{args.model_size}"
    legacy_hmquant_dir = output_dir / "hmquant"
    hmquant_dir = (
        size_specific_hmquant_dir
        if size_specific_hmquant_dir.is_dir()
        else legacy_hmquant_dir
    )
    model_prefix = f"{args.model_name}-{args.model_size}"
    model_suffix = ".hmms" if len(args.devices) > 1 else ".hmm"
    args.prefill_path = first_not_none(
        args.prefill_path, output_dir / f"{model_prefix}_prefill{model_suffix}"
    )
    if args.visual_paths is None:
        args.visual_paths = sorted(
            output_dir.glob(f"{model_prefix}_visual_m*{model_suffix}"),
            key=lambda path: int(visual_component_name(path).removeprefix("visual_m")),
        )
        if not args.visual_paths:
            raise FileNotFoundError(
                f"No visual gear HMM files found for {model_prefix!r} in {output_dir}"
            )
    args.embedding_path = first_not_none(
        args.embedding_path, hmquant_dir / "quant_embedding.pt"
    )
    args.tokenizer_dir = first_not_none(args.tokenizer_dir, hmquant_dir / "hf_config")
    return args


def load_embedding(path: Path) -> nn.Embedding:
    """Load the host-side token embedding table exported by PTQ."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, nn.Embedding):
        embedding = state
    elif isinstance(state, Mapping) and isinstance(state.get("weight"), torch.Tensor):
        weight = state["weight"]
        embedding = nn.Embedding(weight.shape[0], weight.shape[1], _weight=weight)
    else:
        raise TypeError(f"Unsupported token embedding format: {type(state).__name__}")
    return embedding.eval().to(dtype=torch.float16)


def get_rope_index(
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Build Qwen multimodal RoPE indices for text, image, and video tokens.

    Text uses ordinary sequential positions. Vision tokens use independent
    temporal, height, and width coordinates after spatial merging.
    """
    if image_grid_thw is None and video_grid_thw is None:
        if attention_mask is None:
            positions = torch.arange(input_ids.shape[1])
            return positions.view(1, 1, -1).expand(3, input_ids.shape[0], -1)
        positions = attention_mask.long().cumsum(-1) - 1
        positions.masked_fill_(attention_mask == 0, 1)
        return positions.unsqueeze(0).expand(3, -1, -1)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    if video_grid_thw is not None:
        # Qwen3-VL inserts one vision marker for each temporal video patch.
        video_grid_thw = torch.repeat_interleave(
            video_grid_thw, video_grid_thw[:, 0], dim=0
        ).clone()
        video_grid_thw[:, 0] = 1
    position_ids = torch.ones(3, *input_ids.shape, dtype=input_ids.dtype)
    image_index = video_index = 0
    for batch_index, ids in enumerate(input_ids):
        ids = ids[attention_mask[batch_index] == 1]
        starts = torch.argwhere(ids == vision_start_token_id).squeeze(1)
        vision_tokens = ids[starts + 1]
        image_count = int((vision_tokens == image_token_id).sum().item())
        video_count = int((vision_tokens == video_token_id).sum().item())
        tokens = ids.tolist()
        chunks: list[torch.Tensor] = []
        start = 0
        remaining_images, remaining_videos = image_count, video_count
        for _ in range(image_count + video_count):
            image_end = (
                tokens.index(image_token_id, start)
                if remaining_images
                else len(tokens) + 1
            )
            video_end = (
                tokens.index(video_token_id, start)
                if remaining_videos
                else len(tokens) + 1
            )
            if image_end < video_end:
                temporal, height, width = image_grid_thw[image_index].tolist()
                image_index += 1
                remaining_images -= 1
                end = image_end
            else:
                temporal, height, width = video_grid_thw[video_index].tolist()
                video_index += 1
                remaining_videos -= 1
                end = video_end
            grid_h = height // spatial_merge_size
            grid_w = width // spatial_merge_size
            text_length = end - start
            offset = int(chunks[-1].max().item()) + 1 if chunks else 0
            chunks.append(torch.arange(text_length).view(1, -1).expand(3, -1) + offset)
            time_ids = (
                torch.arange(temporal).view(-1, 1).expand(-1, grid_h * grid_w).flatten()
            )
            height_ids = (
                torch.arange(grid_h)
                .view(1, -1, 1)
                .expand(temporal, -1, grid_w)
                .flatten()
            )
            width_ids = (
                torch.arange(grid_w)
                .view(1, 1, -1)
                .expand(temporal, grid_h, -1)
                .flatten()
            )
            chunks.append(
                torch.stack((time_ids, height_ids, width_ids)) + text_length + offset
            )
            start = end + temporal * grid_h * grid_w
        if start < len(tokens):
            offset = int(chunks[-1].max().item()) + 1 if chunks else 0
            text_length = len(tokens) - start
            chunks.append(torch.arange(text_length).view(1, -1).expand(3, -1) + offset)
        positions = torch.cat(chunks, dim=1)
        position_ids[:, batch_index, attention_mask[batch_index] == 1] = positions
    return position_ids


class HmWeMMEmbedder:
    """Own the host preprocessing and HMM execution for one WeMM model."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.perf = PerfTracker.create(True, aggregate_parents=True)
        self.prefill_tokens = 0
        self.visual_cache: dict[tuple[Any, ...], torch.Tensor] = {}
        self.visual_cache_hits = 0
        self.visual_cache_misses = 0
        if args.video_nframes is not None and (
            args.video_nframes <= 0 or args.video_nframes % 2
        ):
            raise ValueError("--video_nframes must be a positive multiple of 2")

        prefill_path = resolve_path(args.prefill_path)
        visual_paths = [resolve_path(path) for path in args.visual_paths]
        embedding_path = resolve_path(args.embedding_path)
        tokenizer_dir = resolve_path(args.tokenizer_dir)
        hf_model_config = json.loads(
            (tokenizer_dir / "config.json").read_text(encoding="utf-8")
        )

        with self.perf.scope(f"{PERF_ROOT}.init.runtime"):
            self.dev_manager = tcim.runtime.DevManager(args.devices, "Xh2HalBackend")
        # Visual and prefill are independent models and must not share weights.
        with self.perf.scope(f"{PERF_ROOT}.prefill.load"):
            self.prefill_weight_manager = tcim.runtime.WeightManager(self.dev_manager)
            self.prefill = tcim.runtime.load(
                str(prefill_path),
                option=tcim.runtime.Option(self.prefill_weight_manager),
            )
        self.visual_weight_manager = tcim.runtime.WeightManager(self.dev_manager)
        self.visual_models = []
        visual_names = []
        for path in visual_paths:
            component_name = visual_component_name(path)
            with self.perf.scope(f"{PERF_ROOT}.{component_name}.load"):
                model = tcim.runtime.load(
                    str(path), option=tcim.runtime.Option(self.visual_weight_manager)
                )
            self.visual_models.append(model)
            visual_names.append(component_name)

        # Read and validate the compiled protocols before running any request.
        self.prefill_inputs = [
            self.prefill.get_input_name(index)
            for index in range(self.prefill.get_num_inputs())
        ]
        self.prefill_outputs = [
            self.prefill.get_output_name(index)
            for index in range(self.prefill.get_num_outputs())
        ]
        self._validate_runtime_signature()

        with self.perf.scope(f"{PERF_ROOT}.init.load_embedding"):
            self.embedding = load_embedding(embedding_path)
        with self.perf.scope(f"{PERF_ROOT}.init.processor"):
            self.processor = AutoProcessor.from_pretrained(
                str(tokenizer_dir), trust_remote_code=True, use_fast=True
            )
            self.processor.image_processor = Qwen2VLImageProcessor(
                **vars(self.processor.image_processor)
            )
            self.processor.image_processor.min_pixels = 65536
        visual_config = hf_model_config["vision_config"]
        self.patch_size = int(visual_config["patch_size"])
        self.spatial_merge_size = int(visual_config["spatial_merge_size"])
        self.num_position_embeddings = int(visual_config["num_position_embeddings"])
        self.visual_models_by_gear = {}
        self.visual_names_by_gear = {}
        # Derive each gear from the compiled pixel input instead of trusting
        # only the filename. A mismatch usually means the wrong HMM was passed.
        for model, component_name in zip(self.visual_models, visual_names, strict=True):
            patch_capacity = int(model.get_input_info("pixel_values").shape[1])
            merge_unit = self.spatial_merge_size**2
            if patch_capacity % merge_unit:
                raise RuntimeError(f"Invalid visual patch capacity: {patch_capacity}")
            gear = patch_capacity // merge_unit
            if gear in self.visual_models_by_gear:
                raise RuntimeError(f"Duplicate visual gear: m{gear}")
            expected_name = f"visual_m{gear}"
            if component_name != expected_name:
                raise RuntimeError(
                    f"Visual gear mismatch: filename={component_name}, "
                    f"model_input={expected_name}"
                )
            self.visual_models_by_gear[gear] = model
            self.visual_names_by_gear[gear] = expected_name
        self.visual_gears = tuple(sorted(self.visual_models_by_gear))
        configure_visual_processor(
            self.processor,
            visual_config,
            max(self.visual_gears) * self.spatial_merge_size**2,
        )
        self.visual_max_pixels = (
            max(self.visual_gears) * self.spatial_merge_size**2 * self.patch_size**2
        )
        image_processor = getattr(self.processor, "image_processor", None)
        if image_processor is not None:
            image_processor.max_pixels = self.visual_max_pixels
        prefill_shape = tuple(self.prefill.get_input_info("input_1").shape)
        self.prefill_length = int(prefill_shape[1])
        self.hidden_dimension = int(prefill_shape[2])
        key_cache = next(name for name in self.cache_inputs if "kcache_input" in name)
        self.context_length = int(self.prefill.get_input_info(key_cache).shape[2])
        self.image_token_id = int(hf_model_config["image_token_id"])
        self.video_token_id = int(hf_model_config["video_token_id"])
        self.vision_start_token_id = int(hf_model_config["vision_start_token_id"])
        self.pad_token_id = int(self.processor.tokenizer.pad_token_id)

    def _validate_runtime_signature(self) -> None:
        """Validate the tensor protocol expected by the host implementation."""
        expected_prefix = [
            "input_1",
            "time_position_ids",
            "hight_position_ids",
            "width_position_ids",
            "valid_length",
            "current_length",
            "linear_attn_mask",
        ]
        if self.prefill_inputs[:7] != expected_prefix:
            raise RuntimeError(f"Unexpected prefill inputs: {self.prefill_inputs[:7]}")
        if self.prefill_outputs[0] != "hidden_states":
            raise RuntimeError(f"Unexpected prefill output: {self.prefill_outputs[0]}")
        for visual in self.visual_models:
            visual_inputs = [
                visual.get_input_name(index) for index in range(visual.get_num_inputs())
            ]
            if tuple(visual_inputs) != VISUAL_INPUT_NAMES:
                raise RuntimeError(f"Unexpected visual inputs: {visual_inputs}")
            if visual.get_num_outputs() != 1:
                raise RuntimeError("Visual gear must have exactly one output")
        self.cache_inputs = self.prefill_inputs[7:]
        self.kv_cache_inputs = [
            name for name in self.cache_inputs if "model_layers" in name
        ]
        self.conv_cache_inputs = [
            name for name in self.cache_inputs if name.startswith("past_conv_cache_")
        ]
        self.recurrent_state_inputs = [
            name
            for name in self.cache_inputs
            if name.startswith("past_recurrent_state_")
        ]

    @staticmethod
    def override_video_nframes(
        messages: Sequence[Mapping[str, Any]], nframes: int | None
    ) -> None:
        """Apply an explicit frame count to every video message element."""
        if nframes is None:
            return
        for message in messages:
            content = message.get("content", [])
            if not isinstance(content, list):
                continue
            for element in content:
                if isinstance(element, dict) and element.get("type") == "video":
                    element["nframes"] = nframes

    def messages(self, item: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Convert one retrieval item into a Qwen chat message."""
        if item.get("messages") is not None:
            messages = deepcopy(item["messages"])
            self.override_video_nframes(messages, self.args.video_nframes)
            return messages

        content = []
        if item.get("image") is not None:
            image = {"type": "image", "image": item["image"]}
            for key in ("min_pixels", "max_pixels", "resized_height", "resized_width"):
                if item.get(key) is not None:
                    image[key] = int(item[key])
            content.append(image)
        if item.get("video") is not None:
            video = {"type": "video", "video": item["video"]}
            if self.args.video_nframes is not None:
                video["nframes"] = self.args.video_nframes
            content.append(video)
        if item.get("text") is not None:
            content.append({"type": "text", "text": str(item["text"])})
        if not content:
            raise ValueError("WeMM input must contain text, image, or video")
        return [{"role": "user", "content": content}]

    def preprocess(self, item: Mapping[str, Any]) -> dict[str, Any]:
        """Create token and visual tensors from one text/image/video item.

        Automatic video sampling follows qwen-vl-utils. If that result exceeds
        the compiled context, the video is processed again with the largest
        supported even frame count.
        """
        from qwen_vl_utils import process_vision_info

        messages = self.messages(item)
        options = {
            "tokenize": False,
            "add_generation_prompt": False,
            "enable_thinking": False,
        }
        try:
            text = self.processor.apply_chat_template(messages, **options)
        except TypeError:
            options.pop("enable_thinking")
            text = self.processor.apply_chat_template(messages, **options)
        while True:
            # This step reads media, samples video frames, and returns metadata
            # required by the joint text/vision processor.
            images, videos, video_kwargs = process_vision_info(
                messages,
                image_patch_size=self.patch_size,
                return_video_kwargs=True,
                return_video_metadata=True,
            )
            if videos is not None:
                videos, video_metadata = zip(*videos, strict=True)
                videos, video_metadata = list(videos), list(video_metadata)
            else:
                video_metadata = None
            inputs = dict(
                self.processor(
                    text=[text],
                    images=images,
                    videos=videos,
                    video_metadata=video_metadata,
                    padding=True,
                    return_tensors="pt",
                    **video_kwargs,
                )
            )
            inputs.pop("hm_pixel_values", None)
            inputs.pop("mm_token_type_ids", None)
            if self.args.video_nframes is not None or videos is None:
                return inputs
            capped_frames = capped_video_nframes(
                inputs,
                context_length=self.context_length,
                video_token_id=self.video_token_id,
                temporal_patch_size=2,
            )
            sampled_frames = int(inputs["video_grid_thw"][:, 0].sum().item()) * 2
            if capped_frames is None:
                logger.info(
                    f"[Video] qwen-vl-utils sampled {sampled_frames} frames; "
                    f"input fits context_length={self.context_length}"
                )
                return inputs
            # Re-run the same frontend with an explicit frame count. The even
            # count preserves the model's temporal patch size of two frames.
            logger.info(
                f"[Video] input exceeds context_length={self.context_length}; "
                f"recalculating frame count: original_sampled_frames={sampled_frames}, "
                f"recalculated_sampled_frames={capped_frames} "
                "(aligned down to a multiple of 2)"
            )
            self.override_video_nframes(messages, capped_frames)

    def reset_cache(self) -> None:
        """Reset device cache inputs before embedding an independent item."""
        for name in self.kv_cache_inputs:
            self.prefill.set_input(name, self.prefill.get_dev_input(name))
        for name in (*self.conv_cache_inputs, *self.recurrent_state_inputs):
            shape = self.prefill.get_input_info(name).shape
            self.prefill.set_input(name, np.zeros(shape, dtype=np.float16))

    def update_conv_cache(self) -> None:
        """Bind the previous chunk's convolution cache to the next chunk."""
        for input_name in self.conv_cache_inputs:
            output_name = input_name.replace("past_conv_cache_", "conv_cache_out_", 1)
            self.prefill.set_input(input_name, self.prefill.get_dev_output(output_name))

    def run_visual(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        media_type: str,
    ) -> torch.Tensor:
        """Encode visual patches with dynamically selected visual HMM gears."""
        outputs = []
        patches = split_visual_patches(pixel_values, image_grid_thw)
        patch_count = len(patches)
        for patch_index, (value, grid) in enumerate(
            zip(patches, image_grid_thw, strict=True), start=1
        ):
            valid_image_tokens = int(grid.prod().item()) // self.spatial_merge_size**2
            # Pick the smallest compiled graph that can hold this patch. Inputs
            # are padded to its capacity; outputs are sliced back afterwards.
            gear = select_gear(valid_image_tokens, self.visual_gears)
            model = self.visual_models_by_gear[gear]
            perf_path = f"{PERF_ROOT}.{self.visual_names_by_gear[gear]}"
            logger.info(
                f"[Visual] type={media_type} patch={patch_index}/{patch_count} "
                f"valid_tokens={valid_image_tokens} selected_gear=m{gear}"
            )
            with self.perf.scope(f"{perf_path}.preprocess"):
                position_dtype = torch.from_numpy(
                    np.empty((), dtype=model.get_input_info("position_weights").dtype)
                ).dtype
                values, valid_image_tokens = prepare_visual_inputs(
                    value,
                    grid,
                    gear=gear,
                    spatial_merge_size=self.spatial_merge_size,
                    num_position_embeddings=self.num_position_embeddings,
                    float_dtype=position_dtype,
                )
            with self.perf.scope(f"{perf_path}.set_input"):
                for name in VISUAL_INPUT_NAMES:
                    model.set_input(name, values[name].numpy())
            with self.perf.scope(f"{perf_path}.infer"):
                model.run()
                model.sync()
            with self.perf.scope(f"{perf_path}.get_output"):
                output_name = model.get_output_name(0)
                output = model.get_output(output_name).numpy()
            with self.perf.scope(f"{perf_path}.postprocess"):
                outputs.append(
                    torch.from_numpy(output).reshape(-1, output.shape[-1])[
                        :valid_image_tokens
                    ]
                )
        return torch.cat(outputs, dim=0)

    def visual_cache_key(
        self,
        item: Mapping[str, Any],
        media_type: str,
        grid_thw: torch.Tensor,
    ) -> tuple[Any, ...] | None:
        """Identify reusable visual features for one local media input."""
        source = item.get(media_type)
        if not isinstance(source, (str, Path)):
            return None
        path = Path(source).expanduser().resolve()
        stat = path.stat()
        grid = tuple(int(value) for value in grid_thw.reshape(-1).tolist())
        resize_options = tuple(
            (name, item.get(name))
            for name in ("min_pixels", "max_pixels", "resized_height", "resized_width")
        )
        return (
            media_type,
            str(path),
            stat.st_size,
            stat.st_mtime_ns,
            grid,
            resize_options,
        )

    def get_visual_embeddings(
        self,
        item: Mapping[str, Any],
        media_type: str,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        prefill_preprocess_span,
    ) -> torch.Tensor:
        """Reuse visual HMM output when the processed media signature matches."""
        cache_key = self.visual_cache_key(item, media_type, grid_thw)
        if cache_key is not None and cache_key in self.visual_cache:
            self.visual_cache_hits += 1
            cached = self.visual_cache[cache_key]
            logger.info(
                f"[Visual] cache hit type={media_type} tokens={cached.shape[0]}"
            )
            return cached

        if cache_key is not None:
            self.visual_cache_misses += 1
            logger.info(f"[Visual] cache miss type={media_type}")
        self.perf.pause(prefill_preprocess_span)
        try:
            embeddings = self.run_visual(pixel_values, grid_thw, media_type=media_type)
        finally:
            self.perf.resume(prefill_preprocess_span)
        if cache_key is not None:
            self.visual_cache[cache_key] = embeddings.detach().clone()
        return embeddings

    def build_inputs(
        self,
        item: Mapping[str, Any],
        inputs: Mapping[str, Any],
        prefill_preprocess_span,
    ) -> tuple[torch.Tensor, ...]:
        """Build prefill embeddings and multimodal position indices.

        The prefill preprocessing timer is paused while a visual HMM executes,
        so visual runtime is not counted twice in the performance report.
        """
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        input_length = (
            int(attention_mask.sum().item())
            if attention_mask is not None
            else int(input_ids.shape[1])
        )
        if input_length <= 0 or input_length > self.context_length:
            raise ValueError(
                f"Processed input length {input_length} is outside "
                f"[1, {self.context_length}]"
            )
        input_ids = input_ids[:, :input_length]
        inputs_embeds = self.embedding(input_ids)
        image_grid_thw = inputs.get("image_grid_thw")
        pixel_values = inputs.get("pixel_values")
        if pixel_values is not None:
            if image_grid_thw is None:
                raise ValueError("Image processor did not provide image_grid_thw")
            image_embeds = self.get_visual_embeddings(
                item,
                "image",
                pixel_values,
                image_grid_thw,
                prefill_preprocess_span,
            ).to(inputs_embeds.dtype)
            # Replace image placeholder embeddings with visual encoder output.
            image_mask = (
                (input_ids == self.image_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
            )
            if int(image_mask[..., 0].sum().item()) != image_embeds.shape[0]:
                raise ValueError("Image features and image tokens do not match")
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
        video_grid_thw = inputs.get("video_grid_thw")
        video_values = inputs.get("pixel_values_videos")
        if video_values is not None:
            if video_grid_thw is None:
                raise ValueError("Video processor did not provide video_grid_thw")
            frame_grids = video_frame_grids(
                video_values, video_grid_thw, self.spatial_merge_size
            )
            video_embeds = self.get_visual_embeddings(
                item,
                "video",
                video_values,
                frame_grids,
                prefill_preprocess_span,
            ).to(inputs_embeds.dtype)
            # Video features follow the same placeholder replacement contract.
            video_mask = (
                (input_ids == self.video_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
            )
            if int(video_mask[..., 0].sum().item()) != video_embeds.shape[0]:
                raise ValueError("Video features and video tokens do not match")
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)
        position_ids = get_rope_index(
            input_ids,
            image_grid_thw,
            video_grid_thw,
            attention_mask,
            self.image_token_id,
            self.video_token_id,
            self.vision_start_token_id,
            self.spatial_merge_size,
        )
        return inputs_embeds, position_ids, input_length

    def run_prefill(
        self,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        input_length: int,
        preprocess_span,
    ) -> torch.Tensor:
        """Run the prefill HMM chunk by chunk and return one normalized vector.

        The compiled graph consumes ``prefill_length`` tokens per invocation.
        Only ``current_length`` tokens are valid in the final padded chunk. Cache
        outputs are rebound between chunks, while every item starts from a clean
        cache. The final valid hidden state is the pooled embedding position.
        """
        perf_path = f"{PERF_ROOT}.prefill"
        steps = math.ceil(input_length / self.prefill_length)
        padded_length = steps * self.prefill_length
        if padded_length > input_length:
            padding = torch.full(
                (1, padded_length - input_length),
                self.pad_token_id,
                dtype=torch.long,
            )
            inputs_embeds = torch.cat((inputs_embeds, self.embedding(padding)), dim=1)
            position_ids = torch.cat(
                (
                    position_ids,
                    position_ids[:, :, -1:].expand(
                        -1, -1, padded_length - input_length
                    ),
                ),
                dim=2,
            )

        final_hidden = None
        final_length = 0
        past_length = 0
        for index in range(steps):
            start = index * self.prefill_length
            end = start + self.prefill_length
            current_length = min(end, input_length) - start
            linear_mask = (
                torch.cat(
                    (
                        torch.ones(current_length),
                        torch.zeros(self.prefill_length - current_length),
                    )
                )
                .unsqueeze(0)
                .to(torch.float16)
            )
            values = {
                "input_1": inputs_embeds[:, start:end].to(torch.float16).numpy(),
                "time_position_ids": position_ids[0, 0, start:end]
                .to(torch.int32)
                .numpy(),
                "hight_position_ids": position_ids[1, 0, start:end]
                .to(torch.int32)
                .numpy(),
                "width_position_ids": position_ids[2, 0, start:end]
                .to(torch.int32)
                .numpy(),
                "valid_length": np.asarray([past_length], dtype=np.int32),
                "current_length": np.asarray([current_length], dtype=np.int32),
                "linear_attn_mask": linear_mask.numpy(),
            }
            self.perf.pause(preprocess_span)
            # Cache binding and host-to-device input setup are reported
            # separately from accelerator execution and output transfer.
            with self.perf.scope(f"{perf_path}.set_input"):
                if index == 0:
                    self.reset_cache()
                else:
                    self.update_conv_cache()
                for name, value in values.items():
                    self.prefill.set_input(name, value)
            with self.perf.scope(f"{perf_path}.infer"):
                self.prefill.run()
                self.prefill.sync()
            self.prefill_tokens += current_length
            with self.perf.scope(f"{perf_path}.get_output"):
                final_hidden = torch.from_numpy(
                    self.prefill.get_output("hidden_states").numpy()
                )
            final_length = current_length
            past_length += current_length
            if index + 1 < steps:
                self.perf.resume(preprocess_span)
        if final_hidden is None or final_hidden.shape[-1] != self.hidden_dimension:
            raise RuntimeError("Invalid WeMM HMM hidden-state output")
        with self.perf.scope(f"{perf_path}.postprocess"):
            embedding = final_hidden[:, final_length - 1].float()
            return F.normalize(embedding, p=2, dim=-1)

    @torch.no_grad()
    def embed(self, item: Mapping[str, Any]) -> torch.Tensor:
        """Encode one independent retrieval item into an L2-normalized vector."""
        with self.perf.scope(f"{PERF_ROOT}.pipeline.preprocess"):
            inputs = self.preprocess(item)
        preprocess_span = self.perf.start_span(f"{PERF_ROOT}.prefill.preprocess")
        try:
            inputs_embeds, position_ids, input_length = self.build_inputs(
                item, inputs, preprocess_span
            )
            embedding = self.run_prefill(
                inputs_embeds,
                position_ids,
                input_length,
                preprocess_span,
            )
            logger.info(f"[Embedding] complete input_length={input_length}")
            return embedding
        finally:
            # Commit the preprocessing sample even if visual or prefill
            # execution raises, so no active lifecycle span leaks out.
            self.perf.end(preprocess_span)

    def embed_items(self, items: Sequence[Mapping[str, Any]]) -> torch.Tensor:
        """Encode items sequentially and stack their embeddings."""
        if not items:
            raise ValueError("At least one input is required")
        return torch.cat([self.embed(item) for item in items], dim=0)


def optional_document_value(value: str) -> str | None:
    """Convert CLI document placeholders into missing modality values."""
    stripped = value.strip()
    if not stripped or stripped.lower() in {"null", "none"}:
        return None
    return value


def normalize_document_texts(values: Sequence[str]) -> list[str | None]:
    """Normalize text placeholders while preserving list positions."""
    return [optional_document_value(value) for value in values]


def validate_media(paths: Sequence[str], kind: str) -> list[str | None]:
    """Resolve media paths while preserving empty index placeholders."""
    media: list[str | None] = []
    for path_text in paths:
        value = optional_document_value(path_text)
        if value is None:
            media.append(None)
            continue
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"{kind} file not found: {path}")
        media.append(str(path))
    return media


def build_documents(
    texts: Sequence[str | None],
    images: Sequence[str | None],
    videos: Sequence[str | None],
) -> tuple[list[str], list[dict[str, str]], list[dict[str, Any]]]:
    """Build document variants within index-aligned multimodal groups."""
    labels: list[str] = []
    items: list[dict[str, str]] = []
    records: list[dict[str, Any]] = []

    lengths = {len(values) for values in (texts, images, videos) if values}
    if not lengths:
        return labels, items, records
    if len(lengths) != 1:
        raise ValueError(
            "Non-empty --document_text, --document_image, and --document_video "
            f"lists must have the same length, got text={len(texts)}, "
            f"image={len(images)}, video={len(videos)}"
        )
    group_count = lengths.pop()

    def aligned(values: Sequence[str | None]) -> list[str | None]:
        return list(values) if values else [None] * group_count

    aligned_texts = aligned(texts)
    aligned_images = aligned(images)
    aligned_videos = aligned(videos)

    def source_name(modality: str, group_index: int) -> str:
        return modality if group_count == 1 else f"{modality} {group_index}"

    def add(document_type: str, display_type: str, **item: str) -> None:
        index = len(items)
        label = f"Doc {index} [{display_type}]"
        labels.append(label)
        items.append(item)
        records.append(
            {
                "id": index,
                "label": label,
                "type": document_type,
                "input": {
                    "text": item.get("text"),
                    "image": item.get("image"),
                    "video": item.get("video"),
                },
            }
        )

    for group_index, (text, image, video) in enumerate(
        zip(aligned_texts, aligned_images, aligned_videos, strict=True)
    ):
        if text is None and image is None and video is None:
            raise ValueError(
                f"Document group {group_index} must contain text, image, or video"
            )
        text_name = source_name("text", group_index)
        image_name = source_name("image", group_index)
        video_name = source_name("video", group_index)
        if text is not None:
            add("text", text_name, text=text)
        if image is not None:
            add("image", image_name, image=image)
        if video is not None:
            add("video", video_name, video=video)
        if text is not None and image is not None:
            add("text+image", f"{text_name}+{image_name}", text=text, image=image)
        if text is not None and video is not None:
            add("text+video", f"{text_name}+{video_name}", text=text, video=video)
        if text is not None and image is not None and video is not None:
            add(
                "text+image+video",
                f"{text_name}+{image_name}+{video_name}",
                text=text,
                image=image,
                video=video,
            )
    return labels, items, records


def build_retrieval_report(
    query_labels: Sequence[str],
    document_labels: Sequence[str],
    query_embeddings: torch.Tensor,
    document_embeddings: torch.Tensor,
    top_k: int,
) -> dict[str, Any]:
    """Compute cosine scores and the top-k document ranking for each query."""
    # Embeddings are already normalized, so the dot product is cosine similarity.
    scores = query_embeddings.float() @ document_embeddings.float().T
    count = min(max(top_k, 1), len(document_labels))
    rankings = []
    for query_index, query_label in enumerate(query_labels):
        values, indices = scores[query_index].topk(count)
        rankings.append(
            {
                "query": query_label,
                "matches": [
                    {
                        "rank": rank,
                        "document": document_labels[index],
                        "score": value,
                    }
                    for rank, (index, value) in enumerate(
                        zip(indices.tolist(), values.tolist(), strict=True), start=1
                    )
                ],
            }
        )
    return {
        "query_labels": list(query_labels),
        "document_labels": list(document_labels),
        "score_matrix": scores.tolist(),
        "rankings": rankings,
    }


def print_retrieval_report(
    report: Mapping[str, Any],
    *,
    document_texts: Sequence[str | None] = (),
    document_images: Sequence[str | None] = (),
    document_videos: Sequence[str | None] = (),
) -> None:
    queries = report["query_labels"]
    documents = report["document_labels"]
    scores = report["score_matrix"]
    query_headers = [f"Q{index}" for index in range(len(queries))]
    document_width = max(20, max(map(len, documents)) + 2)
    score_width = 12

    print("\nQueries:")
    for query in queries:
        print(f"  {query}")

    if document_texts or document_images or document_videos:
        print("\nDocument inputs:")
        for index, text in enumerate(document_texts):
            if text is None:
                continue
            name = f"Text {index}" if len(document_texts) > 1 else "Text"
            print(f"  {name}: {text}")
        for index, path in enumerate(document_images):
            if path is None:
                continue
            name = f"Image {index}" if len(document_images) > 1 else "Image"
            print(f"  {name}: {path}")
        for index, path in enumerate(document_videos):
            if path is None:
                continue
            name = f"Video {index}" if len(document_videos) > 1 else "Video"
            print(f"  {name}: {path}")

    separator = "=" * (document_width + score_width * len(queries))
    print("\nSimilarity matrix:\n" + separator)
    print(
        f"{'Document':<{document_width}}"
        + "".join(f"{header:>{score_width}}" for header in query_headers)
    )
    print(separator)
    for document_index, document in enumerate(documents):
        print(
            f"{document:<{document_width}}"
            + "".join(
                f"{scores[query_index][document_index]:>{score_width}.4f}"
                for query_index in range(len(queries))
            )
        )
    print(separator)
    print("\nTop matches:")
    for result in report["rankings"]:
        query = result["query"]
        display_query = query if len(query) <= 96 else query[:93] + "..."
        print(f"  {display_query}")
        for match in result["matches"]:
            print(
                f"    {match['rank']}. score: {match['score']:.4f}  "
                f"{match['document']}"
            )


def main() -> None:
    args = parse_args()
    logger.info(
        f"[Model] model_name={args.model_name} model_size={args.model_size} "
        f"devices={args.devices}"
    )
    # Validate user media before the relatively expensive runtime and HMM loads.
    texts = normalize_document_texts(args.document_text)
    images = validate_media(args.document_images, "Image")
    videos = validate_media(args.document_videos, "Video")
    model = HmWeMMEmbedder(args)

    # E2E starts after all runtime, HMM, processor, and embedding-table loads.
    # Console rendering, JSON serialization, and file I/O are intentionally
    # outside this scope so the metric represents the retrieval pipeline itself.
    with model.perf.scope(f"{PERF_ROOT}.e2e"):
        query_labels = [
            f"Q{index} [text]: {text}" for index, text in enumerate(args.queries)
        ]
        query_items = [{"text": text} for text in args.queries]
        document_labels, document_items, document_records = build_documents(
            texts, images, videos
        )
        if not document_items:
            raise ValueError(
                "Specify at least one --document_text, --document_image, or "
                "--document_video"
            )

        # Queries and documents share the same encoder and embedding space.
        query_embedding_list = []
        for index, (label, item) in enumerate(
            zip(query_labels, query_items, strict=True)
        ):
            logger.info(f"[Embedding] start query={index} type=text label={label!r}")
            query_embedding_list.append(model.embed(item))
        query_embeddings = torch.cat(query_embedding_list, dim=0)

        document_embedding_list = []
        for index, (label, item, record) in enumerate(
            zip(document_labels, document_items, document_records, strict=True)
        ):
            logger.info(
                f"[Embedding] start document={index} type={record['type']} "
                f"label={label!r}"
            )
            document_embedding_list.append(model.embed(item))
        document_embeddings = torch.cat(document_embedding_list, dim=0)
        with model.perf.scope(f"{PERF_ROOT}.pipeline.postprocess"):
            logger.info(
                f"[Retrieval] start similarity ranking: "
                f"queries={len(query_labels)} documents={len(document_labels)}"
            )
            retrieval = build_retrieval_report(
                query_labels,
                document_labels,
                query_embeddings,
                document_embeddings,
                args.top_k,
            )
            report = {
                "prefill_path": str(resolve_path(args.prefill_path)),
                "visual_paths": [str(resolve_path(path)) for path in args.visual_paths],
                "embedding_path": str(resolve_path(args.embedding_path)),
                "tokenizer_dir": str(resolve_path(args.tokenizer_dir)),
                "documents": document_records,
                "visual_cache": {
                    "hits": model.visual_cache_hits,
                    "misses": model.visual_cache_misses,
                    "entries": len(model.visual_cache),
                },
                "embedding": {
                    "dimension": model.hidden_dimension,
                    "dtype": str(query_embeddings.dtype),
                    "query_norms": query_embeddings.norm(dim=-1).tolist(),
                    "document_norms": document_embeddings.norm(dim=-1).tolist(),
                },
                "retrieval": retrieval,
            }
    model.perf.set_metrics(
        PERF_ROOT,
        input_tokens=model.prefill_tokens,
    )
    print_retrieval_report(
        retrieval,
        document_texts=texts,
        document_images=images,
        document_videos=videos,
    )
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info(f"JSON report: {output_path}")
    visual_cache_requests = model.visual_cache_hits + model.visual_cache_misses
    visual_cache_hit_rate = (
        model.visual_cache_hits / visual_cache_requests
        if visual_cache_requests
        else 0.0
    )
    logger.info(
        f"[Visual Cache] hits={model.visual_cache_hits} "
        f"misses={model.visual_cache_misses} "
        f"entries={len(model.visual_cache)} "
        f"hit_rate={visual_cache_hit_rate:.2%}"
    )
    model.perf.print_summary()


if __name__ == "__main__":
    main()
