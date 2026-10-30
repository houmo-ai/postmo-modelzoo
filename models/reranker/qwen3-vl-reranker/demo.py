#!/usr/bin/python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 HOUMO AI
#
# File: demo.py
# Description:
#   Qwen3-VL-Reranker Inference Demo - Python script for running Qwen3-VL-Reranker
#   inference on HOUMO AI device.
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
import os
import re
import sys
import json
import math
import time
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from loguru import logger

import tcim_lite as tcim
from hmatc.python.get_hm_devices import get_hm_devices
from hmatc.utils.utils import first_not_none, get_model_configs

from processing_qwen3_vl import Qwen3VLProcessor

HOUMO_TARGET = os.getenv("HOUMO_TARGET")
assert HOUMO_TARGET in ["xh2"], f"Unsupported HOUMO_TARGET: {HOUMO_TARGET}"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.yaml")
MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = MODEL_DIR / "output" / HOUMO_TARGET
HOUMO_PIC_PATH = os.getenv("HOUMO_PIC_PATH", str(MODEL_DIR.parents[2] / "data" / "pic"))


# 给定一个搜索查询，检索回答该查询的相关候选人。
DEFAULT_INSTRUCTION = (
    "Given a search query, retrieve relevant candidates that answer the query."
)
# 根据查询和提供的指令判断文档是否满足要求。请注意，答案只能是“是”或“否”。
SYSTEM_PROMPT = (
    "Judge whether the Document meets the requirements based on the Query and "
    "the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
)


def _normalize_item(item):
    """Normalize a query/document spec to {"text": str|None, "image": [paths]}."""
    if isinstance(item, str):
        item = {"image": item} if item.startswith(("http://", "https://", "file://")) else {"text": item}
    if not isinstance(item, dict):
        raise ValueError(f"Each query/document must be a string or dict, got {type(item)}")
    unknown = set(item) - {"text", "image"}
    if unknown:
        raise ValueError(f"Unsupported query/document fields: {sorted(unknown)}")
    text = item.get("text")
    if text is not None and (not isinstance(text, str) or not text.strip()):
        raise ValueError("text must be a non-empty string")
    images = item.get("image")
    images = images if isinstance(images, (list, tuple)) else ([] if images is None else [images])
    if text is None and not images:
        raise ValueError("Each query/document requires text or image")
    return {"text": text, "image": list(images)}


def build_messages(query, document, instruction=DEFAULT_INSTRUCTION):
    """Build the official reranker chat messages (matches xh2modelzoo)."""
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    content = [{"type": "text", "text": "<Instruct>: " + instruction}]
    for prefix, item in [("<Query>:", query), ("\n<Document>:", document)]:
        normalized = _normalize_item(item)
        content.append({"type": "text", "text": prefix})
        content.extend({"type": "image", "image": image} for image in normalized["image"])
        if normalized["text"] is not None:
            content.append({"type": "text", "text": normalized["text"]})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def format_instruction(instruction, query, doc):
    if instruction is None:
        instruction = DEFAULT_INSTRUCTION
    output = "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
        instruction=instruction, query=query, doc=doc
    )
    return output


def get_default_tokenizer_dir(model_config: dict) -> str:
    repo_ids = model_config.get("modelscope_repo", [])
    if repo_ids:
        name = repo_ids[0].rsplit("/", maxsplit=1)[-1]
    else:
        name = f"{model_config.get('model_name','qwen3-vl-reranker')}-{model_config.get('model_size','2b')}"
    candidate = MODEL_DIR / name
    if candidate.is_dir():
        return str(candidate)
    hf_config = DEFAULT_OUTPUT_DIR / "hmquant" / "hf_config"
    if hf_config.is_dir():
        return str(hf_config)
    return name


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ("true", "1", "yes", "on"):
        return True
    if value.lower() in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean value, got {value!r}")


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        dest="config_path",
        type=str,
        default=DEFAULT_CONFIG_PATH,
        help="config path",
    )
    parser.add_argument(
        "--model_dir",
        dest="model_dir",
        type=str,
        default=None,
        help="model dir",
    )
    parser.add_argument(
        "--model_name",
        dest="model_name",
        type=str,
        default=None,
        help="model name",
    )
    parser.add_argument(
        "--model_size",
        dest="model_size",
        type=str,
        default=None,
        help="model size",
    )
    parser.add_argument(
        "--tokenizer_dir",
        dest="tokenizer_dir",
        type=str,
        default=None,
        help="tokenizer dir",
    )
    parser.add_argument(
        "--embedding_path",
        dest="embedding_path",
        type=str,
        default=os.path.join("output", HOUMO_TARGET, "hmquant", "quant_embedding.pt"),
        help="houmo embedding weight path",
    )
    parser.add_argument(
        "--prefill_path",
        dest="prefill_path",
        type=str,
        default=None,
        help="houmo prefill model path",
    )
    parser.add_argument(
        "--output_dir",
        dest="output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="houmo output directory",
    )
    parser.add_argument(
        "--ndevice",
        dest="ndevice",
        type=int,
        default=None,
        help="device number",
    )
    parser.add_argument(
        "--image",
        dest="image",
        type=str,
        default=f"{HOUMO_PIC_PATH}/beach.jpeg",
        help="demo image path",
    )
    parser.add_argument(
        "--query",
        dest="query",
        type=str,
        default="A woman playing with her dog on a beach at sunset.",
        help="query text",
    )
    parser.add_argument("--test-case", choices=("text", "multimodal", "all"), default="all")
    parser.add_argument("--instruction", type=str, default=None, help="override the reranking instruction")
    parser.add_argument(
        "--sigmoid",
        type=_parse_bool,
        default=True,
        nargs="?",
        const=True,
        help="apply sigmoid to relevance logits (default: true)",
    )
    args = parser.parse_args()

    default_model_size, default_model_name, model_configs = get_model_configs(
        args.config_path
    )
    args.model_name = first_not_none(args.model_name, default_model_name)
    args.model_size = first_not_none(args.model_size, default_model_size)
    model_config = model_configs.get(args.model_name, {}).get(args.model_size, {})
    args.ndevice = first_not_none(args.ndevice, model_config.get("ndevice", 1))
    if args.tokenizer_dir is None:
        args.tokenizer_dir = get_default_tokenizer_dir(model_config)
    if args.prefill_path is None:
        args.prefill_path = os.path.join(
            args.output_dir, f"{args.model_name}-{args.model_size}_prefill.hmm"
        )
    if args.ndevice > 1 and args.prefill_path.endswith(".hmm"):
        args.prefill_path = args.prefill_path.replace(".hmm", ".hmms")
    return args


def show_statistics(input_tokens, prefill_time, total_time):
    logger.success(
        f"Total Input: {input_tokens} tokens, Prefill Cost {prefill_time*1000:.3f} ms"
    )
    logger.success(f"Prefill Speed: {input_tokens / prefill_time:.2f} tokens/s")
    logger.success(f"E2E Latency (End-to-End Latency): {total_time:.3f} seconds")


def _merge_major(tensor: torch.Tensor, t: int, h: int, w: int) -> torch.Tensor:
    """Reorder (t,h,w) grid indices to merge-major (2x2) layout used by ViT."""
    leading_shape = tensor.shape[:-2]
    tensor = tensor.unsqueeze(-3).expand(*leading_shape, t, h, w)
    tensor = tensor.reshape(*leading_shape, t, h // 2, 2, w // 2, 2)
    base = len(leading_shape)
    return tensor.permute(
        *range(base), base, base + 1, base + 3, base + 2, base + 4
    ).flatten(len(leading_shape))


def _build_vision_inputs(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    patch_capacity: int,
    dtype: np.dtype,
    num_position_embeddings: int,
    rotary_cache_length: int,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Build the 5 HMM inputs for the static-shape ViT.

    pixel_values: torch.Tensor [valid_patches, patch_dim]
    grid_thw: torch.Tensor [3] = (t, h, w)
    patch_capacity: int -- the HMM patch_token_capacity (image_token_capacity * 4)
    dtype: np.dtype -- pixel_values/position_weights/attention_mask dtype
    num_position_embeddings: int -- side**2 (e.g. 2304 -> side=48)
    rotary_cache_length: int -- max rotary position
    Returns (feed_dict, valid_image_tokens)
    """
    t, h, w = (int(v) for v in grid_thw.reshape(-1).tolist())
    if t != 1 or h <= 0 or w <= 0 or h % 2 or w % 2:
        raise ValueError(f"dynamic visual grid must be (1, h, w) with even h/w, got {(t,h,w)}")
    valid_patches = t * h * w
    if valid_patches > patch_capacity:
        raise ValueError(f"image needs {valid_patches} patches, capacity is {patch_capacity}")

    pixels = pixel_values.detach().cpu().float().numpy() if isinstance(pixel_values, torch.Tensor) else np.asarray(pixel_values)
    if pixels.ndim == 3 and pixels.shape[0] == 1:
        pixels = pixels[0]
    if pixels.ndim != 2 or pixels.shape[0] != valid_patches:
        raise ValueError(
            f"pixel_values shape {pixels.shape} does not match grid {(t,h,w)} -> {valid_patches} patches"
        )
    padded = np.zeros((1, patch_capacity, pixels.shape[-1]), dtype=np.float32)
    padded[:, :valid_patches] = pixels

    side = math.isqrt(num_position_embeddings)
    if side * side != num_position_embeddings:
        raise ValueError(f"num_position_embeddings must be a square, got {num_position_embeddings}")
    h_coords = torch.linspace(0, side - 1, h)
    w_coords = torch.linspace(0, side - 1, w)
    h_floor, w_floor = h_coords.to(torch.int64), w_coords.to(torch.int64)
    h_ceil = (h_floor + 1).clamp(max=side - 1)
    w_ceil = (w_floor + 1).clamp(max=side - 1)
    dh, dw = h_coords - h_floor, w_coords - w_floor
    ids = torch.stack(
        (
            h_floor[:, None] * side + w_floor[None, :],
            h_floor[:, None] * side + w_ceil[None, :],
            h_ceil[:, None] * side + w_floor[None, :],
            h_ceil[:, None] * side + w_ceil[None, :],
        )
    )
    weights = torch.stack(
        (
            (1 - dh)[:, None] * (1 - dw)[None, :],
            (1 - dh)[:, None] * dw[None, :],
            dh[:, None] * (1 - dw)[None, :],
            dh[:, None] * dw[None, :],
        )
    )
    ids = _merge_major(ids, t, h, w).reshape(4, -1)
    weights = _merge_major(weights, t, h, w).reshape(4, -1)
    position_ids = torch.zeros((4, patch_capacity), dtype=torch.int64)
    position_weights = torch.zeros((4, patch_capacity), dtype=torch.float32)
    position_ids[:, :valid_patches] = ids
    position_weights[:, :valid_patches] = weights

    rows = _merge_major(torch.arange(h).view(h, 1).expand(h, w), t, h, w).reshape(-1)
    cols = _merge_major(torch.arange(w).view(1, w).expand(h, w), t, h, w).reshape(-1)
    rotary = torch.zeros((2, patch_capacity), dtype=torch.int64)
    rotary[0, :valid_patches] = rows
    rotary[1, :valid_patches] = cols
    if max(h, w) - 1 >= rotary_cache_length:
        raise ValueError(f"visual position exceeds rotary cache length {rotary_cache_length}")

    mask_dtype = np.dtype(dtype)
    if mask_dtype == np.dtype(np.float16):
        mask = np.zeros((1, 1, 1, patch_capacity), dtype=np.float16)
        mask[..., valid_patches:] = np.finfo(np.float16).min
    elif mask_dtype == np.dtype(np.float32):
        mask = np.zeros((1, 1, 1, patch_capacity), dtype=np.float32)
        mask[..., valid_patches:] = np.finfo(np.float32).min
    else:
        raise TypeError(f"vision mask dtype must be float16 or float32, got {mask_dtype}")

    feed = {
        "pixel_values": padded.astype(mask_dtype, copy=False),
        "position_ids": position_ids.numpy().astype(np.int32),
        "position_weights": position_weights.numpy().astype(mask_dtype, copy=False),
        "rotary_position_ids": rotary.numpy().astype(np.int32),
        "attention_mask": mask,
    }
    return feed, valid_patches // 4


class HmQwen3VLReranker:
    IMAGE_TOKEN_ID = 151655
    VISION_START_TOKEN_ID = 151652
    VISION_GEARS = [96, 196, 384, 704, 1536]
    NUM_POSITION_EMBEDDINGS = 2304
    VISUAL_ROPE_CACHE_LENGTH = 3072
    PATCH_SIZE = 16
    MERGE_SIZE = 2
    TEMPORAL_PATCH_SIZE = 2

    def __init__(self, args):
        self.args = args
        self.ndevice = args.ndevice
        dev_manager = tcim.runtime.DevManager(
            get_hm_devices(self.ndevice), "Xh2HalBackend"
        )
        weight_manager = tcim.runtime.WeightManager(dev_manager)
        option = tcim.runtime.Option(weight_manager)

        # Load all visual models (multiple gears simulate dynamic resolution)
        self.visual_models: Dict[int, Any] = {}
        self.visual_patch_capacities: Dict[int, int] = {}
        self.visual_input_dtypes: Dict[int, np.dtype] = {}
        output_dir = args.output_dir
        model_prefix = f"{args.model_name}-{args.model_size}"
        for gear in self.VISION_GEARS:
            vit_path = os.path.join(output_dir, f"{model_prefix}_visual_m{gear}.hmm")
            if not os.path.exists(vit_path):
                logger.warning(f"Visual model m{gear} not found: {vit_path}")
                continue
            model = tcim.runtime.load(vit_path, option=option)
            self.visual_models[gear] = model
            pixel_info = model.get_input_info("pixel_values")
            self.visual_patch_capacities[gear] = int(pixel_info.shape[1])
            self.visual_input_dtypes[gear] = np.dtype(pixel_info.dtype)
            logger.info(
                f"Loaded visual model m{gear}: patch_capacity={self.visual_patch_capacities[gear]}"
            )

        if not self.visual_models:
            raise FileNotFoundError(f"No visual models found in {output_dir}")

        self.prefill = tcim.runtime.load(args.prefill_path, option=option)
        logger.info("prefill model loaded successfully")

        self.processor = Qwen3VLProcessor.from_pretrained(args.tokenizer_dir)
        self.patch_size = int(getattr(self.processor.image_processor, "patch_size", self.PATCH_SIZE))
        self.merge_size = int(getattr(self.processor.image_processor, "merge_size", self.MERGE_SIZE))
        self.temporal_patch_size = int(
            getattr(self.processor.image_processor, "temporal_patch_size", self.TEMPORAL_PATCH_SIZE)
        )

        embedding = torch.load(args.embedding_path, map_location="cpu", weights_only=False)
        if isinstance(embedding, torch.nn.Embedding):
            embedding = embedding.weight
        elif isinstance(embedding, dict) and "weight" in embedding:
            embedding = embedding["weight"]
        self.embedding = embedding.float()

        self.prefill_input_names = [
            self.prefill.get_input_name(i) for i in range(self.prefill.get_num_inputs())
        ]
        self.nblocks = self.get_nblocks()
        self.prefill_length = int(
            self.prefill.get_input_info("input_1").shape[1]
        )
        self.embedding_len = int(
            self.prefill.get_input_info("input_1").shape[2]
        )
        self.hidden_dims = self.embedding_len
        # context_max_length comes from kcache seq dim (index 3rd dim of input 9+)
        self.context_max_length = int(
            self.prefill.get_input_info(next(name for name in self.prefill_input_names if name.endswith("_kcache_input"))).shape[2]
        )
        self.num_deepstack_in = sum(
            1
            for name in self.prefill_input_names
            if name.startswith("deepstack_image_embed")
        )
        self.deepstack_input_names = [
            name
            for name in self.prefill_input_names
            if name.startswith("deepstack_image_embed")
        ]

        self.context_length = 0
        self.prefill_time = 0.0
        self.num_images = 0

        logger.info(
            f"Loaded Qwen3-VL-Reranker [{args.model_name}-{args.model_size}] | "
            f"blocks={self.nblocks} prefill_length={self.prefill_length} "
            f"ctx_max={self.context_max_length} hidden={self.hidden_dims} "
            f"visual_gears={list(self.visual_models.keys())} deepstack_in={self.num_deepstack_in}"
        )

    def get_nblocks(self):
        pattern = r"^model_layers_(\d+)_self_attn_kcache_input$"
        return sum(1 for item in self.prefill_input_names if re.match(pattern, item))

    def reset(self):
        self.context_length = 0
        self.prefill_time = 0.0
        for input_name in self.prefill_input_names:
            if "model_layers" in input_name:
                cache = self.prefill.get_dev_input(input_name)
                cache.set_zero()

    def _select_gear(self, valid_tokens: int) -> Optional[int]:
        """Pick the smallest gear whose image_token_capacity >= valid_tokens."""
        for gear in sorted(self.visual_models.keys()):
            if valid_tokens <= gear:
                return gear
        return None

    def run_visual(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor):
        """Run the static-shape ViT HMM.

        pixel_values: [num_patches_total, patch_dim] -- concat over images
        image_grid_thw: [num_images, 3]
        Returns (image_embeds [valid_tokens_total, hidden], list of deepstack tensors
        [valid_tokens_total, hidden] each, list of (t,h,w) grids used).
        """
        pixels = torch.as_tensor(pixel_values).reshape(-1, pixel_values.shape[-1])
        grids = torch.as_tensor(image_grid_thw).reshape(-1, 3)
        total_valid_patches = sum(int(torch.prod(g).item()) for g in grids)
        if int(pixels.shape[0]) != total_valid_patches:
            raise ValueError(
                f"pixel_values rows {pixels.shape[0]} != sum(prod(grid_thw)) {total_valid_patches}"
            )

        out_embeds = []
        out_deepstacks: List[List[torch.Tensor]] = []
        offset = 0
        for grid in grids:
            t, h, w = (int(v) for v in grid.tolist())
            valid_patches = t * h * w
            valid_tokens = valid_patches // (self.merge_size * self.merge_size)
            gear = self._select_gear(valid_tokens)
            if gear is None:
                raise ValueError(
                    f"image needs {valid_tokens} post-merge tokens; loaded gears "
                    f"are {sorted(self.visual_models.keys())}"
                )
            patch_capacity = self.visual_patch_capacities[gear]
            dtype = self.visual_input_dtypes[gear]
            model = self.visual_models[gear]

            image_pixels = pixels[offset : offset + valid_patches]
            offset += valid_patches

            feed, _ = _build_vision_inputs(
                image_pixels,
                grid,
                patch_capacity,
                dtype,
                self.NUM_POSITION_EMBEDDINGS,
                self.VISUAL_ROPE_CACHE_LENGTH,
            )
            for name, arr in feed.items():
                model.set_input(name, arr)
            t0 = time.time()
            model.run()
            model.sync()
            self.prefill_time += time.time() - t0

            embeds = torch.as_tensor(model.get_output("image_embeds").numpy())
            embeds = embeds.reshape(-1, embeds.shape[-1])[:valid_tokens]
            out_embeds.append(embeds)

            ds_feats = []
            for i in range(self.num_deepstack_in):
                name = f"deepstack_feature_{i}"
                ds = torch.as_tensor(model.get_output(name).numpy())
                ds = ds.reshape(-1, ds.shape[-1])[:valid_tokens]
                ds_feats.append(ds)
            out_deepstacks.append(ds_feats)

        image_embeds = torch.cat(out_embeds, dim=0)
        deepstacks = [
            torch.cat([parts[i] for parts in out_deepstacks], dim=0)
            for i in range(self.num_deepstack_in)
        ]
        return image_embeds, deepstacks

    def preprocess(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Apply the official reranker chat template + image processor."""
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        from qwen_vl_utils import process_vision_info

        # Use the same resize budget as the exported visual token gears.
        import copy
        messages = copy.deepcopy(messages)
        max_tokens = max(self.visual_models)
        for message in messages:
            for item in message.get("content", []):
                if item.get("type") == "image":
                    unit = (self.patch_size * self.merge_size) ** 2
                    item.update(min_pixels=4 * unit, max_pixels=max_tokens * unit)
        images, videos = process_vision_info(messages, image_patch_size=self.patch_size)
        if videos is not None:
            raise ValueError("Video inputs are not supported")
        inputs = self.processor(
            text=[text],
            images=images or None,
            videos=None,
            do_resize=False,
            padding=False,
            return_tensors="pt",
        )
        suffix = self.processor.tokenizer.encode(
            "<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False
        )
        if inputs["input_ids"][0, -len(suffix):].tolist() != suffix:
            raise ValueError("Reranker chat template must end with the assistant scoring suffix")
        if images:
            self.num_images += len(images)
        return inputs

    def get_rope_index(
        self, input_ids: torch.Tensor, image_grid_thw: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Calculate mrope position IDs for multimodal inputs."""
        attention_mask = torch.ones_like(input_ids)
        if image_grid_thw is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            return (
                position_ids.unsqueeze(0)
                .expand(3, -1, -1)
                .to(input_ids.device)
            )

        position_ids = torch.ones(
            3, input_ids.shape[0], input_ids.shape[1],
            dtype=input_ids.dtype, device=input_ids.device,
        )
        image_index = 0
        for i, batch_ids in enumerate(input_ids):
            batch_ids = batch_ids[attention_mask[i] == 1]
            vision_start_indices = torch.argwhere(
                batch_ids == self.VISION_START_TOKEN_ID
            ).squeeze(1)
            image_nums = 0
            if len(vision_start_indices) > 0:
                vision_tokens = batch_ids[vision_start_indices + 1]
                image_nums = int((vision_tokens == self.IMAGE_TOKEN_ID).sum())
            input_tokens = batch_ids.tolist()
            llm_pos_ids_list: List[torch.Tensor] = []
            st = 0
            remain_images = image_nums
            while remain_images > 0:
                try:
                    ed = input_tokens.index(self.IMAGE_TOKEN_ID, st)
                except ValueError:
                    ed = len(input_tokens) + 1

                t, h, w = (
                    image_grid_thw[image_index][0],
                    image_grid_thw[image_index][1],
                    image_grid_thw[image_index][2],
                )
                image_index += 1
                remain_images -= 1

                llm_grid_t, llm_grid_h, llm_grid_w = (
                    int(t.item()),
                    int(h.item()) // self.merge_size,
                    int(w.item()) // self.merge_size,
                )
                text_len = ed - st
                st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
                llm_pos_ids_list.append(
                    torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                )
                t_index = (
                    torch.arange(llm_grid_t)
                    .view(-1, 1)
                    .expand(-1, llm_grid_h * llm_grid_w)
                    .flatten()
                )
                h_index = (
                    torch.arange(llm_grid_h)
                    .view(1, -1, 1)
                    .expand(llm_grid_t, -1, llm_grid_w)
                    .flatten()
                )
                w_index = (
                    torch.arange(llm_grid_w)
                    .view(1, 1, -1)
                    .expand(llm_grid_t, llm_grid_h, -1)
                    .flatten()
                )
                llm_pos_ids_list.append(
                    torch.stack([t_index, h_index, w_index]) + text_len + st_idx
                )
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w

            if st < len(input_tokens):
                st_idx = int(llm_pos_ids_list[-1].max()) + 1 if llm_pos_ids_list else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(
                    torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                )
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(
                position_ids.device
            )
        return position_ids

    def build_inputs_embeds(
        self, inputs: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], int, Optional[torch.Tensor]]:
        input_ids = inputs["input_ids"]
        prompt_len = int(input_ids.shape[1])
        inputs_embeds = F.embedding(input_ids, self.embedding).to(torch.float16)
        deepstack_tensors = tuple(
            torch.zeros_like(inputs_embeds) for _ in range(self.num_deepstack_in)
        )

        image_grid_thw = inputs.get("image_grid_thw")
        n_image_tokens = int((input_ids == self.IMAGE_TOKEN_ID).sum().item())
        if n_image_tokens <= 0:
            return inputs_embeds, deepstack_tensors, prompt_len, None

        pixel_values = inputs["pixel_values"]
        image_embeds, deepstacks = self.run_visual(pixel_values, image_grid_thw)
        image_embeds = image_embeds.to(inputs_embeds.dtype)
        if int(image_embeds.shape[0]) != n_image_tokens:
            raise ValueError(
                f"image tokens={n_image_tokens} but visual emitted "
                f"{image_embeds.shape[0]} features"
            )
        image_mask = (
            (input_ids == self.IMAGE_TOKEN_ID)
            .unsqueeze(-1)
            .expand_as(inputs_embeds)
        )
        inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        deepstack_outputs = []
        for layer_index in range(self.num_deepstack_in):
            layer_embed = torch.zeros_like(inputs_embeds)
            if layer_index < len(deepstacks):
                feat = deepstacks[layer_index].to(layer_embed.dtype)
                layer_embed = layer_embed.masked_scatter(image_mask, feat)
            deepstack_outputs.append(layer_embed)
        deepstack_tensors = tuple(deepstack_outputs)
        return inputs_embeds, deepstack_tensors, prompt_len, image_grid_thw

    def run_prefill(
        self,
        inputs_embeds: torch.Tensor,
        deepstack_tensors: Tuple[torch.Tensor, ...],
        position_ids: torch.Tensor,
        prompt_len: int,
    ):
        if prompt_len <= 0 or math.ceil(prompt_len / self.prefill_length) * self.prefill_length > self.context_max_length:
            logger.error(
                f"Question long than {self.context_max_length}, please shorten it!"
            )
            sys.exit(1)

        steps = math.ceil(prompt_len / self.prefill_length)
        input_sequence_length = steps * self.prefill_length
        if input_sequence_length > inputs_embeds.shape[1]:
            pad_len = input_sequence_length - inputs_embeds.shape[1]
            pad_embed = torch.zeros(
                1,
                pad_len,
                self.hidden_dims,
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
            inputs_embeds = torch.cat([inputs_embeds, pad_embed], dim=1)

        last_logits = None
        for step in range(steps):
            start = step * self.prefill_length
            end = min((step + 1) * self.prefill_length, prompt_len)
            current_embeds = inputs_embeds[:, start:end]
            current_length = end - start
            valid_length = start

            pad_embed = torch.zeros(
                1,
                self.prefill_length - current_length,
                self.hidden_dims,
                dtype=current_embeds.dtype,
                device=current_embeds.device,
            )
            padded_embeds = torch.cat([current_embeds, pad_embed], dim=1)

            input_name = "input_1"
            time_pos_name = "time_position_ids"
            height_pos_name = "height_position_ids" if "height_position_ids" in self.prefill_input_names else "hight_position_ids"
            width_pos_name = "width_position_ids"
            valid_length_name = "valid_length"
            current_length_name = "current_length"

            current_pos_ids = position_ids[:, 0, start:end]
            if current_length < self.prefill_length:
                pad_len = self.prefill_length - current_length
                pad_pos = torch.zeros(
                    (current_pos_ids.shape[0], pad_len),
                    dtype=current_pos_ids.dtype,
                    device=current_pos_ids.device,
                )
                current_pos_ids = torch.cat([current_pos_ids, pad_pos], dim=1)
            time_pos = current_pos_ids[0].cpu().numpy().astype("int32")
            height_pos = current_pos_ids[1].cpu().numpy().astype("int32")
            width_pos = current_pos_ids[2].cpu().numpy().astype("int32")

            self.prefill.set_input(input_name, padded_embeds.numpy())
            self.prefill.set_input(time_pos_name, time_pos)
            self.prefill.set_input(height_pos_name, height_pos)
            self.prefill.set_input(width_pos_name, width_pos)
            self.prefill.set_input(
                valid_length_name, np.array([valid_length]).astype("int32")
            )
            self.prefill.set_input(
                current_length_name, np.array([current_length]).astype("int32")
            )

            for i, deepstack_tensor in enumerate(deepstack_tensors):
                if i >= len(self.deepstack_input_names):
                    break
                current_ds = deepstack_tensor[:, start:end]
                pad = torch.zeros(
                    1,
                    self.prefill_length - current_length,
                    self.hidden_dims,
                    dtype=current_ds.dtype,
                    device=current_ds.device,
                )
                padded_ds = torch.cat([current_ds, pad], dim=1)
                self.prefill.set_input(
                    self.deepstack_input_names[i], padded_ds.numpy()
                )

            prefill_start = time.time()
            self.prefill.run()
            self.prefill.sync()
            self.prefill_time += time.time() - prefill_start

            if step == steps - 1:
                last_logits = self.prefill.get_output(
                    "score_logits"
                ).numpy()

        return last_logits

    def rank(self, query: Any, doc: Any, instruction: Optional[str] = None):
        self.reset()
        start_time = time.time()
        if instruction is None:
            instruction = DEFAULT_INSTRUCTION

        messages = build_messages(query, doc, instruction)
        inputs = self.preprocess(messages)
        input_ids = inputs["input_ids"]
        prompt_len = int(input_ids.shape[1])

        (
            inputs_embeds,
            deepstack_tensors,
            prompt_len,
            image_grid_thw,
        ) = self.build_inputs_embeds(inputs)
        position_ids = self.get_rope_index(input_ids, image_grid_thw)
        output_data = self.run_prefill(
            inputs_embeds, deepstack_tensors, position_ids, prompt_len
        )
        total_time = time.time() - start_time
        return output_data, prompt_len, self.prefill_time, total_time

def compute_logits(batch_scores, tokenizer, sigmoid=True):
    """Return relevance scores, optionally applying sigmoid as in the HMONNX demo.

    The first score_logits component is the yes-minus-no logit difference.
    """
    del tokenizer
    scores_t = torch.as_tensor(batch_scores, dtype=torch.float32)
    if scores_t.dim() == 1:
        scores_t = scores_t.unsqueeze(0)
    scores = scores_t[:, 0]
    return (torch.sigmoid(scores) if sigmoid else scores).tolist()


if __name__ == "__main__":
    args = get_args()
    hmqwen = HmQwen3VLReranker(args)

    description = (
        "A woman shares a joyful moment with her golden retriever on a "
        "sun-drenched beach at sunset, as the dog offers its paw in a "
        "heartwarming display of companionship and trust."
    )
    cases = []
    if args.test_case in ("text", "all"):
        cases.append((
            {"text": "存算一体有什么优势？"},
            [{"text": "存算一体减少数据搬运，降低功耗并提高计算效率。"},
             {"text": "今天的天气很好。"}],
            args.instruction or DEFAULT_INSTRUCTION,
        ))
    if args.test_case in ("multimodal", "all"):
        cases.append((
            args.query,
            [{"text": description}, {"image": args.image},
             {"text": description, "image": args.image}],
            args.instruction or "Retrieve images or text relevant to the user's query.",
        ))
    for query, documents, instruction in cases:
        start_time = time.time()
        first_score_start = time.perf_counter()
        scores = []
        input_tokens_total = 0
        prefill_time_total = 0.0
        for doc in documents:
            output, tokens, prefill_time, _ = hmqwen.rank(query, doc, instruction)
            scores.extend(compute_logits(np.asarray(output).reshape(1, -1), None, sigmoid=args.sigmoid))
            input_tokens_total += tokens
            prefill_time_total += prefill_time
        rankings = sorted(
            [{"corpus_id": i, "score": score} for i, score in enumerate(scores)],
            key=lambda item: item["score"], reverse=True,
        )
        print("\nQuery:", json.dumps(query, ensure_ascii=False))
        print("Instruction:", instruction)
        print("Score type:", "sigmoid" if args.sigmoid else "raw logit")
        for rank, item in enumerate(rankings, start=1):
            index = item["corpus_id"]
            document = _normalize_item(documents[index])
            print(f"\nRank {rank} | Document {index} | Score: {item['score']:.6f}")
            if document["text"] is not None:
                print("  Text:", document["text"])
            for image in document["image"]:
                print("  Image:", image)
        show_statistics(input_tokens_total, prefill_time_total, time.time() - start_time)
