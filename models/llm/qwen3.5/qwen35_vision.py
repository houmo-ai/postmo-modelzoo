# Copyright (c) 2026 HOUMO AI
#
# File: qwen35_vision.py
# Description:
#   Qwen3.5 model-local Vision processor construction helpers.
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

"""Model-local Qwen3.5 vision processor construction helpers."""

from pathlib import Path

from transformers import AutoTokenizer
from transformers.video_processing_utils import BaseVideoProcessor

from image_processing_qwen3_5 import Qwen3_5ImageProcessor
from processing_qwen3_5 import Qwen3_5Processor as Qwen35Processor
from vision_process_qwen3_5 import process_vision_info


class _ImageOnlyVideoProcessor(BaseVideoProcessor):
    model_input_names = ["pixel_values_videos", "video_grid_thw"]

    def __call__(self, videos=None, **kwargs):
        raise ValueError("Video processor must be initialized before processing videos")


def ensure_video_processor(processor, tokenizer_path, patch_size):
    if not isinstance(processor.video_processor, _ImageOnlyVideoProcessor):
        return
    from transformers import AutoVideoProcessor

    video_processor = AutoVideoProcessor.from_pretrained(
        tokenizer_path, patch_size=patch_size, temporal_patch_size=2, merge_size=2,
    )
    for name, expected in (("patch_size", patch_size), ("temporal_patch_size", 2), ("merge_size", 2)):
        if int(getattr(video_processor, name)) != expected:
            raise ValueError(f"Video processor {name} must be {expected} for the Vision HMM")
    processor.video_processor = video_processor


def build_vision_processor(
    tokenizer_path,
    *,
    min_pixels: int,
    max_pixels: int,
    patch_size: int,
) -> Qwen35Processor:
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    chat_template = getattr(tokenizer, "chat_template", None)
    template_path = Path(tokenizer_path) / "chat_template.jinja"
    if chat_template is None and template_path.exists():
        chat_template = template_path.read_text(encoding="utf-8")
    image_processor = Qwen3_5ImageProcessor.from_pretrained(
        tokenizer_path,
        patch_size=patch_size,
        merge_size=2,
        temporal_patch_size=2,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    return Qwen35Processor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=_ImageOnlyVideoProcessor(),
        chat_template=chat_template,
    )


__all__ = ["build_vision_processor", "process_vision_info"]
