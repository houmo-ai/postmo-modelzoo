# Copyright (c) 2026 HOUMO AI
#
# File: host.py
# Description:
#   Implement CPU preprocessing, feature adapters, latent layouts,
#   numerical solvers, and video output helpers for Sol-H3 inference.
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
#
# Sol-H3 licensing:
# This file's Apache-2.0 license covers the HOUMO integration code only.
# Model weights and separately downloaded author sources retain their own terms.
# See models/media_gen/minimax-h3/README.MD, repository-root NOTICE and
# THIRD_PARTY_NOTICES, under "MiniMax Sol-H3", for sources and conditions.
#
# Upstream portions (Apache-2.0):
# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Reference-VAE tiling follows Diffusers v0.41.0:
# https://github.com/huggingface/diffusers/blob/v0.41.0/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py
# Qwen3-VL feature/vision adapters follow Transformers v5.16.1:
# https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
# HOUMO AI modifications: CPU geometry, static exported-session I/O, ordered VAE
# tile scheduling, packed feature/cache adapters and host-side validation.

"""CPU preprocessing, feature adapters, latent layouts and numerical solvers."""
from __future__ import annotations

import math
from copy import deepcopy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from collections.abc import Sequence
from fractions import Fraction
from math import ceil, prod, lcm
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image

from .config import (
    AUDIO_SIGMAS,
    FP16_MIN_POSITIVE,
    PLAIN_RMS_POLICY,
    REFINER_SIGMAS,
    ROLE_LAYOUT_FORMAT,
    ROLE_NAMES,
    SCALED_RMS_POLICY,
    VIDEO_SIGMAS,
)

@dataclass(frozen=True)
class H3PrecisionPolicy:
    residual_scale: float = 1024.0
    rms_norm_mode: str = "plain"
    rms_norm_eps: float | None = None
    text_residual_scale: float = 4.0
    attention_output_scale: float = 16.0
    ffn_product_scale: float = 512.0
    ffn_output_scale: float = 512.0

    def __post_init__(self):
        for name in (
            "residual_scale",
            "text_residual_scale",
            "attention_output_scale",
            "ffn_product_scale",
            "ffn_output_scale",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or (not math.isfinite(value))
                or (value < 1)
                or math.log2(value) % 1
            ):
                raise ValueError(f"{name} must be a finite power of two >= 1")
        if self.rms_norm_mode not in ("plain", "stable"):
            raise ValueError("rms_norm_mode must be plain or stable")
        if self.rms_norm_mode == "stable":
            if self.rms_norm_eps is not None:
                raise ValueError(
                    "stable RMSNorm uses source epsilon; set rms_norm_eps to null"
                )
        else:
            epsilon = (
                FP16_MIN_POSITIVE if self.rms_norm_eps is None else self.rms_norm_eps
            )
            if (
                not isinstance(epsilon, (int, float))
                or isinstance(epsilon, bool)
                or (not math.isfinite(epsilon))
            ):
                raise ValueError("rms_norm_eps must be finite")
            epsilon = float(torch.tensor(epsilon, dtype=torch.float32))
            if not math.isfinite(epsilon) or epsilon < 65504.0 ** (-2):
                raise ValueError(
                    "rms_norm_eps must keep the FP16 reciprocal <= 65504 after FP32 rounding"
                )
            object.__setattr__(self, "rms_norm_eps", epsilon)

    @property
    def scaled_rms_policy(self):
        return PLAIN_RMS_POLICY if self.rms_norm_mode == "plain" else SCALED_RMS_POLICY


@contextmanager
def measure_host(runtime, name):
    """Inclusive host/setup wall time; nested model work is reported separately."""
    with runtime.perf.scope(f"sol_h3.host.{name}"):
        yield


def require_finite(values, *, name):
    if isinstance(values, torch.Tensor):
        values = (values,)
    for value in values:
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise ValueError(
                f"{name}: non-finite tensor with shape {tuple(value.shape)}"
            )


def artifact_path(root, value):
    """Resolve bundle-relative files without permitting traversal outside it."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"Invalid bundle resource: {value!r}")
    relative = Path(value)
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise FileNotFoundError(f"Missing or invalid bundle resource: {value}")
    return path


MODES = ("t2va", "i2va", "l2va", "fl2va", "ref2va")
KEYFRAME_MODES = ("i2va", "l2va", "fl2va")

BRANCH_GRAPHS = ("h3_text_refiner", "h3_denoiser")


def mode_metadata(metadata, mode):
    """Select the native mode ABI while keeping every path relative to one root."""
    if metadata.get("mode") != "all" or mode not in MODES:
        raise ValueError(
            "mode views require a unified bundle and a supported input mode"
        )
    profiles, branches = metadata.get("mode_profiles", {}), metadata.get("branches", {})
    if set(profiles) != set(MODES) or set(branches) != {"base", "ref"}:
        raise ValueError(
            "unified Sol-H3 requires five mode profiles and two H3 branches"
        )
    selected = profiles[mode]
    branch_name = "ref" if mode == "ref2va" else "base"
    if selected.get("branch") != branch_name:
        raise ValueError("Sol-H3 input mode selects the wrong H3 weight branch")
    branch = branches[branch_name]
    aliases = branch.get("graphs", {})
    if set(aliases) != set(BRANCH_GRAPHS):
        raise ValueError("each H3 branch requires its own text refiner and denoiser")
    physical = [
        name for item in branches.values() for name in item.get("graphs", {}).values()
    ]
    if len(set(physical)) != 4 or any(
        name not in metadata["graphs"] for name in physical
    ):
        raise ValueError(
            "H3 branch graphs must identify four distinct exported components"
        )
    if len({metadata["graphs"][name]["path"] for name in physical}) != 4:
        raise ValueError("H3 branch graphs cannot alias the same exported weight file")
    resource = selected.get("input_config")
    if resource not in metadata["resources"]:
        raise ValueError("Sol-H3 mode is missing its native input contract")
    result = deepcopy(metadata)
    result.update(
        schema_version=(
            metadata["schema_version"]
            if metadata.get("schema_version") in (8, 9)
            else 4
        ),
        mode=mode,
        profile=selected["profile"],
        capacity_plan=deepcopy(selected["capacity_plan"]),
        text_capacity=selected["capacity_plan"]["text_capacity"],
        h3_adapter=deepcopy(branch["h3_adapter"]),
        h3_rope_config=deepcopy(branch["h3_rope_config"]),
        h3_role_layout=deepcopy(branch["h3_role_layout"]),
        folded_h3_projection_parameters=branch["folded_h3_projection_parameters"],
    )
    result["graphs"] = {
        name: value for name, value in result["graphs"].items() if name not in physical
    }
    result["graphs"].update(
        {name: deepcopy(metadata["graphs"][target]) for name, target in aliases.items()}
    )
    result["resources"]["input_config"] = metadata["resources"][resource]
    return result


@dataclass
class PreparedRequest:
    mode: str
    state: object
    components: object

    @property
    def keyframes(self):
        return self.state.get("keyframes") or []

    @property
    def references(self):
        return self.state.get("normalized_references") or []


def _local_image(value):
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    with Image.open(Path(value).expanduser().resolve(strict=True)) as image:
        return image.convert("RGB")


def _reference(value):
    from diffusers.modular_pipelines.minimax_h3.references import (
        MiniMaxH3AudioReference,
        MiniMaxH3ImageReference,
        MiniMaxH3Reference,
        MiniMaxH3VideoReference,
    )

    if isinstance(value, MiniMaxH3Reference):
        return value
    if not isinstance(value, dict) or set(value) != {"kind", "path"}:
        raise ValueError(
            "references must be native H3 references or {kind, path} dictionaries"
        )
    classes = dict(
        image=MiniMaxH3ImageReference,
        video=MiniMaxH3VideoReference,
        audio=MiniMaxH3AudioReference,
    )
    if value["kind"] not in classes:
        raise ValueError("reference kind must be image, video or audio")
    path = Path(value["path"]).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError("reference path must name a local media file")
    reference = classes[value["kind"]].from_file(path)
    if reference.has_audio:
        _trim_file_audio_padding(reference, path)
    return reference


def _trim_file_audio_padding(reference, path):
    """Remove only a codec's partial final frame beyond the audio presentation.

    Native file decoding already skips encoder priming, but concatenates the
    final decoded frame in full. Stream duration is a length (independent of
    start_time), not the container/video duration or the configured budget.
    Unknown duration and larger discrepancies retain the decoded samples so
    normal duration validation can reject them instead of hiding real audio.
    """
    import av

    with av.open(str(path)) as container:
        # Match the native from_file loader's first audio stream selection.
        stream = container.streams.audio[0]
        frame_size = stream.codec_context.frame_size
        if stream.duration is None or stream.time_base is None or not frame_size:
            return
        samples = ceil(stream.duration * stream.time_base * reference.sample_rate)
        excess = reference.audio.shape[-1] - samples
        if samples > 0 and 0 < excess < frame_size:
            reference.audio = reference.audio[..., :samples]


def _validate_durations(references, limits=None):
    totals = dict(video=0.0, audio=0.0)
    if limits is not None:
        for kind in ("image", "video", "audio"):
            maximum = limits.get(kind, {}).get("max_count", 0)
            if sum((ref.kind == kind for ref in references)) > maximum:
                raise ValueError(
                    f"reference {kind} count exceeds configured maximum {maximum}"
                )
    for reference in references:
        if reference.kind == "video":
            if not np.isfinite(reference.fps) or reference.fps <= 0:
                raise ValueError("reference video fps must be finite and positive")
            duration = len(reference.frames) / reference.fps
            if not 2 <= duration <= 15:
                raise ValueError(
                    "each reference video must last between 2 and 15 seconds"
                )
            if (
                limits is not None
                and duration
                > limits.get("video", {}).get("max_duration_seconds", 5) + 1e-06
            ):
                raise ValueError("reference video duration exceeds configured maximum")
            totals["video"] += duration
        if reference.has_audio:
            rate = 32000 if reference.sample_rate is None else reference.sample_rate
            if not np.isfinite(rate) or rate <= 0:
                raise ValueError(
                    "reference audio requires its finite positive sample_rate"
                )
            duration = reference.audio.shape[-1] / rate
            if not 2 <= duration <= 15:
                raise ValueError(
                    "each reference soundtrack must last between 2 and 15 seconds"
                )
            if (
                limits is not None
                and duration
                > limits.get("audio", {}).get("max_duration_seconds", 5) + 1e-06
            ):
                raise ValueError(
                    "reference soundtrack duration exceeds configured maximum"
                )
            totals["audio"] += duration
    if any((total > 15 + 1e-06 for total in totals.values())):
        raise ValueError(
            "reference videos and soundtracks each have a 15-second total budget"
        )


def infer_mode(*, image=None, last_image=None, references=None):
    """Resolve media routing before opening any file or loading model weights."""
    if references is not None and (
        not isinstance(references, (list, tuple)) or not references
    ):
        raise ValueError("references must be a nonempty ordered sequence")
    if references is not None and (image is not None or last_image is not None):
        raise ValueError(
            "Ref2VA references cannot be combined with first/last keyframes"
        )
    return (
        "ref2va"
        if references is not None
        else (
            "fl2va"
            if image is not None and last_image is not None
            else (
                "i2va"
                if image is not None
                else "l2va" if last_image is not None else "t2va"
            )
        )
    )


def image_gears(options):
    gears = options.get("vae_gears")
    if gears is None:
        return None
    if (
        not isinstance(gears, (list, tuple))
        or not gears
        or any(
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or any(type(n) is not int or n < 64 or n % 32 for n in shape)
            for shape in gears
        )
    ):
        raise ValueError(
            "reference image VAE gears must be positive 32-aligned height/width pairs"
        )
    result = tuple(tuple(shape) for shape in gears)
    if len(set(result)) != len(result):
        raise ValueError("reference image VAE gears must be unique")
    return result


def video_gear(options):
    shape = options.get("vae_size")
    if shape is None:
        return None
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(type(n) is not int or n < 64 or n % 32 for n in shape)
    ):
        raise ValueError(
            "reference video VAE size must be a positive 32-aligned height/width pair"
        )
    return tuple(shape)


def image_size(height, width, gears, target_area):
    """Choose the fixed gear whose aspect ratio is closest to the source."""
    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
        raise ValueError("reference image dimensions must be positive integers")
    if type(target_area) is not int or target_area <= 0:
        raise ValueError("reference image target_area must be a positive integer")
    ratio = width / height
    if not 0.25 <= ratio <= 4:
        raise ValueError(
            "reference images must have an aspect ratio between 1:4 and 4:1"
        )
    if not gears:
        raise ValueError("reference image requires at least one VAE gear")
    return min(
        (tuple(shape) for shape in gears),
        key=lambda shape: (
            abs(math.log((shape[1] / shape[0]) / ratio)),
            abs(math.log(shape[0] * shape[1] / target_area)),
        ),
    )


def video_size(height, width, canvas):
    """Use the fixed spatial size exported for reference video."""
    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
        raise ValueError("reference video dimensions must be positive integers")
    if not 0.25 <= width / height <= 4:
        raise ValueError(
            "reference videos must have an aspect ratio between 1:4 and 4:1"
        )
    return tuple(canvas)


def _reference_image(value):
    """Convert an already decoded native reference to an RGB PIL image."""
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().movedim(0, -1).numpy()
    value = np.asarray(value)
    if value.ndim != 3 or value.shape[2] != 3:
        raise ValueError("reference images must contain RGB pixels")
    if value.dtype != np.uint8:
        value = (value * 255).round().clip(0, 255).astype(np.uint8)
    return Image.fromarray(value, mode="RGB")


def _reference_video_shape(frames):
    if isinstance(frames, list):
        width, height = frames[0].size
        return height, width
    if isinstance(frames, torch.Tensor):
        return int(frames.shape[-2]), int(frames.shape[-1])
    return int(frames.shape[1]), int(frames.shape[2])




def prepare_request(
    prompt,
    *,
    size,
    image=None,
    last_image=None,
    references=None,
    mode=None,
    reference_image_short_edge=2048,
    num_frames=124,
    reference_limits=None,
):
    """Resolve five modes without reimplementing native crop, resample or labels.

    Source media keep their own rates. Ref2VA order is never regrouped by kind.
    The reference image edge is explicit because native H3 and Sol-H3 variants
    can use different conditioning resolutions.
    """
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.modular_pipelines.minimax_h3.before_encoder import (
        MiniMaxH3Ref2VASetupStep,
        MiniMaxH3ResizeStep,
    )
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
        MiniMaxH3ModularPipeline,
    )
    from diffusers.modular_pipelines.modular_pipeline import PipelineState

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Sol-H3 requires a nonempty prompt")
    if len(size) != 2 or any(type(n) is not int or n <= 0 or n % 32 for n in size):
        raise ValueError(
            "Sol-H3 canvas height and width must be positive multiples of 32"
        )
    inferred = infer_mode(image=image, last_image=last_image, references=references)
    if mode is not None and mode != inferred:
        raise ValueError(f"mode {mode!r} does not match inputs for {inferred}")
    if reference_limits and inferred != "ref2va":
        raise ValueError("reference limits apply only to ref2va")
    if (
        type(reference_image_short_edge) is not int
        or reference_image_short_edge <= 0
        or reference_image_short_edge % 32
    ):
        raise ValueError("reference_image_short_edge must be a positive multiple of 32")
    config = SimpleNamespace(
        canvas_short_edge=min(size),
        canvas_max_pixels=size[0] * size[1],
        reference_image_short_edge=reference_image_short_edge,
    )
    components = SimpleNamespace(
        config=config,
        image_processor=VaeImageProcessor(vae_scale_factor=16),
        canvas_multiple=32,
        fps=24,
        vae_frames_per_chunk=17,
        vae_latents_per_chunk=5,
        # The 15-second Sol-H3 gear uses 362 aligned H3 frames, slightly
        # exceeding 15 seconds before the adapter crops to 361 output frames.
        min_duration=min(5, num_frames / 24),
        max_duration=max(15, num_frames / 24),
        audio_sampling_rate=32000,
    )
    components._execution_device = torch.device("cpu")
    for name in (
        "pixel_mean",
        "pixel_std",
        "keyframe_encode_seed",
        "keyframe_noise_aug",
        "text_tag",
        "video_tag",
        "audio_tag",
        "audio_channels",
        "audio_latent_channels",
    ):
        setattr(
            components, name, getattr(MiniMaxH3ModularPipeline, name).fget(components)
        )
    state = PipelineState(
        values=dict(prompt=prompt, height=size[0], width=size[1], num_frames=num_frames)
    )
    if inferred == "ref2va":
        entries = [_reference(value) for value in references]
        _validate_durations(entries, reference_limits)
        limits = reference_limits or {}
        gears = image_gears(limits.get("image", {}))
        canvas = video_gear(limits.get("video", {}))
        if gears:
            # The native setup normalizes references in order; its short-edge
            # result is replaced below by one direct aspect-aware resize.
            components.config.reference_image_short_edge = 32
        if limits.get("independent_duration", False):
            from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
                align_num_frames,
            )

            reference_seconds = max(
                limits.get("video", {}).get("max_duration_seconds", 0),
                limits.get("audio", {}).get("max_duration_seconds", 0),
            )
            target_frames = align_num_frames(num_frames, 17, 5)
            reference_frames = (
                align_num_frames(ceil(reference_seconds * 24), 17, 5)
                if reference_seconds
                else 0
            )
            state.set("num_frames", max(target_frames, reference_frames))
            components.max_duration = max(
                components.max_duration, state.get("num_frames") / 24
            )
        state.set("references", entries)
        if canvas:

            class FixedCanvasSetup(MiniMaxH3Ref2VASetupStep):
                @staticmethod
                def _normalize_video_condition(
                    frames, fps, count, multiple, short_edge, max_pixels, target_fps
                ):
                    height, width = _reference_video_shape(frames)
                    wanted = video_size(height, width, canvas)
                    result = MiniMaxH3Ref2VASetupStep._normalize_video_condition(
                        frames,
                        fps,
                        count,
                        multiple,
                        min(wanted),
                        wanted[0] * wanted[1],
                        target_fps,
                    )
                    if tuple(result.shape[1:3]) != wanted:
                        result = np.stack(
                            [
                                np.asarray(
                                    Image.fromarray(frame).resize(
                                        (wanted[1], wanted[0]), Image.Resampling.LANCZOS
                                    )
                                )
                                for frame in result
                            ]
                        )
                    return result

            setup = FixedCanvasSetup()
        else:
            setup = MiniMaxH3Ref2VASetupStep()
        setup(components, state)
        if limits.get("independent_duration", False):
            state.set("num_frames", target_frames)
        if gears:
            from diffusers.modular_pipelines.minimax_h3.references import (
                MiniMaxH3ImageReference,
            )

            normalized = list(state.get("normalized_references"))
            area = limits["image"].get("target_area", size[0] * size[1])
            for index, entry in enumerate(entries):
                if entry.kind == "image":
                    image_value = _reference_image(entry.image)
                    height, width = image_size(
                        image_value.height, image_value.width, gears, area
                    )
                    image_value = image_value.resize(
                        (width, height), Image.Resampling.LANCZOS
                    )
                    normalized[index] = MiniMaxH3ImageReference(image=image_value)
            state.set("normalized_references", normalized)
    else:
        state.set("image", None if image is None else _local_image(image))
        state.set(
            "last_image", None if last_image is None else _local_image(last_image)
        )
        MiniMaxH3ResizeStep()(components, state)
    return PreparedRequest(inferred, state, components)


def tokenize_prompt(prompt, tokenizer, maximum):
    """Validate user text before media work, without truncation or chat templates."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Sol-H3 requires a nonempty prompt")
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not 0 < len(ids) <= maximum:
        raise ValueError(f"Sol-H3 prompt must contain between one and {maximum} tokens")
    return ids


def prepare_configured_request(
    prompt, *, config, tokenizer, image=None, last_image=None, references=None
):
    """Apply an export profile's input contract to native media preparation.

    The caller supplies the validated export configuration saved with the bundle.
    Duration/count limits concern source media, before native truncation/resampling.
    Video soundtracks use the audio duration limit but not the standalone audio count.
    """
    tokenize_prompt(
        prompt,
        tokenizer,
        config.get("prompt", {}).get("max_tokens", config.get("text_capacity", 1024)),
    )
    limits = config.get("references", {})
    return prepare_request(
        prompt,
        size=config["draft_size"],
        num_frames=config["draft_frames"],
        mode=config.get("mode", "t2va"),
        image=image,
        last_image=last_image,
        references=references,
        reference_limits=limits,
        reference_image_short_edge=limits.get("image", {}).get("vae_short_edge", 2048),
    )


def encode_request(
    request,
    *,
    text_encoder,
    tokenizer,
    processor,
    vae=None,
    audio_vae=None,
    text_encoder_layer=50,
):
    """Run native presentation/conditioning blocks with supplied encoder adapters.

    Adapters may own exported sessions or native modules. They expose the same
    small encode/forward protocol, so reference labeling and latent sampling
    remain owned by Diffusers rather than duplicated in the deployment runtime.
    """
    from diffusers.modular_pipelines.minimax_h3 import encoders

    components, state = (request.components, request.state)
    components.text_encoder, components.tokenizer, components.processor = (
        text_encoder,
        tokenizer,
        processor,
    )
    components.vae, components.audio_vae = (vae, audio_vae)
    components.text_encoder_layer = text_encoder_layer
    if request.mode == "ref2va":
        if vae is None or audio_vae is None:
            raise ValueError(
                "Ref2VA requires the reference video and audio VAE adapters"
            )
        encoders.MiniMaxH3Ref2VATextEncoderStep()(components, state)
        encoders.MiniMaxH3Ref2VAReferenceEncoderStep()(components, state)
    else:
        encoders.MiniMaxH3FL2VATextEncoderStep()(components, state)
        if request.keyframes:
            if vae is None:
                raise ValueError("keyframes require the reference video VAE adapter")
            encoders.MiniMaxH3KeyframeVaeEncoderStep()(components, state)
        else:
            state.set("condition_latents", [])
        state.set("audio_condition_latents", [])
    return (state.get("prompt_embeds"), state.get("text_token_tags"))


def prepare_latents(request, *, seed, latent_channels=24):
    """Use native layout/noise/packing, including conditioning-first RNG order."""
    from diffusers.modular_pipelines.minimax_h3 import before_denoise
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Sol-H3 seed is outside the supported range")
    components, state = (request.components, request.state)
    components.scheduler = MiniMaxH3Scheduler()
    components.vae_spatial_compression_ratio = 16
    components.vae_latent_channels = latent_channels
    components.patch_size = (1, 2, 2)
    state.set("generator", torch.Generator(device="cpu").manual_seed(seed))
    layout = (
        before_denoise.MiniMaxH3Ref2VAPrepareLayoutStep
        if request.mode == "ref2va"
        else before_denoise.MiniMaxH3PrepareLayoutStep
    )
    layout()(components, state)
    if state.get("condition_latents"):
        before_denoise.MiniMaxH3PrepareConditionLatentsStep()(components, state)
    before_denoise.MiniMaxH3PrepareLatentsStep()(components, state)
    if request.mode == "ref2va":
        before_denoise.MiniMaxH3Ref2VAPrepareLatentsStep()(components, state)
    elif request.keyframes:
        before_denoise.MiniMaxH3FL2VAPrepareLatentsStep()(components, state)
    vi, ai, ti = (
        state.get(name) for name in ("video_indices", "audio_indices", "text_indices")
    )
    order = torch.cat((vi, ai, ti))
    roles = state.get("token_tags").clone()
    cv, ca = (
        state.get("num_condition_video_rows"),
        state.get("num_condition_audio_rows"),
    )
    roles[vi[:cv]], roles[ai[:ca]] = (3, 4)
    return (
        state.get("latents")[None],
        state.get("audio_latents")[None],
        roles[order].int(),
        state.get("position_ids")[order].float(),
        cv,
        ca,
    )


def geometry_inputs(grid_hw, capacity, grid_side, head_dim, *, device, dtype):
    """Host geometry in the processor's merge-major 2x2 patch order."""
    height, width = map(int, grid_hw)
    if (
        height <= 0
        or width <= 0
        or height % 2
        or width % 2
        or (height * width > capacity)
    ):
        raise ValueError("vision patch grid must be even and fit the patch capacity")
    if capacity % 4 or head_dim % 4 or grid_side <= 0:
        raise ValueError("invalid Qwen3-VL geometry configuration")
    count = height * width
    order = (
        torch.arange(count)
        .reshape(height // 2, 2, width // 2, 2)
        .permute(0, 2, 1, 3)
        .flatten()
    )
    h = torch.linspace(0, grid_side - 1, height)
    w = torch.linspace(0, grid_side - 1, width)
    hf, wf = (h.int(), w.int())
    hc, wc = ((hf + 1).clamp(max=grid_side - 1), (wf + 1).clamp(max=grid_side - 1))
    dh, dw = (h - hf, w - wf)
    indices = torch.stack(
        [
            (a[:, None] * grid_side + b[None, :]).flatten()[order]
            for a, b in ((hf, wf), (hf, wc), (hc, wf), (hc, wc))
        ]
    )
    weights = torch.stack(
        [
            (a[:, None] * b[None, :]).flatten()[order]
            for a, b in ((1 - dh, 1 - dw), (1 - dh, dw), (dh, 1 - dw), (dh, dw))
        ]
    )
    row = torch.arange(height)[:, None].expand(height, width).flatten()[order]
    col = torch.arange(width)[None, :].expand(height, width).flatten()[order]
    inv = 1.0 / 10000.0 ** (torch.arange(0, head_dim // 2, 2).float() / (head_dim // 2))
    angle = torch.cat((row[:, None] * inv, col[:, None] * inv), dim=-1)
    angle = torch.cat((angle, angle), dim=-1)
    pad = capacity - count
    indices = torch.nn.functional.pad(indices, (0, pad)).to(
        device=device, dtype=torch.int32
    )
    weights = torch.nn.functional.pad(weights, (0, pad)).to(device=device, dtype=dtype)
    cos = torch.nn.functional.pad(angle.cos(), (0, 0, 0, pad), value=1).to(
        device=device, dtype=dtype
    )
    sin = torch.nn.functional.pad(angle.sin(), (0, 0, 0, pad)).to(
        device=device, dtype=dtype
    )
    mask = (
        (torch.arange(capacity, device=device) < count)
        .to(dtype)
        .reshape(1, capacity, 1)
    )
    return (
        indices,
        weights,
        cos[None, None],
        sin[None, None],
        (1 - mask.reshape(1, 1, 1, capacity)) * -65504,
    )


class PackedVisionSession:
    def __init__(
        self,
        session,
        capacity,
        grid_side,
        head_dim,
        *,
        device,
        dtype=torch.float16,
    ):
        self.session, self.capacity = (session, capacity)
        self.grid_side, self.head_dim, self.device = (grid_side, head_dim, device)
        self.dtype = dtype

    def __call__(self, patches, grid_thw):
        time, height, width = map(int, grid_thw)
        if time != 1 or patches.shape != (height * width, 1536):
            raise ValueError("vision session requires one image's processor patches")
        geometry = geometry_inputs(
            (height, width),
            self.capacity,
            self.grid_side,
            self.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        patches = patches.to(device=self.device, dtype=self.dtype)
        patches = torch.nn.functional.pad(
            patches, (0, 0, 0, self.capacity - patches.shape[0])
        )[None]
        output = self.session(patches, *geometry)
        return tuple((value[:, : height * width // 4].clone() for value in output))


class MappedTokenEmbedding(nn.Module):
    """CPU-only embedding lookup without a full FP32 vocabulary allocation.

    The immutable FP16 table stays file-backed. Only requested rows are copied,
    converted to FP32 and scaled, in the same order as the original full-table
    implementation. Mapping does not pre-read all file pages into RAM.
    """

    def __init__(self, path, *, divisor):
        super().__init__()
        table = np.load(path, mmap_mode="r", allow_pickle=False)
        if table.ndim != 2 or table.dtype != np.float16 or min(table.shape) <= 0:
            if isinstance(table, np.memmap):
                table._mmap.close()
            raise ValueError("Text embedding must be a nonempty FP16 matrix")
        self._table = table
        self.num_embeddings, self.embedding_dim = table.shape
        self.divisor = divisor

    def forward(self, input_ids):
        if self._table is None:
            raise RuntimeError("Text embedding mapping has been closed")
        if input_ids.device.type != "cpu" or input_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Text embedding IDs must be CPU INT32/INT64 tensors")
        ids = input_ids.detach().numpy()
        if ids.size and (ids.min() < 0 or ids.max() >= self.num_embeddings):
            raise IndexError("Text embedding token ID is outside the vocabulary")
        # Return owning, writable storage, never a view into the mapped file.
        rows = torch.from_numpy(np.array(self._table[ids], copy=True)).float()
        return rows * self.divisor

    def close(self):
        table, self._table = self._table, None
        if table is not None:
            table._mmap.close()


class LanguageFeatureAdapter(nn.Module):
    def __init__(self, config, embedding, run_features, *, feature_layer, divisor):
        super().__init__()
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLTextRotaryEmbedding,
        )

        if not 0 < feature_layer < config.num_hidden_layers:
            raise ValueError(
                "conditioning must select an intermediate, pre-norm hidden state"
            )
        self.config, self.feature_layer, self.divisor = (config, feature_layer, divisor)
        self.embed_tokens = embedding
        self.rotary_emb = Qwen3VLTextRotaryEmbedding(config)
        self.run_features = run_features

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(
        self,
        *,
        inputs_embeds,
        position_ids=None,
        attention_mask=None,
        past_key_values=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        **kwargs,
    ):
        from transformers.modeling_outputs import BaseModelOutputWithPast

        if (
            inputs_embeds.ndim != 3
            or inputs_embeds.shape[0] != 1
            or past_key_values is not None
        ):
            raise ValueError(
                "H3 conditioning consumes a complete batch-one presentation"
            )
        if attention_mask is not None and (
            attention_mask.shape != inputs_embeds.shape[:2]
            or not bool(attention_mask.bool().all())
        ):
            raise ValueError(
                "H3 presentation must contain only valid tokens before chunk padding"
            )
        hidden = inputs_embeds.float().cpu() / self.divisor
        if position_ids is None:
            position_ids = torch.arange(hidden.shape[1])[None, None].expand(3, 1, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None].expand(3, -1, -1)
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[1:]
        cos, sin = self.rotary_emb(hidden, position_ids.cpu())
        additions = [torch.zeros_like(hidden) for _ in range(3)]
        if deepstack_visual_embeds is not None:
            if len(deepstack_visual_embeds) != 3 or visual_pos_masks is None:
                raise ValueError(
                    "H3 vision conditioning requires three DeepStack features and their token mask"
                )
            mask = visual_pos_masks.cpu()
            for target, value in zip(additions, deepstack_visual_embeds, strict=True):
                target[mask] = value.float().cpu() / self.divisor
        if self.feature_layer <= len(additions):
            additions[self.feature_layer - 1].zero_()
        features = self.run_features(hidden, cos, sin, additions).float() * self.divisor
        if features.shape != hidden.shape:
            raise ValueError(
                "conditioner feature sessions must preserve the complete presentation length"
            )
        states = (None,) * self.feature_layer + (features,)
        return BaseModelOutputWithPast(last_hidden_state=features, hidden_states=states)


class H3FeatureEncoder(nn.Module):
    def __init__(
        self, config, embedding, vision, run_features, *, feature_layer=50, divisor=16
    ):
        super().__init__()
        from transformers import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

        self.config = Qwen3VLConfig.from_dict(config)
        if (embedding.num_embeddings, embedding.embedding_dim) != (
            self.config.text_config.vocab_size,
            self.config.text_config.hidden_size,
        ):
            raise ValueError("Mapped embedding shape disagrees with Qwen text config")
        with torch.device("meta"):
            self.model = Qwen3VLModel(self.config)
        self.model.visual = vision
        self.model.language_model = LanguageFeatureAdapter(
            self.config.text_config,
            embedding,
            run_features,
            feature_layer=feature_layer,
            divisor=divisor,
        )
        self.dtype = torch.float32

    def forward(self, **kwargs):
        return self.model(**kwargs)


class VisionFeatureAdapter(torch.nn.Module):
    """Native Qwen vision protocol over exported per-frame packed sessions.

    Native vision attention is independent between temporal patch groups. The
    original grid and media order are retained when their outputs are joined.
    This adapter owns no floating vision backbone or fallback weights.
    """

    def __init__(
        self,
        invoke,
        config,
        *,
        gears,
        device="cpu",
        dtype=torch.float16,
    ):
        super().__init__()
        capacities = [gear["capacity"] for gear in gears]
        if (
            not capacities
            or capacities != sorted(set(capacities))
            or any(
                (
                    type(value) is not int or value <= 0 or value % 4
                    for value in capacities
                )
            )
            or (len({gear["graph"] for gear in gears}) != len(gears))
        ):
            raise ValueError(
                "vision gears require distinct graphs and increasing patch capacities"
            )
        self.sessions = [
            (
                gear["capacity"],
                PackedVisionSession(
                    lambda *values, name=gear["graph"]: invoke(name, *values),
                    gear["capacity"],
                    int(config["num_position_embeddings"] ** 0.5),
                    config["hidden_size"] // config["num_heads"],
                    device=device,
                    dtype=dtype,
                ),
            )
            for gear in gears
        ]
        self.dtype = dtype
        self.spatial_merge_size = config["spatial_merge_size"]

    def forward(self, pixel_values, grid_thw, **kwargs):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            BaseModelOutputWithDeepstackFeatures,
        )

        if grid_thw.ndim != 2 or grid_thw.shape[1] != 3 or grid_thw.is_floating_point():
            raise ValueError("vision grids must be an integer [media, 3] tensor")
        grids = grid_thw.detach().cpu().tolist()
        if not grids or any(
            (t <= 0 or h <= 0 or w <= 0 or h % 2 or w % 2 for t, h, w in grids)
        ):
            raise ValueError(
                "vision grids require positive temporal groups and even spatial dimensions"
            )
        if pixel_values.shape != (sum((t * h * w for t, h, w in grids)), 1536):
            raise ValueError(
                "vision pixels do not match the complete image/video grids"
            )
        outputs, offset = ([[], [], [], []], 0)
        for temporal, height, width in grids:
            count = height * width
            session = next(
                (session for capacity, session in self.sessions if count <= capacity),
                None,
            )
            if session is None:
                raise ValueError(
                    f"vision patch count {count} exceeds exported maximum {self.sessions[-1][0]}"
                )
            for _ in range(temporal):
                result = session(
                    pixel_values[offset : offset + count], (1, height, width)
                )
                for rows, value in zip(outputs, result, strict=True):
                    rows.append(value[0])
                offset += count
        joined = [torch.cat(values, dim=0) for values in outputs]
        return BaseModelOutputWithDeepstackFeatures(
            pooler_output=joined[0], deepstack_features=joined[1:]
        )


class MiniMaxH3VAEEncoderWrapper(nn.Module):
    def __init__(
        self,
        vae: nn.Module,
        tile_encoder: nn.Module | None = None,
        *,
        wrap_modules: bool = True,
    ):
        super().__init__()
        if tile_encoder is None or wrap_modules:
            raise ValueError(
                "Standalone reference VAE requires an exported tile encoder"
            )
        self.vae = vae
        self.tile_encoder = tile_encoder

    def _encode_clip(self, video: torch.Tensor, encode=None, *, collect_only=False):
        encode = self.tile_encoder if encode is None else encode
        if not self.vae.use_tiling:
            return encode(video)
        height, width = video.shape[-2:]
        y_indices, y_lengths, y_overlaps = self.vae._split_tiles(
            height,
            self.vae.tile_sample_min_height,
            self.vae.tile_sample_min_overlap_height,
        )
        x_indices, x_lengths, x_overlaps = self.vae._split_tiles(
            width,
            self.vae.tile_sample_min_width,
            self.vae.tile_sample_min_overlap_width,
        )
        rows = []
        for y_index, y_length in zip(y_indices, y_lengths, strict=True):
            row = []
            for x_index, x_length in zip(x_indices, x_lengths, strict=True):
                tile = video[
                    ..., y_index : y_index + y_length, x_index : x_index + x_length
                ]
                row.append(encode(tile))
            rows.append(row)
        ratio = self.vae.spatial_compression_ratio
        if collect_only:
            return None
        latent_y_overlaps = [overlap // ratio for overlap in y_overlaps]
        latent_x_overlaps = [overlap // ratio for overlap in x_overlaps]
        return self.vae._stitch_tiles(rows, latent_y_overlaps, latent_x_overlaps)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        clip_length = self.vae.config.clip_length
        num_frames = video.shape[2]
        if num_frames == 1:
            return self._encode_clip(video)
        if num_frames % clip_length != 0:
            pad_frames = -num_frames % clip_length
            video = torch.cat(
                [video, video[:, :, -1:].repeat(1, 1, pad_frames, 1, 1)], dim=2
            )
        clips = list(video.split(clip_length, dim=2))
        invoke_many = getattr(self.tile_encoder, "invoke_many", None)
        if invoke_many is None:
            encoded = [self._encode_clip(clip) for clip in clips]
        else:
            # Record tile views without encoding/stitching, then replay the
            # exact native traversal with ordered results. No RNG is consumed.
            tiles = []

            def record(tile):
                tiles.append(tile)
                return tile

            # Capture only the tiling traversal; stitching must wait for latents.
            for clip in clips:
                self._encode_clip(clip, record, collect_only=True)
            results = iter(invoke_many(tiles))
            encoded = [
                self._encode_clip(clip, lambda _: next(results)) for clip in clips
            ]
        moments = torch.cat(encoded, dim=2)
        if self.vae.config.token_drop > 0:
            moments = moments[:, :, : -self.vae.config.token_drop]
        return moments


def _vae_shell(config, *, keep_encoder):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
        AutoencoderKLMiniMaxH3,
    )

    with torch.device("meta"):
        vae = AutoencoderKLMiniMaxH3.from_config(config)
    vae.decoder = vae.post_quant_conv = nn.Identity()
    if not keep_encoder:
        vae.encoder = vae.quant_conv = nn.Identity()
    return vae


def invoke_reference_tile(metadata, shape, pixels, invoke, *, mode=None):
    """1103 fixed_v1 encoders: no padding/masked legacy VAE interfaces."""
    if tuple(pixels.shape[2:]) != tuple(shape):
        raise ValueError("Reference pixels do not match the requested fixed geometry")
    if (mode or metadata.get("mode")) in KEYFRAME_MODES:
        base = metadata["reference_vae_base"]
        if tuple(shape) != tuple(base["shape"]):
            raise ValueError(
                "Keyframe pixels do not match the full-frame reference VAE"
            )
        name = base["graph"]
    else:
        name = metadata["reference_vae_tiles"].get("x".join(map(str, shape)))
        if name is None:
            raise ValueError(
                f"Reference VAE geometry {shape} is outside the exported profile"
            )
    return invoke(name, pixels)


class _TileSession(nn.Module):
    def __init__(self, invoke):
        super().__init__()
        self.invoke = invoke

    def forward(self, value):
        return self.invoke(tuple(value.shape[2:]), value).float()


class ReferenceVAEAdapter(nn.Module):
    def __init__(
        self, config, invoke, *, tile_size=(768, 768), overlap=(64, 64), untiled=False
    ):
        super().__init__()
        vae = _vae_shell(config, keep_encoder=False)
        ratio = vae.spatial_compression_ratio
        if (
            len(tile_size) != 2
            or len(overlap) != 2
            or any((type(n) is not int or n <= 0 or n % ratio for n in tile_size))
            or any((type(n) is not int or n < 0 or n % ratio for n in overlap))
            or any((o >= t for o, t in zip(overlap, tile_size, strict=True)))
        ):
            raise ValueError(
                "reference VAE tiles and overlaps must be latent-aligned with positive stride"
            )
        vae.enable_tiling(
            tile_sample_min_height=tile_size[0],
            tile_sample_min_width=tile_size[1],
            tile_sample_min_overlap_height=overlap[0],
            tile_sample_min_overlap_width=overlap[1],
        )
        vae.tile_sample_min_overlap_height, vae.tile_sample_min_overlap_width = overlap
        if untiled:
            vae.disable_tiling()
        self.config, self.spatial_compression_ratio = (vae.config, ratio)
        self.encoder = MiniMaxH3VAEEncoderWrapper(
            vae, tile_encoder=_TileSession(invoke), wrap_modules=False
        )
        self.dtype = torch.float32

    def encode(self, pixels, return_dict=True):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
        from diffusers.models.modeling_outputs import AutoencoderKLOutput

        if (
            pixels.ndim != 5
            or pixels.shape[0] != 1
            or pixels.shape[1] != self.config.in_channels
        ):
            raise ValueError("reference VAE requires batch-one [B, C, T, H, W] pixels")
        posterior = DiagonalGaussianDistribution(self.encoder(pixels.float()))
        return (
            AutoencoderKLOutput(latent_dist=posterior) if return_dict else (posterior,)
        )


class _MeanPosterior:
    def __init__(self, mean):
        self.mean = mean

    def mode(self):
        return self.mean


class ReferenceAudioAdapter:
    """The native reference path consumes posterior.mode(), never a sample."""

    def __init__(self, config, invoke, *, max_frames):
        from types import SimpleNamespace

        self.config = SimpleNamespace(**config)
        self.hop_length = prod(config["encoder_rates"])
        self.max_frames, self.invoke = (max_frames, invoke)

    def encode(self, waveform, return_dict=True):
        from types import SimpleNamespace

        if (
            waveform.ndim != 3
            or waveform.shape[:2] != (2, 1)
            or waveform.shape[-1] <= 0
        ):
            raise ValueError("reference audio expects two mono batches [2, 1, samples]")
        count = (waveform.shape[-1] + self.hop_length - 1) // self.hop_length
        if count > self.max_frames:
            raise ValueError("reference audio exceeds the exported frame capacity")
        padded = F.pad(
            waveform.float(),
            (0, self.max_frames * self.hop_length - waveform.shape[-1]),
        )
        mask = (torch.arange(self.max_frames) < count).float().reshape(1, 1, -1)
        mean = self.invoke(padded, mask)[:, :, :count].float()
        posterior = _MeanPosterior(mean)
        return SimpleNamespace(latent_dist=posterior) if return_dict else (posterior,)


def decoder_mask_inputs(latent, shape, scales):
    """Pad one native tile and describe its valid rectangle at every resolution."""
    frames, height, width = map(int, shape)
    if (
        latent.ndim != 5
        or latent.shape[2] != frames
        or any(
            (
                n > limit
                for n, limit in zip(latent.shape[-2:], (height, width), strict=True)
            )
        )
    ):
        raise ValueError(
            "decoder tile exceeds the shared graph or changes its temporal boundary"
        )
    h, w = latent.shape[-2:]
    masks = []
    for sy, sx in scales:
        mask = latent.new_zeros((1, 1, 1, height * sy, width * sx))
        mask[..., : h * sy, : w * sx] = 1
        masks.append(mask)
    padded = torch.nn.functional.pad(latent, (0, width - w, 0, height - h))
    return (padded, *masks)


def initial_h3(seed, *, size=(384, 672), video_frames=37, audio_frames=207):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        patchify_video_latents,
    )

    generator = torch.Generator(device="cpu").manual_seed(seed)
    height, width = size
    video = torch.randn(
        (1, 24, video_frames, height // 16, width // 16),
        generator=generator,
        dtype=torch.float32,
    )
    video = patchify_video_latents(video, (1, 2, 2))[None]
    audio = torch.randn(
        (1, 2 * audio_frames, 32), generator=generator, dtype=torch.float32
    )
    return video, audio


def unpatch_h3(video, *, size=(384, 672), frames=37):
    height, width = size[0] // 16, size[1] // 16
    return (
        video.reshape(1, frames, height // 2, width // 2, 24, 1, 2, 2)
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .reshape(1, 24, frames, height, width)
    )


def upscale_h3(invoke, latent, plans, statistics, *, prepared=None):
    chain = upscale_h3_calls(latent, plans, statistics, prepared=prepared)
    try:
        name, segment = next(chain)
        while True:
            name, segment = chain.send(invoke(name, segment))
    except StopIteration as done:
        return done.value


def prepare_upscale_h3(latent, plans, statistics):
    """Normalize and pad once; keep source views alive until all calls finish."""
    mean, std = (
        torch.tensor(statistics[name], dtype=torch.float32).reshape(1, 24, 1, 1, 1)
        for name in ("mean", "std")
    )
    normalized = (latent.float() - mean) / std
    padded = F.pad(normalized, (0, 0, 0, 0, 5, 5), mode="replicate")
    calls = []
    for plan in plans:
        segment = padded[:, :, plan["input_start"] : plan["input_end"]]
        calls.append((f"h3_upscale_t{segment.shape[2]}", segment))
    return calls, mean, std


def upscale_h3_calls(latent, plans, statistics, *, prepared=None):
    """Yield model calls; serial and asynchronous paths share identical fusion."""
    calls, mean, std = (
        prepare_upscale_h3(latent, plans, statistics)
        if prepared is None else prepared
    )
    output = torch.zeros(
        1, 24, latent.shape[2], latent.shape[3] * 2, latent.shape[4] * 2
    )
    weights = torch.zeros(1, 1, latent.shape[2], 1, 1)
    for plan, (name, segment) in zip(plans, calls, strict=True):
        value = (yield name, segment).float()
        value = value[:, :, plan["crop_start"] : plan["crop_end"]]
        weight = torch.tensor(plan["weights"]).reshape(1, 1, -1, 1, 1)
        start, end = (plan["output_start"], plan["output_end"])
        output[:, :, start:end] += value * weight
        weights[:, :, start:end] += weight
    if bool((weights <= 0).any()):
        raise ValueError("upscaler chunk plan leaves frames uncovered")
    result = output / weights * std + mean
    require_finite(result, name="H3 x2 upscale")
    return result


def denormalize_h3_audio(latent, config):
    """Restore the native H3 audio VAE's channel-wise scale before decoding."""
    mean, std = (
        torch.tensor(config[key]).reshape(1, 32, 1)
        for key in ("latents_mean", "latents_std")
    )
    return latent.float() * std + mean


def fit_ltx_audio(encoded, refiner_frames):
    """Crop or zero-pad encoded audio to the static LTX temporal gear."""
    frames = round(refiner_frames / 24 * 25)
    result = torch.zeros(1, 8, frames, 16)
    count = min(frames, encoded.shape[2])
    result[:, :, :count] = encoded[:, :, :count]
    return result


def audio_mel(pcm, *, source_rate, config):
    import torchaudio

    waveform = pcm.detach().float().reshape(1, 2, -1)
    rate = config["sample_rate"]
    if source_rate != rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, rate)
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=rate,
        n_fft=config["n_fft"],
        win_length=config["n_fft"],
        hop_length=config["mel_hop_length"],
        f_min=0,
        f_max=rate / 2,
        n_mels=config["mel_bins"],
        window_fn=torch.hann_window,
        center=True,
        pad_mode="reflect",
        power=1.0,
        mel_scale="slaney",
        norm="slaney",
    )
    result = transform(waveform).clamp_min(1e-05).log().permute(0, 1, 3, 2).contiguous()
    require_finite(result, name="LTX log-mel frontend")
    return result


def conditioned_h3_layout(
    text_tags,
    *,
    size=(384, 672),
    anchors=(),
    references=(),
    visual_latents=(),
    audio_latents=(),
    video_frames=37,
    audio_frames=207,
):
    """Reuse native rotary positions, retaining the export's video/audio/text order."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3PrepareLayoutStep,
        MiniMaxH3Ref2VAPrepareLayoutStep,
    )

    geometry = (
        video_frames,
        size[0] // 16,
        size[1] // 16,
        audio_frames,
        (1, 2, 2),
        2,
        2,
        0,
    )
    if references:
        if anchors:
            raise ValueError(
                "reference and first/last frame inputs are mutually exclusive"
            )
        layout = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            text_tags,
            list(references),
            list(visual_latents),
            list(audio_latents),
            *geometry,
        )
    else:
        layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_tags, *geometry, keyframe_anchors=anchors
        )
    positions, tags, vi, ai, ti, cv, ca = layout
    order = torch.cat((vi, ai, ti))
    roles = tags.clone()
    roles[vi[:cv]] = 3
    roles[ai[:ca]] = 4
    return positions[order].float(), roles[order].int(), cv, ca


def conditioned_h3_updates(
    invoke,
    video,
    audio,
    text,
    cos,
    sin,
    text_length,
    row_roles,
    *,
    condition_video_rows=0,
    condition_audio_rows=0,
    schedule=None,
    step_scope=nullcontext,
):
    """Keep reference rows fixed, including their attention updates inside every DiT call."""
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler

    schedule = schedule or H3Schedule()
    vs, aus = (MiniMaxH3Scheduler(), MiniMaxH3Scheduler())
    vs.set_timesteps(sigmas=schedule.video_sigmas)
    aus.set_timesteps(sigmas=schedule.audio_sigmas)
    video, audio = (video.float().clone(), audio.float().clone())
    cv, ca = (condition_video_rows, condition_audio_rows)
    length = torch.tensor(
        [video.shape[1] + audio.shape[1] + text_length], dtype=torch.int32
    )
    for step in range(schedule.steps):
        # One sample covers input packing, the DiT call and both solver updates.
        with step_scope():
            v, a = invoke(
                video,
                audio,
                text,
                torch.tensor([step], dtype=torch.int32),
                cos,
                sin,
                length,
                row_roles,
            )
            require_finite((v, a), name=f"conditioned H3 velocity step {step}")
            video[:, cv:] = vs.step(
                v[:, cv:].float(), vs.timesteps[step], video[:, cv:], return_dict=False
            )[0]
            audio[:, ca:] = aus.step(
                a[:, ca:].float(), aus.timesteps[step], audio[:, ca:], return_dict=False
            )[0]
            require_finite((video, audio), name=f"conditioned H3 solver step {step}")
    return (video[:, cv:], audio[:, ca:])


def blend_decoded_tile(output, weights, pixels, tile, masks, index):
    """Accumulate one owning decoder result with only frame-sized FP32 pixels.

    Preserve tile order, mask multiplication order and FP32 multiply/add rounding.
    Crop the FP16 output before casting; boundary padding never needs FP32 storage.
    """
    oc = tuple(slice(*value) for value in tile["output"])
    frames = min(pixels.shape[2], oc[2].stop - oc[2].start)
    height, width = oc[3].stop - oc[3].start, oc[4].stop - oc[4].start
    mask = torch.ones((1, 1, 1, 1, 1))
    for axis in range(5):
        value = torch.from_numpy(masks[f"tile_{index}_axis_{axis}"])
        if axis == 2:
            value = value[:frames]
        shape = [1] * 5
        shape[axis] = value.numel()
        mask = mask * value.reshape(shape)
    for frame in range(frames):
        target = (*oc[:2], slice(oc[2].start + frame, oc[2].start + frame + 1), *oc[3:])
        current = pixels[:, :, frame : frame + 1, :height, :width].float()
        frame_mask = mask[:, :, frame : frame + 1] if mask.shape[2] > 1 else mask
        output[target] += current * frame_mask
        weights[:, :1, *target[2:]] += frame_mask[:, :1]


def decoded_video_uint8(output, weights):
    """Consume FP32 blend buffers, normalize/validate/convert one frame at a time."""
    _, channels, frames, height, width = output.shape
    result = np.empty((frames, height, width, channels), dtype=np.uint8)
    for index in range(frames):
        weight = weights[:, :, index]
        if bool((weight <= 0).any()):
            raise ValueError("video decoder tile plans leave output pixels uncovered")
        frame = output[:, :, index]
        frame.div_(weight)
        require_finite(frame, name="decoded video")
        # Separate in-place operations retain the original FP32 operation order.
        frame.add_(1).mul_(127.5).round_().clamp_(0, 255)
        result[index] = frame[0].permute(1, 2, 0).to(torch.uint8).numpy()
    return result


def write_video(path, pixels, pcm):
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = pcm.detach().float().reshape(2, -1).numpy()
    with av.open(str(path), mode="w") as container:
        video = container.add_stream("libx264", rate=24)
        video.width, video.height, video.pix_fmt = (
            pixels.shape[2],
            pixels.shape[1],
            "yuv420p",
        )
        video.options = {"crf": "19", "preset": "veryfast"}
        audio = container.add_stream("aac", rate=32000)
        audio.layout = "stereo"
        for index, image in enumerate(pixels):
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts, frame.time_base = (index, Fraction(1, 24))
            for packet in video.encode(frame):
                container.mux(packet)
        for start in range(0, waveform.shape[1], 1024):
            frame = av.AudioFrame.from_ndarray(
                np.ascontiguousarray(waveform[:, start : start + 1024]),
                format="fltp",
                layout="stereo",
            )
            frame.sample_rate, frame.pts, frame.time_base = (
                32000,
                start,
                Fraction(1, 32000),
            )
            for packet in audio.encode(frame):
                container.mux(packet)
        for stream in (video, audio):
            for packet in stream.encode(None):
                container.mux(packet)


@dataclass(frozen=True)
class H3Schedule:
    video_sigmas: tuple[float, ...] = VIDEO_SIGMAS
    audio_sigmas: tuple[float, ...] = AUDIO_SIGMAS

    def __post_init__(self):
        if len(self.video_sigmas) < 2 or len(self.video_sigmas) != len(
            self.audio_sigmas
        ):
            raise ValueError(
                "H3 requires matching video/audio schedules with at least two points"
            )
        for name, values in (
            ("video", self.video_sigmas),
            ("audio", self.audio_sigmas),
        ):
            if (
                values[0] != 1.0
                or values[-1] != 0.0
                or any(
                    (not a > b for a, b in zip(values[:-1], values[1:], strict=True))
                )
            ):
                raise ValueError(
                    f"{name} sigmas must decrease strictly from one to zero"
                )

    @property
    def steps(self):
        return len(self.video_sigmas) - 1


def role_spans(capacities):
    """Return nonempty ``(start, stop, role)`` spans in numeric role order."""
    if (
        len(capacities) != 5
        or any((type(n) is not int or n < 0 for n in capacities))
        or (not sum(capacities))
    ):
        raise ValueError(
            "H3 fixed-role capacities must contain five nonnegative integers with a positive total"
        )
    offset, spans = (0, [])
    for role, count in enumerate(capacities):
        if count:
            spans.append((offset, offset + count, role))
        offset += count
    return tuple(spans)


def role_capacities_from_plan(plan, *, block_size=256):
    """Conservatively cover a native capacity plan without calibration counts.

    The presentation budget includes visual rows and their delimiters. Charge
    that whole non-prompt budget to role zero and charge the presentation
    overhead to role one as well: its text/vision split can vary with media.
    This small overestimate avoids treating vision delimiters as plain text.
    Shared branches take componentwise maxima across their per-mode results.
    """
    if block_size not in (64, 128, 256, 512):
        raise ValueError("H3 role attention block_size must be 64, 128, 256 or 512")
    fields = (
        "target_video_tokens",
        "target_audio_tokens",
        "reference_video_tokens",
        "reference_audio_tokens",
        "text_tokens",
        "prompt_max_tokens",
        "presentation_overhead",
    )
    if any((type(plan.get(key)) is not int or plan[key] < 0 for key in fields)):
        raise ValueError("H3 role planning requires nonnegative native token counts")
    if plan["text_tokens"] < plan["prompt_max_tokens"]:
        raise ValueError(
            "H3 presentation token budget cannot be below the prompt budget"
        )
    alignment = plan.get("token_alignment", 256)
    if type(alignment) is not int or alignment <= 0:
        raise ValueError("H3 role token_alignment must be a positive integer")
    alignment = lcm(alignment, block_size)
    raw = (
        plan["target_video_tokens"] + plan["text_tokens"] - plan["prompt_max_tokens"],
        plan["prompt_max_tokens"] + plan["presentation_overhead"],
        plan["target_audio_tokens"],
        plan["reference_video_tokens"],
        plan["reference_audio_tokens"],
    )
    return tuple(((value + alignment - 1) // alignment * alignment for value in raw))


def valid_tokens_from_blocks(block_sizes, block_size):
    """O(N) validity used by the eager dense oracle, never an N-by-N mask."""
    offsets = torch.arange(block_size, device=block_sizes.device)
    return (offsets[None, None] < block_sizes[..., None]).flatten(1)


@dataclass(frozen=True)
class RoleLayout:
    capacities: tuple[int, ...]
    counts: tuple[int, ...]
    block_size: int
    positions: torch.Tensor
    roles: torch.Tensor
    pack: torch.Tensor
    head_unpack: torch.Tensor
    block_sizes: torch.Tensor
    attention_heads: int

    @property
    def valid_mask(self):
        return valid_tokens_from_blocks(self.block_sizes, self.block_size)

    @property
    def key_mask(self):
        """FP16 additive mask, broadcast over heads and queries: O(N), not O(N²)."""
        return torch.where(self.valid_mask[:, None, None, :], 0.0, -65504.0).half()


def make_role_layout(
    lengths,
    capacities,
    roles,
    positions,
    role_capacities,
    *,
    attention_heads,
    block_size=256,
):
    """Map native valid rows into fixed role slots and prepare an exact KV mask.

    Native rows and coordinates arrive in compact video/audio/text order. Each
    stream's input still has its original static capacity. ``pack`` indexes
    projected input rows plus one explicit zero row; padding maps to that zero
    row. ``head_unpack`` restores only video/audio output slots, also using an
    explicit zero row for their padding. No layer needs a hidden-state repack.

    Every physical block contains a valid prefix followed by padding. Block
    sizes retain that geometry for future routing; the exported dense graph
    consumes their O(N) broadcast key mask. Query padding is never selected by
    the output map and cannot become a key for any live row in a later layer.
    """
    if (
        len(lengths) != 3
        or len(capacities) != 3
        or any(
            (
                type(n) is not int
                or type(c) is not int
                or (not 0 <= n <= c)
                or (c <= 0)
                for n, c in zip(lengths, capacities, strict=True)
            )
        )
    ):
        raise ValueError(
            "H3 native row lengths must fit three positive source capacities"
        )
    spans = role_spans(role_capacities)
    if block_size not in (64, 128, 256, 512) or any(
        (capacity % block_size for capacity in role_capacities)
    ):
        raise ValueError("each H3 role capacity must align to the attention block size")
    if type(attention_heads) is not int or attention_heads <= 0:
        raise ValueError("H3 attention_heads must be a positive integer")
    valid = sum(lengths)
    if (
        roles.shape != (valid,)
        or roles.dtype not in (torch.int32, torch.int64)
        or positions.shape != (valid, 3)
    ):
        raise ValueError(
            "native H3 roles/positions must describe exactly the valid rows"
        )
    roles, positions = (roles.detach().cpu().long(), positions.detach().cpu().float())
    if not bool(torch.isfinite(positions).all()) or not bool(
        ((roles >= 0) & (roles < 5)).all()
    ):
        raise ValueError(
            "native H3 coordinates must be finite and roles must lie in [0,4]"
        )
    offset = 0
    for count, allowed in zip(lengths, ((0, 3), (2, 4), (0, 1)), strict=True):
        stream = roles[offset : offset + count]
        if not bool(((stream == allowed[0]) | (stream == allowed[1])).all()):
            raise ValueError("native H3 roles disagree with video/audio/text origins")
        offset += count
    source_rows, source_offset = ([], 0)
    for length, capacity in zip(lengths, capacities, strict=True):
        source_rows.append(torch.arange(source_offset, source_offset + length))
        source_offset += capacity
    source_rows = torch.cat(source_rows)
    total = sum(role_capacities)
    pack = torch.full((total,), source_offset, dtype=torch.int32)
    head_unpack = torch.full((capacities[0] + capacities[1],), total, dtype=torch.int32)
    destination_positions = torch.zeros((total, 3), dtype=torch.float32)
    fixed_roles = torch.empty(total, dtype=torch.int32)
    block_sizes = torch.zeros((1, total // block_size), dtype=torch.int32)
    counts = tuple((int((roles == role).sum()) for role in range(5)))
    if any(
        (
            count > capacity
            for count, capacity in zip(counts, role_capacities, strict=True)
        )
    ):
        raise ValueError(
            f"native H3 role counts {counts} exceed fixed capacities {tuple(role_capacities)}"
        )
    for start, stop, role in spans:
        selected = torch.nonzero(roles == role, as_tuple=False).flatten()
        count = selected.numel()
        destination = torch.arange(start, start + count)
        original = source_rows[selected]
        pack[destination] = original.to(torch.int32)
        destination_positions[destination] = positions[selected]
        fixed_roles[start:stop] = role
        head = original < head_unpack.numel()
        head_unpack[original[head]] = destination[head].to(torch.int32)
        blocks = torch.arange((stop - start) // block_size)
        block_sizes[0, start // block_size : stop // block_size] = (
            count - blocks * block_size
        ).clamp(0, block_size)
    return RoleLayout(
        tuple(role_capacities),
        counts,
        block_size,
        destination_positions,
        fixed_roles,
        pack,
        head_unpack,
        block_sizes,
        attention_heads,
    )


class RolePartitionedDraft:
    """Native request state over fixed AdaLN role slots and block-valid holes."""

    def __init__(
        self,
        request,
        *,
        seed,
        capacities,
        rope_config,
        role_capacities,
        attention_heads,
        attention_block_size=256,
    ):
        self.role_capacities = tuple(role_capacities)
        self.attention_heads, self.attention_block_size = (
            attention_heads,
            attention_block_size,
        )
        self.video, self.audio, roles, positions, self.cv, self.ca = prepare_latents(
            request, seed=seed
        )
        self.text_length = request.state.get("text_token_tags").numel()
        self._configure_slots(capacities, rope_config, roles, positions)

    @classmethod
    def from_text(
        cls,
        *,
        seed,
        size,
        text_length,
        capacities,
        rope_config,
        role_capacities,
        attention_heads,
        attention_block_size=256,
        video_frames=37,
        audio_frames=207,
    ):
        result = cls.__new__(cls)
        result.role_capacities = tuple(role_capacities)
        result.attention_heads, result.attention_block_size = (
            attention_heads,
            attention_block_size,
        )
        result.video, result.audio = initial_h3(
            seed, size=size, video_frames=video_frames, audio_frames=audio_frames
        )
        result.text_length = text_length
        positions, roles, result.cv, result.ca = conditioned_h3_layout(
            torch.ones(text_length, dtype=torch.int64),
            size=size,
            video_frames=video_frames,
            audio_frames=audio_frames,
        )
        result._configure_slots(capacities, rope_config, roles, positions)
        return result

    def _configure_slots(self, capacities, rope_config, roles, positions):
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3RotaryPosEmbed,
        )

        self.lengths = (self.video.shape[1], self.audio.shape[1], self.text_length)
        self.capacities = tuple(
            (
                capacities[key]
                for key in ("video_capacity", "audio_capacity", "text_capacity")
            )
        )
        self.layout = make_role_layout(
            self.lengths,
            self.capacities,
            roles,
            positions,
            self.role_capacities,
            attention_heads=self.attention_heads,
            block_size=self.attention_block_size,
        )
        self.roles = self.layout.roles
        self.key_mask = self.layout.key_mask
        cos, sin = MiniMaxH3RotaryPosEmbed(**rope_config)(self.layout.positions)
        self.cos, self.sin = (cos[None, None], sin[None, None])

    def inputs(self, text, *, video=None, audio=None, step=None):
        video = self.video if video is None else video
        audio = self.audio if audio is None else audio
        if text.shape[1] not in (self.text_length, self.capacities[2]):
            raise ValueError(
                "conditioned text must contain its valid rows or the exported capacity"
            )
        padded = tuple(
            (
                F.pad(value, (0, 0, 0, capacity - value.shape[1]))
                for value, capacity in zip(
                    (video, audio, text), self.capacities, strict=True
                )
            )
        )
        return (
            *padded,
            torch.zeros(1, dtype=torch.int32) if step is None else step,
            self.cos,
            self.sin,
            self.layout.pack,
            self.layout.head_unpack,
            self.key_mask,
        )

    def run(self, invoke, text, *, schedule=None, step_scope=nullcontext):
        def velocities(video, audio, text, step, *_):
            v, a = invoke(*self.inputs(text, video=video, audio=audio, step=step))
            return (v[:, : self.lengths[0]], a[:, : self.lengths[1]])

        return conditioned_h3_updates(
            velocities,
            self.video,
            self.audio,
            text,
            self.cos,
            self.sin,
            self.text_length,
            self.roles,
            schedule=schedule,
            condition_video_rows=self.cv,
            condition_audio_rows=self.ca,
            step_scope=step_scope,
        )


@dataclass(frozen=True)
class DurationGear:
    seconds: int
    draft_frames: int
    refiner_frames: int
    fps: int = 24

    @property
    def h3_video_frames(self):
        return (self.draft_frames - 5) // 17 * 5 + 2

    @property
    def h3_audio_frames(self):
        return round(self.draft_frames / self.fps * 40)

    @property
    def ltx_video_frames(self):
        return (self.refiner_frames - 1) // 8 + 1

    @property
    def ltx_audio_frames(self):
        return round(self.refiner_frames / self.fps * 25)


GEARS = {5: DurationGear(5, 124, 121), 15: DurationGear(15, 362, 361)}




def duration_gear(draft_frames, refiner_frames, fps=24):
    """Resolve an explicitly supported pair; never infer a gear by truncation."""
    for gear in GEARS.values():
        if (draft_frames, refiner_frames, fps) == (
            gear.draft_frames,
            gear.refiner_frames,
            gear.fps,
        ):
            return gear
    raise ValueError(
        f"unsupported Sol-H3 temporal gear: {(draft_frames, refiner_frames, fps)}"
    )


def validate_duration(metadata, requested=None):
    gear = duration_gear(
        metadata["draft_frames"], metadata["refiner_frames"], metadata["fps"]
    )
    if requested is not None and requested != gear.seconds:
        raise ValueError(
            f"Requested {requested}s, but this static bundle is {gear.seconds}s; use a matching --hmm-dir with its hmquant/ resources"
        )
    return gear


def audio_for_video(pcm, *, frames, fps=24, sample_rate=32000):
    """Fit output PCM to the presentation duration of the decoded video."""
    if type(frames) is not int or frames <= 0 or fps <= 0 or sample_rate <= 0:
        raise ValueError("video frames, fps and audio sample rate must be positive")
    samples = round(frames * sample_rate / fps)
    if pcm.shape[-1] < samples:
        return F.pad(pcm, (0, samples - pcm.shape[-1]))
    return pcm[..., :samples]


def _validate_size(size):
    if (
        not isinstance(size, Sequence)
        or len(size) != 2
        or any((type(n) is not int or n <= 0 or n % 32 for n in size))
    ):
        raise ValueError("LTX keyframe size must be two positive multiples of 32")


def _validate_latent(value, shape, name):
    if (
        not isinstance(value, torch.Tensor)
        or tuple(value.shape) != tuple(shape)
        or (not value.is_floating_point())
    ):
        raise ValueError(f"{name} must be a floating tensor of shape {tuple(shape)}")
    require_finite(value, name=name)


def prepare_keyframe_pixels(image, size, crf) -> torch.Tensor:
    """Prepare an SDR PIL image or local image path for the LTX image encoder.

    CRF is checkpoint metadata and must be supplied by the caller. Match the
    native SDR path: supported EXIF rotations, sRGB color conversion, optional
    H.264 recompression, bilinear aspect-ratio-preserving center crop, and
    [-1, 1] normalization. Recompression alone crops odd dimensions to even.
    Returns a CPU FP32 tensor shaped ``(1, 3, 1, H, W)`` without author imports.
    """
    from io import BytesIO
    from pathlib import Path
    import numpy as np
    from PIL import Image, ImageCms

    _validate_size(size)
    if type(crf) is not int or not 0 <= crf <= 51:
        raise ValueError(
            "LTX image conditioning CRF must be a resolved integer in [0, 51]"
        )
    if isinstance(image, Image.Image):
        source = image.copy()
    else:
        path = Path(image).expanduser().resolve(strict=True)
        if path.suffix.lower() == ".exr":
            raise ValueError(
                "LTX SDR keyframe preprocessing does not accept HDR EXR images"
            )
        with Image.open(path) as opened:
            source = opened.copy()
    orientation = source.getexif().get(274)
    if orientation in (3, 6, 8):
        source = source.rotate({3: 180, 6: 270, 8: 90}[orientation], expand=True)
    profile = source.info.get("icc_profile")
    if source.mode == "RGBA":
        source = source.convert("RGB")
    elif source.mode == "LA":
        source = source.convert("L")
    if profile:
        try:
            source = ImageCms.profileToProfile(
                source,
                ImageCms.ImageCmsProfile(BytesIO(profile)),
                ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")),
                outputMode="RGB",
            )
        except (ImageCms.PyCMSError, OSError, ValueError):
            source = source.convert("RGB")
    else:
        source = source.convert("RGB")
    pixels = np.array(source, dtype=np.uint8)
    if crf and min(pixels.shape[:2]) >= 2:
        import av

        with BytesIO() as buffer:
            with av.open(buffer, "w", format="mp4") as container:
                stream = container.add_stream(
                    "libx264", rate=1, options={"crf": str(crf), "preset": "veryfast"}
                )
                height, width = (pixels.shape[0] // 2 * 2, pixels.shape[1] // 2 * 2)
                stream.height, stream.width = (height, width)
                frame = av.VideoFrame.from_ndarray(
                    pixels[:height, :width], format="rgb24"
                ).reformat(format="yuv420p")
                container.mux(stream.encode(frame))
                container.mux(stream.encode())
            video = buffer.getvalue()
        with av.open(BytesIO(video)) as container:
            stream = next(
                (stream for stream in container.streams if stream.type == "video")
            )
            pixels = next(container.decode(stream)).to_ndarray(format="rgb24")
    value = torch.tensor(pixels, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    scale = max(size[0] / pixels.shape[0], size[1] / pixels.shape[1])
    height, width = (
        math.ceil(pixels.shape[0] * scale),
        math.ceil(pixels.shape[1] * scale),
    )
    value = torch.nn.functional.interpolate(
        value, size=(height, width), mode="bilinear", align_corners=False
    )
    top, left = ((height - size[0]) // 2, (width - size[1]) // 2)
    value = value[:, :, top : top + size[0], left : left + size[1]].unsqueeze(2)
    value = value / 127.5 - 1.0
    require_finite(value, name="LTX normalized keyframe pixels")
    return value


def align_keyframe_geometry(image, *, size):
    """Return one RGB canvas shared by H3/Qwen and LTX, without recompression.

    H3's native first-keyframe resize stretches to its fixed draft canvas,
    whereas LTX uses cover/center-crop. Resolve that conflict before branching.
    Keep CRF augmentation in the LTX encoder only; the shared image remains an
    uncompressed uint8 PIL image. Neither a caller-owned image nor a file is
    modified, and an already canvas-sized RGB input is pixel-idempotent.
    """
    if image is None:
        return None
    pixels = prepare_keyframe_pixels(image, size=size, crf=0)
    rgb = (
        ((pixels[0, :, 0].permute(1, 2, 0) + 1) * 127.5)
        .round()
        .clamp(0, 255)
        .to(torch.uint8)
        .numpy()
    )
    return Image.fromarray(rgb)


@dataclass(frozen=True)
class StaticKeyframeState:
    """Source-free solver state for the fixed 16-target plus one-guide graph.

    ``first_role`` selects noisy=0 or clean=1 for the first target frame.
    ``video_valid_length`` excludes an unused guide from attention. The guide
    remains present and frozen in solver storage, even when it is not valid.
    All floating tensors are FP32; only graph invocation casts model inputs.
    """

    video: torch.Tensor
    audio: torch.Tensor
    clean_video: torch.Tensor
    video_mask: torch.Tensor
    first_role: torch.Tensor
    video_valid_length: torch.Tensor
    size: tuple[int, int]
    target_frames: int
    audio_frozen: bool = False


@torch.no_grad()
def prepare_static_keyframe_state(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    *,
    keyframe_latents: Sequence[tuple[int, torch.Tensor]] = (),
    seed: int,
    size=(768, 1344),
    refiner_frames=121,
    device="cpu",
    dtype=torch.float16,
    noise_dtype=torch.bfloat16,
    video_noise: torch.Tensor | None = None,
    audio_noise: torch.Tensor | None = None,
    freeze_audio: bool = False,
) -> StaticKeyframeState:
    """Prepare native-strength endpoint conditions without author libraries.

    The fixed package accepts the first and last pixel-frame indices. Target video
    noise is drawn before audio noise at the requested device, using BF16 by
    default, and no noise is drawn for the appended guide. The two FP32 lerps
    preserve native GaussianNoiser arithmetic, including conditioned rows.
    Replay noise, when provided, uses packed target BNC shapes.
    """
    _validate_size(size)
    if type(freeze_audio) is not bool:
        raise ValueError("LTX freeze_audio must be a boolean")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("LTX keyframe seed is outside the supported range")
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("LTX keyframe dtype must be float16, bfloat16 or float32")
    if noise_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("LTX noise dtype must be float16, bfloat16 or float32")
    height, width = size[0] // 32, size[1] // 32
    frame_tokens = height * width
    if (
        type(refiner_frames) is not int
        or refiner_frames < 9
        or (refiner_frames - 1) % 8
    ):
        raise ValueError("LTX output frame count must be a positive 8n+1 temporal gear")
    target_frames = (refiner_frames - 1) // 8 + 1
    audio_frames = round(refiner_frames / 24 * 25)
    last_frame = refiner_frames - 1
    video_shape = (1, 128, target_frames, height, width)
    audio_shape = (1, 8, audio_frames, 16)
    image_shape = (1, 128, 1, height, width)
    _validate_latent(video_latent, video_shape, "LTX target video latent")
    _validate_latent(audio_latent, audio_shape, "LTX target audio latent")
    if not isinstance(keyframe_latents, Sequence):
        raise ValueError(
            "LTX keyframe latents must be a sequence of (pixel index, latent) pairs"
        )
    images = {}
    for frame_idx, latent in keyframe_latents:
        if (
            type(frame_idx) is not int
            or frame_idx not in (0, last_frame)
            or frame_idx in images
        ):
            raise ValueError(
                "static LTX keyframes require unique endpoint first/last indices"
            )
        _validate_latent(latent, image_shape, "LTX image latent")
        images[frame_idx] = latent

    device = torch.device(device)
    video = (
        video_latent.to(device=device, dtype=torch.float32)
        .permute(0, 2, 3, 4, 1)
        .reshape(1, -1, 128)
    )
    audio = (
        audio_latent.to(device=device, dtype=torch.float32)
        .permute(0, 2, 1, 3)
        .reshape(1, audio_frames, 128)
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    sampled = [
        torch.randn(
            value.shape, generator=generator, device=device, dtype=noise_dtype
        ).float()
        for value in (video, audio)
    ]
    for index, (value, reference) in enumerate(
        zip((video_noise, audio_noise), (video, audio), strict=True)
    ):
        if value is not None:
            _validate_latent(value, reference.shape, "LTX replay noise")
            sampled[index] = value.to(device=device, dtype=torch.float32)

    padded_video = torch.nn.functional.pad(video, (0, 0, 0, frame_tokens))
    clean = padded_video.clone()
    mask = torch.ones(
        (1, frame_tokens * (target_frames + 1), 1), device=device, dtype=torch.float32
    )
    mask[:, frame_tokens * target_frames :] = 0
    for frame_idx, value in images.items():
        value = (
            value.to(device=device, dtype=dtype)
            .float()
            .permute(0, 2, 3, 4, 1)
            .reshape(1, frame_tokens, 128)
        )
        begin = 0 if frame_idx == 0 else frame_tokens * target_frames
        clean[:, begin : begin + frame_tokens] = value
        mask[:, begin : begin + frame_tokens] = 0
    sigma = REFINER_SIGMAS[0]
    noised = torch.lerp(
        padded_video,
        torch.nn.functional.pad(sampled[0], (0, 0, 0, frame_tokens)),
        sigma,
    )
    video = torch.lerp(clean, noised, mask)
    if not freeze_audio:
        audio = torch.lerp(audio, sampled[1], sigma)
    require_finite((video, audio), name="static LTX initial state")
    return StaticKeyframeState(
        video=video,
        audio=audio,
        clean_video=clean,
        video_mask=mask,
        first_role=torch.tensor([int(0 in images)], dtype=torch.int32, device=device),
        video_valid_length=torch.tensor(
            [frame_tokens * (target_frames + int(last_frame in images))],
            dtype=torch.int32,
            device=device,
        ),
        size=tuple(size),
        target_frames=target_frames,
        audio_frozen=freeze_audio,
    )


@torch.no_grad()
def static_keyframe_step(
    state, video_velocity, audio_velocity, sigma: float, next_sigma: float
):
    """Native X0/postprocess/Euler operation order, entirely in package Host.

    Keep the conversion to X0 and back to velocity: simplifying to a direct
    velocity update changes FP32 rounding and clean-reference semantics.
    """
    if (
        not math.isfinite(sigma)
        or not math.isfinite(next_sigma)
        or not 0 <= next_sigma < sigma <= 1
    ):
        raise ValueError("LTX Euler sigmas must decrease from (0, 1] towards zero")
    _validate_latent(video_velocity, state.video.shape, "LTX video velocity")
    _validate_latent(audio_velocity, state.audio.shape, "LTX audio velocity")
    sigmas = state.video.new_tensor([sigma, next_sigma], dtype=torch.float32)
    current, delta = sigmas[0], sigmas[1] - sigmas[0]
    video_x0 = state.video - video_velocity.float() * (state.video_mask * sigma)
    video_x0 = video_x0 * state.video_mask + state.clean_video * (1 - state.video_mask)
    video = state.video + ((state.video - video_x0) / current) * delta
    audio = state.audio
    if not state.audio_frozen:
        audio_x0 = state.audio - audio_velocity.float() * sigma
        audio = state.audio + ((state.audio - audio_x0) / current) * delta
    require_finite((video, audio), name="static LTX solver step")
    return replace(state, video=video, audio=audio)


def clear_static_keyframe_state(state: StaticKeyframeState) -> torch.Tensor:
    """Drop the guide and return normalized BCTHW target latents for decode."""
    height, width = state.size[0] // 32, state.size[1] // 32
    target_tokens = state.target_frames * height * width
    return (
        state.video[:, :target_tokens]
        .reshape(1, state.target_frames, height, width, 128)
        .permute(0, 4, 1, 2, 3)
        .contiguous()
    )


def _validate_role_layout(meta):
    layout = meta.get("h3_role_layout")
    if not isinstance(layout, dict) or layout.get("format") != ROLE_LAYOUT_FORMAT:
        raise ValueError("Current H3 ABI requires fixed_adaln_role_slots_v1 layout")
    caps, block = (layout.get("role_capacities"), layout.get("attention_block_size"))
    if not isinstance(caps, list) or block not in (64, 128, 256, 512):
        raise ValueError("invalid H3 role capacity or attention block size")
    spans = role_spans(caps)
    if (
        any((n % block for n in caps))
        or layout.get("role_names") != list(ROLE_NAMES)
        or layout.get("role_spans") != [list(x) for x in spans]
        or (layout.get("sequence_capacity") != sum(caps))
        or (type(layout.get("attention_heads")) is not int)
        or (layout["attention_heads"] <= 0)
        or (layout.get("attention_mode") != "broadcast_key_mask")
    ):
        raise ValueError(
            "H3 fixed role spans, capacity and attention metadata disagree"
        )
    minimum = role_capacities_from_plan(meta["capacity_plan"], block_size=block)
    if any((actual < required for actual, required in zip(caps, minimum, strict=True))):
        raise ValueError(
            "H3 role capacity does not cover the mode's native token budget"
        )
    return layout


def _validate_ltx_reference_policy(meta):
    policy = meta.get("ltx_reference_conditioning")
    if policy is None:
        # Legacy component fixtures remain useful independent of new build defaults.
        return None
    if not isinstance(policy, dict) or type(policy.get("enabled")) is not bool:
        raise ValueError(
            "LTX reference conditioning requires an explicit enabled boolean"
        )
    require_native = policy.get("require_native_resolution", False)
    if type(require_native) is not bool or (require_native and not policy["enabled"]):
        raise ValueError(
            "require_native_resolution must be a boolean and requires enabled LTX image conditioning"
        )
    size = meta["refiner_size"]
    frames = (size[0] // 32) * (size[1] // 32)
    target_frames = (meta.get("refiner_frames", 121) - 1) // 8 + 1
    maximum = policy.get("graph_mode") == "static_maximum_guide"
    if (
        policy.get("graph_mode") not in ("static_maximum_guide", "target_only")
        or policy["enabled"] != maximum
        or policy.get("first_frame_tokens") != frames
        or policy.get("target_tokens") != target_frames * frames
        or policy.get("video_tokens") != (target_frames + int(maximum)) * frames
        or policy.get("end_pixel_frame") != meta.get("refiner_frames", 121) - 1
        or policy.get("encoder_residual_scale") != 32.0
    ):
        raise ValueError(
            "LTX reference policy disagrees with the fixed target/guide geometry"
        )
    if maximum and (
        type(policy.get("image_crf")) is not int or not 0 <= policy["image_crf"] <= 51
    ):
        raise ValueError("LTX reference encoder must publish its checkpoint image CRF")
    epsilon = policy.get("encoder_norm_eps")
    if epsilon is not None:
        import math

        if (
            type(epsilon) not in (int, float)
            or not math.isfinite(epsilon)
            or epsilon < 2**-24
        ):
            raise ValueError("LTX encoder_norm_eps must be None or finite and >= 2^-24")
    return policy


def _validate_current_graph_abi(meta):
    """Require the deployed graph family, independently of residency policy.

    Keep all five modes' native media/role handling; only old graph ABIs are
    rejected. Shapes that vary with a mode remain described by its metadata.
    """
    if meta.get("h3_packed_inputs") is not True:
        raise ValueError("Current H3 ABI requires h3_packed_inputs=true")
    chunk = meta.get("text_prefill_chunk_length")
    if type(chunk) is not int or chunk != 256:
        raise ValueError("Current text ABI requires text_prefill_chunk_length=256")
    cache_shape = meta.get("text_cache_shape")
    if (
        not isinstance(cache_shape, (list, tuple))
        or len(cache_shape) != 4
        or any(type(n) is not int or n <= 0 for n in cache_shape)
    ):
        raise ValueError(
            "Current text ABI requires a positive four-dimensional text_cache_shape"
        )
    if meta.get("ltx_rope_mode") != "inputs":
        raise ValueError("Current LTX ABI requires ltx_rope_mode=inputs")
    ltx_names = [
        "video",
        "audio",
        "step",
        "vcos",
        "vsin",
        "acos",
        "asin",
        "vccos",
        "vcsin",
        "accos",
        "acsin",
        "first_role",
        "video_valid_length",
    ]
    if meta.get("schema_version") == 9:
        ltx_names.append("audio_mode")
    if meta["graphs"]["ltx_denoiser"]["input_names"] != ltx_names:
        raise ValueError("LTX input ABI disagrees with its declared audio policy")
    tile_height, tile_width = (24, 14) if is_portrait(meta) else (14, 24)
    if meta.get("refiner_frames") == 361:
        policies = meta.get("video_decoder_masks", {})
        for name in meta["video_decoder_graphs"]:
            frames = int(name.rsplit("_t", 1)[1])
            if policies.get(name) != dict(
                shape=[frames, tile_height, tile_width],
                scales=[[1, 1], [2, 2], [4, 4], [8, 8]],
            ):
                raise ValueError(f"Invalid temporal decoder mask for {name}")
    elif meta.get("video_decoder_mask") != dict(
        shape=[16, tile_height, tile_width], scales=[[1, 1], [2, 2], [4, 4], [8, 8]]
    ):
        raise ValueError(
            "Current decoder ABI requires the matching temporal/spatial tile and four spatial masks"
        )
    if meta.get("reference_vae_layout") != "fixed_v1":
        raise ValueError("1103 requires fixed_v1 reference VAE interfaces")
    layout = _validate_role_layout(meta)
    policy = _validate_ltx_reference_policy(meta)
    if (
        layout is None
        or policy is None
        or not policy["enabled"]
        or not policy.get("require_native_resolution")
    ):
        raise ValueError(
            "1103 requires fixed roles and native-resolution static LTX guides"
        )
    for name, graph in meta["graphs"].items():
        if name.startswith("h3_visual_"):
            expected = [
                "patches",
                "position_indices",
                "position_weights",
                "cos",
                "sin",
                "key_mask",
            ]
            if graph["input_names"] != expected:
                raise ValueError(
                    f"{name}: 1103 visual requires six inputs including key_mask"
                )
        if name == "h3_text_refiner" and graph["input_names"] != [
            "text_features",
            "key_mask",
        ]:
            raise ValueError("1103 text refiner requires text_features/key_mask")


def _validate_ltx_audio_policy(meta):
    """Validate the same dynamic/fixed audio contract as upstream Sol-H3."""
    if meta.get("schema_version") == 9:
        policy = meta.get("ltx_audio_policy")
        if (
            not isinstance(policy, dict)
            or set(policy) != {"input_name", "dtype", "shape", "modes", "default"}
            or policy.get("input_name") != "audio_mode"
            or policy.get("dtype") != "int32"
            or policy.get("shape") != [1]
            or type(policy["shape"][0]) is not int
            or not isinstance(policy.get("modes"), dict)
            or set(policy["modes"]) != {"joint", "frozen"}
            or type(policy["modes"]["joint"]) is not int
            or type(policy["modes"]["frozen"]) is not int
            or policy["modes"] != {"joint": 0, "frozen": 1}
            or policy.get("default") != "frozen"
            or "ltx_audio_frozen" in meta
        ):
            raise ValueError(
                "Schema 9 requires the dynamic INT32 LTX audio_mode contract"
            )
        return
    if "ltx_audio_policy" in meta:
        raise ValueError("Dynamic LTX audio policy requires schema 9 graphs")
    frozen = meta.get("ltx_audio_frozen", False)
    if type(frozen) is not bool or frozen != (meta.get("schema_version") == 8):
        raise ValueError("LTX frozen-audio policy does not match the bundle schema")


def resolve_ltx_audio_mode(meta, mode=None):
    """Choose one policy for graph controls, noise preparation and solver updates."""
    _validate_ltx_audio_policy(meta)
    if mode is not None and (
        not isinstance(mode, str) or mode not in ("joint", "frozen")
    ):
        raise ValueError("ltx_audio_mode must be 'joint' or 'frozen'")
    policy = meta.get("ltx_audio_policy")
    if policy is not None:
        return policy["default"] if mode is None else mode
    fixed = "frozen" if meta.get("ltx_audio_frozen", False) else "joint"
    if mode is not None and mode != fixed:
        raise ValueError(f"This Sol-H3 bundle supports only LTX audio mode {fixed!r}")
    return fixed


def _resolve_refiner_options(meta, guide_policy, audio_mode):
    """Resolve mode-specific defaults and reject graphs unable to host the guide."""
    if guide_policy is not None and guide_policy not in ("midguide", "none"):
        raise ValueError("ltx_guide_policy must be 'midguide' or 'none'")
    mode = meta.get("mode", "t2va")
    selected_guide = (
        ("midguide" if mode == "ref2va" else "none")
        if guide_policy is None
        else guide_policy
    )
    if selected_guide == "midguide":
        if mode != "ref2va":
            raise ValueError("ltx_guide_policy='midguide' requires Ref2VA inputs")
        frames = meta.get("refiner_frames")
        if type(frames) is not int or frames not in (121, 361):
            raise ValueError(
                "ltx_guide_policy='midguide' requires a 5s or 15s refiner gear"
            )
        policy = meta.get("ltx_reference_conditioning") or {}
        if not isinstance(policy, dict):
            policy = {}
        names = meta.get("graphs", {}).get("ltx_denoiser", {}).get("input_names", [])
        required = [
            "video",
            "audio",
            "step",
            "vcos",
            "vsin",
            "acos",
            "asin",
            "vccos",
            "vcsin",
            "accos",
            "acsin",
            "first_role",
            "video_valid_length",
        ]
        if (
            policy.get("enabled") is not True
            or policy.get("graph_mode") != "static_maximum_guide"
            or meta.get("ltx_rope_mode", "inputs") != "inputs"
            or names[: len(required)] != required
            or "ltx_rope" not in meta.get("resources", {})
        ):
            raise ValueError(
                "ltx_guide_policy='midguide' requires a static_maximum_guide LTX graph with input RoPE; "
                "use ltx_guide_policy='none' for an older bundle"
            )
        size = meta.get("refiner_size", ())
        if (
            not isinstance(size, (tuple, list))
            or len(size) != 2
            or any(type(n) is not int or n <= 0 or n % 32 for n in size)
            or policy.get("first_frame_tokens") != (size[0] // 32) * (size[1] // 32)
            or policy.get("target_tokens")
            != ((frames - 1) // 8 + 1) * policy["first_frame_tokens"]
            or policy.get("video_tokens")
            != policy["target_tokens"] + policy["first_frame_tokens"]
        ):
            raise ValueError(
                "ltx_guide_policy='midguide' requires a complete target and one full guide frame"
            )
    if audio_mode is None and mode == "ref2va":
        audio_mode = "joint"
    return selected_guide, resolve_ltx_audio_mode(meta, audio_mode)


def is_portrait(metadata):
    return metadata.get("draft_size") == [672, 384]

__all__ = [
    'BRANCH_GRAPHS',
    'DurationGear',
    'GEARS',
    'H3FeatureEncoder',
    'H3PrecisionPolicy',
    'H3Schedule',
    'KEYFRAME_MODES',
    'LanguageFeatureAdapter',
    'MODES',
    'MappedTokenEmbedding',
    'MiniMaxH3VAEEncoderWrapper',
    'PackedVisionSession',
    'PreparedRequest',
    'ReferenceAudioAdapter',
    'ReferenceVAEAdapter',
    'RoleLayout',
    'RolePartitionedDraft',
    'StaticKeyframeState',
    'VisionFeatureAdapter',
    '_MeanPosterior',
    '_TileSession',
    '_local_image',
    '_reference',
    '_reference_image',
    '_reference_video_shape',
    '_resolve_refiner_options',
    '_trim_file_audio_padding',
    '_vae_shell',
    '_validate_current_graph_abi',
    '_validate_durations',
    '_validate_latent',
    '_validate_ltx_audio_policy',
    '_validate_ltx_reference_policy',
    '_validate_role_layout',
    '_validate_size',
    'align_keyframe_geometry',
    'artifact_path',
    'audio_for_video',
    'audio_mel',
    'blend_decoded_tile',
    'clear_static_keyframe_state',
    'conditioned_h3_layout',
    'conditioned_h3_updates',
    'decoded_video_uint8',
    'decoder_mask_inputs',
    'denormalize_h3_audio',
    'duration_gear',
    'encode_request',
    'fit_ltx_audio',
    'geometry_inputs',
    'image_gears',
    'image_size',
    'infer_mode',
    'initial_h3',
    'invoke_reference_tile',
    'is_portrait',
    'make_role_layout',
    'measure_host',
    'mode_metadata',
    'prepare_configured_request',
    'prepare_keyframe_pixels',
    'prepare_latents',
    'prepare_request',
    'prepare_static_keyframe_state',
    'prepare_upscale_h3',
    'require_finite',
    'resolve_ltx_audio_mode',
    'role_capacities_from_plan',
    'role_spans',
    'static_keyframe_step',
    'tokenize_prompt',
    'unpatch_h3',
    'upscale_h3',
    'upscale_h3_calls',
    'valid_tokens_from_blocks',
    'validate_duration',
    'video_gear',
    'video_size',
    'write_video',
]
