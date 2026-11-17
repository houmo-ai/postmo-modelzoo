# Copyright (c) 2026 HOUMO AI
#
# File: config.py
# Description:
#   Define compiled Sol-H3 model families, device deployment tables,
#   memory snapshots, and numerical solver constants.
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
# Pipeline recipe reference: NVlabs/Sana, models/minimax_h3/Sol-H3-Spark.
# Its integration code and the referenced model weights have separate terms.

"""Compiled model families, placements, memory snapshots and solver constants."""
from __future__ import annotations



HMM_COMPONENTS = {
    "h3_feature_00_50": ("h3_text_encode", 2),
    "h3_text_refiner_base": ("h3_text_refiner_base", 1),
    "h3_text_refiner_ref": ("h3_text_refiner_ref", 1),
    "h3_denoiser_base": ("h3_denoiser_base", 4),
    "h3_denoiser_ref": ("h3_denoiser_ref", 4),
    "h3_visual_p1280": ("h3_visual_p1280", 1),
    "h3_reference_encode_base_t1_h384_w672": ("h3_reference_encode_base", 1),
    "h3_reference_encode_ref_t1_h448_w672": ("h3_reference_encode_ref_t1_672x448", 1),
    "h3_reference_encode_ref_t1_h512_w512": ("h3_reference_encode_ref_t1_512x512", 1),
    "h3_reference_encode_ref_t1_h672_w448": ("h3_reference_encode_ref_t1_448x672", 1),
    "h3_reference_encode_ref_t17_h384_w672": ("h3_reference_encode_ref_t17_672x384", 1),
    "h3_reference_audio_encode": ("h3_reference_audio_encode", 1),
    "h3_audio_decode": ("h3_audio_decode", 1),
    "h3_upscale_t20": ("visual_h3_upscale_t20", 1),
    "h3_upscale_t42": ("visual_h3_upscale_t42", 1),
    "h3_upscale_t26": ("visual_h3_upscale_t26", 1),
    "h3_upscale_t52": ("visual_h3_upscale_t52", 1),
    "h3_to_ltx": ("visual_h3_to_ltx", 1),
    "ltx_audio_encode": ("ltx_audio_encode", 1),
    "ltx_image_encode": ("ltx_image_encode", 1),
    "ltx_denoiser": ("ltx_denoiser", 4),
    "ltx_video_decode": ("ltx_video_decode", 1),
    "ltx_video_decode_t8": ("ltx_video_decode_t8", 1),
    "ltx_video_decode_t16": ("ltx_video_decode_t16", 1),
    "ltx_video_decode_t17": ("ltx_video_decode_t17", 1),
}

# The 1104 all-single-chip landscape family has its own filename contract.
# Its t17 filename spells HxW, unlike the older multi-chip family; check its ABI.
HMM_COMPONENTS_5S_1CHIP = {
    name: (stem, 1) for name, (stem, _) in HMM_COMPONENTS.items()
}
HMM_COMPONENTS_5S_1CHIP["h3_reference_encode_ref_t17_h384_w672"] = (
    "h3_reference_encode_ref_t17_384x672",
    1,
)

# The dual-chip family retains the original WxH filename contract. HMMS files
# contain two shards for Qwen/H3/LTX; other components remain single-chip HMMs.
HMM_COMPONENTS_5S_2CHIP = {
    name: (stem, 2 if chips == 4 else chips)
    for name, (stem, chips) in HMM_COMPONENTS.items()
}
HMM_COMPONENTS_15S_2CHIP = dict(HMM_COMPONENTS_5S_2CHIP)

# Portrait remains a separate compiled family; current t20/t42 are single-chip HMMs.
# Do not resolve portrait filenames/chip counts through the landscape table.
HMM_COMPONENTS_5S_PORTRAIT = {
    "h3_feature_00_50": ("h3_text_encode", 2),
    "h3_text_refiner_base": ("h3_text_refiner_base", 1),
    "h3_text_refiner_ref": ("h3_text_refiner_ref", 1),
    "h3_denoiser_base": ("h3_denoiser_base", 4),
    "h3_denoiser_ref": ("h3_denoiser_ref", 4),
    "h3_visual_p1280": ("h3_visual_p1280", 1),
    "h3_reference_encode_base_t1_h672_w384": ("h3_reference_encode_base", 1),
    "h3_reference_encode_ref_t1_h384_w672": ("h3_reference_encode_ref_t1_672x384", 1),
    "h3_reference_encode_ref_t1_h448_w672": ("h3_reference_encode_ref_t1_672x448", 1),
    "h3_reference_encode_ref_t1_h512_w512": ("h3_reference_encode_ref_t1_512x512", 1),
    "h3_reference_encode_ref_t1_h672_w448": ("h3_reference_encode_ref_t1_448x672", 1),
    "h3_reference_encode_ref_t17_h672_w384": ("h3_reference_encode_ref_t17_384x672", 1),
    "h3_reference_audio_encode": ("h3_reference_audio_encode", 1),
    "h3_audio_decode": ("h3_audio_decode", 1),
    "h3_upscale_t20": ("visual_h3_upscale_t20", 1),
    "h3_upscale_t42": ("visual_h3_upscale_t42", 1),
    "h3_to_ltx": ("visual_h3_to_ltx", 1),
    "ltx_audio_encode": ("ltx_audio_encode", 1),
    "ltx_image_encode": ("ltx_image_encode", 1),
    "ltx_denoiser": ("ltx_denoiser", 4),
    "ltx_video_decode": ("ltx_video_decode", 1),
}

# Independent two-chip portrait family; retain portrait WxH names and VAE gears.
HMM_COMPONENTS_5S_PORTRAIT_2CHIP = {
    name: (stem, 2 if chips == 4 else chips)
    for name, (stem, chips) in HMM_COMPONENTS_5S_PORTRAIT.items()
}

# Independent 1105 portrait 15s filenames/chip counts, inspected on 111.
# Reference image gears stay aspect-aware; the t17 video canvas is portrait.
HMM_COMPONENTS_15S_PORTRAIT = {
    "h3_feature_00_50": ("h3_text_encode", 2),
    "h3_text_refiner_base": ("h3_text_refiner_base", 1),
    "h3_text_refiner_ref": ("h3_text_refiner_ref", 1),
    "h3_denoiser_base": ("h3_denoiser_base", 4),
    "h3_denoiser_ref": ("h3_denoiser_ref", 4),
    "h3_visual_p1280": ("h3_visual_p1280", 1),
    "h3_reference_encode_base_t1_h672_w384": ("h3_reference_encode_base", 1),
    "h3_reference_encode_ref_t1_h384_w672": ("h3_reference_encode_ref_t1_672x384", 1),
    "h3_reference_encode_ref_t1_h448_w672": ("h3_reference_encode_ref_t1_672x448", 1),
    "h3_reference_encode_ref_t1_h512_w512": ("h3_reference_encode_ref_t1_512x512", 1),
    "h3_reference_encode_ref_t1_h672_w448": ("h3_reference_encode_ref_t1_448x672", 1),
    "h3_reference_encode_ref_t17_h672_w384": ("h3_reference_encode_ref_t17_384x672", 1),
    "h3_reference_audio_encode": ("h3_reference_audio_encode", 1),
    "h3_audio_decode": ("h3_audio_decode", 1),
    "h3_upscale_t26": ("visual_h3_upscale_t26", 1),
    "h3_upscale_t42": ("visual_h3_upscale_t42", 1),
    "h3_upscale_t52": ("visual_h3_upscale_t52", 1),
    "h3_to_ltx": ("visual_h3_to_ltx", 1),
    "ltx_audio_encode": ("ltx_audio_encode", 1),
    "ltx_image_encode": ("ltx_image_encode", 1),
    "ltx_denoiser": ("ltx_denoiser", 4),
    "ltx_video_decode_t16": ("ltx_video_decode_t16", 1),
    "ltx_video_decode_t17": ("ltx_video_decode_t17", 1),
    "ltx_video_decode_t8": ("ltx_video_decode_t8", 1),
}

# Independent portrait 15s two-chip files retain portrait reference/decoder gears.
HMM_COMPONENTS_15S_PORTRAIT_2CHIP = {
    name: (stem, 2 if chips == 4 else chips)
    for name, (stem, chips) in HMM_COMPONENTS_15S_PORTRAIT.items()
}

# slots are positions in --device-ids. Residents share an exact-device-group WM.
# The reference-video VAE rotates in A, never alongside LTX/decoders.
MODEL_DEPLOYMENT = {
    "h3_audio_decode": dict(
        slots=(3,), group="resident", order=0, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t20": dict(
        slots=(2,), group="resident", order=1, load_source="file", io_lazy_mode=False
    ),
    "h3_text_refiner": dict(
        slots=(3,), group="resident", order=2, load_source="file", io_lazy_mode=False
    ),
    "ltx_image_encode": dict(
        slots=(3,), group="resident", order=3, load_source="file", io_lazy_mode=False
    ),
    "h3_to_ltx": dict(
        slots=(0,), group="resident", order=4, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_base_t1_h384_w672": dict(
        slots=(3,), group="resident", order=5, load_source="file", io_lazy_mode=False
    ),
    "ltx_audio_encode": dict(
        slots=(3,), group="resident", order=6, load_source="file", io_lazy_mode=False
    ),
    "h3_visual_p1280": dict(
        slots=(1,), group="resident", order=7, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t42": dict(
        slots=(0,), group="resident", order=8, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h448_w672": dict(
        slots=(0,), group="resident", order=9, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h512_w512": dict(
        slots=(1,), group="resident", order=10, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h672_w448": dict(
        slots=(3,), group="resident", order=11, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_audio_encode": dict(
        slots=(1,), group="resident", order=12, load_source="file", io_lazy_mode=False
    ),
    "h3_denoiser": dict(
        slots=(0, 1, 2, 3), group="A", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "h3_feature_00_50": dict(
        slots=(0, 1), group="A", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "h3_reference_encode_ref_t17_h384_w672": dict(
        slots=(2,), group="A", order=2, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_denoiser": dict(
        slots=(0, 1, 2, 3), group="B", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode": dict(
        slots=(2,),
        replica_slots=(0, 1, 2, 3),
        group="C",
        order=0,
        load_source="buffer",
        io_lazy_mode=None,
    ),
}

# Every slot in this independent profile refers to the single requested device.
# Keep A/B/C rotation, buffer loading and the asynchronous branch scheduler.
MODEL_DEPLOYMENT_5S_1CHIP = {
    name: dict(spec, slots=(0,)) for name, spec in MODEL_DEPLOYMENT.items()
}
MODEL_DEPLOYMENT_5S_1CHIP["ltx_video_decode"]["replica_slots"] = (0,)

# Independent 2 x 24G landscape profile. Keep the two bridge queues on their
# assigned chips, but remove condition-only models before H3. Standalone header
# totals leave LTX + residents below 23.5 GiB on each chip.
MODEL_DEPLOYMENT_5S_2CHIP_24G = {
    name: dict(spec, slots=(0,)) for name, spec in MODEL_DEPLOYMENT.items()
}
for _name, _spec in MODEL_DEPLOYMENT_5S_2CHIP_24G.items():
    if _name in ("h3_feature_00_50", "h3_denoiser", "ltx_denoiser"):
        _spec["slots"] = (0, 1)
    elif _name in (
        "h3_upscale_t20", "h3_audio_decode", "ltx_audio_encode",
        "ltx_image_encode", "h3_text_refiner",
        "h3_reference_encode_base_t1_h384_w672",
        "h3_reference_encode_ref_t1_h672_w448", "h3_reference_audio_encode",
    ):
        _spec["slots"] = (1,)
    if _name in (
        "h3_text_refiner", "h3_visual_p1280",
        "h3_reference_encode_base_t1_h384_w672",
        "h3_reference_encode_ref_t1_h448_w672",
        "h3_reference_encode_ref_t1_h512_w512",
        "h3_reference_encode_ref_t1_h672_w448", "h3_reference_audio_encode",
    ):
        _spec["group"] = "condition"
MODEL_DEPLOYMENT_5S_2CHIP_24G["ltx_video_decode"]["replica_slots"] = (0, 1)
del _name, _spec

# 24G has no device models resident across these phases. Sources and I/O modes
# retain the verified model-specific settings from the 48G deployment.
SINGLE_CHIP_24G_GROUPS = (
    "condition",
    "reference",
    "draft",
    "bridge",
    "image",
    "refiner",
    "decoder",
)
MODEL_DEPLOYMENT_5S_1CHIP_24G = {}
for _order, (_name, _spec) in enumerate(MODEL_DEPLOYMENT_5S_1CHIP.items()):
    _group = (
        "draft"
        if _name == "h3_denoiser"
        else (
            "refiner"
            if _name == "ltx_denoiser"
            else (
                "decoder"
                if _name == "ltx_video_decode"
                else (
                    "image"
                    if _name == "ltx_image_encode"
                    else (
                        "reference"
                        if _name.startswith("h3_reference_encode_ref_t17")
                        else (
                            "bridge"
                            if _name.startswith("h3_upscale_")
                            or _name
                            in ("h3_audio_decode", "h3_to_ltx", "ltx_audio_encode")
                            else "condition"
                        )
                    )
                )
            )
        )
    )
    MODEL_DEPLOYMENT_5S_1CHIP_24G[_name] = dict(_spec, group=_group, order=_order)
del _order, _name, _spec, _group


def is_single_chip_24g(metadata):
    return bool(
        metadata.get("single_chip") and metadata.get("single_chip_memory_gib") == 24
    )


# Independent 15s placement, based on the supplied 1104 HMM headers.
# With Qwen + base H3 live, move h3_to_ltx off slot 0: its conservative
# phase-A total falls from 23.413 GiB to 22.170 GiB. Video slots {0, 2}
# remain disjoint from the audio branch on slot 3. Release these residents
# before LTX (21.608 GiB/shard); image encoding belongs to B, not preload.
# Ref2VA uses the matching ref-branch files; inspect their actual headers.
MODEL_DEPLOYMENT_15S = {
    "h3_audio_decode": dict(
        slots=(3,), group="resident", order=0, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t26": dict(
        slots=(2,), group="resident", order=1, load_source="file", io_lazy_mode=False
    ),
    "h3_text_refiner": dict(
        slots=(3,), group="resident", order=2, load_source="file", io_lazy_mode=False
    ),
    "h3_to_ltx": dict(
        slots=(2,), group="resident", order=3, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_base_t1_h384_w672": dict(
        slots=(3,), group="resident", order=4, load_source="file", io_lazy_mode=False
    ),
    "ltx_audio_encode": dict(
        slots=(3,), group="resident", order=5, load_source="file", io_lazy_mode=False
    ),
    "h3_visual_p1280": dict(
        slots=(1,), group="resident", order=6, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t42": dict(
        slots=(0,), group="resident", order=7, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t52": dict(
        slots=(2,), group="resident", order=8, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h448_w672": dict(
        slots=(0,), group="resident", order=9, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h512_w512": dict(
        slots=(1,), group="resident", order=10, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h672_w448": dict(
        slots=(3,), group="resident", order=11, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_audio_encode": dict(
        slots=(1,), group="resident", order=12, load_source="file", io_lazy_mode=False
    ),
    "h3_denoiser": dict(
        slots=(0, 1, 2, 3), group="A", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "h3_feature_00_50": dict(
        slots=(0, 1), group="A", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "h3_reference_encode_ref_t17_h384_w672": dict(
        slots=(2,), group="A", order=2, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_image_encode": dict(
        slots=(3,), group="B", order=0, load_source="file", io_lazy_mode=None
    ),
    "ltx_denoiser": dict(
        slots=(0, 1, 2, 3), group="B", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode_t16": dict(
        slots=(2,), group="C", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode_t17": dict(
        slots=(2,), group="C", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode_t8": dict(
        slots=(2,), group="C", order=2, load_source="buffer", io_lazy_mode=None
    ),
}

# 15s two-chip LTX consumes 23.383 GiB/shard: no bridge or image encoder
# may coexist with it. H3 also runs without bridge residents. Buffer sources
# for bridge/B/C are prefetched during H3; image latents are prepared before B.
MODEL_DEPLOYMENT_15S_2CHIP_24G = {
    name: dict(spec, slots=(0,)) for name, spec in MODEL_DEPLOYMENT_15S.items()
}
for _name, _spec in MODEL_DEPLOYMENT_15S_2CHIP_24G.items():
    if _name in ("h3_feature_00_50", "h3_denoiser", "ltx_denoiser"):
        _spec["slots"] = (0, 1)
    elif _name in (
        "h3_upscale_t26", "h3_audio_decode", "ltx_audio_encode",
        "ltx_image_encode", "h3_text_refiner",
        "h3_reference_encode_base_t1_h384_w672",
        "h3_reference_encode_ref_t1_h672_w448", "h3_reference_audio_encode",
    ):
        _spec["slots"] = (1,)
    if _spec["group"] == "resident":
        _spec["group"] = (
            "bridge" if _name in (
                "h3_audio_decode", "h3_upscale_t26", "h3_upscale_t42",
                "h3_upscale_t52", "h3_to_ltx", "ltx_audio_encode",
            ) else "condition"
        )
    if _spec["group"] == "bridge" or _name == "ltx_image_encode":
        _spec.update(group="bridge", load_source="buffer", io_lazy_mode=False)
# Original priorities are unique among former residents; image needs its own.
MODEL_DEPLOYMENT_15S_2CHIP_24G["ltx_image_encode"]["order"] = 13
del _name, _spec


def is_dual_chip_15s(metadata):
    return bool(metadata.get("dual_chip") and metadata.get("refiner_frames") == 361)


# Independent 1105 portrait 5s placement, based on ci20 container 2f9699f8f1bf.
# Single-chip upscalers and audio run on disjoint slots 0/2/3.
# Updated upscaler memory totals must come from their actual HMM headers.
MODEL_DEPLOYMENT_5S_PORTRAIT = {
    "h3_audio_decode": dict(
        slots=(3,), group="resident", order=0, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t20": dict(
        slots=(2,), group="resident", order=1, load_source="file", io_lazy_mode=False
    ),
    "h3_text_refiner": dict(
        slots=(3,), group="resident", order=2, load_source="file", io_lazy_mode=False
    ),
    "ltx_image_encode": dict(
        slots=(3,), group="resident", order=3, load_source="file", io_lazy_mode=False
    ),
    "h3_to_ltx": dict(
        slots=(0,), group="resident", order=4, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_base_t1_h672_w384": dict(
        slots=(3,), group="resident", order=5, load_source="file", io_lazy_mode=False
    ),
    "ltx_audio_encode": dict(
        slots=(3,), group="resident", order=6, load_source="file", io_lazy_mode=False
    ),
    "h3_visual_p1280": dict(
        slots=(1,), group="resident", order=7, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t42": dict(
        slots=(0,), group="resident", order=8, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h384_w672": dict(
        slots=(0,), group="resident", order=9, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h448_w672": dict(
        slots=(0,), group="resident", order=10, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h512_w512": dict(
        slots=(1,), group="resident", order=11, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h672_w448": dict(
        slots=(3,), group="resident", order=12, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_audio_encode": dict(
        slots=(1,), group="resident", order=13, load_source="file", io_lazy_mode=False
    ),
    "h3_denoiser": dict(
        slots=(0, 1, 2, 3), group="A", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "h3_feature_00_50": dict(
        slots=(0, 1), group="A", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "h3_reference_encode_ref_t17_h672_w384": dict(
        slots=(2,), group="A", order=2, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_denoiser": dict(
        slots=(0, 1, 2, 3), group="B", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode": dict(
        slots=(2,),
        replica_slots=(0, 1, 2, 3),
        group="C",
        order=0,
        load_source="buffer",
        io_lazy_mode=None,
    ),
}

# 111 portrait 5s, 2 x 24G. Actual totals: LTX 19.029 GiB/shard;
# slot 0 bridge residents 3.403 GiB, slot 1 at most 3.497 GiB.
# Qwen/small condition encoders leave before H3. Residents survive A/B/C;
# reference video and decoder replicas use both requested physical devices.
MODEL_DEPLOYMENT_5S_PORTRAIT_2CHIP_24G = {
    name: dict(spec, slots=(0,)) for name, spec in MODEL_DEPLOYMENT_5S_PORTRAIT.items()
}
for _name, _spec in MODEL_DEPLOYMENT_5S_PORTRAIT_2CHIP_24G.items():
    if _name in ("h3_feature_00_50", "h3_denoiser", "ltx_denoiser"):
        _spec["slots"] = (0, 1)
    elif _name in (
        "h3_upscale_t20", "h3_audio_decode", "ltx_audio_encode", "ltx_image_encode",
        "h3_text_refiner", "h3_reference_encode_base_t1_h672_w384",
        "h3_reference_encode_ref_t1_h672_w448", "h3_reference_audio_encode",
    ):
        _spec["slots"] = (1,)
    if _name in (
        "h3_text_refiner", "h3_visual_p1280", "h3_reference_encode_base_t1_h672_w384",
        "h3_reference_encode_ref_t1_h384_w672", "h3_reference_encode_ref_t1_h448_w672",
        "h3_reference_encode_ref_t1_h512_w512", "h3_reference_encode_ref_t1_h672_w448",
        "h3_reference_audio_encode",
    ):
        _spec["group"] = "condition"
MODEL_DEPLOYMENT_5S_PORTRAIT_2CHIP_24G["ltx_video_decode"]["replica_slots"] = (0, 1)
del _name, _spec

# Independent 1105 portrait 15s deployment. Keep bridge slots 0/2 disjoint
# from audio on slot 3; release these residents before loading four-chip LTX.
# Load ordering is derived from per-chip memory, not dictionary order.
MODEL_DEPLOYMENT_15S_PORTRAIT = {
    "h3_audio_decode": dict(
        slots=(3,), group="resident", order=0, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t26": dict(
        slots=(2,), group="resident", order=1, load_source="file", io_lazy_mode=False
    ),
    "h3_text_refiner": dict(
        slots=(3,), group="resident", order=2, load_source="file", io_lazy_mode=False
    ),
    "h3_to_ltx": dict(
        slots=(2,), group="resident", order=3, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_base_t1_h672_w384": dict(
        slots=(3,), group="resident", order=4, load_source="file", io_lazy_mode=False
    ),
    "ltx_audio_encode": dict(
        slots=(3,), group="resident", order=5, load_source="file", io_lazy_mode=False
    ),
    "h3_visual_p1280": dict(
        slots=(1,), group="resident", order=6, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t42": dict(
        slots=(0,), group="resident", order=7, load_source="file", io_lazy_mode=False
    ),
    "h3_upscale_t52": dict(
        slots=(2,), group="resident", order=8, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h384_w672": dict(
        slots=(0,), group="resident", order=9, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h448_w672": dict(
        slots=(0,), group="resident", order=10, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h512_w512": dict(
        slots=(1,), group="resident", order=11, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_encode_ref_t1_h672_w448": dict(
        slots=(3,), group="resident", order=12, load_source="file", io_lazy_mode=False
    ),
    "h3_reference_audio_encode": dict(
        slots=(1,), group="resident", order=13, load_source="file", io_lazy_mode=False
    ),
    "h3_denoiser": dict(
        slots=(0, 1, 2, 3), group="A", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "h3_feature_00_50": dict(
        slots=(0, 1), group="A", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "h3_reference_encode_ref_t17_h672_w384": dict(
        slots=(2,), group="A", order=2, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_image_encode": dict(
        slots=(3,), group="B", order=0, load_source="file", io_lazy_mode=None
    ),
    "ltx_denoiser": dict(
        slots=(0, 1, 2, 3), group="B", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode_t16": dict(
        slots=(2,), group="C", order=0, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode_t17": dict(
        slots=(2,), group="C", order=1, load_source="buffer", io_lazy_mode=None
    ),
    "ltx_video_decode_t8": dict(
        slots=(2,), group="C", order=2, load_source="buffer", io_lazy_mode=None
    ),
}

# Portrait 15s, 2 x 24G, inspected on 111: H3 base/ref peak 15.998/17.456
# GiB per shard, LTX 23.383 GiB per shard and reference-video VAE 8.544 GiB.
# Keep every bridge/image encoder out of H3/LTX residency; the shared 15s
# phase scheduler encodes keyframes before loading LTX and rotates decoder gears.
MODEL_DEPLOYMENT_15S_PORTRAIT_2CHIP_24G = {
    name: dict(spec, slots=(0,)) for name, spec in MODEL_DEPLOYMENT_15S_PORTRAIT.items()
}
for _name, _spec in MODEL_DEPLOYMENT_15S_PORTRAIT_2CHIP_24G.items():
    if _name in ("h3_feature_00_50", "h3_denoiser", "ltx_denoiser"):
        _spec["slots"] = (0, 1)
    elif _name in (
        "h3_upscale_t26", "h3_audio_decode", "ltx_audio_encode",
        "ltx_image_encode", "h3_text_refiner",
        "h3_reference_encode_base_t1_h672_w384",
        "h3_reference_encode_ref_t1_h672_w448", "h3_reference_audio_encode",
    ):
        _spec["slots"] = (1,)
    if _spec["group"] == "resident":
        _spec["group"] = (
            "bridge" if _name in (
                "h3_audio_decode", "h3_upscale_t26", "h3_upscale_t42",
                "h3_upscale_t52", "h3_to_ltx", "ltx_audio_encode",
            ) else "condition"
        )
    if _spec["group"] == "bridge" or _name == "ltx_image_encode":
        _spec.update(group="bridge", load_source="buffer", io_lazy_mode=False)
MODEL_DEPLOYMENT_15S_PORTRAIT_2CHIP_24G["ltx_image_encode"]["order"] = 14
del _name, _spec

# readhmm per-device mem_usage.total, measured in container 6c3130ea6ef2.
# Standalone totals are conservatively summed; sharing may reduce actual usage.
# Includes single-chip t20/t42 and the user-supplied schema-9 four-chip LTX totals.
HMM_MEMORY_BYTES = {
    "h3_audio_decode": (1238960000,),
    "h3_denoiser_base": (11808912832, 11809022720, 11808938240, 11809093248),
    "h3_denoiser_ref": (12772812544, 12772805184, 12772941760, 12772863616),
    "h3_reference_audio_encode": (1155005632,),
    "h3_reference_encode_base_t1_h384_w672": (500628992,),
    # Upcoming single-chip build: provisional total; a readable HMM header wins.
    "h3_reference_encode_ref_t17_h384_w672": (4 * 2**30,),
    "h3_reference_encode_ref_t1_h672_w448": (573075776,),
    "h3_reference_encode_ref_t1_h512_w512": (506912256,),
    "h3_reference_encode_ref_t1_h448_w672": (572894016,),
    "h3_feature_00_50": (6945267776, 6947810624),
    "h3_text_refiner_base": (1050700288,),
    "h3_text_refiner_ref": (1452576512,),
    "h3_visual_p1280": (668964224,),
    "ltx_audio_encode": (41192000,),
    "ltx_denoiser": (17745200576, 17800265856, 17819514560, 17728605504),
    "ltx_video_decode": (4856215296,),
    "ltx_image_encode": (932830080,),
    "h3_to_ltx": (625326080,),
    "h3_upscale_t20": (1314569920,),
    "h3_upscale_t42": (2103015168,),
}

LTX_MEMORY_BYTES_BY_CHIPS = {4: HMM_MEMORY_BYTES["ltx_denoiser"]}

# readhmm totals from the 16 supplied 15s 1104 files (2026-11-06).
# Full kernel/weights/inout/workspace breakdown: hmm_sol_h3_15s_1104_inspection.json.
# Runtime header inspection takes precedence over these snapshots. Ref2VA
# builds are not present: never substitute their 5s estimates for a 15s run.
HMM_MEMORY_BYTES_15S = {
    "h3_audio_decode": (3507734464,),
    "h3_denoiser_base": (14669768704, 14669734208, 14669733888, 14669728256),
    "h3_feature_00_50": (6831773568, 6834332672),
    "h3_reference_encode_base_t1_h384_w672": (500452352,),
    "h3_text_refiner_base": (1050722048,),
    "h3_to_ltx": (1335241664,),
    "h3_upscale_t26": (2071761472,),
    "h3_upscale_t42": (2303158336,),
    "h3_upscale_t52": (3588630976,),
    "h3_visual_p1280": (586281408,),
    "ltx_audio_encode": (90136512,),
    "ltx_denoiser": (23200998336, 23197784960, 23197784000, 23201158528),
    "ltx_image_encode": (932961856,),
    "ltx_video_decode_t16": (5749320192,),
    "ltx_video_decode_t17": (6121967296,),
    "ltx_video_decode_t8": (2884064384,),
}


# ci20 readhmm snapshot, 2026-11-06. No landscape memory fallback is allowed.
# h3_reference_audio_encode is absent from the supplied directory; its live
# header is required if that model is supplied later for Ref2VA.
# Superseded two-chip upscaler totals are intentionally absent; inspect live headers.
HMM_MEMORY_BYTES_5S_PORTRAIT = {
    "h3_feature_00_50": (6831773568, 6834332672),
    "h3_text_refiner_base": (1050722048,),
    "h3_text_refiner_ref": (1271589440,),
    "h3_denoiser_base": (11764526976, 11764322752, 11764327104, 11789322240),
    "h3_denoiser_ref": (13058194560, 13058201600, 13058634560, 13058477888),
    "h3_visual_p1280": (585102208,),
    "h3_reference_encode_base_t1_h672_w384": (368234752,),
    "h3_reference_encode_ref_t1_h384_w672": (434130048,),
    "h3_reference_encode_ref_t1_h448_w672": (572797632,),
    "h3_reference_encode_ref_t1_h512_w512": (506709440,),
    "h3_reference_encode_ref_t1_h672_w448": (573076288,),
    "h3_reference_encode_ref_t17_h672_w384": (9174847040,),
    "h3_audio_decode": (1002684672,),
    "h3_to_ltx": (627146944,),
    "ltx_audio_encode": (40917504,),
    "ltx_image_encode": (957198784,),
    "ltx_denoiser": (17745200576, 17800265856, 17819514560, 17728605504),
    "ltx_video_decode": (5702847424,),
}


# 111 container 0f2125c58037, readhmm totals captured 2026-11-11.
# Interfaces and measurements: tests/fixtures/sol_h3_portrait_15s_1105.json.
# No landscape or 5s memory fallback is used for this compiled family.
HMM_MEMORY_BYTES_15S_PORTRAIT = {
    "h3_feature_00_50": (6831778008, 6834337080),
    "h3_text_refiner_base": (1038774535,),
    "h3_text_refiner_ref": (1263654255,),
    "h3_denoiser_base": (15138871132, 15138994860, 15111341044, 14944818836),
    "h3_denoiser_ref": (15987757536, 15987545916, 15988021184, 15988044256),
    "h3_visual_p1280": (584315737,),
    "h3_reference_encode_base_t1_h672_w384": (368230268,),
    "h3_reference_encode_ref_t1_h384_w672": (434125540,),
    "h3_reference_encode_ref_t1_h448_w672": (572673372,),
    "h3_reference_encode_ref_t1_h512_w512": (506706596,),
    "h3_reference_encode_ref_t1_h672_w448": (573102804,),
    "h3_reference_encode_ref_t17_h672_w384": (9173667804,),
    "h3_reference_audio_encode": (1112782100,),
    "h3_audio_decode": (2086334537,),
    "h3_upscale_t26": (2039423125,),
    "h3_upscale_t42": (3011296781,),
    "h3_upscale_t52": (3573315101,),
    "h3_to_ltx": (1374952429,),
    "ltx_audio_encode": (99762131,),
    "ltx_image_encode": (957183155,),
    "ltx_denoiser": (23776590497, 23709319257, 23709317493, 23775607645),
    "ltx_video_decode_t16": (5702844687,),
    "ltx_video_decode_t17": (6117836475,),
    "ltx_video_decode_t8": (2882574839,),
}


ROLE_NAMES = (
    "video_time_video",
    "video_time_text",
    "audio_time_audio",
    "reference_video",
    "reference_audio",
)
ROLE_LAYOUT_FORMAT = "fixed_adaln_role_slots_v1"


VIDEO_SIGMAS = (1.0, 0.972972989, 0.923076928, 0.8, 0.0)

AUDIO_SIGMAS = (1.0, 0.9, 0.75, 0.5, 0.0)

REFINER_SIGMAS = (0.909375, 0.725, 0.421875, 0.0)

ATTENTION_VALUE_DIVISOR = 512.0

SCALED_RMS_POLICY = "max_rebased_augmented"

PLAIN_RMS_POLICY = "plain_wide_reduction"

FP16_MIN_POSITIVE = 2.0**-24

__all__ = [
    'ATTENTION_VALUE_DIVISOR',
    'AUDIO_SIGMAS',
    'FP16_MIN_POSITIVE',
    'HMM_COMPONENTS',
    'HMM_COMPONENTS_15S_2CHIP',
    'HMM_COMPONENTS_15S_PORTRAIT',
    'HMM_COMPONENTS_15S_PORTRAIT_2CHIP',
    'HMM_COMPONENTS_5S_1CHIP',
    'HMM_COMPONENTS_5S_2CHIP',
    'HMM_COMPONENTS_5S_PORTRAIT',
    'HMM_COMPONENTS_5S_PORTRAIT_2CHIP',
    'HMM_MEMORY_BYTES',
    'HMM_MEMORY_BYTES_15S',
    'HMM_MEMORY_BYTES_15S_PORTRAIT',
    'HMM_MEMORY_BYTES_5S_PORTRAIT',
    'LTX_MEMORY_BYTES_BY_CHIPS',
    'MODEL_DEPLOYMENT',
    'MODEL_DEPLOYMENT_15S',
    'MODEL_DEPLOYMENT_15S_2CHIP_24G',
    'MODEL_DEPLOYMENT_15S_PORTRAIT',
    'MODEL_DEPLOYMENT_15S_PORTRAIT_2CHIP_24G',
    'MODEL_DEPLOYMENT_5S_1CHIP',
    'MODEL_DEPLOYMENT_5S_1CHIP_24G',
    'MODEL_DEPLOYMENT_5S_2CHIP_24G',
    'MODEL_DEPLOYMENT_5S_PORTRAIT',
    'MODEL_DEPLOYMENT_5S_PORTRAIT_2CHIP_24G',
    'PLAIN_RMS_POLICY',
    'REFINER_SIGMAS',
    'ROLE_LAYOUT_FORMAT',
    'ROLE_NAMES',
    'SCALED_RMS_POLICY',
    'SINGLE_CHIP_24G_GROUPS',
    'VIDEO_SIGMAS',
    'is_dual_chip_15s',
    'is_single_chip_24g',
]
