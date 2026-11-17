# Copyright (c) 2026 HOUMO AI
#
# File: deployment.py
# Description:
#   Validate Sol-H3 bundle and HMM interfaces, resolve compiled models,
#   and plan per-device memory budgets and model residency.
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

"""Bundle/HMM ABI validation and per-device residency planning."""
from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from pathlib import Path

from loguru import logger

from .config import (
    ATTENTION_VALUE_DIVISOR,
    AUDIO_SIGMAS,
    HMM_COMPONENTS,
    HMM_COMPONENTS_15S_2CHIP,
    HMM_COMPONENTS_15S_PORTRAIT,
    HMM_COMPONENTS_15S_PORTRAIT_2CHIP,
    HMM_COMPONENTS_5S_1CHIP,
    HMM_COMPONENTS_5S_2CHIP,
    HMM_COMPONENTS_5S_PORTRAIT,
    HMM_COMPONENTS_5S_PORTRAIT_2CHIP,
    HMM_MEMORY_BYTES,
    HMM_MEMORY_BYTES_15S,
    HMM_MEMORY_BYTES_15S_PORTRAIT,
    HMM_MEMORY_BYTES_5S_PORTRAIT,
    LTX_MEMORY_BYTES_BY_CHIPS,
    MODEL_DEPLOYMENT_5S_1CHIP_24G,
    REFINER_SIGMAS,
    SINGLE_CHIP_24G_GROUPS,
    VIDEO_SIGMAS,
    is_dual_chip_15s,
    is_single_chip_24g,
)
from .host import (
    H3PrecisionPolicy,
    KEYFRAME_MODES,
    MODES,
    _validate_current_graph_abi,
    _validate_ltx_audio_policy,
    artifact_path,
    is_portrait,
    mode_metadata,
    validate_duration,
)
from . import config

def normalize_name(name):
    """Strip only compiler-generated numeric suffixes, retaining semantic names."""
    return re.sub(r"(?:\.hmcc\.format|\.\d+|:\d+)+$", "", name)


def name_map(names):
    result = {normalize_name(name): name for name in names}
    if len(result) != len(names):
        raise ValueError(f"Ambiguous compiled tensor names: {names}")
    return result


def canonical_hmm_inputs(mapping, graph):
    """Normalize the two mask spellings actually present in 1103 HMMs.

    The compiled base text refiner/base denoiser use attention_mask; the
    published schema-8 ONNX and ref branch call that same additive port key_mask.
    This does not accept old length controls or change any tensor data.
    """
    result = dict(mapping)
    if (
        "key_mask" in graph["input_names"]
        and "key_mask" not in result
        and "attention_mask" in result
    ):
        result["key_mask"] = result.pop("attention_mask")
    return result


def _sdk_memory_totals(info, count):
    """Read per-chip totals from SDK headers, supporting both JSON layouts."""
    usage = info.get("mem_usage") or {}
    devices = usage.get("devices")
    parts = info.get("models")
    try:
        if devices:
            ordered = sorted(devices, key=lambda item: item["logical_device_id"])
            if [item["logical_device_id"] for item in ordered] != list(range(count)):
                raise ValueError("memory device slots do not match the deployment")
            values = [item["total"] for item in ordered]
        elif parts:
            values = [part["mem_usage"]["total"] for _, part in sorted(parts.items())]
        elif count == 1 and usage.get("total") is not None:
            values = [usage["total"]]
        else:
            return None
        totals = tuple(int(value) for value in values)
        if len(totals) != count or any(value <= 0 for value in totals):
            raise ValueError("missing or invalid per-chip totals")
        return totals
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid SDK per-chip memory metadata: {exc}") from exc


def inspect_hmm_entries(entries, metadata, tcim):
    """Read header ABIs/totals without creating DevManager or loading a model."""
    for name, entry in entries.items():
        raw = tcim.runtime.load_model_info(str(entry["path"]))
        info = json.loads(raw) if isinstance(raw, str) else raw
        tensors = [(v.get("info", v)) for v in info["input"]]
        graph = metadata["graphs"][name]
        mapping = canonical_hmm_inputs(name_map([v["name"] for v in tensors]), graph)
        if set(mapping) != set(graph["input_names"]):
            raise ValueError(
                f"{name}: compiled input ABI mismatch: {list(mapping)} != {graph['input_names']}"
            )
        outputs = [v.get("info", v)["name"] for v in info["output"]]
        if set(name_map(outputs)) != set(graph["output_names"]):
            raise ValueError(f"{name}: compiled output ABI mismatch: {outputs}")
        specs = {normalize_name(v["name"]): v for v in tensors}
        if (
            metadata.get("refiner_frames") == 361
            or is_portrait(metadata)
            or metadata.get("single_chip")
            or metadata.get("dual_chip")
        ):
            gear = validate_duration(metadata)
            height, width = (n // 16 for n in metadata["draft_size"])
            shapes = {}
            if name.startswith("h3_denoiser_"):
                view = mode_metadata(
                    metadata, "ref2va" if name.endswith("_ref") else "t2va"
                )
                plan = view["capacity_plan"]
                layout = view["h3_role_layout"]
                width = 6 * view["h3_rope_config"]["rope_freq_dim"]
                shapes = dict(
                    video_tokens=(1, plan["video_capacity"], 96),
                    audio_tokens=(1, plan["audio_capacity"], 32),
                    cos=(1, 1, layout["sequence_capacity"], width),
                )
            elif name == "ltx_denoiser":
                shapes = dict(
                    video=(
                        1,
                        metadata["ltx_reference_conditioning"]["video_tokens"],
                        128,
                    ),
                    audio=(1, gear.ltx_audio_frames, 128),
                )
            elif name == "h3_audio_decode":
                shapes = {graph["input_names"][0]: (2, 32, gear.h3_audio_frames)}
            elif name.startswith("h3_upscale_t"):
                shapes = {
                    graph["input_names"][0]: (
                        1,
                        24,
                        int(name.rsplit("_t", 1)[1]),
                        height,
                        width,
                    )
                }
            elif name == "h3_to_ltx":
                shapes = {
                    graph["input_names"][0]: (
                        1,
                        24,
                        gear.h3_video_frames,
                        height * 2,
                        width * 2,
                    )
                }
            elif name == "ltx_image_encode":
                shapes = dict(pixels=(1, 3, 1, *metadata["refiner_size"]))
            elif name in metadata["video_decoder_graphs"]:
                policy = (
                    metadata["video_decoder_masks"][name]
                    if "video_decoder_masks" in metadata
                    else metadata["video_decoder_mask"]
                )
                shapes = dict(latent=(1, 128, *policy["shape"]))
            for key, expected in shapes.items():
                if tuple(specs[normalize_name(mapping[key])]["shape"]) != expected:
                    raise ValueError(
                        f"{name}.{key}: compiled shape does not match bundle {expected}"
                    )
            output_shapes = {}
            if name.startswith("h3_upscale_t"):
                output_shapes = {
                    graph["output_names"][0]: (
                        1,
                        24,
                        int(name.rsplit("_t", 1)[1]),
                        height * 2,
                        width * 2,
                    )
                }
            elif name == "h3_to_ltx":
                output_shapes = {
                    graph["output_names"][0]: (
                        1,
                        128,
                        gear.ltx_video_frames,
                        height,
                        width,
                    )
                }
            elif name in metadata["video_decoder_graphs"]:
                t, h, w = policy["shape"]
                output_shapes = {
                    graph["output_names"][0]: (1, 3, (t - 1) * 8 + 1, h * 32, w * 32)
                }
            actual_outputs = {
                normalize_name(v.get("info", v)["name"]): v.get("info", v)
                for v in info["output"]
            }
            for key, shape in output_shapes.items():
                if tuple(actual_outputs[key]["shape"]) != shape:
                    raise ValueError(
                        f"{name}.{key}: compiled output geometry differs from canvas"
                    )
        if name == "ltx_denoiser":
            for control in ("step", "first_role", "video_valid_length", "audio_mode"):
                if control not in graph["input_names"]:
                    continue
                if specs[control]["shape"] != [1] or specs[control]["dtype"] != "INT32":
                    raise ValueError(f"LTX {control} must be INT32 [1]")
        if name.startswith("h3_reference_encode_"):
            shape = [
                1,
                3,
                *map(int, re.search(r"_t(\d+)_h(\d+)_w(\d+)$", name).groups()),
            ]
            if specs["pixels"]["shape"] != shape:
                raise ValueError(
                    f"{name}: compiled reference geometry is {specs['pixels']['shape']}, expected {shape}"
                )
        try:
            totals = _sdk_memory_totals(info, len(entry["devices"]))
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if totals is not None:
            entry["memory_bytes"] = totals
        if totals is None and (
            metadata.get("single_chip")
            or metadata.get("dual_chip")
            or metadata["refiner_frames"] == 361
            or is_portrait(metadata)
        ):
            raise ValueError(
                f"{name}: SDK load_model_info did not return per-chip memory totals; "
                "use an SDK that exposes HMM/HMMS memory metadata"
            )
        fallback = memory_snapshot(metadata)
        if "memory_bytes" not in entry and name in fallback:
            entry["memory_bytes"] = fallback[name]
        entry["header_inputs"] = tensors
        logger.info(
            f"[HMM ABI] {name}: {len(tensors)} inputs, chips={len(entry['devices'])}, "
            f"total_GiB={[round(v / 2**30, 3) for v in entry.get('memory_bytes', ())]}",
        )




def validate_canvas(metadata):
    """Match the upstream 5s/15s landscape and portrait canvas/profile contract."""
    size = metadata.get("draft_size")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(n) is not int for n in size)
        or tuple(size) not in ((384, 672), (672, 384))
        or metadata.get("refiner_size") != [n * 2 for n in size]
    ):
        raise ValueError("Unsupported Sol-H3 deployment canvas (height, width)")
    gear = validate_duration(metadata)
    profiles = set()
    for mode in (None, metadata.get("mode", "t2va")):
        prefix = f"{mode}-" if mode else ""
        profiles.add(f"{prefix}dense-{size[0]}p-{size[0] * 2}p-{gear.seconds}s")
        if size[0] > size[1]:
            profiles.add(
                f"{prefix}dense-{size[1]}p-{size[1] * 2}p-portrait-{gear.seconds}s"
            )
    if metadata.get("profile") not in profiles:
        raise ValueError("Sol-H3 profile disagrees with deployment canvas/duration")


def reference_video_component(metadata):
    """Resolve the exported fixed reference-video canvas, for either orientation."""
    names = [
        name
        for shape, name in metadata["reference_vae_tiles"].items()
        if shape.startswith("17x")
    ]
    if len(set(names)) != 1:
        raise ValueError("Expected one fixed t17 reference-video graph")
    return names[0]


def read_host_metadata(root):
    """Validate host contracts without resolving any ONNX model paths.

    The reference metadata validator also checks quantized graph files. Replace
    only that file-presence requirement: HMM ABIs are checked by HmmSession.
    """
    meta = json.loads(artifact_path(root, "runtime_meta_info.json").read_text())
    if meta.get("kind") != "sol_h3" or meta.get("complete") is not True:
        raise ValueError("Expected a complete Sol-H3 bundle")
    if meta.get("schema_version") not in (8, 9) or meta.get("mode") != "all":
        raise ValueError("This HMM demo requires a unified schema-8/9 bundle")
    _validate_ltx_audio_policy(meta)
    if meta.get("attention_contract") != dict(
        mask_input_index=4, min_flash_kv_length=512
    ):
        raise ValueError(
            "1103 requires compiler mask slot 4 and minimum FlashAttention KV 512"
        )
    if meta.get("target_device") != "XH2a" or meta.get("input_dtype") != "float16":
        raise ValueError("Expected XH2a static FP16 interfaces")
    policy = H3PrecisionPolicy(**meta["h3_precision"])
    if meta.get("scaled_rms_policy") != policy.scaled_rms_policy:
        raise ValueError("RMS policy disagrees with h3_precision")
    if meta.get("attention_value_divisor") != ATTENTION_VALUE_DIVISOR:
        raise ValueError("Unsupported attention compensation")
    validate_canvas(meta)
    for key, expected in (
        ("fps", 24),
        ("draft_steps", 4),
        ("refiner_steps", 3),
        ("h3_sigmas", list(VIDEO_SIGMAS)),
        ("audio_sigmas", list(AUDIO_SIGMAS)),
        ("refiner_sigmas", list(REFINER_SIGMAS)),
        ("refiner_cache_policy", "per_sigma_exact_fixed_prompt"),
    ):
        if meta.get(key) != expected:
            raise ValueError(f"Unsupported {key}: {meta.get(key)!r}")
    divisor = meta.get("text_feature_divisor")
    if (
        divisor not in (16.0, 256.0)
        or meta.get("text_refiner_input_divisor", divisor) != divisor
    ):
        raise ValueError("Mismatched text scales")
    if not meta.get("refiner_prompt_fingerprint"):
        raise ValueError("Missing fixed LTX prompt fingerprint")
    for field in ("draft_attention", "refiner_attention"):
        if meta.get(field, "dense") != "dense":
            raise ValueError("Only dense attention is supported")
    for value in meta["resources"].values():
        artifact_path(root, value)
    for value in meta.get("tokenizer_files", []) + meta.get("processor_files", []):
        artifact_path(root, value)
    for mode in MODES:
        view = mode_metadata(meta, mode)
        validate_canvas(view)
        _validate_current_graph_abi(view)
        plan = view["capacity_plan"]
        if plan["dit_capacity"] != sum(
            plan[k] for k in ("video_capacity", "audio_capacity", "text_capacity")
        ):
            raise ValueError("Inconsistent modality capacities")
        config = json.loads(
            artifact_path(root, view["resources"]["input_config"]).read_text()
        )
        if config.get("mode") != mode:
            raise ValueError("Input config selects a different mode")
        if (
            config.get("draft_size") != view["draft_size"]
            or config.get("draft_frames") != view["draft_frames"]
        ):
            raise ValueError("Input preprocessing canvas/duration differs from bundle")
    # Use schema-8/9 published ABIs unchanged. Compiled key_mask/attention_mask
    # spelling aliases are resolved against the actual HMM by HmmSession.
    return meta


def selected_graphs(meta, mode):
    """Resolve physical H3 branches while excluding encoders unused by T2VA."""
    if mode not in MODES:
        raise ValueError(f"Unsupported Sol-H3 mode: {mode}")
    view = mode_metadata(meta, mode)
    names = set(
        view["feature_graphs"] + view["upscaler_graphs"] + view["video_decoder_graphs"]
    )
    names.update(
        (
            "h3_denoiser",
            "h3_text_refiner",
            "h3_to_ltx",
            "h3_audio_decode",
            "ltx_audio_encode",
            "ltx_denoiser",
        )
    )
    if mode != "t2va":
        names.update(g["graph"] for g in view["visual_graphs"])
    if mode in KEYFRAME_MODES:
        names.add("ltx_image_encode")
        names.add(view["reference_vae_base"]["graph"])
    elif mode == "ref2va":
        names.update(view["reference_vae_tiles"].values())
        if view["capacity_plan"]["reference_audio_tokens"]:
            names.add("h3_reference_audio_encode")
    by_path = {spec["path"]: name for name, spec in meta["graphs"].items()}
    return {by_path[view["graphs"][name]["path"]] for name in names}


def deployment_key(name):
    return {
        "h3_denoiser_base": "h3_denoiser",
        "h3_denoiser_ref": "h3_denoiser",
        "h3_text_refiner_base": "h3_text_refiner",
        "h3_text_refiner_ref": "h3_text_refiner",
    }.get(name, name)


def deployment_table_name(metadata):
    if metadata is not None and metadata.get("dual_chip"):
        if is_portrait(metadata):
            if metadata.get("refiner_frames") not in (121, 361):
                raise ValueError("Dual-chip portrait deployment requires a 5s/15s bundle")
            return (
                "MODEL_DEPLOYMENT_15S_PORTRAIT_2CHIP_24G"
                if is_dual_chip_15s(metadata)
                else "MODEL_DEPLOYMENT_5S_PORTRAIT_2CHIP_24G"
            )
        if metadata.get("refiner_frames") not in (121, 361) or metadata.get("draft_size") != [384, 672]:
            raise ValueError("Dual-chip deployment requires a 5s/15s landscape bundle")
        return ("MODEL_DEPLOYMENT_15S_2CHIP_24G" if is_dual_chip_15s(metadata)
                else "MODEL_DEPLOYMENT_5S_2CHIP_24G")
    if metadata is not None and metadata.get("single_chip"):
        if metadata.get("refiner_frames") != 121 or metadata.get("draft_size") != [
            384,
            672,
        ]:
            raise ValueError(
                "All-single-chip deployment requires the 5s landscape bundle"
            )
        return (
            "MODEL_DEPLOYMENT_5S_1CHIP_24G"
            if is_single_chip_24g(metadata)
            else "MODEL_DEPLOYMENT_5S_1CHIP"
        )
    if metadata is not None and metadata.get("draft_size") == [672, 384]:
        seconds = validate_duration(metadata).seconds
        return f"MODEL_DEPLOYMENT_{seconds}S_PORTRAIT"
    if metadata is not None and metadata.get("refiner_frames") == 361:
        return "MODEL_DEPLOYMENT_15S"
    return "MODEL_DEPLOYMENT"


def memory_snapshot(metadata):
    if is_portrait(metadata):
        return (
            HMM_MEMORY_BYTES_15S_PORTRAIT
            if metadata.get("refiner_frames") == 361
            else HMM_MEMORY_BYTES_5S_PORTRAIT
        )
    return (
        HMM_MEMORY_BYTES_15S
        if metadata.get("refiner_frames") == 361
        else HMM_MEMORY_BYTES
    )


def deployment_spec(name, entries=None, *, metadata=None):
    key = deployment_key(name)
    if entries is not None:
        for physical, entry in entries.items():
            if deployment_key(physical) == key and "deployment" in entry:
                return entry["deployment"]
    table = getattr(config, deployment_table_name(metadata))
    return table[key]


def deployment_group(view, group, entries=None, estimates=None):
    names = [
        n
        for n in component_order(view)
        if deployment_spec(n, entries, metadata=view)["group"] == group
    ]

    def priority(name):
        spec = deployment_spec(name, entries, metadata=view)
        if entries is None:
            return (spec["order"], name)
        physical = next(p for p in entries if deployment_key(p) == deployment_key(name))
        entry = entries[physical]
        sizes = (
            estimates[physical]
            if estimates is not None
            else _entry_memory_bytes(physical, entry)
        )
        # Peak shard, not the sum across chips: a four-chip model must not
        # outrank a larger single-chip allocation merely because it is sharded.
        memory = -max(sizes)
        if group == "resident":
            return (len(entry["devices"]), memory, spec["order"], name)
        return (memory, spec["order"], name)

    return sorted(names, key=priority)


def validate_deployment_io(name, spec):
    # Phase-local small encoders/bridge models retain eager I/O allocation.
    expected = (
        False
        if spec["group"] in ("resident", "bridge", "image")
        or (spec["group"] == "condition" and name != "h3_feature_00_50")
        else None
    )
    if spec.get("io_lazy_mode") is not expected:
        raise ValueError(f"{name}: {spec['group']} requires io_lazy_mode={expected!r}")


def validate_deployment(view, entries):
    """Reject schedules that would unload inputs' encoders before their use."""
    seen = set()
    early = (
        set(component_order(view))
        - set(view["video_decoder_graphs"])
        - {
            "ltx_denoiser",
            "ltx_video_decode",
            "ltx_image_encode",
        }
    )
    for name in component_order(view):
        spec = deployment_spec(name, entries, metadata=view)
        validate_deployment_io(name, spec)
        group, order = spec["group"], spec["order"]
        if (
            group
            not in (
                SINGLE_CHIP_24G_GROUPS
                if is_single_chip_24g(view)
                else (
                    ("resident", "condition", "A", "bridge", "B", "C")
                    if view.get("dual_chip")
                    else ("resident", "A", "B", "C")
                )
            )
            or type(order) is not int
            or order < 0
        ):
            raise ValueError(f"{name}: invalid deployment group/order")
        if (group, order) in seen:
            raise ValueError(f"Duplicate deployment order {order} in group {group}")
        seen.add((group, order))
        if spec["load_source"] not in ("file", "buffer"):
            raise ValueError(f"{name}: load_source must be file or buffer")
        if is_single_chip_24g(view):
            expected = MODEL_DEPLOYMENT_5S_1CHIP_24G[deployment_key(name)]["group"]
            if group != expected:
                raise ValueError(f"{name}: 24G requires phase {expected}")
            continue
        allowed = (
            ({"resident", "A", "condition", "bridge"} if is_dual_chip_15s(view)
             else {"resident", "A", "condition"} if view.get("dual_chip") else {"resident", "A"})
            if name in early
            else (
                ({"resident", "B", "bridge"} if is_dual_chip_15s(view) else {"resident", "B"})
                if name == "ltx_image_encode"
                else ({"B"} if name == "ltx_denoiser" else {"C"})
            )
        )
        if group not in allowed:
            raise ValueError(
                f"{name}: group {group} cannot satisfy inference dependencies; allowed={sorted(allowed)}"
            )


def automatic_execution_policy(metadata, device_ids):
    """Shared CLI policy for memory planning, reporting and runtime execution.

    Reference-video batching also controls conditioning/H3 lifetimes on 48G
    single-chip profiles; one device must not disable that lifecycle.
    """
    return dict(
        serial_video_decoder=len(device_ids) == 1,
        parallel_reference_video=not is_single_chip_24g(metadata),
        parallel_bridge=True,
    )


def print_deployment(view, entries, *, serial_video_decoder=False, estimates=None):
    table = deployment_table_name(view)
    logger.info(f"[Deployment] table={table}; slots index --device-ids")
    logger.info(
        "[Deployment] model | compiled chips | devices | group | load priority | source | host cache GiB | io lazy mode",
    )
    for group in (
        SINGLE_CHIP_24G_GROUPS
        if is_single_chip_24g(view)
        else (("resident", "condition", "A", "bridge", "B", "C") if view.get("dual_chip") else ("resident", "A", "B", "C"))
    ):
        for rank, name in enumerate(
            deployment_group(view, group, entries, estimates), 1
        ):
            entry = next(
                e
                for p, e in entries.items()
                if deployment_key(p) == deployment_key(name)
            )
            spec = deployment_spec(name, entries, metadata=view)
            source = spec["load_source"]
            devices = entry["devices"]
            if name == "ltx_video_decode" and not serial_video_decoder:
                devices = entry["replica_devices"]
            size = entry["path"].stat().st_size / 2**30 if source == "buffer" else 0.0
            load_rank = (
                "on-demand"
                if group == "C" and view.get("refiner_frames") == 361
                else rank
            )
            logger.info(
                f"[Deployment] {name} | {len(entry['devices'])} | {devices} | "
                f"{group} | {load_rank} | {source} | {size:.3f} | "
                f"{spec.get('io_lazy_mode') if spec.get('io_lazy_mode') is not None else 'default'}",
            )
    if view.get("refiner_frames") == 361:
        logger.info(
            "[Deployment] C uses one-gear batches in decoder tile order; "
            "release the previous gear before loading the next",
        )
    if view.get("mode") == "ref2va":
        logger.info(
            "[Deployment] With parallel reference video, A is split into "
            "conditioning and draft batches; priority applies within each batch",
        )


def _entry_memory_bytes(name, entry):
    count = len(entry["devices"])
    if entry.get("memory_bytes") is not None:
        values = entry["memory_bytes"]
    elif entry.get("deployment_table") in (
        "MODEL_DEPLOYMENT_5S_1CHIP",
        "MODEL_DEPLOYMENT_5S_1CHIP_24G",
        "MODEL_DEPLOYMENT_5S_2CHIP_24G",
        "MODEL_DEPLOYMENT_15S_2CHIP_24G",
        "MODEL_DEPLOYMENT_5S_PORTRAIT_2CHIP_24G",
        "MODEL_DEPLOYMENT_15S_PORTRAIT_2CHIP_24G",
    ):
        raise ValueError(
            f"{name}: deployment memory must be read from SDK load_model_info"
        )
    elif entry.get("deployment_table") == "MODEL_DEPLOYMENT_5S_PORTRAIT":
        values = HMM_MEMORY_BYTES_5S_PORTRAIT.get(name)
    elif entry.get("deployment_table") == "MODEL_DEPLOYMENT_15S_PORTRAIT":
        values = HMM_MEMORY_BYTES_15S_PORTRAIT.get(name)
    elif entry.get("duration_seconds") == 15:
        values = HMM_MEMORY_BYTES_15S.get(name)
    elif name == "ltx_denoiser":
        values = LTX_MEMORY_BYTES_BY_CHIPS.get(count)
    else:
        values = HMM_MEMORY_BYTES.get(name)
    if (
        values is None
        or len(values) != count
        or any(type(v) is not int or v <= 0 for v in values)
    ):
        raise ValueError(
            f"{name}: missing/invalid static memory estimate for {count} chips; "
            "update the matching orientation/duration memory table"
        )
    return values


def model_memory_estimates(entries):
    """Resolve configured per-chip estimates; no external inspection tool."""
    estimates = {
        name: _entry_memory_bytes(name, entry) for name, entry in entries.items()
    }
    logger.info(
        "[Memory] Source: HMM mem_usage.total (inspected headers first, "
        "duration-specific snapshots otherwise); conservative standalone sums, "
        "not current free memory or loading peaks",
    )
    return estimates


def component_order(view):
    """Required models in native five-mode first-use order."""
    keyframes = view["mode"] in KEYFRAME_MODES
    names = (
        [g["graph"] for g in view.get("visual_graphs", [])]
        if view["mode"] != "t2va"
        else []
    )
    names += view["feature_graphs"]
    if keyframes:
        names.append(view["reference_vae_base"]["graph"])
    elif view["mode"] == "ref2va":
        names += list(view["reference_vae_tiles"].values())
        if view["capacity_plan"]["reference_audio_tokens"]:
            names.append("h3_reference_audio_encode")
    names += ["h3_text_refiner", "h3_denoiser", "h3_audio_decode"]
    names += [
        f"h3_upscale_t{p['input_end'] - p['input_start']}"
        for p in view["upscaler_segments"]
    ]
    names += ["h3_to_ltx", "ltx_audio_encode"]
    if keyframes:
        names.append("ltx_image_encode")
    names += ["ltx_denoiser", *view["video_decoder_graphs"]]
    return list(dict.fromkeys(names))


def rotation_groups(view, entries=None, estimates=None):
    """Ordered groups shared by residency planning and host-byte caching."""
    return (
        deployment_group(view, "A", entries, estimates),
        deployment_group(view, "B", entries, estimates),
    )


def plan_rotation(
    view,
    bundle,
    entries,
    estimates,
    budget_gib,
    decoder_devices,
    *,
    serial_video_decoder=False,
    parallel_reference_video=False,
):
    """Validate resident preload and separate A/B/C phases (bytes/chip)."""
    if not math.isfinite(budget_gib) or budget_gib <= 0:
        raise ValueError("--device-memory-budget-gib must be finite and positive")
    by_path = {g["path"]: n for n, g in bundle["graphs"].items()}

    def physical(name):
        return by_path[view["graphs"][name]["path"]]

    devices = tuple(decoder_devices)
    chip_count = len(devices)
    ltx_devices = entries[physical("ltx_denoiser")]["devices"]
    if (
        chip_count not in (1, 2, 4)
        or len(set(devices)) != chip_count
        or set(devices) != set(entries[physical("h3_denoiser")]["devices"])
        or len(ltx_devices) != chip_count
        or len(set(ltx_devices)) != len(ltx_devices)
        or not set(ltx_devices).issubset(devices)
    ):
        raise ValueError(
            "A/B/C placement requires one, two or four distinct devices with matching H3/LTX groups"
        )
    decoder = view["video_decoder_graphs"][0]
    temporal_decoders = decoder != "ltx_video_decode"
    (base_device,) = entries[physical(decoder)]["devices"]
    if base_device not in devices:
        raise ValueError("Primary decoder must use one of the selected devices")
    target_decoders = (
        (base_device,) if serial_video_decoder or temporal_decoders else devices
    )
    validate_deployment(view, entries)
    if is_single_chip_24g(view):
        phases = {
            group: deployment_group(view, group, entries, estimates)
            for group in SINGLE_CHIP_24G_GROUPS
        }
        # References are encoded after Qwen. Keep small encoders but never
        # co-reside Qwen with the t17 VAE in the full Ref2VA conditioning phase.
        phases["reference"] = (
            [n for n in phases["condition"] if n not in view["feature_graphs"]]
            + phases["reference"]
            if view["mode"] == "ref2va"
            else []
        )
        phase_usage = {}
        for phase, names in phases.items():
            costs = {d: 0 for d in devices}
            for name in names:
                for d, cost in zip(
                    entries[physical(name)]["devices"],
                    estimates[physical(name)],
                    strict=True,
                ):
                    costs[d] += cost
            for d, cost in costs.items():
                if cost > budget_gib * 2**30:
                    raise ValueError(
                        f"24G phase {phase}: device {d} needs {cost / 2**30:.3f} GiB, budget={budget_gib:.3f} GiB"
                    )
            phase_usage[phase] = costs
        return dict(
            phases=phases,
            phase_usage=phase_usage,
            preload=phases["condition"],
            resident=[],
            group_a=phases["draft"],
            group_b=phases["refiner"],
            release=phases["draft"],
            decoder_release=phases["refiner"],
            decoder_devices=(base_device,),
            parallel_reference_video=False,
            initial_usage=phase_usage["condition"],
            condition_usage={
                d: max(phase_usage[p][d] for p in ("condition", "reference"))
                for d in devices
            },
            group_a_usage=phase_usage["draft"],
            refiner_usage=phase_usage["refiner"],
            final_usage=phase_usage["decoder"],
            load_order="24g_phase_rotation",
        )
    order = component_order(view)
    resident = deployment_group(view, "resident", entries, estimates)
    group_a, group_b = rotation_groups(view, entries, estimates)
    bridge = deployment_group(view, "bridge", entries, estimates) if is_dual_chip_15s(view) else []
    if view.get("dual_chip"):
        group_a += deployment_group(view, "condition", entries, estimates)

    def usage(names, copies=()):
        result = {d: 0 for d in devices}
        for name in names:
            p = physical(name)
            for device, cost in zip(entries[p]["devices"], estimates[p], strict=True):
                if device not in result:
                    raise ValueError(f"{p} uses chip {device} outside --device-ids")
                result[device] += cost
        (decoder_cost,) = estimates[physical(decoder)]
        for device in copies:
            if device != base_device:
                result[device] += decoder_cost
        return result

    initial_usage = usage(resident)
    bridge_usage = usage([*resident, *bridge])
    group_a_usage = usage([*resident, *group_a])
    reference_parallel = parallel_reference_video and view.get("mode") == "ref2va"
    condition_usage = dict(group_a_usage)
    if view.get("dual_chip"):
        # Qwen and H3 must not coexist on a 24G shard. Small condition encoders
        # survive until text/reference processing finishes, then leave too.
        condition_usage = usage([*resident, *[n for n in group_a if n != "h3_denoiser"]])
    if reference_parallel:
        reference = reference_video_component(view)
        condition_usage = usage(
            [*resident, *[n for n in group_a if n not in ("h3_denoiser", reference)]]
        )
        (cost,) = estimates[physical(reference)]
        for device in devices:
            condition_usage[device] += cost
        draft_usage = usage([*resident, "h3_denoiser"])
        group_a_usage = {d: max(condition_usage[d], draft_usage[d]) for d in devices}
    elif view.get("dual_chip"):
        draft_usage = usage([*resident, "h3_denoiser"])
        group_a_usage = {d: max(condition_usage[d], draft_usage[d]) for d in devices}
    late_resident = (
        [n for n in resident if n == "ltx_image_encode"]
        if temporal_decoders
        else resident
    )
    bridge_release = [n for n in resident if n not in late_resident]
    refiner_usage = usage([*late_resident, *group_b])
    if temporal_decoders:
        final_usage = {
            d: max(usage([*late_resident, n])[d] for n in view["video_decoder_graphs"])
            for d in devices
        }
    else:
        final_usage = usage([*resident, decoder], target_decoders)
    for phase, values in (
        ("preload", initial_usage),
        ("group A", group_a_usage),
        ("bridge", bridge_usage),
        ("refiner", refiner_usage),
        ("decode", final_usage),
    ):
        for device, cost in values.items():
            if cost > budget_gib * 2**30:
                raise ValueError(
                    f"{phase}: device {device} needs {cost / 2**30:.3f} GiB, "
                    f"budget={budget_gib:.3f} GiB; adjust placement/budget"
                )
    return dict(
        preload=list(resident),
        release=[n for n in order if n in group_a or n in bridge_release or n in bridge],
        decoder_devices=target_decoders,
        initial_usage=initial_usage,
        group_a_usage=group_a_usage,
        condition_usage=condition_usage,
        parallel_reference_video=reference_parallel,
        refiner_usage=refiner_usage,
        final_usage=final_usage,
        decoder_release=list(group_b),
        resident=resident,
        group_a=group_a,
        group_b=group_b,
        bridge=bridge,
        bridge_usage=bridge_usage,
        load_order="per_chip_memory_descending",
    )


def _hmatc_build_counts(directory, required):
    """Read actual chip counts; model paths still use the canonical name rule."""
    import yaml

    path = directory / "effective_build.yaml"
    if not path.is_file():
        return {}
    plan = yaml.safe_load(path.read_text())
    if not isinstance(plan, dict) or not isinstance(plan.get("build"), dict):
        raise ValueError("Invalid HMATC effective_build.yaml")
    components = plan["build"].get("components")
    if not isinstance(components, dict):
        raise ValueError("Invalid HMATC build component mapping")
    counts = {}
    for name in required:
        item = components.get(name)
        if not isinstance(item, dict) or item.get("enable_build") is not True:
            raise ValueError(f"{name}: missing or disabled in effective_build.yaml")
        count = item.get("ndevice")
        if type(count) is not int or count not in (1, 2, 4):
            raise ValueError(f"{name}: unsupported HMATC chip count {count!r}")
        counts[name] = count
    return counts


def read_hmm_entries(
    directory,
    meta,
    required,
    default_devices,
):
    """Resolve canonical/legacy files with deployment tables and HMATC chip counts."""
    entries = {}
    directory = Path(directory)
    build_counts = _hmatc_build_counts(directory, required)
    if (
        len(default_devices) not in (1, 2, 4)
        or len(set(default_devices)) != len(default_devices)
        or any(type(d) is not int or d < 0 for d in default_devices)
    ):
        raise ValueError(
            "Deployment requires one, two or four distinct non-negative device IDs"
        )
    single_chip = len(default_devices) == 1
    dual_chip = len(default_devices) == 2
    if dual_chip:
        meta = dict(meta, dual_chip=True)
        deployment_table_name(meta)
    if single_chip:
        meta = dict(meta, single_chip=True)
        deployment_table_name(meta)  # Reject incompatible duration/orientation.
    if single_chip:
        components = HMM_COMPONENTS_5S_1CHIP
    elif dual_chip:
        components = ((HMM_COMPONENTS_15S_PORTRAIT_2CHIP if is_dual_chip_15s(meta)
                       else HMM_COMPONENTS_5S_PORTRAIT_2CHIP) if is_portrait(meta)
                      else HMM_COMPONENTS_15S_2CHIP if is_dual_chip_15s(meta)
                      else HMM_COMPONENTS_5S_2CHIP)
    elif is_portrait(meta):
        components = (
            HMM_COMPONENTS_15S_PORTRAIT
            if meta.get("refiner_frames") == 361
            else HMM_COMPONENTS_5S_PORTRAIT
        )
    else:
        components = HMM_COMPONENTS
    for name in sorted(required):
        if name not in meta["graphs"]:
            raise ValueError(f"Unknown physical component: {name}")
        stem, count = components[name]
        spec = deepcopy(deployment_spec(name, metadata=meta))
        if name in build_counts:
            count = build_counts[name]
            if count > len(default_devices):
                raise ValueError(f"{name}: HMATC requires {count} devices, got {len(default_devices)}")
            slots = list(spec["slots"])
            spec["slots"] = slots[:count] if count <= len(slots) else list(range(count))
        io_lazy_mode = spec.get("io_lazy_mode")
        if io_lazy_mode is not None and type(io_lazy_mode) is not bool:
            raise ValueError(f"{name}: io_lazy_mode must be False, True or None")
        validate_deployment_io(name, spec)
        if spec is not None:
            slots = spec["slots"]
            if (
                not isinstance(slots, (list, tuple))
                or not slots
                or any(
                    type(s) is not int or s not in range(len(default_devices))
                    for s in slots
                )
                or len(set(slots)) != len(slots)
            ):
                raise ValueError(
                    f"{name}: slots must be distinct positions in --device-ids"
                )
            count = len(slots)
        allowed_counts = (build_counts.get(name, components[name][1]),)
        if count not in allowed_counts:
            raise ValueError(
                f"{name}: compiled chip count {count} must be one of {allowed_counts}"
            )
        devices = [default_devices[s] for s in spec["slots"]]
        if (
            not isinstance(devices, (list, tuple))
            or not devices
            or any(type(i) is not int or i < 0 for i in devices)
            or len(set(devices)) != len(devices)
        ):
            raise ValueError(f"Invalid device group for {name}: {devices}")
        if len(devices) != count:
            raise ValueError(f"{name} requires {count} devices, got {devices}")
        suffix = ".hmms" if count > 1 else ".hmm"
        candidates = [
            directory / f"minimax-h3-33b_{stem}{suffix}",
            directory / f"{name}{suffix}",
            directory / f"sol-h3_{name}{suffix}",
        ]
        found = [p for p in candidates if p.is_file()]
        if len(found) != 1:
            raise FileNotFoundError(
                f"Expected exactly one compiled model among {candidates}; found {found}"
            )
        entries[name] = dict(
            path=found[0].resolve(),
            devices=tuple(devices),
            duration_seconds=15 if meta.get("refiner_frames") == 361 else 5,
            deployment_table=deployment_table_name(meta),
        )
        if spec is not None:
            entries[name]["deployment"] = spec
            if name == "ltx_video_decode":
                replicas = spec.get("replica_slots", ())
                if (
                    not isinstance(replicas, (list, tuple))
                    or len(replicas) != len(default_devices)
                    or set(replicas) != set(range(len(default_devices)))
                ):
                    raise ValueError(
                        "ltx_video_decode replica_slots must cover the selected device slots"
                    )
                entries[name]["replica_devices"] = tuple(
                    default_devices[s] for s in replicas
                )
    return entries

__all__ = [
    '_entry_memory_bytes',
    'automatic_execution_policy',
    'canonical_hmm_inputs',
    'component_order',
    'deployment_group',
    'deployment_key',
    'deployment_spec',
    'deployment_table_name',
    'inspect_hmm_entries',
    'memory_snapshot',
    'model_memory_estimates',
    'name_map',
    'normalize_name',
    'plan_rotation',
    'print_deployment',
    'read_hmm_entries',
    'read_host_metadata',
    'reference_video_component',
    'rotation_groups',
    'selected_graphs',
    'validate_canvas',
    'validate_deployment',
    'validate_deployment_io',
]
