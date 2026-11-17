#!/usr/bin/env python3
# Copyright (c) 2026 HOUMO AI
#
# File: demo_sol_h3.py
# Description:
#   Run Sol-H3 T2VA, I2VA, L2VA, FL2VA and Ref2VA inference with
#   precompiled HMM components on HOUMO XH2 devices. Supports 5s/15s
#   landscape and portrait bundles with CPU host processing.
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

"""Run Sol-H3 video/audio generation with precompiled HMMs on HOUMO XH2.

Supports T2VA, I2VA, L2VA, FL2VA and Ref2VA for 5s/15s landscape and
portrait bundles. CPU host processing connects conditioning, four H3 updates,
latent bridging, three LTX updates, video decoding and MP4 output.

Supply prompt/media JSON with --references-file or override fields via CLI.
Defaults come from prompt_configs; --interactive accepts subsequent requests.
Use --hmm-dir for compiled models and its hmquant/ subdirectory for host resources;
--duration validates the static bundle, while --device-ids selects deployment.
Host buffer prefetch and model rotation manage loading and device memory.
--check-only validates bundle interfaces and budgets without device inference.
PerfTracker reports preload, generation, model I/O/load/release and cleanup.
Generation excludes preload/warmup and final cleanup. Final audio is H3 PCM.

See --help for options, sol_h3_py/README.md for module responsibilities,
and sol_h3_py/config.py for model families and deployment tables.
"""

from __future__ import annotations

import os

# Configure HDPL before importing SDK or host dependencies.
os.environ["HDPL_API_TIMEOUT"] = "300000000"
import argparse
import gc
import math
from copy import copy
from contextlib import ExitStack, contextmanager
from functools import wraps
import json
import time
import threading
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from postmo_engine.perf import PerfTracker

THIS_DIR = Path(__file__).resolve().parent

from sol_h3_py.config import (
    REFINER_SIGMAS,
    is_dual_chip_15s,
    is_single_chip_24g,
)
from sol_h3_py.host import (
    H3FeatureEncoder,
    KEYFRAME_MODES,
    MODES,
    MappedTokenEmbedding,
    ReferenceAudioAdapter,
    ReferenceVAEAdapter,
    RolePartitionedDraft,
    VisionFeatureAdapter,
    _resolve_refiner_options,
    align_keyframe_geometry,
    artifact_path,
    audio_for_video,
    audio_mel,
    blend_decoded_tile,
    clear_static_keyframe_state,
    decoded_video_uint8,
    decoder_mask_inputs,
    denormalize_h3_audio,
    encode_request,
    fit_ltx_audio,
    geometry_inputs,
    infer_mode,
    invoke_reference_tile,
    measure_host,
    mode_metadata,
    prepare_configured_request,
    prepare_keyframe_pixels,
    prepare_static_keyframe_state,
    prepare_upscale_h3,
    require_finite,
    static_keyframe_step,
    tokenize_prompt,
    unpatch_h3,
    upscale_h3,
    validate_duration,
    write_video,
)
from sol_h3_py.deployment import (
    automatic_execution_policy,
    component_order,
    deployment_spec,
    deployment_table_name,
    inspect_hmm_entries,
    model_memory_estimates,
    plan_rotation,
    print_deployment,
    read_hmm_entries,
    read_host_metadata,
    reference_video_component,
    selected_graphs,
    validate_deployment,
)
from sol_h3_py.performance import print_performance
from sol_h3_py.backend import (
    HmmSession,
    MappedModelBuffer,
    apply_ltx_midguide,
    print_device_memory,
)


def _perf_scope(path):
    """Time a complete runtime operation, including exceptions and early returns."""

    def decorate(action):
        @wraps(action)
        def measured(runtime, *args, **kwargs):
            selected = path(runtime, *args, **kwargs) if callable(path) else path
            with runtime.perf.scope(f"sol_h3.{selected}"):
                return action(runtime, *args, **kwargs)

        return measured

    return decorate


# Main inference workflow and model lifecycle.
class SolH3Runtime:
    """Model lifecycle and the complete H3 → bridge → LTX → decoder flow."""

    def __init__(
        self,
        root,
        entries,
        tcim,
        *,
        device_memory_budget_gib=23.5,
        device_ids=(0, 1),
        serial_video_decoder=False,
        print_device_memory=False,
        parallel_bridge=True,
        parallel_reference_video=True,
        host_buffer_pipeline=True,
        single_chip_memory_gib=48,
    ):
        if single_chip_memory_gib not in (24, 48):
            raise ValueError("single_chip_memory_gib must be 24 or 48")
        if single_chip_memory_gib == 24 and len(device_ids) != 1:
            raise ValueError("24G phase rotation requires exactly one device")
        # Share one tracker with all sessions, replicas and background loaders.
        self.perf = PerfTracker.create(enabled=True, time_unit="s")
        self.host_buffer_pipeline = host_buffer_pipeline
        self._buffer_thread = None
        self._buffer_error = None
        self._buffer_cancel = threading.Event()
        self._buffer_lock = threading.Lock()
        self._interactive_15s_ready = False
        self._resident_reload_thread = None
        self._resident_reload_runtime = None
        self._resident_reload_error = None
        self._resident_reload_cancel = threading.Event()
        self._resident_device_locks = {}
        self._resident_reload_deferred = False
        self.parallel_bridge = parallel_bridge
        self.parallel_reference_video = parallel_reference_video
        self.reference_video_replicas = []
        self.root = Path(root).resolve()
        # Metadata fixes the canvas and duration; entries map graphs to HMMs/devices.
        self.bundle_meta = read_host_metadata(self.root)
        if len(device_ids) == 1:
            self.bundle_meta["single_chip"] = True
            self.bundle_meta["single_chip_memory_gib"] = single_chip_memory_gib
            deployment_table_name(self.bundle_meta)
        elif len(device_ids) == 2:
            self.bundle_meta["dual_chip"] = True
            deployment_table_name(self.bundle_meta)
        validate_duration(self.bundle_meta)
        self.meta = self.bundle_meta
        self.single_chip_24g = is_single_chip_24g(self.bundle_meta)
        self._phase_24g = None
        self.device = torch.device("cpu")
        self.entries, self.tcim = entries, tcim
        self.sessions, self.managers = {}, {}
        self.resident_weight_managers = {}
        self.device_memory_budget_gib = device_memory_budget_gib
        self.memory_estimates = None
        if not math.isfinite(device_memory_budget_gib) or device_memory_budget_gib <= 0:
            raise ValueError("--device-memory-budget-gib must be finite and positive")
        self.lifecycle_phase = "generation"
        self.video_decoder_device_ids = tuple(
            entries.get(self.bundle_meta["video_decoder_graphs"][0], {}).get(
                "replica_devices", device_ids
            )
        )
        self.serial_video_decoder = serial_video_decoder or len(device_ids) == 1
        self.print_device_memory = print_device_memory
        self.model_buffers = {}
        self._feature_encoder = None
        self._text_tokenizer = None
        self._condition_tokenizer = None
        self._condition_processor = None
        self._text_embedding = None
        self._text_rope_inv_freq = None
        if (
            len(self.video_decoder_device_ids) not in (1, 2, 4)
            or len(set(self.video_decoder_device_ids))
            != len(self.video_decoder_device_ids)
            or any(type(d) is not int or d < 0 for d in self.video_decoder_device_ids)
        ):
            raise ValueError(
                "Video decoding requires one, two or four distinct non-negative device IDs"
            )
        self.decoder_replicas = []

    def _usage(self):
        usage = {}
        for name in self.sessions:
            physical = self.physical_name(name)
            for dev, value in zip(
                self.entries[physical]["devices"],
                self.memory_estimates[physical],
                strict=True,
            ):
                usage[dev] = usage.get(dev, 0) + value
        if getattr(self, "decoder_replicas", []):
            (cost,) = self.memory_estimates[self.physical_name("ltx_video_decode")]
            for device, _, _ in self.decoder_replicas:
                usage[device] = usage.get(device, 0) + cost
        if getattr(self, "reference_video_replicas", []):
            (cost,) = self.memory_estimates[
                self.physical_name(reference_video_component(self.meta))
            ]
            for device, _, _ in self.reference_video_replicas:
                usage[device] = usage.get(device, 0) + cost
        return usage

    @_perf_scope(lambda runtime, name: f"lifecycle.{runtime.lifecycle_phase}.release")
    @_perf_scope(lambda runtime, name: f"models.{runtime.physical_name(name)}.release")
    def _release_session(self, name):
        session = self.sessions.pop(name)
        physical = self.physical_name(name)
        session.release()
        groups = {self.entries[self.physical_name(n)]["devices"] for n in self.sessions}
        for devices in list(self.managers):
            if devices not in groups:
                del self.managers[devices]
                # 15s releases former residents before LTX. Drop the manager
                # too, so its shared weight/workspace arenas cannot linger.
                self.resident_weight_managers.pop(devices, None)
        gc.collect()
        logger.info(f"[HMM] Released {physical}")

    @_perf_scope("buffers.prefetch")
    def prepare_model_buffers(self, names=None, *, phase="preload"):
        """Map each source once; prefetch file pages without owning a bytes copy."""
        names = [
            name
            for name in (component_order(self.meta) if names is None else names)
            if deployment_spec(name, self.entries)["load_source"] == "buffer"
        ]
        if not names:
            return
        if not callable(getattr(self.tcim.runtime, "load_from_mem", None)):
            raise RuntimeError(
                "Deployment load_source=buffer requires tcim_lite.runtime.load_from_mem"
            )
        paths = list(
            dict.fromkeys(
                self.entries[self.physical_name(name)]["path"].resolve()
                for name in names
            )
        )
        total_bytes = sum(path.stat().st_size for path in paths)
        logger.info(
            f"[Host Buffers] {len(paths)} configured buffer files; "
            f"total={total_bytes / 2**30:.3f} GiB; "
            + (
                f"pipeline phase={phase}"
                if self.host_buffer_pipeline
                else "retained until runtime close"
            ),
        )
        for path in paths:
            if self._buffer_cancel.is_set():
                return
            if path in self.model_buffers:
                continue
            data = MappedModelBuffer(path)
            if not data.prefetch(self._buffer_cancel):
                data.close()
                return
            with self._buffer_lock:
                if self._buffer_cancel.is_set():
                    return
                self.model_buffers[path] = data
            logger.info(
                f"[Host Buffers] {path.name}: {len(data) / 2**30:.3f} GiB; "
                "prefetched; storage=mmap",
            )
            # Do not retain the previous file in a worker local while reading
            # another file, or after the cache entry is released by the host.
            del data

    def _start_buffer_prefetch(self, names, phase):
        self._wait_buffer_prefetch()
        self._buffer_cancel.clear()
        self._buffer_error = None

        def read():
            try:
                self.prepare_model_buffers(names, phase=phase)
            except Exception as exc:
                # Keep no traceback: its frames could retain large file bytes.
                self._buffer_error = f"{type(exc).__name__}: {exc}"

        logger.info(f"[Buffer Pipeline] prefetch {phase} started")
        self._buffer_thread = threading.Thread(target=read, name="sol-h3-buffer-reader")
        self._buffer_thread.start()

    @_perf_scope("buffers.wait")
    def _wait_buffer_prefetch(self):
        thread = self._buffer_thread
        if thread is not None:
            thread.join()
            self._buffer_thread = None
            logger.info(
                "[Buffer Pipeline] prefetch joined",
            )
        if self._buffer_error is not None:
            error, self._buffer_error = self._buffer_error, None
            raise RuntimeError(f"Host buffer prefetch failed: {error}")

    def _release_model_buffers(self, names):
        """Drop cache ownership; live multi-chip sessions retain borrowed mappings."""
        if not getattr(self, "host_buffer_pipeline", False):
            return
        paths = {self.entries[self.physical_name(n)]["path"].resolve() for n in names}
        freed = 0
        with self._buffer_lock:
            for path in paths:
                data = self.model_buffers.pop(path, None)
                if data is not None:
                    freed += len(data)
                    if isinstance(data, MappedModelBuffer):
                        data.discard_resident_pages()
                del data
            cached = sum(map(len, self.model_buffers.values()))
        logger.info(
            f"[Buffer Pipeline] released cache={freed/2**30:.3f} GiB; cached mappings={cached/2**30:.3f} GiB; "
            "live .hmms mappings retained; mapped file bytes are not RSS",
        )

    def _model_bytes(self, name):
        if deployment_spec(name, self.entries)["load_source"] != "buffer":
            return None
        path = self.entries[self.physical_name(name)]["path"].resolve()
        if path not in self.model_buffers:
            raise RuntimeError(f"Host model bytes not prepared: {path}")
        return self.model_buffers[path]

    @_perf_scope(lambda runtime, name: f"lifecycle.{runtime.lifecycle_phase}.load")
    @_perf_scope(lambda runtime, name: f"models.{runtime.physical_name(name)}.load")
    def _load_session(self, name):
        physical = self.physical_name(name)
        entry = self.entries[physical]
        devices = entry["devices"]
        # Managers own device arenas; reuse them only for identical device groups.
        if devices not in self.managers:
            self.managers[devices] = self.tcim.runtime.DevManager(
                list(devices), "Xh2HalBackend"
            )
        weight_manager = None
        if deployment_spec(name, self.entries)["group"] == "resident":
            # Exact device groups only: the runtime cannot share a multi-chip
            # weight manager with a single-chip model on an overlapping chip.
            if devices not in self.resident_weight_managers:
                self.resident_weight_managers[devices] = (
                    self.tcim.runtime.WeightManager(self.managers[devices])
                )
            weight_manager = self.resident_weight_managers[devices]
            logger.info(f"[Weight Manager] {name}: resident shared group={devices}")
        self.sessions[name] = HmmSession(
            self.tcim,
            self.managers[devices],
            entry,
            self.meta["graphs"][name],
            model_bytes=self._model_bytes(name),
            weight_manager=weight_manager,
            perf=self.perf,
            perf_path=f"sol_h3.models.{physical}",
        )
        if self.host_buffer_pipeline and name in ("h3_denoiser", "ltx_denoiser"):
            self.sessions[name].enable_async_polling(self.tcim.runtime)
            self.sessions[name].poll_before_collect = True
        logger.info(
            f"[HMM] {physical} loaded phase={self.lifecycle_phase} "
            f"source={'buffer' if self._model_bytes(name) is not None else 'file'}",
        )

    @contextmanager
    def _decoder_device_guard(self, name):
        """Serialize reload and decoder SDK work only on overlapping chips."""
        locks = getattr(self, "_resident_device_locks", {})
        if not locks:
            yield
            return
        with ExitStack() as stack:
            for device in sorted(self.entries[self.physical_name(name)]["devices"]):
                if device in locks:
                    stack.enter_context(locks[device])
            yield

    def _start_resident_reload(self, *, during_decode=True):
        """Prepare next-request residents privately; publish only after decoding."""
        self._wait_buffer_prefetch()
        if self._resident_reload_thread is not None:
            raise RuntimeError("Resident reload is already running")
        if during_decode:
            usage = dict(self.residency_plan["initial_usage"])
            decoder_peak = {}
            for name in self.meta["video_decoder_graphs"]:
                physical = self.physical_name(name)
                for device, cost in zip(
                    self.entries[physical]["devices"],
                    self.memory_estimates[physical],
                    strict=True,
                ):
                    decoder_peak[device] = max(decoder_peak.get(device, 0), cost)
            if any(
                usage.get(d, 0) + cost > self.device_memory_budget_gib * 2**30
                for d, cost in decoder_peak.items()
            ):
                self._resident_reload_deferred = True
                logger.info(
                    "[15s Pipeline] Resident + decoder budget exceeded; "
                    "prepare residents after decoder release",
                )
                return
        self._resident_reload_deferred = False
        self._resident_reload_cancel.clear()
        self._resident_reload_error = None
        # The worker owns its dictionaries and arenas. It never mutates live
        # decoder sessions or caches.
        staged = copy(self)
        staged.sessions, staged.managers, staged.resident_weight_managers = {}, {}, {}
        for name in self.residency_plan["resident"]:
            if name in self.sessions:
                devices = self.entries[self.physical_name(name)]["devices"]
                staged.managers[devices] = self.managers[devices]
                staged.resident_weight_managers[devices] = (
                    self.resident_weight_managers[devices]
                )
        resident_paths = {
            self.entries[self.physical_name(n)]["path"].resolve()
            for n in self.residency_plan["resident"]
        }
        # Do not pin decoder gear bytes after their final load, or capture
        # next A bytes that are owned exclusively by the main runtime.
        staged.model_buffers = {
            p: data for p, data in self.model_buffers.items() if p in resident_paths
        }
        staged.lifecycle_phase = "generation"
        staged.print_device_memory = False
        self._resident_reload_runtime = staged
        self._resident_device_locks = {
            d: threading.RLock() for d in self.video_decoder_device_ids
        }
        # Both runtimes must use the same lock objects, including custom maps.
        staged._resident_device_locks = self._resident_device_locks
        selected = [n for n in self.residency_plan["preload"] if n not in self.sessions]

        def reload():
            with self.perf.scope("sol_h3.next_resident.reload"):
                try:
                    with torch.inference_mode():
                        for chips in (1, 2, 4):
                            batch = [
                                n
                                for n in selected
                                if len(self.entries[self.physical_name(n)]["devices"])
                                == chips
                            ]
                            for name in batch:
                                if self._resident_reload_cancel.is_set():
                                    return
                                with staged._decoder_device_guard(name):
                                    staged._load_session(name)
                            if chips > 1:
                                for name in batch:
                                    if self._resident_reload_cancel.is_set():
                                        return
                                    with staged._decoder_device_guard(name):
                                        staged.warmup_resident_models([name])
                except Exception as exc:
                    self._resident_reload_error = f"{type(exc).__name__}: {exc}"

        logger.info("[15s Pipeline] Preparing next-request residents")
        self._resident_reload_thread = threading.Thread(
            target=reload, name="sol-h3-resident-loader"
        )
        self._resident_reload_thread.start()

    def _discard_resident_reload(self):
        """Join before releasing any worker-owned model, manager or source bytes."""
        cancel = getattr(self, "_resident_reload_cancel", None)
        if cancel is not None:
            cancel.set()
        thread = getattr(self, "_resident_reload_thread", None)
        if thread is not None:
            thread.join()
        self._resident_reload_thread = None
        staged = getattr(self, "_resident_reload_runtime", None)
        if staged is not None:
            try:
                for name in list(staged.sessions):
                    staged._release_session(name)
            finally:
                staged.model_buffers.clear()
                staged.managers.clear()
                staged.resident_weight_managers.clear()
                self._resident_reload_runtime = None
        self._resident_reload_error = None
        self._resident_reload_deferred = False
        self._resident_device_locks = {}

    @_perf_scope("next_resident.wait")
    def _finish_resident_reload(self):
        if self._resident_reload_deferred:
            self._start_resident_reload(during_decode=False)
        thread = self._resident_reload_thread
        if thread is not None:
            thread.join()
        self._resident_reload_thread = None
        if self._resident_reload_error is not None:
            error = self._resident_reload_error
            self._discard_resident_reload()
            raise RuntimeError(f"Resident reload failed: {error}")
        staged = self._resident_reload_runtime
        if staged is None:
            raise RuntimeError("Next-request residents were not prepared")
        expected = set(self.residency_plan["resident"]) - self.sessions.keys()
        if set(staged.sessions) != expected:
            self._discard_resident_reload()
            raise RuntimeError("Next-request resident loading was incomplete")
        if self.sessions.keys() & staged.sessions.keys() or any(
            key in self.managers and self.managers[key] is not value
            for key, value in staged.managers.items()
        ):
            raise RuntimeError("Release decoder sessions before adopting residents")
        self.sessions.update(staged.sessions)
        self.managers.update(staged.managers)
        self.resident_weight_managers.update(staged.resident_weight_managers)
        staged.sessions.clear()
        staged.model_buffers.clear()
        self._resident_reload_runtime = None
        self._resident_device_locks = {}
        self._release_model_buffers(self.residency_plan["resident"])
        self._interactive_15s_ready = True
        logger.info("[15s Pipeline] Next-request residents and A buffers ready")

    def preload(self):
        """Load resident chip-count batches by memory; warm multi-chip batches."""
        self.lifecycle_phase = "preload"
        try:
            self.memory_estimates = model_memory_estimates(self.entries)
            # Keep common models resident and rotate A (H3), B (LTX) and C (decode).
            # The selected profile may split conditioning and bridge into more phases.
            self.residency_plan = plan_rotation(
                self.meta,
                self.bundle_meta,
                self.entries,
                self.memory_estimates,
                self.device_memory_budget_gib,
                self.video_decoder_device_ids,
                serial_video_decoder=self.serial_video_decoder,
                parallel_reference_video=self.parallel_reference_video,
            )
            if getattr(self, "single_chip_24g", False):
                self.prepare_host_resources()
                self.prepare_condition_encoder()
                self._buffer_cancel.clear()
                if not self.host_buffer_pipeline:
                    self.prepare_model_buffers()
                self._enter_24g_phase("condition")
                self.switch_complete = False
                return
            selected = self.residency_plan["preload"]
            self.prepare_host_resources()
            self.prepare_condition_encoder()
            self._buffer_cancel.clear()
            if self.host_buffer_pipeline:
                self.prepare_model_buffers([*selected, *self.residency_plan["group_a"]])
            else:
                self.prepare_model_buffers()
            usage = self.residency_plan["initial_usage"]
            logger.info(
                f"[Preload] {len(selected)} resident models; deferred="
                f"{len(self.entries[self.physical_name('ltx_denoiser')]['devices'])}-chip LTX and video decoders; "
                f"estimated_GiB={ {d: round(v / 2**30, 3) for d, v in usage.items()} }",
            )
            logger.info(
                f"[Preload] Resident={self.residency_plan['resident']}; "
                f"group A={self.residency_plan['group_a']}; "
                f"group B={self.residency_plan['group_b']}; "
                "group C=video decoders",
            )
            logger.info(
                "[Preload] Residents only; no LTX priming; resident/A/B "
                "loads follow per-chip memory priority (order breaks ties)",
            )
            if self.residency_plan["parallel_reference_video"]:
                logger.info(
                    "[Preload] Ref2VA: Qwen/conditioning -> release Qwen + reference VAE "
                    "instances -> load H3 denoiser; reference replicas load on first video",
                )
            elif self.meta.get("dual_chip"):
                logger.info(
                    "[Preload] Dual-chip: conditioning -> release Qwen/condition models -> H3",
                )
            for chips in (1, 2, 4):
                batch = [
                    name
                    for name in selected
                    if len(self.entries[self.physical_name(name)]["devices"]) == chips
                ]
                for name in batch:
                    self._load_session(name)
                if chips > 1 and batch:
                    self.warmup_resident_models(batch)
            print_device_memory(
                self.video_decoder_device_ids,
                checkpoint="resident preload/warmup complete; weight managers=shared",
            )
            self.switch_complete = False
            self._release_model_buffers(selected)
        finally:
            self.lifecycle_phase = "generation"

    def _enter_24g_phase(self, phase):
        """Finish one phase, release its arenas, then load the next on one chip."""
        names = self.residency_plan["phases"][phase]
        if self._phase_24g == phase and set(self.sessions) == set(names):
            return
        self._wait_buffer_prefetch()
        removed = [n for n in self.sessions if n not in names]
        for name in removed:
            self._release_session(name)
        self._release_model_buffers(removed)
        # _release_session removes the last DevManager/WeightManager reference
        # when no model uses its device group. A/B/C never share live arenas.
        gc.collect()
        self.prepare_model_buffers(names, phase=f"24g:{phase}")
        for name in names:
            if name not in self.sessions:
                self._load_session(name)
        self._release_model_buffers(names)
        self._phase_24g = phase
        logger.info(
            f"[24G Phase] {phase}: models={list(self.sessions)}; "
            f"planned_GiB={ {d: round(v / 2**30, 3) for d, v in self._usage().items()} }",
        )
        if self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids, checkpoint=f"24G phase {phase}"
            )
        if self.host_buffer_pipeline:
            if phase == "condition":
                # Ref2VA: only read t17 while Qwen is live. Start H3
                # prefetch after entering reference (Qwen has been released).
                # Keyframe/T2VA requests have no reference phase.
                next_names = (
                    self.residency_plan["phases"]["reference"]
                    or self.residency_plan["phases"]["draft"]
                )
            elif phase == "reference":
                next_names = self.residency_plan["phases"]["draft"]
            elif phase == "draft":
                next_names = [
                    n
                    for p in ("bridge", "image", "refiner", "decoder")
                    for n in self.residency_plan["phases"][p]
                ]
            else:
                next_names = []
            # Exclude live models whose source bytes have just been released.
            next_names = [
                n for n in dict.fromkeys(next_names) if n not in self.sessions
            ]
            if next_names:
                self._start_buffer_prefetch(next_names, f"24g:after_{phase}")

    def _resident_warmup_inputs(self, name, session, generator):
        """Random model data, but ABI-valid indices, rotary values and masks."""
        graph = self.meta["graphs"][name]
        if name in self.meta.get("feature_graphs", ()):
            values = {
                key: torch.from_numpy(np.zeros(shape, dtype=dtype))
                for key, (shape, dtype) in session.specs.items()
                if key not in session.cache_names
            }
            values["hidden"] = (
                torch.randn(values["hidden"].shape, generator=generator) * 0.01
            )
            values["cos"].fill_(1)
            values["valid_length"].fill_(1)
            return values
        if name.startswith("h3_denoiser"):
            gear = validate_duration(self.meta)
            layout = self.meta["h3_role_layout"]
            draft = RolePartitionedDraft.from_text(
                seed=0,
                size=self.meta["draft_size"],
                text_length=1,
                video_frames=gear.h3_video_frames,
                audio_frames=gear.h3_audio_frames,
                capacities=self.meta["capacity_plan"],
                rope_config=self.meta["h3_rope_config"],
                role_capacities=layout["role_capacities"],
                attention_heads=layout["attention_heads"],
                attention_block_size=layout["attention_block_size"],
            )
            text = torch.zeros(session.specs["text_features"][0], dtype=torch.float32)
            return dict(zip(graph["input_names"], draft.inputs(text), strict=True))
        if name.startswith("h3_upscale_t") and graph["input_names"] == ["latent"]:
            shape, _ = session.specs["latent"]
            return {"latent": torch.randn(shape, generator=generator) * 0.01}
        if name.startswith("h3_visual_"):
            shape, _ = session.specs["patches"]
            capacity = shape[1]
            if capacity <= 0 or capacity % 4:
                raise ValueError(
                    f"{name}: warmup patch capacity must be a positive multiple of four"
                )
            config = self.json_resource("qwen_vision_config")
            # A full valid even grid; prefer a near-square layout.
            height = max(2, math.isqrt(capacity) // 2 * 2)
            while capacity % height or (capacity // height) % 2:
                height -= 2
            geometry = geometry_inputs(
                (height, capacity // height),
                capacity,
                math.isqrt(config["num_position_embeddings"]),
                config["hidden_size"] // config["num_heads"],
                device="cpu",
                dtype=torch.float16,
            )
            values = (torch.randn(shape, generator=generator) * 0.01, *geometry)
            return dict(zip(graph["input_names"], values, strict=True))
        raise ValueError(
            f"{name}: no safe resident multi-chip warmup input builder; "
            "define valid controls before enabling resident warmup for this graph"
        )

    @_perf_scope("warmup")
    def warmup_resident_models(self, names=None):
        """Warm only multi-chip residents, once per loaded session."""
        generator = torch.Generator(device="cpu").manual_seed(0)
        warmed = False
        for name in (list(self.sessions) if names is None else names):
            session = self.sessions[name]
            entry = self.entries[self.physical_name(name)]
            if (
                deployment_spec(name, self.entries)["group"] != "resident"
                or len(entry["devices"]) == 1
                or getattr(session, "_resident_warmup_complete", False)
            ):
                continue
            logger.info(
                f"[Warmup] {name} devices={entry['devices']} started (random data)",
            )
            inference_path = session.perf_path
            session.perf_path = f"sol_h3.warmup.models.{self.physical_name(name)}"
            try:
                values = self._resident_warmup_inputs(name, session, generator)
                if name in self.meta.get("feature_graphs", ()):
                    session.reset_caches()
                    outputs = session.run(values, persistent=True)
                    session.reset_caches()
                else:
                    outputs = session.run(values)
                require_finite(outputs, name=f"{name} resident warmup")
                session._resident_warmup_complete = True
                warmed = True
                del values, outputs
            finally:
                session.perf_path = inference_path
            logger.info(
                f"[Warmup] {name} completed "
                + (
                    "(included in preload, excluded from video generation)"
                    if getattr(self, "lifecycle_phase", "preload") == "preload"
                    else "(included in video generation)"
                ),
            )
        if warmed and self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids,
                checkpoint="after resident multi-chip warmup, before video generation",
            )

    def physical_name(self, name):
        path = self.meta["graphs"][name]["path"]
        return next(
            k for k, v in self.bundle_meta["graphs"].items() if v["path"] == path
        )

    def select_mode(self, *, image=None, last_image=None, references=None):
        self.close()
        mode = infer_mode(image=image, last_image=last_image, references=references)
        selected_graphs(self.bundle_meta, mode)
        # Logical H3 graph names resolve to the base or reference weight branch.
        self.meta = mode_metadata(self.bundle_meta, mode)
        self.meta["visual_graphs"] = [
            gear for gear in self.meta["visual_graphs"] if mode != "t2va"
        ]
        logger.info(f"[Mode] {mode}; PyTorch host=cpu; model execution=HOUMO XH2")
        return mode

    def session(self, name):
        # Residency changes occur only at the explicit phase switches.
        if name not in self.sessions:
            raise RuntimeError(f"{name} is not resident in the current A/B/C phase")
        return self.sessions[name]

    def invoke(self, name, *values):
        session = self.session(name)
        names = self.meta["graphs"][name]["input_names"]
        if len(names) != len(values):
            raise ValueError(f"{name}: expected {len(names)} inputs, got {len(values)}")
        if name in ("h3_denoiser", "ltx_denoiser"):
            step = int(values[names.index("step")].item())
            logger.info(f"[HMM] {name} step={step} started")
        outputs = session.run(dict(zip(names, values, strict=True)))
        logger.info(f"[HMM] {name} completed")
        return outputs

    def release_video_decoders(self):
        """Finish group C without disturbing any common resident models."""
        for device, session, manager in getattr(self, "decoder_replicas", []):
            physical = self.physical_name("ltx_video_decode")
            with (
                self.perf.scope(f"sol_h3.models.{physical}.release"),
                self.perf.scope(f"sol_h3.lifecycle.{self.lifecycle_phase}.release"),
            ):
                session.release()
                logger.info(
                    f"[HMM] Released ltx_video_decode@{device}",
                )
        self.decoder_replicas = []
        for name in list(self.sessions):
            if name.startswith("ltx_video_decode"):
                self._release_session(name)
        gc.collect()

    def close(self):
        self._interactive_15s_ready = False
        self._discard_resident_reload()
        if getattr(self, "_buffer_thread", None) is not None:
            self._buffer_cancel.set()
            self._buffer_thread.join()
            self._buffer_thread = None
        self._buffer_error = None
        self.release_reference_video_replicas()
        self.release_video_decoders()
        self._text_tokenizer = None
        self._condition_tokenizer = None
        self._condition_processor = None
        self._text_rope_inv_freq = None
        if self._text_embedding is not None:
            mapping = getattr(self._text_embedding, "_mmap", None)
            if mapping is not None:
                mapping.close()
            self._text_embedding = None
        if self._feature_encoder is not None:
            self._feature_encoder.model.language_model.embed_tokens.close()
            self._feature_encoder = None
        if not self.sessions and not self.managers:
            self.resident_weight_managers.clear()
            self.model_buffers.clear()
            return
        for name in list(self.sessions):
            self._release_session(name)
        # Destroy sessions/options before the last shared weight-manager refs.
        self.resident_weight_managers.clear()
        self.managers.clear()
        self.model_buffers.clear()
        gc.collect()

    def feature_prefill(self, hidden, cos, sin, additions):
        """Keep caches on NPU between chunks; return every valid feature row."""
        if not 0 < hidden.shape[1] <= self.meta["text_capacity"]:
            raise ValueError("Qwen presentation exceeds the exported capacity")
        cursor = 0
        for name in self.meta["feature_graphs"]:
            start_layer, end_layer = self.meta["graphs"][name]["text_layers"]
            if start_layer != cursor or end_layer <= start_layer:
                raise ValueError("Non-contiguous text layer groups")
            cursor = end_layer
            session = self.session(name)
            chunk_length = self.meta["text_prefill_chunk_length"]
            expected_caches = {
                f"{kind}_cache_{i}"
                for kind in ("key", "value")
                for i in range(end_layer - start_layer)
            }
            if session.cache_names != expected_caches or any(
                session.specs[n][0] != tuple(self.meta["text_cache_shape"])
                for n in expected_caches
            ):
                raise ValueError("Language HMM cache ABI differs from metadata")
            with measure_host(self, "text.kv_cache_zero_and_upload"):
                session.reset_caches()
            results = []
            # Upload KV caches once, then reuse their device storage across chunks.
            # Only valid rows are returned; padded rows never become text features.
            for start in range(0, hidden.shape[1], chunk_length):
                length = min(chunk_length, hidden.shape[1] - start)

                def chunk(value):
                    return F.pad(
                        value[:, start : start + length],
                        (0, 0, 0, chunk_length - length),
                    )

                inputs = dict(
                    hidden=chunk(hidden),
                    cos=chunk(cos),
                    sin=chunk(sin),
                    valid_length=torch.tensor([length], dtype=torch.int32),
                    past_length=torch.tensor([start], dtype=torch.int32),
                    **{
                        f"deepstack_{i}": chunk(value)
                        for i, value in enumerate(additions)
                    },
                )
                result = session.run(inputs, persistent=True)[0]
                if result.shape != (1, chunk_length, hidden.shape[-1]):
                    raise ValueError("Language HMM must return all chunk features")
                results.append(result[:, :length])
                logger.info(
                    f"[HMM] {name} chunk start={start} valid_length={length}",
                )
            hidden = torch.cat(results, dim=1)
        if cursor != self.meta["text_layers"]:
            raise ValueError("Feature groups do not cover text_layers")
        return hidden

    def ltx_image_encode(self, *, image=None, last_image=None):
        policy = self.meta["ltx_reference_conditioning"]
        if not policy["enabled"]:
            return []
        latents = []
        for value, index in (
            (image, 0),
            (last_image, self.meta["refiner_frames"] - 1),
        ):
            if value is not None:
                pixels = prepare_keyframe_pixels(
                    value, size=self.meta["refiner_size"], crf=policy["image_crf"]
                )
                latents.append((index, self.invoke("ltx_image_encode", pixels)[0]))
        return latents

    def refine(
        self,
        video,
        audio,
        seed,
        *,
        image=None,
        last_image=None,
        ltx_audio_mode=None,
        ltx_guide_policy=None,
        keyframe_latents=None,
    ):
        selected_guide, selected_audio_mode = _resolve_refiner_options(
            self.meta, ltx_guide_policy, ltx_audio_mode
        )
        if selected_guide == "midguide" and (
            image is not None or last_image is not None
        ):
            raise ValueError("Ref2VA midguide does not accept first/last keyframes")
        freeze_audio = selected_audio_mode == "frozen"
        audio_mode_input = ()
        # The graph control and host solver must use the same audio-update policy.
        if "ltx_audio_policy" in self.meta:
            audio_mode_input = (
                torch.tensor(
                    [self.meta["ltx_audio_policy"]["modes"][selected_audio_mode]],
                    dtype=torch.int32,
                ),
            )
        with measure_host(self, "refiner.prepare_image_rope_noise"):
            keyframes = (
                ()
                if selected_guide == "midguide"
                else (
                    keyframe_latents
                    if keyframe_latents is not None
                    else self.ltx_image_encode(image=image, last_image=last_image)
                )
            )
            if getattr(self, "single_chip_24g", False):
                # First/last image encoding must finish before the 23-GiB LTX loads.
                self._enter_24g_phase("refiner")
            with self.numpy_resource("ltx_rope") as data:
                rope = tuple(torch.from_numpy(data[f"rope_{i}"]) for i in range(8))
            state = prepare_static_keyframe_state(
                video,
                audio,
                keyframe_latents=keyframes,
                seed=seed,
                size=self.meta["refiner_size"],
                refiner_frames=self.meta["refiner_frames"],
                device="cpu",
                freeze_audio=freeze_audio,
            )
            policy = self.meta["ltx_reference_conditioning"]
            original = {}
            if selected_guide == "midguide":
                # Save the guide RoPE suffix so the last step can disable it cleanly.
                target = policy["target_tokens"]
                if any(
                    rope[i].ndim != 4 or rope[i].shape[2] != policy["video_tokens"]
                    for i in (0, 1, 4, 5)
                ):
                    raise ValueError(
                        "LTX input RoPE does not match the static target/guide token layout"
                    )
                original = {i: rope[i][:, :, target:].clone() for i in (0, 1, 4, 5)}
        for step, (sigma, next_sigma) in enumerate(
            zip(REFINER_SIGMAS[:-1], REFINER_SIGMAS[1:], strict=True)
        ):
            with self.perf.scope("sol_h3.refiner.step"):
                if selected_guide == "midguide":
                    apply_ltx_midguide(
                        state, rope, policy, step, original, self.meta["refiner_frames"]
                    )
                v, a = self.invoke(
                    "ltx_denoiser",
                    state.video,
                    state.audio,
                    torch.tensor([step], dtype=torch.int32),
                    *rope,
                    state.first_role,
                    state.video_valid_length,
                    *audio_mode_input,
                )
                state = static_keyframe_step(state, v, a, sigma, next_sigma)
        return clear_static_keyframe_state(state)

    @_perf_scope("request")
    def generate(
        self,
        prompt,
        *,
        seed=42,
        output_path="sol_h3_hmm.mp4",
        image=None,
        last_image=None,
        references=None,
        keep_resident=False,
        ltx_audio_mode=None,
        ltx_guide_policy=None,
    ):
        with self.perf.scope("sol_h3.request.setup"):
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or type(seed) is not int
                or not 0 <= seed < 2**63
            ):
                raise ValueError(
                    "Expected nonempty prompt and non-negative 63-bit seed"
                )
            if getattr(self, "single_chip_24g", False):
                # All device models are released per request; the REPL still works.
                keep_resident = False
            temporal = getattr(self, "bundle_meta", self.meta)["refiner_frames"] == 361
            interactive_15s = keep_resident and temporal and self.host_buffer_pipeline
            # Reuse is allowed only at a completed request boundary in the same mode.
            reuse = keep_resident and (
                getattr(self, "_interactive_15s_ready", False)
                if interactive_15s
                else bool(self.sessions)
            )
            if temporal and not interactive_15s:
                if keep_resident:
                    logger.info(
                        "[Resident] 15s releases bridge/conditioning models before LTX; reload on next request",
                    )
                keep_resident, reuse = False, False
            if reuse:
                mode = infer_mode(
                    image=image, last_image=last_image, references=references
                )
                if mode != self.meta["mode"]:
                    raise ValueError(
                        "Resident generation cannot change input mode; restart the process"
                    )
                if set(self.sessions) != set(self.residency_plan["resident"]):
                    raise RuntimeError("Unexpected residents at request boundary")
            else:
                self.select_mode(
                    image=image, last_image=last_image, references=references
                )
            self._interactive_15s_ready = False
            selected_guide, selected_audio_mode = _resolve_refiner_options(
                self.meta, ltx_guide_policy, ltx_audio_mode
            )
            logger.info(
                f"[LTX Audio] mode={selected_audio_mode}, frozen={selected_audio_mode == 'frozen'}; "
                "final soundtrack=H3 PCM",
            )
            logger.info(f"[LTX Guide] policy={selected_guide}")
            if image is not None or last_image is not None:
                logger.info(
                    "[Keyframes] Allow bilinear enlargement before shared center-crop",
                )
        # Keep startup/warmup separate from the generation wall-time measurement.
        with self.perf.scope("sol_h3.preload"):
            if not reuse:
                self.preload()

        def stage(name, action, *args, **kwargs):
            logger.info(f"[Stage] {name} started")
            with self.perf.scope(f"sol_h3.generation.{name}"):
                result = action(*args, **kwargs)
            logger.info(f"[Stage] {name} completed")
            return result

        def load_group_a():
            if getattr(self, "single_chip_24g", False):
                return  # Conditioning was loaded during preload; H3 is deferred.
            for name in self.residency_plan["group_a"]:
                if (
                    self.residency_plan["parallel_reference_video"]
                    or self.meta.get("dual_chip")
                ) and name in (
                    "h3_denoiser",
                    reference_video_component(self.meta),
                ):
                    continue
                self._load_session(name)

        with self.perf.scope("sol_h3.generation"):
            with self.perf.scope("sol_h3.generation.before_h3_dit"):
                stage("group_a_load", load_group_a)
                self.switch_complete = False

                # Use one center-cropped keyframe canvas for both H3 and LTX.
                if image is not None or last_image is not None:
                    image, last_image = stage(
                        "keyframe_geometry",
                        lambda: (
                            align_keyframe_geometry(
                                image, size=self.meta["refiner_size"]
                            ),
                            align_keyframe_geometry(
                                last_image, size=self.meta["refiner_size"]
                            ),
                        ),
                    )
                    logger.info(
                        f"[Keyframes] Shared H3/LTX center-crop canvas "
                        f"{self.meta['refiner_size'][1]}x{self.meta['refiner_size'][0]}; "
                        "source images unchanged",
                    )
                request = None
                # T2VA needs text only; conditioned modes also encode media and layout.
                if self.meta["mode"] == "t2va":
                    text, length = stage("text", self.text, prompt)
                else:
                    text, length, request = stage(
                        "condition",
                        self.condition,
                        prompt,
                        image=image,
                        last_image=last_image,
                        references=references,
                    )
                if getattr(self, "single_chip_24g", False):
                    stage("draft_model_switch", self._enter_24g_phase, "draft")
                if self.residency_plan["parallel_reference_video"] or self.meta.get(
                    "dual_chip"
                ):
                    # Conditioning and draft never overlap: keep four VAE copies
                    # away from the large four-chip H3 denoiser's allocations.
                    self.release_reference_video_replicas()
                    for name in self.residency_plan["group_a"]:
                        if name != "h3_denoiser" and name in self.sessions:
                            self._release_session(name)
                    stage("h3_denoiser_load", self._load_session, "h3_denoiser")
                if self.host_buffer_pipeline and not getattr(
                    self, "single_chip_24g", False
                ):
                    self._release_model_buffers(self.residency_plan["group_a"])
                    self._start_buffer_prefetch(
                        [
                            *self.residency_plan.get("bridge", []),
                            *self.residency_plan["group_b"],
                            *self.meta["video_decoder_graphs"],
                        ],
                        "generation:B/C",
                    )
            # Four H3 solver updates produce the low-resolution video/audio draft.
            video, audio = stage(
                "draft", self.draft, text, length, seed, request=request
            )
            # Conditioning state can retain decoded reference media and Qwen features.
            # Draft has consumed it; downstream stages only need the generated latents.
            del text, request
            # Transfer the draft to LTX latents; retain H3 PCM as the final soundtrack.
            # Overlap audio and video branches only when device placement permits it.
            with self.perf.scope("sol_h3.generation.bridge_total"):
                if getattr(self, "single_chip_24g", False):
                    stage("bridge_model_switch", self._enter_24g_phase, "bridge")
                if is_dual_chip_15s(self.meta):
                    stage("bridge_model_switch", self.switch_to_bridge)
                bridge_plan = self.bridge_overlap_plan()
                if bridge_plan["enabled"]:
                    video, pcm, audio = stage(
                        "bridge_parallel", self.parallel_bridge_stages, video, audio
                    )
                else:
                    if self.parallel_bridge:
                        logger.info(
                            f"[Bridge Parallel] using serial: {bridge_plan['reason']}",
                        )
                    pcm = stage("audio_decode", self.audio_decode, audio)
                    video = stage("bridge", self.bridge, video)
                    audio = stage("audio_encode", self.audio_encode, pcm)
            if self.host_buffer_pipeline:
                stage("buffer_wait_bc", self._wait_buffer_prefetch)
            refiner_keyframes = None
            if is_dual_chip_15s(self.meta) and self.meta["mode"] in KEYFRAME_MODES:
                # Encode endpoint images before the large LTX model occupies the chips.
                refiner_keyframes = stage(
                    "ltx_image_condition",
                    self.ltx_image_encode,
                    image=image,
                    last_image=last_image,
                )
            stage("model_switch", self.switch_to_refiner)
            if self.host_buffer_pipeline and not getattr(
                self, "single_chip_24g", False
            ):
                self._release_model_buffers(self.residency_plan["group_b"])
                if keep_resident:
                    self._start_buffer_prefetch(
                        (
                            [
                                *self.residency_plan["resident"],
                                *self.residency_plan["group_a"],
                            ]
                            if interactive_15s
                            else self.residency_plan["group_a"]
                        ),
                        "generation:next_A",
                    )
            # Three LTX updates refine video; joint audio still affects conditioning.
            video = stage(
                "refiner",
                self.refine,
                video,
                audio,
                seed,
                image=image,
                last_image=last_image,
                ltx_audio_mode=selected_audio_mode,
                ltx_guide_policy=selected_guide,
                keyframe_latents=refiner_keyframes,
            )
            del audio
            stage("decoder_model_switch", self.switch_to_video_decoder)
            if interactive_15s:
                stage("next_resident_start", self._start_resident_reload)
            if self.meta["refiner_frames"] == 121:
                self._release_model_buffers(self.meta["video_decoder_graphs"])
            # Decode tiled latents, blend on the host, then mux frames with H3 PCM.
            pixels = stage("video_decode", self.video_decode, video)
            del video
            if self.meta["refiner_frames"] != 121:
                pcm = audio_for_video(pcm, frames=len(pixels), fps=self.meta["fps"])
            output = Path(output_path).expanduser().resolve()
            stage("mux", write_video, output, pixels, pcm)
            del pixels
            stage("decoder_release", self.release_video_decoders)
            if interactive_15s:
                stage("next_resident_wait", self._finish_resident_reload)
            if self.host_buffer_pipeline and keep_resident:
                stage("buffer_wait_next_a", self._wait_buffer_prefetch)
        # Interactive requests retain common models; main() owns exit cleanup.
        if not keep_resident:
            self.lifecycle_phase = "cleanup"
            try:
                with self.perf.scope("sol_h3.request.cleanup"):
                    self.close()
            finally:
                self.lifecycle_phase = "generation"
        return dict(output_path=str(output))

    def json_resource(self, name):
        return json.loads(
            artifact_path(self.root, self.meta["resources"][name]).read_text()
        )

    def numpy_resource(self, name):
        return np.load(
            artifact_path(self.root, self.meta["resources"][name]), allow_pickle=False
        )

    @_perf_scope("host.initialize")
    def prepare_host_resources(self):
        """Request-independent imports/resources, outside generation timing."""
        from importlib import import_module

        for module in (
            "diffusers.modular_pipelines.minimax_h3.before_denoise",
            "diffusers.models.transformers.transformer_minimax_h3",
            "diffusers.schedulers.scheduling_minimax_h3",
        ):
            import_module(module)
        if self.meta["mode"] == "t2va" and self._text_tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.root / "tokenizer", local_files_only=True
            )
            embedding = np.load(
                artifact_path(self.root, self.meta["resources"]["text_embedding"]),
                mmap_mode="r",
                allow_pickle=False,
            )
            try:
                inv_freq = torch.from_numpy(self.numpy_resource("text_rope_inv_freq"))
            except BaseException:
                mapping = getattr(embedding, "_mmap", None)
                if mapping is not None:
                    mapping.close()
                raise
            self._text_tokenizer = tokenizer
            self._text_embedding = embedding
            self._text_rope_inv_freq = inv_freq
        elif self.meta["mode"] != "t2va" and self._condition_tokenizer is None:
            from transformers import AutoProcessor, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.root / "tokenizer", local_files_only=True
            )
            processor = AutoProcessor.from_pretrained(
                self.root / "processor", local_files_only=True
            )
            # Publish the pair only after both have initialized successfully.
            self._condition_tokenizer = tokenizer
            self._condition_processor = processor
            logger.info(
                f"[Host Setup] {self.meta['mode']} tokenizer/processor cached",
            )
        logger.info(
            f"[Host Setup] {self.meta['mode']} dependencies/resources ready",
        )

    def text(self, prompt):
        if self._text_tokenizer is None or self._text_embedding is None:
            raise RuntimeError("T2VA host resources must be prepared during preload")
        with measure_host(self, "text.embedding_and_rope_prepare"):
            capacity = self.meta["text_capacity"]
            maximum = self.meta.get("prompt_max_tokens", capacity)
            ids = tokenize_prompt(prompt, self._text_tokenizer, maximum)
            embedding = self._text_embedding
            hidden = torch.zeros(1, capacity, embedding.shape[1])
            hidden[:, : len(ids)] = torch.from_numpy(
                np.array(embedding[ids], copy=True)
            ).float()
            inv = self._text_rope_inv_freq
            positions = torch.ones(capacity)
            positions[: len(ids)] = torch.arange(len(ids))
            phase = positions[:, None] * inv[None]
            phase = torch.cat((phase, phase), -1)[None]
            cos, sin = phase.cos(), phase.sin()
        hidden, cos, sin = (
            hidden[:, : len(ids)],
            cos[:, : len(ids)],
            sin[:, : len(ids)],
        )
        additions = [torch.zeros_like(hidden) for _ in range(3)]
        hidden = self.feature_prefill(hidden, cos, sin, additions)
        hidden = torch.nn.functional.pad(hidden, (0, 0, 0, capacity - len(ids)))
        result = self.refine_text(hidden, len(ids))
        return (result, len(ids))

    @_perf_scope("host.condition_encoder")
    def prepare_condition_encoder(self):
        """Request-independent host setup, included in preload, not generation."""
        if self.meta["mode"] == "t2va" or self._feature_encoder is not None:
            return
        # This adapter supplies host token lookup and calls exported HMM graphs.
        # It does not load a second floating-point Qwen backbone.
        divisor = self.meta["text_feature_divisor"]
        embedding = MappedTokenEmbedding(
            artifact_path(self.root, self.meta["resources"]["text_embedding"]),
            divisor=divisor,
        )
        try:
            self._feature_encoder = H3FeatureEncoder(
                self.json_resource("qwen_config"),
                embedding,
                self.vision(),
                self.feature_prefill,
                feature_layer=self.meta["text_layers"],
                divisor=divisor,
            )
        except BaseException:
            embedding.close()
            raise
        logger.info(
            f"[Host Embedding] FP16 mmap {embedding.num_embeddings}x{embedding.embedding_dim}; "
            "adapter initialized; "
            "token lookup/FP32 scaling remains in video generation",
        )

    def feature_encoder(self):
        if self._feature_encoder is None:
            raise RuntimeError("Condition encoder must be initialized during preload")
        return self._feature_encoder

    def refine_text(self, features, length):
        capacity = self.meta["text_capacity"]
        if not 0 < length <= capacity:
            raise ValueError(
                f"Text presentation length {length} exceeds capacity {capacity}"
            )
        mask = (
            torch.where(torch.arange(capacity) < length, 0.0, -65504.0)
            .half()
            .reshape(1, 1, 1, capacity)
        )
        return self.invoke("h3_text_refiner", features, mask)[0]

    def condition(self, prompt, *, image=None, last_image=None, references=None):
        tokenizer, processor = self._condition_tokenizer, self._condition_processor
        if tokenizer is None or processor is None:
            raise RuntimeError(
                "Condition tokenizer/processor must be initialized during preload"
            )
        with measure_host(self, "condition.request_prepare"):
            request = prepare_configured_request(
                prompt,
                config=self.json_resource("input_config"),
                tokenizer=tokenizer,
                image=image,
                last_image=last_image,
                references=references,
            )
        with measure_host(self, "condition.encoder_adapter_init"):
            text_encoder = self.feature_encoder()
            vae = self.reference_vae()
            audio_vae = self.reference_audio() if request.mode == "ref2va" else None
        with measure_host(self, "condition.native_encode_host"):
            features, _ = encode_request(
                request,
                text_encoder=text_encoder,
                tokenizer=tokenizer,
                processor=processor,
                vae=vae,
                audio_vae=audio_vae,
                text_encoder_layer=self.meta["text_layers"],
            )
        length = features.shape[1]
        features = torch.nn.functional.pad(
            features / self.meta["text_feature_divisor"],
            (0, 0, 0, self.meta["text_capacity"] - length),
        )
        text = self.refine_text(features, length)
        return (text, length, request)

    def reference_vae(self):
        def invoke(shape, pixels):
            if (
                getattr(self, "single_chip_24g", False)
                and self.meta["mode"] == "ref2va"
                and self._phase_24g == "condition"
            ):
                # Native encode_request has completed Qwen before entering VAE.
                self._enter_24g_phase("reference")
            return invoke_reference_tile(
                self.meta,
                shape,
                pixels,
                lambda name, *args: self.invoke(name, *args)[0],
            )

        adapter = ReferenceVAEAdapter(
            self.json_resource("reference_vae_config"),
            invoke,
            untiled=self.meta.get("mode") in ("i2va", "l2va", "fl2va"),
            **self.meta["reference_vae_policy"],
        )
        if (
            self.parallel_reference_video
            and not getattr(self, "single_chip_24g", False)
            and self.meta.get("mode") == "ref2va"
        ):
            adapter.encoder.tile_encoder.invoke_many = self.reference_video_tiles
        return adapter

    def release_reference_video_replicas(self):
        for device, session, manager in self.reference_video_replicas:
            physical = self.physical_name(reference_video_component(self.meta))
            with (
                self.perf.scope(f"sol_h3.models.{physical}.release"),
                self.perf.scope(f"sol_h3.lifecycle.{self.lifecycle_phase}.release"),
            ):
                session.release()
        self.reference_video_replicas = []

    def reference_video_tiles(self, tiles):
        """Submit up to four independent t17 tiles before any blocking sync."""
        name = reference_video_component(self.meta)
        results = [None] * len(tiles)
        jobs = []
        for index, tile in enumerate(tiles):
            shape = tuple(tile.shape[2:])
            selected = self.meta["reference_vae_tiles"].get("x".join(map(str, shape)))
            if selected == name:
                jobs.append((index, tile))
            else:
                results[index] = invoke_reference_tile(
                    self.meta, shape, tile, lambda n, *args: self.invoke(n, *args)[0]
                ).float()
        if not jobs:
            return results
        physical = self.physical_name(name)
        (cost,) = self.memory_estimates[physical]
        if not self.reference_video_replicas:
            logger.info(
                f"[Reference VAE Parallel] {len(self.video_decoder_device_ids)} independent instances, devices={self.video_decoder_device_ids}; "
                f"estimated/header total per chip={cost / 2**30:.3f} GiB",
            )
            for device in self.video_decoder_device_ids:
                if (
                    self._usage().get(device, 0) + cost
                    > self.device_memory_budget_gib * 2**30
                ):
                    raise RuntimeError(
                        f"Reference video VAE replica on chip {device} exceeds budget"
                    )
                manager = self.managers.get((device,))
                if manager is None:
                    manager = self.tcim.runtime.DevManager([device], "Xh2HalBackend")
                with (
                    self.perf.scope(f"sol_h3.models.{physical}.load"),
                    self.perf.scope(f"sol_h3.lifecycle.{self.lifecycle_phase}.load"),
                ):
                    session = HmmSession(
                        self.tcim,
                        manager,
                        dict(self.entries[physical], devices=(device,)),
                        self.meta["graphs"][name],
                        model_bytes=self._model_bytes(name),
                        perf=self.perf,
                        perf_path=f"sol_h3.models.{physical}",
                    )  # Independent WeightManager: never alias live resident workspaces.
                    self.reference_video_replicas.append((device, session, manager))
                    session.bridge_stream = self.tcim.runtime.Stream()
                    session.model.set_stream(session.bridge_stream)
        wave_size = len(self.reference_video_replicas)
        for start in range(0, len(jobs), wave_size):
            with self.perf.scope("sol_h3.reference_video.wave"):
                active = []
                error = None
                try:
                    for (index, tile), (device, session, _) in zip(
                        jobs[start : start + wave_size], self.reference_video_replicas
                    ):
                        session.submit({"pixels": tile})
                        active.append((index, session))
                        logger.info(
                            f"[Reference VAE Parallel] tile={index} device={device} submitted",
                        )
                except BaseException as exc:
                    error = exc
                for index, session in active:
                    try:
                        results[index] = session.collect()[0].float()
                    except BaseException as exc:
                        if error is None:
                            error = exc
                if error is not None:
                    raise error
                logger.info(
                    f"[Reference VAE Parallel] wave tiles={len(active)} completed",
                )
        return results

    def vision(self):
        return VisionFeatureAdapter(
            lambda name, *values: self.invoke(name, *values),
            self.json_resource("qwen_vision_config"),
            gears=self.meta["visual_graphs"],
            device=self.device,
        )

    def reference_audio(self):
        return ReferenceAudioAdapter(
            self.json_resource("reference_audio_config"),
            lambda *values: self.invoke("h3_reference_audio_encode", *values)[0],
            max_frames=self.meta["reference_audio_frames"],
        )

    def draft(self, text, length, seed, *, request=None):
        size = self.meta["draft_size"]
        gear = validate_duration(self.meta)
        with measure_host(self, "draft.prepare_noise_layout_rope"):
            layout = self.meta["h3_role_layout"]
            options = dict(
                seed=seed,
                capacities=self.meta["capacity_plan"],
                rope_config=self.meta["h3_rope_config"],
                role_capacities=layout["role_capacities"],
                attention_heads=layout["attention_heads"],
                attention_block_size=layout["attention_block_size"],
            )
            draft = (
                RolePartitionedDraft(request, **options)
                if request is not None
                else RolePartitionedDraft.from_text(
                    size=size,
                    text_length=length,
                    video_frames=gear.h3_video_frames,
                    audio_frames=gear.h3_audio_frames,
                    **options,
                )
            )
        with measure_host(self, "draft.host_denoise_loop"):
            video, audio = draft.run(
                lambda *args: self.invoke("h3_denoiser", *args),
                text,
                step_scope=lambda: self.perf.scope("sol_h3.draft.step"),
            )
        return (
            unpatch_h3(video, size=size, frames=gear.h3_video_frames),
            audio.reshape(2, gear.h3_audio_frames, 32).permute(0, 2, 1).contiguous(),
        )

    def audio_decode(self, latent):
        inputs = denormalize_h3_audio(latent, self.json_resource("h3_audio_config"))
        return self.invoke("h3_audio_decode", inputs)[0]

    def bridge(self, latent):
        highres = upscale_h3(
            lambda name, x: self.invoke(name, x)[0],
            latent,
            self.meta["upscaler_segments"],
            self.json_resource("upscaler_statistics"),
        )
        result = self.invoke("h3_to_ltx", highres)[0]
        return result

    def bridge_overlap_plan(self):
        """Enable one three-way scheme only when branch chip groups are disjoint."""
        if not self.parallel_bridge:
            return dict(enabled=False, reason="disabled")
        video_models = list(
            dict.fromkeys(
                [
                    f"h3_upscale_t{p['input_end'] - p['input_start']}"
                    for p in self.meta["upscaler_segments"]
                ]
                + ["h3_to_ltx"]
            )
        )
        audio_models = ["h3_audio_decode", "ltx_audio_encode"]

        def devices(names):
            return sorted(
                set().union(
                    *(
                        set(self.entries[self.physical_name(n)]["devices"])
                        for n in names
                    )
                )
            )

        vd, ad = devices(video_models), devices(audio_models)
        # Upscalers sharing a chip are queued by the async scheduler. In 5s,
        # preserve the original three-way disjoint-placement requirement.
        upscalers = [n for n in video_models if n.startswith("h3_upscale_")]
        conflicts = set()
        if "h3_upscale_t20" in upscalers:
            conflicts = set(devices(["h3_upscale_t42"])) & set(
                devices(["h3_upscale_t20"])
            )
        overlap = sorted((set(vd) & set(ad)) | conflicts)
        return dict(
            enabled=self.meta.get("single_chip", False)
            or self.meta.get("dual_chip", False)
            or not overlap,
            video_models=video_models,
            audio_models=audio_models,
            video_devices=vd,
            audio_devices=ad,
            reason=(
                "single-chip async queues; device work serialized, host pipeline retained"
                if self.meta.get("single_chip")
                else (
                    "dual-chip async queues; shared chips serialized, disjoint work overlaps"
                    if self.meta.get("dual_chip")
                    else (
                        f"shared chips {overlap}; falling back to serial bridge"
                        if overlap
                        else "three-way parallel bridge on disjoint chip groups"
                    )
                )
            ),
        )

    def _bridge_audio_calls(self, audio):
        inputs = denormalize_h3_audio(audio, self.json_resource("h3_audio_config"))
        pcm = yield "h3_audio_decode", inputs
        mel = audio_mel(
            pcm, source_rate=32000, config=self.json_resource("ltx_audio_frontend")
        )
        encoded = yield "ltx_audio_encode", mel
        return pcm, fit_ltx_audio(encoded, self.meta["refiner_frames"])

    @_perf_scope("bridge.parallel")
    def parallel_bridge_stages(self, video, audio):
        """Overlap upscalers and the audio chain when their chip groups are free.

        The default placement starts all three on disjoint chip groups.
        Custom placements are still scheduled safely by free chip sets.
        All CPU fusion follows metadata order, regardless of completion order.
        """
        import tcim_lite as tcim

        plan = self.bridge_overlap_plan()
        if not plan["enabled"]:
            raise ValueError(f"Bridge cannot overlap: {plan['reason']}")
        for name in plan["video_models"] + plan["audio_models"]:
            self.sessions[name].enable_async_polling(tcim.runtime)
        logger.info(
            "[Bridge Parallel] three-way scheduling; "
            f"t42={self.entries[self.physical_name('h3_upscale_t42')]['devices']} "
            f"other_upscalers={[(n, self.entries[self.physical_name(n)]['devices']) for n in plan['video_models'] if n.startswith('h3_upscale_') and n != 'h3_upscale_t42']} "
            f"audio={plan['audio_devices']}; shared chips are serialized",
        )
        waiting, pending, clips, results = {}, {}, {}, {}
        plans = self.meta["upscaler_segments"]
        statistics = self.json_resource("upscaler_statistics")
        prepared = prepare_upscale_h3(video, plans, statistics)
        for i, call in enumerate(prepared[0]):
            waiting[f"upscale_{i}"] = call
        audio_chain = self._bridge_audio_calls(audio)
        waiting["audio"] = next(audio_chain)
        try:
            while waiting or pending:
                progressed = False
                # Pending calls reserve their chips until outputs have been collected.
                used = set().union(*(job[2] for job in pending.values()))
                for key in tuple(waiting):
                    name, tensor = waiting[key]
                    devices = set(self.entries[self.physical_name(name)]["devices"])
                    if used & devices:
                        continue
                    session = self.sessions[name]
                    session.submit(
                        dict(
                            zip(
                                self.meta["graphs"][name]["input_names"],
                                (tensor,),
                                strict=True,
                            )
                        )
                    )
                    pending[key] = (name, session, devices)
                    del waiting[key]
                    used.update(devices)
                    progressed = True
                for key in tuple(pending):
                    name, session, _ = pending[key]
                    # Poll first so one unfinished branch cannot block another ready one.
                    if not session.ready():
                        continue
                    output = session.collect()[0]
                    del pending[key]
                    logger.info(f"[HMM] {name} completed (parallel)")
                    if key.startswith("upscale_"):
                        clips[int(key.split("_")[1])] = output
                        if len(clips) == len(plans):
                            # Fuse in original metadata order, not completion order.
                            ordered = iter(clips[i] for i in range(len(plans)))
                            highres = upscale_h3(
                                lambda *_: next(ordered),
                                video,
                                plans,
                                statistics,
                                prepared=prepared,
                            )
                            clips.clear()
                            waiting["video"] = ("h3_to_ltx", highres)
                    elif key == "audio":
                        try:
                            waiting["audio"] = audio_chain.send(output)
                        except StopIteration as done:
                            results["audio"] = done.value
                    else:
                        results["video"] = output
                    progressed = True
                if not progressed:
                    time.sleep(0.001)
        except BaseException:
            for name, session, _ in pending.values():
                try:
                    if session._pending_inputs is not None:
                        session.collect()
                except BaseException as exc:
                    logger.warning(f"[Bridge Parallel] WARNING: draining {name}: {exc}")
            raise
        finally:
            audio_chain.close()
        logger.info("[Bridge Parallel] completed")
        return results["video"], *results["audio"]

    def audio_encode(self, pcm):
        mel = audio_mel(
            pcm, source_rate=32000, config=self.json_resource("ltx_audio_frontend")
        )
        encoded = self.invoke("ltx_audio_encode", mel)[0]
        return fit_ltx_audio(encoded, self.meta["refiner_frames"])

    def _load_decoder_replica(self, device):
        """Load one independent instance; caller has already validated the plan."""
        physical = self.physical_name("ltx_video_decode")
        entry = self.entries[physical]
        (base_device,) = entry["devices"]
        if device == base_device:
            if "ltx_video_decode" not in self.sessions:
                self._load_session("ltx_video_decode")
            return
        if any(d == device for d, _, _ in self.decoder_replicas):
            return
        (cost,) = self.memory_estimates[physical]
        budget = self.device_memory_budget_gib * 2**30
        if self._usage().get(device, 0) + cost > budget:
            raise RuntimeError(
                f"Decoder replica on chip {device} exceeds planned budget"
            )
        with (
            self.perf.scope(f"sol_h3.models.{physical}.load"),
            self.perf.scope(f"sol_h3.lifecycle.{self.lifecycle_phase}.load"),
        ):
            manager = self.managers.get((device,))
            if manager is None:
                manager = self.tcim.runtime.DevManager([device], "Xh2HalBackend")
            replica_entry = dict(entry, devices=(device,))
            replica = HmmSession(
                self.tcim,
                manager,
                replica_entry,
                self.meta["graphs"]["ltx_video_decode"],
                model_bytes=self._model_bytes("ltx_video_decode"),
                perf=self.perf,
                perf_path=f"sol_h3.models.{physical}",
            )
            self.decoder_replicas.append((device, replica, manager))
        logger.info(
            f"[HMM] ltx_video_decode@{device} loaded "
            f"phase={self.lifecycle_phase} "
            f"source={'buffer' if self._model_bytes('ltx_video_decode') is not None else 'file'}",
        )

    def switch_to_bridge(self):
        """15s two-chip bridge starts only after H3's device arena is gone."""
        self._wait_buffer_prefetch()
        for name in self.residency_plan["group_a"]:
            if name in self.sessions:
                self._release_session(name)
        for name in self.residency_plan["bridge"]:
            self._load_session(name)
        self._release_model_buffers(self.residency_plan["bridge"])
        if self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids, checkpoint="15s dual-chip bridge"
            )

    def switch_to_refiner(self):
        """Release group A before loading group B by per-chip memory priority."""
        if getattr(self, "single_chip_24g", False):
            phase = "image" if self.meta["mode"] in KEYFRAME_MODES else "refiner"
            self._enter_24g_phase(phase)
            self.switch_complete = True
            return
        if self.switch_complete:
            raise RuntimeError("The model switch has already completed")
        if self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids, checkpoint="before midway model releases"
            )
        for name in self.residency_plan["release"]:
            if name in self.sessions:
                self._release_session(name)
        if self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids,
                checkpoint="after midway model releases, before loading ltx_denoiser",
            )
        for name in self.residency_plan["group_b"]:
            self._load_session(name)
        self.switch_complete = True
        logger.info(
            f"[Memory] Refiner residents GiB="
            f"{ {d: round(v / 2**30, 3) for d, v in self._usage().items()} }",
        )

    def switch_to_video_decoder(self):
        """Release group B before loading group C decoder instances."""
        if not self.switch_complete:
            raise RuntimeError("Decoder switch requires the refiner phase")
        if "ltx_denoiser" not in self.sessions:
            raise RuntimeError("LTX denoiser has already been released")
        if getattr(self, "single_chip_24g", False):
            self._enter_24g_phase("decoder")
            return
        if self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids, checkpoint="before LTX model releases"
            )
        for name in self.residency_plan["decoder_release"]:
            self._release_session(name)
        if self.meta["refiner_frames"] == 361:
            logger.info(
                "[Decoder] 15s temporal gears loaded lazily, one gear at a time on the primary chip",
            )
            return
        if self.print_device_memory:
            print_device_memory(
                self.video_decoder_device_ids,
                checkpoint="after LTX model releases, before decoder loads",
            )
        for device in self.residency_plan["decoder_devices"]:
            self._load_decoder_replica(device)
        logger.info(
            f"[Memory] Decoder residents GiB="
            f"{ {d: round(v / 2**30, 3) for d, v in self._usage().items()} }",
        )

    def _parallel_decoder_sessions(self):
        """Reuse the four pre-existing instances, without model lifecycle changes."""
        if not self.switch_complete:
            raise RuntimeError("Switch to the refiner phase before video decoding")
        physical = self.physical_name("ltx_video_decode")
        (base_device,) = self.entries[physical]["devices"]
        sessions = {base_device: self.sessions["ltx_video_decode"]}
        sessions.update({d: session for d, session, _ in self.decoder_replicas})
        return [sessions[d] for d in self.video_decoder_device_ids]

    def _decoder_tile_feeds(self, latent):
        tiles = self.meta["decoder_tiles"]
        if len(tiles) != 4 or any(t["graph"] != "ltx_video_decode" for t in tiles):
            raise ValueError("Video decoding requires four ltx_video_decode tiles")
        with measure_host(self, "video_decode.prepare_tile_inputs"):
            feeds = []
            names = self.meta["graphs"]["ltx_video_decode"]["input_names"]
            for tile in tiles:
                sample = latent[tuple(slice(*v) for v in tile["input"])]
                values = decoder_mask_inputs(sample, **self.meta["video_decoder_mask"])
                feeds.append(dict(zip(names, values, strict=True)))
        return feeds

    @_perf_scope("decoder.serial")
    def _decode_tiles_serial(self, latent, consume=None):
        """Decode identical tile feeds in order on one resident instance."""
        if not self.switch_complete:
            raise RuntimeError("Switch to the refiner phase before video decoding")
        (device,) = self.entries[self.physical_name("ltx_video_decode")]["devices"]
        feeds = self._decoder_tile_feeds(latent)
        logger.info(
            f"[HMM] ltx_video_decode serial started; "
            f"device={device}; tiles={len(feeds)}; instances=1",
        )
        session = self.sessions["ltx_video_decode"]
        results = []
        for index, feed in enumerate(feeds):
            result = session.run(feed)[0]
            if consume is None:
                results.append(result)
            else:
                consume(index, result)
            del result
            logger.info(
                f"[HMM] ltx_video_decode serial tile={index} device={device} completed",
            )
        logger.info("[HMM] ltx_video_decode serial completed")
        return results

    @_perf_scope("decoder.parallel")
    def _decode_tiles_parallel(self, latent, consume=None):
        """Decode four tiles in waves, one independent session per selected chip."""
        sessions = self._parallel_decoder_sessions()
        feeds = self._decoder_tile_feeds(latent)
        if len(sessions) not in (2, 4):
            raise ValueError("Parallel video decoder requires two or four sessions")
        logger.info(
            f"[HMM] ltx_video_decode parallel started; "
            f"devices={self.video_decoder_device_ids}; tiles={len(feeds)}; "
            f"instances={len(sessions)}",
        )
        results = []
        for first in range(0, len(feeds), len(sessions)):
            with self.perf.scope("sol_h3.decoder.parallel.wave"):
                active = []
                try:
                    # Submit every chip in this wave before any blocking collect.
                    for slot, feed in enumerate(feeds[first : first + len(sessions)]):
                        session = sessions[slot]
                        session.submit(feed)
                        active.append((first + slot, slot, session))
                        logger.info(
                            f"[HMM] ltx_video_decode tile={first + slot} "
                            f"device={self.video_decoder_device_ids[slot]} submitted",
                        )
                except BaseException:
                    for _, _, session in active:
                        try:
                            session.collect()
                        except BaseException:
                            pass
                    raise
                error = None
                for index, slot, session in active:
                    result = None
                    try:
                        result = session.collect()[0]
                        if consume is None:
                            results.append(result)
                        logger.info(
                            f"[HMM] ltx_video_decode tile={index} "
                            f"device={self.video_decoder_device_ids[slot]} completed",
                        )
                        if consume is not None and error is None:
                            consume(index, result)
                    except BaseException as exc:
                        if error is None:
                            error = exc
                    finally:
                        result = None
                # Drain every submitted chip before propagating a blend/download error.
                if error is not None:
                    raise error
        logger.info("[HMM] ltx_video_decode parallel completed")
        return results

    def _video_decode_temporal(self, latent):
        """Decode 15s tiles with one temporal gear resident; blend in native order."""
        if not self.switch_complete:
            raise RuntimeError("Switch to refiner/decoder phase before decoding")
        frames = self.meta["refiner_frames"]
        output = torch.zeros(1, 3, frames, *self.meta["refiner_size"])
        weights = torch.zeros(1, 1, frames, *self.meta["refiner_size"])
        masks = self.numpy_resource("decoder_masks")
        # Temporal gears load lazily and can appear in more than one run of
        # tiles. Keep bytes until the last load, not merely the first use.
        last_load = {}
        previous = None
        for index, tile in enumerate(self.meta["decoder_tiles"]):
            name = tile["graph"]
            if name != previous:
                last_load[name] = index
            previous = name
        current = None
        try:
            for i, tile in enumerate(self.meta["decoder_tiles"]):
                name = tile["graph"]
                if name != current:
                    if current is not None and current in self.sessions:
                        with self._decoder_device_guard(current):
                            self._release_session(current)
                    with self._decoder_device_guard(name):
                        self._load_session(name)
                    current = name
                    if i == last_load[name]:
                        self._release_model_buffers([name])
                sample = latent[tuple(slice(*v) for v in tile["input"])]
                with self._decoder_device_guard(name):
                    pixels = self.invoke(
                        name,
                        *decoder_mask_inputs(
                            sample, **self.meta["video_decoder_masks"][name]
                        ),
                    )[0]
                blend_decoded_tile(output, weights, pixels, tile, masks, i)
                del sample, pixels
        finally:
            masks.close()
            if current is not None and current in self.sessions:
                with self._decoder_device_guard(current):
                    self._release_session(current)
        return decoded_video_uint8(output, weights)

    def video_decode(self, latent):
        # Host-only preparation/blending has dedicated scopes. The enclosing
        # generation.video_decode scope measures overlapped decoding wall time.
        if self.meta["refiner_frames"] == 361:
            return self._video_decode_temporal(latent)
        with measure_host(self, "video_decode.prepare_buffers"):
            masks = self.numpy_resource("decoder_masks")
            output = torch.zeros(
                1,
                3,
                self.meta["refiner_frames"],
                *self.meta["refiner_size"],
                dtype=torch.float32,
            )
            weights = torch.zeros(
                1,
                1,
                self.meta["refiner_frames"],
                *self.meta["refiner_size"],
                dtype=torch.float32,
            )
        logger.info("[CPU] Video decoder streamed blending enabled")

        def consume(index, pixels):
            with measure_host(self, "video_decode.host_tiles_and_blend"):
                blend_decoded_tile(
                    output,
                    weights,
                    pixels,
                    self.meta["decoder_tiles"][index],
                    masks,
                    index,
                )
            logger.info(
                f"[CPU] Video decoder streamed tile={index} blended",
            )

        try:
            if self.serial_video_decoder:
                self._decode_tiles_serial(latent, consume=consume)
            else:
                self._decode_tiles_parallel(latent, consume=consume)
        finally:
            masks.close()
        logger.info("[CPU] Video decoder tile blending completed")
        with measure_host(self, "video_decode.normalize_and_uint8"):
            return decoded_video_uint8(output, weights)


# Request JSON defaults, input precedence, and interactive commands.
DEFAULT_PROMPT_CONFIGS = {
    (5, "landscape"): {
        "t2va": "cyberpunk_shrine",
        "i2va": "astronaut",
        "l2va": "mountain_gate",
        "fl2va": "desert",
        "ref2va": "fairyland",
    },
    (15, "landscape"): {
        "t2va": "underwater_temple",
        "i2va": "medusa",
        "l2va": "mermaid",
        "fl2va": "cybercity",
        "ref2va": "ancient_lady",
    },
    (5, "portrait"): {
        "t2va": "mechanical_whale",
        "i2va": "glowing_mushroom",
        "l2va": "neon_alley",
        "fl2va": "lake_thaw",
        "ref2va": "steampunk_balloon",
    },
    (15, "portrait"): {
        "t2va": "ink_crane",
        "i2va": "kitsune",
        "l2va": "coral_mermaid",
        "fl2va": "tree_spring",
        "ref2va": "aroma",
    },
}


def default_prompt_path(mode, seconds, *, size=None):
    orientation = "portrait" if size is not None and size[0] > size[1] else "landscape"
    try:
        scene = DEFAULT_PROMPT_CONFIGS[seconds, orientation][mode]
    except KeyError as exc:
        raise ValueError(
            f"No default prompt for {seconds}s {orientation} {mode}"
        ) from exc
    return (
        THIS_DIR
        / "prompt_configs"
        / f"references_{seconds}s_{orientation}_{mode}_{scene}.json"
    )


def load_default_config(mode, seconds, *, size=None):
    """Read the lowest-priority request fields without validating unused media."""
    path = default_prompt_path(mode, seconds, size=size)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load default prompt from {path}: {exc}") from exc
    if not isinstance(config, dict) or config.get("mode", mode) != mode:
        raise ValueError(f"Invalid default config or mode in {path}")
    return config


def load_default_prompt(mode, seconds, *, size=None):
    config = load_default_config(mode, seconds, size=size)
    prompt = config.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            f"Invalid default prompt in {default_prompt_path(mode, seconds, size=size)}"
        )
    return prompt


def resolve_default_prompt(args, seconds, *, size=None):
    """Resolve CLI > request JSON > defaults again for the actual bundle gear."""
    if not hasattr(args, "_request_cli"):
        # Programmatic callers without startup provenance retain text-only behavior.
        if args.prompt_was_default:
            mode = infer_mode(
                image=args.image, last_image=args.last_image, references=args.references
            )
            args.prompt = load_default_prompt(mode, seconds, size=size)
        return
    cli, supplied = args._request_cli, args._request_json
    fields = {}
    bases = {}
    for key in ("prompt", "image", "last_image", "references"):
        if cli.get(key) is not None:
            fields[key], bases[key] = cli[key], Path.cwd()
        else:
            fields[key], bases[key] = supplied.get(key), args._request_json_base
    mode = infer_mode(
        image=fields["image"],
        last_image=fields["last_image"],
        references=fields["references"],
    )
    declared = supplied.get("mode")
    if declared is not None:
        if declared not in MODES:
            raise ValueError(f"Invalid JSON mode: {declared!r}")
        mode = declared
    required = {
        "t2va": (),
        "i2va": ("image",),
        "l2va": ("last_image",),
        "fl2va": ("image", "last_image"),
        "ref2va": ("references",),
    }[mode]
    missing = [key for key in required if fields[key] is None]
    if missing:
        defaults = load_default_config(mode, seconds, size=size)
        default_base = default_prompt_path(mode, seconds, size=size).parent
        for key in missing:
            fields[key], bases[key] = defaults.get(key), default_base
            if fields[key] is None:
                raise ValueError(
                    f"Missing {key} in default config {default_prompt_path(mode, seconds, size=size)}"
                )
    for key in ("image", "last_image"):
        raw = fields[key]
        if raw is not None:
            if not isinstance(raw, (str, Path)) or not str(raw).strip():
                raise ValueError(f"{key} must be a nonempty local image path")
            path = Path(raw).expanduser()
            fields[key] = (
                (bases[key] / path).resolve()
                if not path.is_absolute()
                else path.resolve()
            )
    if fields["references"] is not None:
        # Keep legacy inline arrays' path behavior; JSON/default paths are file-relative.
        if cli.get("references") is None:
            fields["references"] = interactive_references(
                fields["references"],
                base_directory=bases["references"],
                check_files=False,
            )
    actual = infer_mode(
        image=fields["image"],
        last_image=fields["last_image"],
        references=fields["references"],
    )
    if actual != mode:
        raise ValueError(
            f"JSON mode {mode} differs from the effective CLI inputs ({actual})"
        )
    if fields["prompt"] is None:
        fields["prompt"] = load_default_prompt(mode, seconds, size=size)
    elif not isinstance(fields["prompt"], str):
        raise ValueError("prompt must be text")
    for key, value in fields.items():
        setattr(args, key, value)


def interactive_references(value, *, base_directory=None, check_files=True):
    """Validate and resolve an ordered local-media list."""
    if not isinstance(value, list) or not value:
        raise ValueError("references must be a nonempty JSON array")
    base = Path.cwd() if base_directory is None else Path(base_directory)
    result = []
    for item in value:
        if (
            not isinstance(item, dict)
            or set(item) != {"kind", "path"}
            or item["kind"] not in ("image", "video", "audio")
            or not isinstance(item["path"], str)
            or not item["path"].strip()
        ):
            raise ValueError(
                "references require {kind: image|video|audio, path: ...} entries"
            )
        path = Path(item["path"]).expanduser()
        if not path.is_absolute():
            path = base / path
        path = path.resolve(strict=check_files)
        if check_files and not path.is_file():
            raise ValueError(f"Reference is not a file: {path}")
        result.append(dict(kind=item["kind"], path=str(path)))
    return result


def ref2va_json_inputs(value, *, base_directory=None, check_files=True):
    """Read one complete prompt/reference update, or a legacy reference array."""
    prompt = None
    if isinstance(value, dict):
        if set(value) != {"prompt", "references"}:
            raise ValueError(
                "Ref2VA JSON object requires exactly prompt and references"
            )
        prompt = value["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Ref2VA JSON prompt must be nonempty text")
        value = value["references"]
    references = interactive_references(
        value, base_directory=base_directory, check_files=check_files
    )
    return prompt, references


def request_json_inputs(value, *, base_directory=None, check_files=True):
    """Normalize one complete request for any of the five input modes."""
    if isinstance(value, list):
        prompt, references = ref2va_json_inputs(
            value, base_directory=base_directory, check_files=check_files
        )
        return dict(prompt=prompt, image=None, last_image=None, references=references)
    allowed = {"prompt", "mode", "image", "last_image", "references"}
    if not isinstance(value, dict) or set(value) - allowed:
        raise ValueError("Request JSON requires an object with prompt and media fields")
    prompt = value.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Request JSON prompt must be nonempty text")
    result = dict(prompt=prompt, image=None, last_image=None, references=None)
    base = Path.cwd() if base_directory is None else Path(base_directory)
    for key in ("image", "last_image"):
        raw = value.get(key)
        if raw is None:
            continue
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"{key} must be a nonempty local image path")
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = base / path
        path = path.resolve(strict=check_files)
        if check_files and not path.is_file():
            raise ValueError(f"Image is not a file: {path}")
        result[key] = path
    if "references" in value:
        result["references"] = interactive_references(
            value["references"], base_directory=base, check_files=check_files
        )
    actual_mode = infer_mode(
        image=result["image"],
        last_image=result["last_image"],
        references=result["references"],
    )
    if "mode" in value and value["mode"] != actual_mode:
        raise ValueError(f"JSON mode must match its media inputs ({actual_mode})")
    return result


def run_interactive_session(generate, args):
    """Same-mode REPL; inference errors propagate to main's final cleanup."""
    prompt, seed, image = args.prompt, args.seed, args.image
    session_mode = infer_mode(
        image=image,
        last_image=getattr(args, "last_image", None),
        references=getattr(args, "references", None),
    )
    base_output = args.output.expanduser().resolve()
    index = 0
    help_text = (
        "Commands: run [output.mp4], prompt [text], prompt-file PATH, "
        "references [JSON], references-file PATH, image [path], seed [integer], "
        "help, exit. references-file accepts prompt/media JSON for all modes; "
        "input mode stays fixed."
    )
    logger.info(help_text)
    while True:
        try:
            line = input("\nsol-h3> ").strip()
        except (EOFError, KeyboardInterrupt):
            logger.info("\nExiting; releasing model sessions.")
            return
        if not line:
            continue
        command, _, argument = line.partition(" ")
        command, argument = command.lower(), argument.strip()
        if command in {"exit", "quit", "q"}:
            return
        if command in {"help", "h", "?"}:
            logger.info(help_text)
        elif command == "prompt":
            if argument:
                prompt = argument
            logger.info(f"prompt: {prompt}")
        elif command == "prompt-file":
            if not argument:
                logger.warning("Usage: prompt-file PATH (UTF-8 text)")
                continue
            try:
                candidate = Path(argument).expanduser().read_text(encoding="utf-8")
                if not candidate.strip():
                    raise ValueError("Prompt file must contain nonempty text")
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning(f"Cannot update prompt: {exc}")
            else:
                prompt = candidate
                logger.info(f"prompt: {prompt}")
        elif command in {
            "references",
            "reference",
            "references-file",
            "reference-file",
        }:
            if session_mode != "ref2va" and not command.endswith("-file"):
                logger.warning("Reference changes require restarting with --references")
                continue
            if not argument:
                logger.info(
                    json.dumps(
                        dict(
                            prompt=prompt,
                            image=str(image) if image else None,
                            last_image=(
                                str(args.last_image) if args.last_image else None
                            ),
                            **(
                                {"references": args.references}
                                if session_mode == "ref2va"
                                else {}
                            ),
                        ),
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
                continue
            try:
                base = Path.cwd()
                if command.endswith("-file"):
                    path = Path(argument).expanduser().resolve(strict=True)
                    value = json.loads(path.read_text(encoding="utf-8"))
                    base = path.parent
                else:
                    value = json.loads(argument)
                if command.endswith("-file"):
                    config = request_json_inputs(value, base_directory=base)
                    candidate_mode = infer_mode(
                        image=config["image"],
                        last_image=config["last_image"],
                        references=config["references"],
                    )
                    if candidate_mode != session_mode:
                        raise ValueError(f"Input mode stays fixed at {session_mode}")
                    candidate_prompt = config["prompt"]
                    candidate = config["references"]
                else:
                    candidate_prompt, candidate = ref2va_json_inputs(
                        value, base_directory=base
                    )
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning(
                    f"Cannot update references: {exc}; prompt and references unchanged",
                )
            else:
                # The main generate callback reads args.references on every run.
                # Publish only after the complete list has passed validation.
                args.references = candidate
                if command.endswith("-file"):
                    image = args.image = config["image"]
                    args.last_image = config["last_image"]
                if candidate_prompt is not None:
                    prompt = candidate_prompt
                logger.info(
                    json.dumps(
                        dict(
                            prompt=prompt,
                            **(
                                {"references": candidate}
                                if session_mode == "ref2va"
                                else {}
                            ),
                            **({"image": str(image)} if image else {}),
                            **(
                                {"last_image": str(args.last_image)}
                                if args.last_image
                                else {}
                            ),
                        ),
                        ensure_ascii=False,
                        indent=2,
                    ),
                )
        elif command == "seed":
            try:
                candidate = int(argument) if argument else seed
                if not 0 <= candidate < 2**63:
                    raise ValueError
                seed = candidate
                logger.info(f"seed: {seed}")
            except ValueError:
                logger.warning("seed must be an integer in [0, 2**63)")
        elif command == "image":
            if not argument:
                logger.info(f"image: {image}")
            elif args.image is None:
                logger.warning(
                    "First-image changes require an I2VA/FL2VA session; restart with --image",
                )
            else:
                candidate = Path(argument).expanduser().resolve()
                if candidate.is_file():
                    image = candidate
                    logger.info(f"image: {image}")
                else:
                    logger.warning(f"Image does not exist: {candidate}")
        elif command == "run":
            if argument:
                output = Path(argument).expanduser()
            else:
                while True:
                    index += 1
                    output = base_output.with_name(
                        f"{base_output.stem}_{index:04d}{base_output.suffix}"
                    )
                    if not output.exists():
                        break
            generate(prompt, image, seed, output)
        else:
            logger.warning(f"Unknown command: {command}. {help_text}")


# CLI parsing and startup.
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="HMATC YAML used for quant/build; resolves the HMM directory",
    )
    parser.add_argument(
        "--hmm-dir",
        type=Path,
        default=None,
        help="Compiled HMM directory containing hmquant/ host resources; overrides --config; "
        "default: output/landscape_5s/xh2 under this example",
    )
    parser.add_argument(
        "--duration",
        type=int,
        choices=(5, 15),
        default=None,
        help="Validate static bundle duration; omitted reads metadata",
    )
    parser.add_argument("--device-ids", type=int, nargs="+", default=[0, 1])
    parser.add_argument(
        "--references-file",
        type=Path,
        help="JSON request for any mode; CLI fields override JSON, missing fields use mode defaults; paths relative to the file",
    )
    parser.add_argument(
        "--ltx-audio-mode",
        choices=("joint", "frozen"),
        default=None,
        help="LTX audio strategy: Ref2VA defaults to joint, other modes use bundle default (frozen); final audio remains H3 PCM",
    )
    parser.add_argument(
        "--ltx-guide-policy",
        choices=("midguide", "none"),
        default=None,
        help="Ref2VA defaults to midguide, others to none; none disables midguide only, not endpoint conditioning",
    )
    parser.add_argument(
            "--single-chip-memory-gib",
            type=int,
            choices=(24, 48),
            default=48,
            help="Single-chip 5s landscape loading profile: 24 uses phase rotation; 48 keeps resident A/B/C (default)",
        )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Explicit prompt; if omitted, select by mode, bundle duration (5s/15s) and landscape/portrait geometry",
    )
    parser.add_argument(
        "--image", type=Path, help="First keyframe: I2VA, or FL2VA with --last-image"
    )
    parser.add_argument(
        "--last-image", type=Path, help="Last keyframe: L2VA, or FL2VA with --image"
    )
    parser.add_argument(
        "--references",
        type=json.loads,
        help="Ref2VA JSON array, or prompt/references object; overrides --references-file references",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=THIS_DIR / "output_sol_h3_hmm.mp4"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Repeated generation reusing resident common models and host buffers",
    )
    parser.add_argument(
        "--device-memory-budget-gib",
        type=float,
        default=None,
        help="Per-chip model-memory budget: default 23.5/47.5 GiB for single-chip 24/48 profiles, 23.5 GiB for two/four chips",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Read HMM headers, validate names and residency budgets without creating devices or running inference",
    )
    parser.add_argument(
        "--print-device-memory",
        action="store_true",
        help="Print actual memory of --device-ids before/after midway model releases; "
        "uses SDK HAL, warns on failure; query time is included in model_switch",
    )
    args = parser.parse_args(argv)
    if args.config is not None and args.hmm_dir is None:
        from sol_h3_py.launch import config_hmm_directory

        try:
            args.hmm_dir = config_hmm_directory(args.config)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    if args.hmm_dir is None:
        args.hmm_dir = THIS_DIR / "output/landscape_5s/xh2"
    if (
        len(args.device_ids) not in (1, 2, 4)
        or len(set(args.device_ids)) != len(args.device_ids)
        or any(d < 0 for d in args.device_ids)
    ):
        parser.error("--device-ids requires one, two or four distinct non-negative IDs")
    if args.single_chip_memory_gib == 24 and len(args.device_ids) != 1:
        parser.error("--single-chip-memory-gib 24 requires one --device-ids value")
    if args.device_memory_budget_gib is None:
        args.device_memory_budget_gib = (
            args.single_chip_memory_gib - 0.5 if len(args.device_ids) == 1 else 23.5
        )
    args._request_cli = {
        key: getattr(args, key)
        for key in ("prompt", "image", "last_image", "references")
    }
    args._request_json, args._request_json_base = {}, Path.cwd()
    try:
        if args.references_file is not None:
            path = args.references_file.expanduser().resolve(strict=True)
            value = json.loads(path.read_text(encoding="utf-8"))
            args._request_json_base = path.parent
            if isinstance(value, list):
                args._request_json = dict(references=value)
            elif isinstance(value, dict) and not set(value) - {
                "mode",
                "prompt",
                "image",
                "last_image",
                "references",
            }:
                args._request_json = value
                if (
                    "prompt" in value
                    and (
                        not isinstance(value["prompt"], str)
                        or not value["prompt"].strip()
                    )
                    and args.prompt is None
                ):
                    raise ValueError("Request JSON prompt must be nonempty text")
            else:
                raise ValueError("Invalid request JSON fields")
        if isinstance(args.references, dict):
            embedded_prompt, references = ref2va_json_inputs(
                args.references, check_files=False
            )
            args._request_cli["references"] = references
            if args.prompt is None:
                args._request_cli["prompt"] = embedded_prompt
        args.prompt_was_default = (
            args._request_cli["prompt"] is None
            and args._request_json.get("prompt") is None
        )
        resolve_default_prompt(args, args.duration or 5)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(f"Invalid request JSON or inputs: {exc}")
    return args


def main():
    args = parse_args()
    args.hmm_dir = args.hmm_dir.expanduser().resolve()
    root = args.hmm_dir / "hmquant"
    # Resolve the static bundle and request before creating any device sessions.
    meta = read_host_metadata(root)
    if len(args.device_ids) == 1:
        meta["single_chip"] = True
        meta["single_chip_memory_gib"] = args.single_chip_memory_gib
        deployment_table_name(meta)
    elif len(args.device_ids) == 2:
        meta["dual_chip"] = True
        deployment_table_name(meta)
    gear = validate_duration(meta, args.duration)
    resolve_default_prompt(args, gear.seconds, size=meta["refiner_size"])
    mode = infer_mode(
        image=args.image, last_image=args.last_image, references=args.references
    )
    required = selected_graphs(meta, mode)
    entries = read_hmm_entries(
        args.hmm_dir.expanduser().resolve(),
        meta,
        required,
        args.device_ids,
    )
    if entries[meta["video_decoder_graphs"][0]]["devices"][0] not in args.device_ids:
        raise ValueError("The primary decoder device must be in --device-ids")
    view = mode_metadata(meta, mode)
    selected_guide, selected_audio_mode = _resolve_refiner_options(
        view, args.ltx_guide_policy, args.ltx_audio_mode
    )
    validate_deployment(view, entries)
    import tcim_lite as tcim

    # Read interfaces and memory headers without materializing model weights.
    inspect_hmm_entries(entries, meta, tcim)
    estimates = model_memory_estimates(entries)
    policy = automatic_execution_policy(view, args.device_ids)
    decoder_mode = (
        "serial temporal gears"
        if view["refiner_frames"] == 361
        else (
            "serial single instance"
            if policy["serial_video_decoder"]
            else f"parallel {len(args.device_ids)} instances"
        )
    )
    logger.info(
        f"[Execution] decoder={decoder_mode}; reference-video="
        f"{'batched (Ref2VA only)' if policy['parallel_reference_video'] else '24G phase rotation'}; "
        "bridge=automatic chip-aware scheduling",
    )
    print_deployment(
        view,
        entries,
        serial_video_decoder=policy["serial_video_decoder"],
        estimates=estimates,
    )
    plan = plan_rotation(
        view,
        meta,
        entries,
        estimates,
        args.device_memory_budget_gib,
        args.device_ids,
        serial_video_decoder=policy["serial_video_decoder"],
        parallel_reference_video=policy["parallel_reference_video"],
    )
    for phase in (
        "initial_usage",
        "condition_usage",
        "group_a_usage",
        "refiner_usage",
        "final_usage",
    ):
        logger.info(
            f"[Memory Plan] {phase}: "
            f"{ {d: round(v / 2**30, 3) for d, v in plan[phase].items()} } GiB",
        )
    for phase, usage in plan.get("phase_usage", {}).items():
        logger.info(
            f"[24G Memory Plan] {phase}: { {d: round(v / 2**30, 3) for d, v in usage.items()} } GiB",
        )
    if args.check_only:
        logger.info(
            f"[LTX Audio] {selected_audio_mode}, frozen={selected_audio_mode == 'frozen'}"
        )
        logger.info(f"[LTX Guide] policy={selected_guide}")
        logger.info(
            f"Validated schema-{meta['schema_version']} {mode}: {len(entries)} models; no device/model load or inference"
        )
        return
    if os.getenv("HOUMO_TARGET") != "xh2":
        raise RuntimeError("HOUMO_TARGET must be 'xh2'")

    runtime = SolH3Runtime(
        root,
        entries,
        tcim,
        device_memory_budget_gib=args.device_memory_budget_gib,
        device_ids=args.device_ids,
        serial_video_decoder=policy["serial_video_decoder"],
        print_device_memory=args.print_device_memory,
        parallel_bridge=policy["parallel_bridge"],
        parallel_reference_video=policy["parallel_reference_video"],
        single_chip_memory_gib=args.single_chip_memory_gib,
    )
    try:
        logger.info(
            "[RNG] LTX uses CPU BF16 noise; equal seeds do not reproduce the CUDA RNG stream",
        )

        def generate(prompt, image, seed, output):
            with torch.inference_mode():
                result = runtime.generate(
                    prompt,
                    seed=seed,
                    output_path=output,
                    image=image,
                    last_image=args.last_image,
                    references=args.references,
                    keep_resident=args.interactive,
                    ltx_audio_mode=args.ltx_audio_mode,
                    ltx_guide_policy=args.ltx_guide_policy,
                )
            logger.info(json.dumps(result, ensure_ascii=False, indent=2))

        if args.interactive:
            run_interactive_session(generate, args)
        else:
            generate(args.prompt, args.image, args.seed, args.output)
    finally:
        try:
            # Join background work and release its sessions before summarizing spans.
            runtime.lifecycle_phase = "cleanup"
            with runtime.perf.scope("sol_h3.exit_cleanup"):
                runtime.close()
        finally:
            print_performance(runtime.perf)


if __name__ == "__main__":
    main()
