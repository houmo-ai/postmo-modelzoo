# Copyright (c) 2026 HOUMO AI
#
# File: performance.py
# Description:
#   Render concise Sol-H3 wall-time and per-model performance tables
#   from PerfTracker samples, keeping overlapping timings separate.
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

"""Readable views of one PerfTracker report; no independent clocks or counters."""

from loguru import logger


_GENERATION_PHASES = (
    ("before_h3_dit", "Before H3 DiT"),
    ("draft", "H3 draft stage [wall]"),
    ("bridge_total", "Bridge (video + audio)"),
    ("buffer_wait_bc", "Wait for B/C buffers"),
    ("ltx_image_condition", "LTX keyframe encoding"),
    ("model_switch", "Switch to LTX"),
    ("refiner", "LTX refinement stage [wall]"),
    ("decoder_model_switch", "Switch to decoder"),
    ("next_resident_start", "Start resident reload"),
    ("video_decode", "Video decode + host blending"),
    ("mux", "MP4 encoding/mux"),
    ("decoder_release", "Release decoder"),
    ("next_resident_wait", "Finish resident reload"),
    ("buffer_wait_next_a", "Wait for next A buffers"),
)

_DENOISING_STEPS = {
    "draft": ("draft.step", "H3 solver step [included]"),
    "refiner": ("refiner.step", "LTX solver step [included]"),
}

_BREAKDOWNS = (
    ("lifecycle.preload.load", "Preload model loads [sum]"),
    ("lifecycle.generation.load", "Generation model loads [sum]"),
    ("lifecycle.generation.release", "Generation model releases [sum]"),
    ("lifecycle.cleanup.release", "Cleanup model releases [sum]"),
    ("buffers.prefetch", "File prefetch [worker sum]"),
    ("buffers.wait", "File prefetch join [wall]"),
    ("reference_video.wave", "Reference-video waves [wall sum]"),
    ("decoder.parallel.wave", "Video-decoder waves [wall sum]"),
    ("host.text.kv_cache_zero_and_upload", "Qwen cache reset/upload [wall sum]"),
    ("host.video_decode.prepare_buffers", "Decoder CPU buffers [wall sum]"),
    ("host.video_decode.host_tiles_and_blend", "Decoder CPU blending [wall sum]"),
    ("host.video_decode.normalize_and_uint8", "Decoder CPU uint8 conversion [wall sum]"),
    ("next_resident.reload", "Resident reload [worker sum]"),
    ("next_resident.wait", "Resident reload join/adopt [wall sum]"),
    ("warmup", "Warmup [wall sum, excluded from model calls]"),
)


def _table(headers, rows):
    rows = [tuple(map(str, row)) for row in rows]
    widths = [max(len(header), *(len(row[i]) for row in rows)) for i, header in enumerate(headers)]

    def line(row):
        return "  ".join(
            f"{value:<{width}}" if i == 0 else f"{value:>{width}}"
            for i, (value, width) in enumerate(zip(row, widths, strict=True))
        )

    return "\n".join([line(headers), line(tuple("-" * width for width in widths)), *(line(row) for row in rows)])


def format_performance(report):
    """Format tracked wall times and model averages without adding overlapping work."""
    scopes = report.scopes

    def sample(path):
        return scopes.get("sol_h3." + path)

    def seconds(value):
        return "-" if value is None else f"{value / 1000:.3f}"

    def timing_row(path, title):
        stats = sample(path)
        return None if stats is None else (title, stats.count, seconds(stats.total_ms), seconds(stats.avg_ms))

    rows = []
    for path, title in (
        ("request", "Runtime request [wall]"),
        ("request.setup", "  Request setup [wall]"),
        ("preload", "  Preload, including warmup [wall]"),
        ("generation", "  Generation [wall]"),
    ):
        row = timing_row(path, title)
        if row is not None:
            rows.append(row)
    measured_stages = []
    for path, title in _GENERATION_PHASES:
        row = timing_row("generation." + path, "    " + title)
        if row is not None:
            rows.append(row)
            measured_stages.append(sample("generation." + path))
            if path in _DENOISING_STEPS:
                step_path, step_title = _DENOISING_STEPS[path]
                step_row = timing_row(step_path, "      " + step_title)
                if step_row is not None:
                    rows.append(step_row)
    generation = sample("generation")
    if generation is not None:
        # Only these sequential, disjoint stage scopes partition generation.
        # The residual includes buffer ownership changes and scheduling gaps.
        other_ms = max(0.0, generation.total_ms - sum(stats.total_ms for stats in measured_stages))
        rows.append(("    Other host/scheduling [derived]", generation.count,
                     seconds(other_ms), seconds(other_ms / generation.count) if generation.count else "-"))
    for path, title in (
        ("request.cleanup", "  Request cleanup [wall]"),
        ("exit_cleanup", "Process-exit cleanup [wall, outside request]"),
    ):
        row = timing_row(path, title)
        if row is not None:
            rows.append(row)
    sections = ["Performance Summary: sol_h3 (PerfTracker; seconds)"]
    if rows:
        sections.extend(["", "Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.",
                         _table(("Phase", "Count", "Total(s)", "Avg(s)"), rows)])

    components = sorted({path.split(".")[2] for path in scopes if path.startswith("sol_h3.models.")})
    rows = []
    for component in components:
        prefix = "models." + component + "."

        def value(operation, attribute):
            stats = sample(prefix + operation)
            return None if stats is None else getattr(stats, attribute)

        rows.append((component, value("call", "count") or 0,
                     seconds(value("load", "total_ms")), seconds(value("release", "total_ms")),
                     seconds(value("set_input", "avg_ms")), seconds(value("infer", "avg_ms")),
                     seconds(value("get_output", "avg_ms")), seconds(value("call", "avg_ms"))))
    if rows:
        sections.extend(["", "Model calls: warmup excluded; replicas of the same component are combined.",
                         _table(("Component", "Calls", "LoadSum(s)", "ReleaseSum(s)", "InputAvg(s)",
                                 "SubmitSyncAvg(s)", "OutputAvg(s)", "CallAvg(s)"), rows)])
    rows = [row for path, title in _BREAKDOWNS if (row := timing_row(path, title)) is not None]
    if rows:
        sections.extend(["", "Breakdowns / parallel and background work: OVERLAP the overview; do not add.",
                         _table(("Operation", "Count", "ElapsedSum(s)", "Avg(s)"), rows)])
    sections.extend([
        "",
        "Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.",
        "Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.",
        "Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.",
        "CallAvg = input staging + submit-to-sync + output download/validation + call overhead.",
        "SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.",
        "LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.",
    ])
    return "\n".join(sections)


def print_performance(perf):
    """Log a timestamp-free table using the public PerfTracker report API."""
    logger.opt(raw=True).info("{}\n", format_performance(perf.summary()))
