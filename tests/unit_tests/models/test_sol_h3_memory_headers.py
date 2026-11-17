# Copyright (c) 2026 HOUMO AI
# SPDX-License-Identifier: Apache-2.0

"""Validate SDK-only memory inspection without models or accelerator sessions."""

import importlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit
EXAMPLE = Path(__file__).resolve().parents[3] / "models/media_gen/minimax-h3"


@pytest.fixture
def deployment(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))

    def forbidden_command(*args, **kwargs):
        pytest.fail("Memory inspection must not execute external commands")

    monkeypatch.setattr(subprocess, "check_output", forbidden_command)
    return importlib.import_module("sol_h3_py.deployment")


@pytest.mark.parametrize("count", [1, 2, 4])
@pytest.mark.parametrize("layout", ["legacy", "devices"])
@pytest.mark.parametrize("as_json", [False, True])
def test_inspection_reads_asymmetric_per_chip_totals(deployment, count, layout, as_json):
    totals = tuple((slot + 1) * 1024 for slot in range(count))
    info = {"input": [], "output": []}
    if layout == "devices":
        info["mem_usage"] = {
            "total": sum(totals),
            "devices": [
                {"logical_device_id": slot, "device_id": slot + 7, "total": total}
                for slot, total in reversed(list(enumerate(totals)))
            ],
        }
    elif count == 1:
        info["mem_usage"] = {"total": totals[0]}
    else:
        info["models"] = {
            f"model_{slot}": {"mem_usage": {"total": total}}
            for slot, total in reversed(list(enumerate(totals)))
        }
    calls = []

    def load_model_info(path):
        calls.append(path)
        return json.dumps(info) if as_json else info

    sdk = SimpleNamespace(runtime=SimpleNamespace(load_model_info=load_model_info))
    name = "h3_text_refiner_base"
    path = Path("unused.hmm" if count == 1 else "unused.hmms")
    entries = {name: {"path": path, "devices": tuple(range(3, 3 + count))}}
    metadata = dict(
        graphs={name: {"input_names": [], "output_names": []}},
        video_decoder_graphs=[],
        draft_size=[384, 672],
        draft_frames=124,
        refiner_frames=121,
        fps=24,
        single_chip=count == 1,
        dual_chip=count == 2,
    )
    deployment.inspect_hmm_entries(entries, metadata, sdk)
    assert entries[name]["memory_bytes"] == totals
    assert calls == [str(path)]


@pytest.mark.parametrize(
    "info,count",
    [
        ({"mem_usage": {"total": 100}}, 2),
        ({"mem_usage": {"estimate_available": False}}, 2),
        ({}, 1),
    ],
)
def test_aggregate_or_absent_memory_is_not_divided(deployment, info, count):
    assert deployment._sdk_memory_totals(info, count) is None


@pytest.mark.parametrize(
    "info,count",
    [
        ({"mem_usage": {"total": 0}}, 1),
        ({"mem_usage": {"total": -1}}, 1),
        ({"models": {"only": {"mem_usage": {"total": 100}}}}, 2),
        ({"models": {"only": {}}}, 1),
        ({"mem_usage": {"devices": [{"logical_device_id": 1, "total": 100}]}}, 1),
    ],
)
def test_invalid_memory_metadata_is_rejected(deployment, info, count):
    with pytest.raises(ValueError, match="Invalid SDK per-chip memory metadata"):
        deployment._sdk_memory_totals(info, count)


def test_dual_chip_missing_sdk_memory_fails_before_static_fallback(deployment):
    name = "h3_text_refiner_base"
    info = {"input": [], "output": []}
    sdk = SimpleNamespace(runtime=SimpleNamespace(load_model_info=lambda path: info))
    metadata = dict(
        graphs={name: {"input_names": [], "output_names": []}},
        video_decoder_graphs=[], draft_size=[384, 672],
        draft_frames=124, refiner_frames=121, fps=24, dual_chip=True,
    )
    entries = {name: {"path": Path("unused.hmm"), "devices": (3,)}}
    with pytest.raises(ValueError, match="SDK load_model_info did not return"):
        deployment.inspect_hmm_entries(entries, metadata, sdk)
