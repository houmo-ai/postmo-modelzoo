# Copyright (c) 2026 HOUMO AI
#
# File: test_lm_build_parallel_jobs.py
# Description:
#  Unit tests for version-2 YAML build.parallel_jobs resolution.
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

"""Verify v2 YAML build.parallel_jobs is accepted and passed to compile kwargs."""

from copy import deepcopy

import pytest

from hmatc.lm_runner import BUILD_DEFAULTS, XH2LmRunner, default_build_parallel_jobs

pytestmark = pytest.mark.unit


def _base_config():
    """Return a valid resolved component config for a visual HMONNX."""
    config = deepcopy(BUILD_DEFAULTS)
    config["enable_build"] = True
    config["type"] = "hmonnx"
    return config


def _runner(build_cfg=None):
    cfg = {
        "save_dir": "output",
        "model": {"model_name": "gemma4", "model_size": "e2b"},
        "build": {} if build_cfg is None else build_cfg,
    }
    return XH2LmRunner(cfg)


def test_build_defaults_leave_parallel_jobs_unset():
    """Schema sentinel stays None so the half-core default is computed at resolve."""
    assert BUILD_DEFAULTS["parallel_jobs"] is None


@pytest.mark.parametrize(
    "physical_cores, expected",
    [(8, 4), (5, 2), (1, 1), (None, 1), (0, 1)],
)
def test_default_build_parallel_jobs_is_half_physical_cores(
    monkeypatch, physical_cores, expected
):
    """Unset jobs use half of physical cores, with a floor of 1."""
    monkeypatch.setattr(
        "hmatc.lm_runner.psutil.cpu_count", lambda logical=True: physical_cores
    )
    assert default_build_parallel_jobs() == expected


def test_top_level_parallel_jobs_is_accepted():
    """Top-level YAML build.parallel_jobs is no longer an unsupported field."""
    runner = _runner({"parallel_jobs": 8})
    runner.validate_build_config()
    resolved = runner.resolve_component_build_config("visual", "hmonnx")
    assert resolved["parallel_jobs"] == 8
    kwargs = XH2LmRunner.get_component_build_kwargs(resolved)
    assert kwargs["parallel_jobs"] == 8
    effective = XH2LmRunner.get_effective_component_config(
        resolved, "visual.onnx", "visual.hmm"
    )
    assert effective["parallel_jobs"] == 8


def test_component_parallel_jobs_overrides_top_level():
    """Component-level parallel_jobs wins over the top-level default."""
    runner = _runner(
        {
            "parallel_jobs": 8,
            "components": {"visual": {"parallel_jobs": 2}},
        }
    )
    runner.validate_build_config()
    resolved = runner.resolve_component_build_config("visual", "hmonnx")
    assert resolved["parallel_jobs"] == 2


def test_unset_parallel_jobs_uses_half_physical_cores(monkeypatch):
    """Omitted YAML field resolves to half of physical cores and is forwarded."""
    monkeypatch.setattr("hmatc.lm_runner.psutil.cpu_count", lambda logical=True: 8)
    runner = _runner()
    runner.validate_build_config()
    resolved = runner.resolve_component_build_config("visual", "hmonnx")
    assert resolved["parallel_jobs"] == 4
    kwargs = XH2LmRunner.get_component_build_kwargs(resolved)
    assert kwargs["parallel_jobs"] == 4
    effective = XH2LmRunner.get_effective_component_config(
        resolved, "visual.onnx", "visual.hmm"
    )
    assert effective["parallel_jobs"] == 4


def test_invalid_parallel_jobs_exits():
    """Non-positive parallel_jobs is rejected like other optional integer fields."""
    config = _base_config()
    config["parallel_jobs"] = 0
    with pytest.raises(SystemExit):
        XH2LmRunner.validate_component_build_config("visual", config)
