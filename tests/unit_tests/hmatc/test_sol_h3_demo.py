# Copyright (c) 2026 HOUMO AI
#
# File: test_sol_h3_demo.py
# Description:
#   Validate Sol-H3 demo directory resolution and compiled-model names
#   without loading model weights or creating GPU/device sessions.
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

import importlib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "models/media_gen/minimax-h3"
CONFIGS = sorted((EXAMPLE / "configs").glob("sol-h3-*.yml"))


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    for key in ("HMATC_SAVE_DIR", "HMATC_BUILD_INPUT_DIR", "HMATC_BUILD_OUTPUT_DIR"):
        monkeypatch.delenv(key, raising=False)
    return (
        importlib.import_module("demo_sol_h3"),
        importlib.import_module("sol_h3_py.deployment"),
        importlib.import_module("sol_h3_py.config"),
    )


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_demo_config_locates_artifacts_and_defaults_to_dual_chip(
    modules, monkeypatch, path
):
    monkeypatch.chdir(EXAMPLE)
    args = modules[0].parse_args(["--config", str(path)])
    config = yaml.safe_load(path.read_text())
    assert args.hmm_dir == EXAMPLE / config["save_dir"] / "xh2"
    assert not hasattr(args, "artifact_dir")
    assert args.device_ids == [0, 1]
    assert all(
        config["build"]["components"][name]["ndevice"] == 2
        for name in (
            "h3_denoiser_base",
            "h3_denoiser_ref",
            "ltx_denoiser",
            "h3_feature_00_50",
        )
    )


def test_demo_ignores_hmatc_environment_and_prefers_explicit_directory(
    modules, monkeypatch, tmp_path
):
    monkeypatch.setenv("HMATC_BUILD_INPUT_DIR", str(tmp_path / "host"))
    monkeypatch.setenv("HMATC_BUILD_OUTPUT_DIR", str(tmp_path / "hmm"))
    monkeypatch.setenv("HMATC_SAVE_DIR", str(tmp_path / "save"))
    monkeypatch.chdir(EXAMPLE)
    args = modules[0].parse_args(["-c", str(CONFIGS[0])])
    config = yaml.safe_load(CONFIGS[0].read_text())
    assert args.hmm_dir == EXAMPLE / config["save_dir"] / "xh2"
    explicit = modules[0].parse_args(
        [
            "-c",
            str(CONFIGS[0]),
            "--hmm-dir",
            str(tmp_path / "other-hmm"),
        ]
    )
    assert explicit.hmm_dir == tmp_path / "other-hmm"


def test_demo_default_hmm_directory(modules):
    args = modules[0].parse_args([])
    assert args.hmm_dir == EXAMPLE / "output/landscape_5s/xh2"


def test_demo_rejects_removed_artifact_directory(modules, tmp_path):
    with pytest.raises(SystemExit) as error:
        modules[0].parse_args(["--artifact-dir", str(tmp_path)])
    assert error.value.code == 2


@pytest.mark.parametrize("use_config", [False, True])
def test_demo_reads_host_resources_inside_selected_hmm_directory(
    modules, monkeypatch, tmp_path, use_config
):
    demo = modules[0]
    monkeypatch.setenv("HMATC_BUILD_INPUT_DIR", str(tmp_path / "other-host"))
    selected = tmp_path / "models/xh2"
    config = yaml.safe_load(CONFIGS[0].read_text())
    config["save_dir"] = str(tmp_path / "models")
    config_path = tmp_path / "config.yml"
    config_path.write_text(yaml.safe_dump(config))
    cli = (
        ["--config", str(config_path)]
        if use_config
        else ["--hmm-dir", str(selected)]
    )
    args = demo.parse_args(cli)
    monkeypatch.setattr(demo, "parse_args", lambda: args)
    roots = []

    class StopBeforeInference(Exception):
        pass

    def read_metadata(root):
        roots.append(root)
        raise StopBeforeInference

    monkeypatch.setattr(demo, "read_host_metadata", read_metadata)
    with pytest.raises(StopBeforeInference):
        demo.main()
    assert roots == [selected / "hmquant"]


def fixture_bundle(path):
    portrait = "portrait" in path.name
    long = "-15s-" in path.name
    height, width = (672, 384) if portrait else (384, 672)
    names = [
        "h3_feature_00_50",
        "h3_denoiser_base",
        "ltx_denoiser",
        "h3_to_ltx",
        f"h3_reference_encode_base_t1_h{height}_w{width}",
        "ltx_video_decode_t8" if long else "ltx_video_decode",
    ]
    meta = dict(
        draft_size=[height, width],
        refiner_size=[height * 2, width * 2],
        draft_frames=362 if long else 124,
        refiner_frames=361 if long else 121,
        fps=24,
        graphs={name: {} for name in names},
    )
    return names, meta


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("style", ["hmatc", "legacy", "unprefixed"])
def test_demo_resolves_new_and_old_dual_chip_names(modules, tmp_path, path, style):
    names, meta = fixture_bundle(path)
    config = modules[2]
    portrait = "portrait" in path.name
    long = "-15s-" in path.name
    table = (
        (
            config.HMM_COMPONENTS_15S_PORTRAIT_2CHIP
            if long
            else config.HMM_COMPONENTS_5S_PORTRAIT_2CHIP
        )
        if portrait
        else config.HMM_COMPONENTS_5S_2CHIP
    )
    plan = {}
    for name in names:
        stem, count = table[name]
        suffix = ".hmms" if count > 1 else ".hmm"
        prefix = {
            "hmatc": "sol-h3_" + name,
            "legacy": "minimax-h3-33b_" + stem,
            "unprefixed": name,
        }[style]
        (tmp_path / (prefix + suffix)).touch()
        plan[name] = dict(enable_build=True, ndevice=count)
    if style == "hmatc":
        (tmp_path / "effective_build.yaml").write_text(
            yaml.safe_dump({"build": {"components": plan}})
        )
    entries = modules[1].read_hmm_entries(tmp_path, meta, names, [6, 7])
    assert len(entries) == len(names)
    assert entries["h3_feature_00_50"]["devices"] == (6, 7)
    assert entries["h3_denoiser_base"]["devices"] == (6, 7)
    assert all(entry["path"].is_file() for entry in entries.values())
    if style == "hmatc":
        for name in names:
            assert entries[name]["path"].name.startswith("sol-h3_" + name)
        # Existing ambiguity detection must remain strict.
        name = "h3_to_ltx"
        (tmp_path / (name + ".hmm")).touch()
        with pytest.raises(FileNotFoundError, match="exactly one"):
            modules[1].read_hmm_entries(tmp_path, meta, names, [6, 7])


@pytest.mark.parametrize("count", [True, 3, 4])
def test_effective_build_rejects_invalid_or_unavailable_chip_count(
    modules, tmp_path, count
):
    name = "h3_feature_00_50"
    (tmp_path / "effective_build.yaml").write_text(
        yaml.safe_dump(
            {"build": {"components": {name: dict(enable_build=True, ndevice=count)}}}
        )
    )
    _, meta = fixture_bundle(CONFIGS[0])
    with pytest.raises(ValueError):
        modules[1].read_hmm_entries(tmp_path, meta, [name], [0, 1])
