# Copyright (c) 2026 HOUMO AI
#
# File: test_sol_h3_model_specs.py
# Description:
#   Validate Sol-H3 variant selection, download paths and source asset
#   separation without downloading weights or creating device sessions.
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

import importlib.util
from pathlib import Path
import subprocess

import pytest
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "models/media_gen/minimax-h3"
CONFIGS = sorted((EXAMPLE / "configs").glob("sol-h3-*.yml"))


@pytest.fixture
def downloader(monkeypatch):
    monkeypatch.setenv("HOUMO_TARGET", "xh2")
    monkeypatch.syspath_prepend(str(ROOT / "utils/python"))
    monkeypatch.syspath_prepend(str(EXAMPLE))
    spec = importlib.util.spec_from_file_location(
        "sol_h3_get_model", EXAMPLE / "get_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_houmo_version", lambda: "test-version")
    monkeypatch.setattr(module, "stage_quant_assets", lambda *args, **kwargs: None)
    return module


def assert_demo_asset_download(call, download_dir):
    cfg, kind, cache, destination, source = call
    assert cfg["default_files"] == ["models/dataset/sol-h3-hmm-demo-assets-20261116.zip"]
    assert "modelscope_repo" not in cfg
    assert kind == "hmm"
    assert cache == str(Path(download_dir).resolve())


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("kind", ["raw", "hmm"])
def test_each_config_downloads_its_registered_variant(
    downloader, monkeypatch, tmp_path, path, kind
):
    # Configuration matching must work outside the example directory.
    monkeypatch.chdir(tmp_path)
    calls = []
    monkeypatch.setattr(
        downloader, "hmatc_get_file", lambda *args: (calls.append(args), {"ret": True})
    )
    staged = []
    monkeypatch.setattr(downloader, "stage_quant_assets", lambda *args, **kwargs: staged.append((args, kwargs)))
    prepared = []
    monkeypatch.setattr(
        downloader,
        "prepare_quant_inputs",
        lambda *args, **kwargs: prepared.append((args, kwargs)),
    )
    downloader.main(["--config", str(path), "--type", kind])
    cfg, file_type, _, extract_dir, source = calls[0]
    _, name, size, entry = downloader._load_model_spec(
        str(EXAMPLE / "model_specs.yml"), None, None, str(path)
    )
    portrait = "portrait" in path.name
    duration = 15 if "-15s-" in path.name else 5
    assert size == "33b"
    assert name == cfg["model_name"] == "minimax-h3"
    assert cfg["model_info"]["model_size"] == size
    expected_suffix = f"{'portrait' if portrait else 'landscape'}-{duration}s-{'768x1344' if portrait else '1344x768'}"
    assert entry["hmm_suffix"] == cfg["model_info"]["hmm_suffix"] == expected_suffix
    assert cfg["model_info"]["ndevice"] == 2
    assert entry["duration"] == duration
    assert (entry["video_width"], entry["video_height"]) == (
        (768, 1344) if portrait else (1344, 768)
    )
    assert file_type == kind
    if kind == "raw":
        assert len(calls) == 1
        assert "default_files" not in cfg
        assert cfg["raw_files"] == {
            "raw_path": "models/raw/other/sol-h3-hmquant-assets-20261116.zip"
        }
        assert "raw_files" not in entry
        assert calls[0][2] == "."
        input_dir = (EXAMPLE / yaml.safe_load(path.read_text())["model"]["model_dir"]).resolve()
        assets_dir = downloader.quant_assets_dir(input_dir)
        assert Path(extract_dir) == assets_dir
        assert staged == [((str(input_dir), assets_dir), {"calibration_assets": assets_dir / entry["calibration_assets"] if entry.get("calibration_assets") else None})]
        assert len(prepared) == 1
        assert prepared[0][0][0] == path
        assert prepared[0][1]["base_dir"] == EXAMPLE
        assert prepared[0][1]["model_dir"] == input_dir
        assert prepared[0][1]["assets_dir"] == assets_dir
        assert prepared[0][0][1] == dict(
            zip(
                cfg["modelscope_repo"]["repo_ids"], cfg["modelscope_repo"]["local_dirs"]
            )
        )
        assert source == "jfrog"
        assert len(cfg["modelscope_repo"]["repo_ids"]) == 6
        assert cfg["modelscope_repo"]["local_dirs"] == [
            str((tmp_path / repo.rsplit("/", 1)[-1]).resolve())
            for repo in cfg["modelscope_repo"]["repo_ids"]
        ]
    else:
        assert len(calls) == 1
        assert_demo_asset_download(calls[0], ".")
        assert staged == []
        assert prepared == []
        assert source == "jfrog"
        assert "modelscope_repo" not in cfg
        hmatc = yaml.safe_load(path.read_text())
        assert Path(extract_dir) == EXAMPLE / hmatc["save_dir"] / "xh2"


@pytest.mark.parametrize("args", [
    ["--resolution", "1920x1080"], ["--duration", "10s"],
    ["--unknown-option"],
])
def test_invalid_video_options_fail_before_download(downloader, monkeypatch, args):
    monkeypatch.setattr(downloader, "hmatc_get_file", lambda *a: pytest.fail("must not download"))
    with pytest.raises(SystemExit):
        downloader.main(args)


@pytest.mark.parametrize("option", ["-c", "--config", "--config_path", "--config-path"])
def test_common_parser_accepts_config_and_preserves_other_flags(option):
    script = """source "$1"
CONFIG_PATH="default.yml"
parse_args "$2" "a config.yml" -s quant,build --skip_download
printf '%s\\n' "$CONFIG_PATH" "$CONFIG_PATH_EXPLICIT" "$STEP" "$SKIP_DOWNLOAD"
"""
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            script,
            "bash",
            str(ROOT / "models/test_common.sh"),
            option,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["a config.yml", "true", "quant,build", "true"]


@pytest.mark.parametrize(
    "args", [["-c"], ["--config", ""], ["--config", "--skip_download"]]
)
def test_common_parser_rejects_missing_config(args):
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'source "$1"; shift; parse_args "$@"',
            "bash",
            str(ROOT / "models/test_common.sh"),
            *args,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Missing model config YAML path" in result.stderr


def test_common_parser_preserves_default_config():
    result = subprocess.run(
        [
            "bash",
            "-eu",
            "-c",
            'source "$1"; CONFIG_PATH=default.yml; parse_args -s build; echo "$CONFIG_PATH $CONFIG_PATH_EXPLICIT"',
            "bash",
            str(ROOT / "models/test_common.sh"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "default.yml false"


def test_default_variant_and_download_override(downloader, monkeypatch, tmp_path):
    calls, prepared = [], []
    monkeypatch.setattr(downloader, "hmatc_get_file", lambda *args: (calls.append(args), {"ret": True}))
    monkeypatch.setattr(downloader, "prepare_quant_inputs", lambda *args, **kwargs: prepared.append(args))
    destination = tmp_path / "download root"
    downloader.main(["--type", "raw", "--download_dir", str(destination)])
    cfg = calls[0][0]
    assert cfg["model_info"]["hmm_suffix"] == "landscape-5s-1344x768"
    repositories = cfg["modelscope_repo"]
    assert repositories["local_dirs"] == [
        str(destination / repo.rsplit("/", 1)[-1]) for repo in repositories["repo_ids"]
    ]
    assert calls[0][2] == str(destination)
    assert prepared[0][0] == EXAMPLE / "configs/sol-h3-landscape-5s-1344x768.yml"
    assert prepared[0][1] == dict(zip(repositories["repo_ids"], repositories["local_dirs"]))


@pytest.mark.parametrize("kind,source", [("raw", "jfrog"), ("hmm", "modelscope")])
def test_explicit_download_arguments_take_precedence(downloader, monkeypatch, tmp_path, kind, source):
    monkeypatch.chdir(tmp_path)
    calls, prepared = [], []
    monkeypatch.setattr(downloader, "hmatc_get_file", lambda *args: (calls.append(args), {"ret": True}))
    monkeypatch.setattr(downloader, "prepare_quant_inputs", lambda *args, **kwargs: prepared.append(kwargs))
    downloader.main([
        "--type", kind, "--download_dir", "chosen downloads", "--extract_dir", "chosen assets",
        "--source_type", source, "--ndevice", "1", "--ncore", "1", "--quant_type", "w16a16",
    ])
    cfg, file_type, download_dir, extract_dir, selected_source = calls[0]
    assert (file_type, selected_source) == (kind, source)
    assert download_dir == (
        str(tmp_path / "chosen downloads") if kind == "hmm" else "chosen downloads"
    )
    assert cfg["model_info"]["ndevice"] == cfg["model_info"]["ncore"] == 1
    assert cfg["model_info"]["quant_type"] == "w16a16"
    if kind == "raw":
        assert prepared[0]["model_dir"] == tmp_path / "chosen assets"
        assert Path(extract_dir) == tmp_path / "chosen assets-assets"
        assert prepared[0]["assets_dir"] == Path(extract_dir)
    else:
        assert extract_dir == str(tmp_path / "chosen assets")
        assert prepared == []
        assert len(calls) == 1
        assert_demo_asset_download(calls[0], "chosen downloads")


def test_unknown_config_fails_before_download(downloader, monkeypatch, tmp_path):
    monkeypatch.setattr(downloader, "hmatc_get_file", lambda *args: pytest.fail("must not download"))
    with pytest.raises(ValueError, match="not registered"):
        downloader.main(["--config", str(tmp_path / "unknown.yml")])


def test_hmm_demo_assets_stay_beside_prompts_with_custom_destinations(
    downloader, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    calls = []

    def download(*args):
        assert Path.cwd() == EXAMPLE
        calls.append(args)
        return None, {"ret": True}

    monkeypatch.setattr(downloader, "hmatc_get_file", download)
    downloader.main([
        "--type", "hmm", "--download_dir", "zip cache", "--extract_dir", "compiled models",
    ])
    assert Path.cwd() == tmp_path
    assert len(calls) == 1
    assert_demo_asset_download(calls[0], "zip cache")
    assert calls[0][3] == str(tmp_path / "compiled models")


def test_hmm_demo_asset_download_failure_is_reported(downloader, monkeypatch):
    calls = []

    def download(*args):
        calls.append(args)
        return None, {"ret": False, "default_files": [""]}

    monkeypatch.setattr(downloader, "hmatc_get_file", download)
    with pytest.raises(SystemExit) as error:
        downloader.main(["--type", "hmm"])
    assert error.value.code == 1
    assert len(calls) == 1
    assert_demo_asset_download(calls[0], ".")


def test_hmm_download_exception_restores_working_directory(downloader, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def download(*args):
        assert Path.cwd() == EXAMPLE
        raise OSError("download failed")

    monkeypatch.setattr(downloader, "hmatc_get_file", download)
    with pytest.raises(OSError, match="download failed"):
        downloader.main(["--type", "hmm"])
    assert Path.cwd() == tmp_path
