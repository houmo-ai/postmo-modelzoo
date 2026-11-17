# Copyright (c) 2026 HOUMO AI
#
# File: test_sol_h3_prepare.py
# Description:
#   Validate Sol-H3 asset isolation, source inventories and calibration
#   preparation without loading model weights or creating device sessions.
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
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
from PIL import Image
import yaml

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "models/media_gen/minimax-h3"


@pytest.fixture
def local_inputs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    module = importlib.import_module("prepare_quant_inputs")
    repos = {
        repo: tmp_path / "models" / repo.rsplit("/", 1)[-1]
        for repo in {entry[0] for entry in module.WEIGHTS.values()}
        | {"MiniMax/MiniMax-H3", "Efficient-Large-Model/H3-to-LTX-Latent-Adapter"}
    }
    for root in repos.values():
        root.mkdir(parents=True)
    for repo, relative in module.WEIGHTS.values():
        file = repos[repo] / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"weight fixture")
    h3 = repos["MiniMax/MiniMax-H3"]
    qwen = {
        "model_type": "qwen3_vl",
        "text_config": {"num_hidden_layers": 64, "max_position_embeddings": 1024},
    }
    for part in ("transformer", "transformer_ref", "text_encoder", "vae", "audio_vae"):
        directory = h3 / part
        directory.mkdir()
        (directory / "config.json").write_text(
            json.dumps(qwen if part == "text_encoder" else {})
        )
        (directory / "model.safetensors").write_bytes(b"weight fixture")
    for relative in (
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "processor/preprocessor_config.json",
    ):
        file = h3 / relative
        file.parent.mkdir(exist_ok=True)
        file.write_text("{}")
    adapter = repos["Efficient-Large-Model/H3-to-LTX-Latent-Adapter"]
    (adapter / "config.json").write_text("{}")
    (adapter / "model.safetensors").write_bytes(b"weight fixture")
    assets = tmp_path / "assets"
    assets.mkdir()
    (assets / "config.json").write_text('{"old": true}')
    (assets / "checkpoint-paths.json").write_text(
        json.dumps({**module.SOURCES, "h3_model": "/old/remote/path"})
    )
    downloaded = module.quant_assets_dir(assets)
    (downloaded / "reproduction/Sana/models/minimax_h3/Sol-H3-Spark").mkdir(parents=True)
    for package in ("ltx-core", "ltx-pipelines"):
        (downloaded / f"reproduction/LTX-2/packages/{package}/src").mkdir(parents=True)
    (downloaded / module.SOURCES["upscaler_source"]).write_text("# author source")
    cache = dict(
        schema_version=1,
        fingerprint="fixture",
        prompt="native fixed prompt",
        contexts={
            role: torch.zeros(1, dtype=torch.bfloat16).expand(1, 1024, channels)
            for role, channels in (("video", 4096), ("audio", 2048))
        },
    )
    torch.save(cache, downloaded / module.SOURCES["refiner_prompt_cache"])
    shutil.copy2(downloaded / module.SOURCES["refiner_prompt_cache"], assets / module.INPUT_PROMPT_CACHE)
    torch.save(
        [
            dict(
                input_ids=torch.ones(1, 4, dtype=torch.int64),
                attention_mask=torch.ones(1, 4, dtype=torch.int64),
            )
        ],
        assets / "calibration.pt",
    )
    (assets / "media").mkdir()
    Image.new("RGB", (1344, 1344)).save(assets / "media/first.png")
    (assets / "media/reference.mp4").write_bytes(b"media fixture")
    (assets / "calibration_inputs.json").write_text(
        json.dumps(
            {
                "i2va": {"image": "media/first.png"},
                "l2va": {"last_image": "media/first.png"},
                "fl2va": {"image": "media/first.png", "last_image": "media/first.png"},
                "ref2va": {
                    "references": [
                        {"kind": "image", "path": "media/first.png"},
                        {"kind": "video", "path": "media/reference.mp4"},
                    ]
                },
            }
        )
    )
    for name in ("calibration.pt", "calibration_inputs.json"):
        shutil.copy2(assets / name, downloaded / name)
    shutil.copytree(assets / "media", downloaded / "media")
    cfg = tmp_path / "config.yml"
    config = dict(
        version=2,
        target="xh2",
        save_dir="output/test",
        model=dict(model_id="sol-h3", model_dir="./assets"),
        quant=dict(profile="all-dense-384p-768p-5s"),
    )
    cfg.write_text(yaml.safe_dump(config))
    return module, cfg, assets, repos


def prepare(inputs):
    module, cfg, _, repos = inputs
    return module.prepare_quant_inputs(cfg, repos, base_dir=cfg.parent)


@pytest.mark.parametrize(
    "profile",
    [
        "all-dense-384p-768p-5s",
        "all-dense-384p-768p-15s",
        "all-dense-384p-768p-portrait-5s",
        "all-dense-384p-768p-portrait-15s",
    ],
)
def test_prepares_portable_index_and_identical_qwen_config(local_inputs, profile):
    module, cfg, assets, repos = local_inputs
    config = yaml.safe_load(cfg.read_text())
    config["quant"]["profile"] = profile
    cfg.write_text(yaml.safe_dump(config))
    assert prepare(local_inputs) == assets
    manifest = json.loads((assets / "checkpoint-paths.json").read_text())
    assert (assets / manifest["h3_model"]).resolve() == repos["MiniMax/MiniMax-H3"]
    for name in module.WEIGHTS:
        assert (assets / manifest[name]).is_file()
    assert (assets / "config.json").read_bytes() == (
        repos["MiniMax/MiniMax-H3"] / "text_encoder/config.json"
    ).read_bytes()
    assert all(not Path(value).is_absolute() for value in manifest.values())
    for name in module.AUTHOR_SOURCES:
        assert not (assets / manifest[name]).resolve().is_relative_to(assets)
    assert manifest["refiner_prompt_cache"] == module.INPUT_PROMPT_CACHE
    before = (assets / "checkpoint-paths.json").read_bytes()
    prepare(local_inputs)
    assert (assets / "checkpoint-paths.json").read_bytes() == before
    assert not (assets / "text_encoder").exists()  # Large weight trees stay in models/.


@pytest.mark.parametrize(
    "fault", ["shard", "lfs", "media", "source", "cache", "calibration"]
)
def test_incomplete_inputs_fail_without_changing_active_metadata(local_inputs, fault):
    module, _, assets, repos = local_inputs
    originals = {
        name: (assets / name).read_bytes()
        for name in ("config.json", "checkpoint-paths.json")
    }
    if fault == "shard":
        (
            repos["MiniMax/MiniMax-H3"] / "text_encoder/model.safetensors.index.json"
        ).write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
    elif fault == "lfs":
        repo, relative = module.WEIGHTS["transformer"]
        (repos[repo] / relative).write_bytes(
            b"version https://git-lfs.github.com/spec/v1"
        )
    elif fault == "media":
        (assets / "media/first.png").unlink()
    elif fault == "source":
        (module.quant_assets_dir(assets) / "reproduction/Sana/models/minimax_h3/Sol-H3-Spark").rmdir()
    elif fault == "cache":
        torch.save({"invalid": True}, assets / module.INPUT_PROMPT_CACHE)
    else:
        torch.save([], assets / "calibration.pt")
    with pytest.raises(ValueError, match="incomplete"):
        prepare(local_inputs)
    assert all(
        (assets / name).read_bytes() == value for name, value in originals.items()
    )


def test_portrait_keyframe_size_checked_before_publish(local_inputs):
    _, cfg, assets, _ = local_inputs
    config = yaml.safe_load(cfg.read_text())
    config["quant"]["profile"] = "all-dense-384p-768p-portrait-15s"
    cfg.write_text(yaml.safe_dump(config))
    Image.new("RGB", (2080, 1184)).save(assets / "media/first.png")
    with pytest.raises(ValueError, match="smaller than required 768x1344"):
        prepare(local_inputs)


@pytest.mark.parametrize("override_extract", [False, True])
def test_raw_download_success_runs_actual_preparation(local_inputs, monkeypatch, override_extract):
    module, cfg, assets, repos = local_inputs
    monkeypatch.syspath_prepend(str(ROOT / "utils/python"))
    monkeypatch.setenv("HOUMO_TARGET", "xh2")
    downloader = importlib.import_module("get_model")
    stages = []
    original_prepare = downloader.prepare_quant_inputs

    def prepared(*args, **kwargs):
        stages.append("prepare")
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(downloader, "prepare_quant_inputs", prepared)
    monkeypatch.setattr(downloader, "get_houmo_version", lambda: "test")
    monkeypatch.setattr(
        downloader, "hmatc_get_file", lambda *args: (None, {"ret": True})
    )
    spec = cfg.parent / "model_specs.yml"
    spec.write_text(
        yaml.safe_dump(
            dict(
                default_model_name="minimax-h3",
                default_model_size="33b",
                model_configs={
                    "minimax-h3": {
                        "33b": dict(
                            config_path="config.yml",
                            modelscope_repo=[
                                dict(repo_id=key, local_dir=str(value))
                                for key, value in repos.items()
                            ],
                        )
                    }
                },
            )
        )
    )
    extra_args = []
    if override_extract:
        target = cfg.parent / "explicit assets"
        module.quant_assets_dir(assets).rename(module.quant_assets_dir(target))
        assets.rename(target)
        assets = target
        extra_args = ["--extract_dir", str(assets)]
    monkeypatch.chdir(next(iter(repos.values())).parent)
    downloader.main(["--type", "raw", "--model_specs", str(spec), *extra_args])
    assert (assets / "config.json").read_bytes() == (
        repos["MiniMax/MiniMax-H3"] / "text_encoder/config.json"
    ).read_bytes()
    assert "/old/remote/path" not in (assets / "checkpoint-paths.json").read_text()
    assert stages == ["prepare"]
    monkeypatch.setattr(
        downloader, "hmatc_get_file", lambda *args: (None, {"ret": False})
    )
    monkeypatch.setattr(
        downloader,
        "prepare_quant_inputs",
        lambda *args, **kwargs: pytest.fail("failed download must not prepare"),
    )
    with pytest.raises(SystemExit):
        downloader.main(["--type", "raw", "--model_specs", str(spec)])


def test_creates_metadata_when_no_previous_inventory_exists(local_inputs):
    _, _, assets, _ = local_inputs
    (assets / "checkpoint-paths.json").unlink()
    (assets / "config.json").unlink()
    prepare(local_inputs)
    assert (assets / "checkpoint-paths.json").is_file()
    assert (assets / "config.json").is_file()


@pytest.mark.parametrize("seconds", [5, 15])
def test_portrait_supplement_is_applied_after_download_before_preparation(local_inputs, monkeypatch, seconds):
    _, config_path, assets, repos = local_inputs
    monkeypatch.syspath_prepend(str(ROOT / "utils/python"))
    monkeypatch.setenv("HOUMO_TARGET", "xh2")
    monkeypatch.chdir(next(iter(repos.values())).parent)
    downloader = importlib.import_module("get_model")
    config = yaml.safe_load(config_path.read_text())
    config["quant"]["profile"] = f"all-dense-384p-768p-portrait-{seconds}s"
    config_path.write_text(yaml.safe_dump(config))
    supplement = Path("assets/quant_calibration_portrait_15s")
    assert not (config_path.parent / supplement).exists()
    specs = config_path.parent / "model_specs.yml"
    specs.write_text(yaml.safe_dump(dict(
        default_model_name="minimax-h3", default_model_size="33b",
        model_configs={"minimax-h3": {"33b": dict(
            config_path=config_path.name, calibration_assets=str(supplement),
            modelscope_repo=[dict(repo_id=k, local_dir=str(v)) for k, v in repos.items()],
        )}},
    )))
    events = []
    def downloaded(*args):
        events.append("download")
        archive_root = Path(args[3])
        assert archive_root == local_inputs[0].quant_assets_dir(assets)
        (archive_root / supplement / "media").mkdir(parents=True)
        for name in ("first.png", "last.png"):
            Image.new("RGB", (2080, 1184)).save(archive_root / "media" / name)
            Image.new("RGB", (768, 1344)).save(archive_root / supplement / "media" / name)
        return None, {"ret": True}
    real_prepare = downloader.prepare_quant_inputs
    def prepared(*args, **kwargs):
        events.append("prepare")
        with Image.open(assets / "media/first.png") as image:
            assert image.size == (768, 1344)
        return real_prepare(*args, **kwargs)
    monkeypatch.setattr(downloader, "hmatc_get_file", downloaded)
    monkeypatch.setattr(downloader, "prepare_quant_inputs", prepared)
    monkeypatch.setattr(downloader, "get_houmo_version", lambda: "test")
    downloader.main(["--type", "raw", "--model_specs", str(specs)])
    assert events == ["download", "prepare"]
    assert (assets / "checkpoint-paths.json").is_file()


def test_author_imports_create_bytecode_without_changing_model_inventory(local_inputs):
    module, _, inputs, _ = local_inputs
    prepare(local_inputs)
    manifest = json.loads((inputs / "checkpoint-paths.json").read_text())
    author = inputs / manifest["upscaler_source"]

    def inventory():
        return {
            str(p.relative_to(inputs)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in inputs.rglob("*") if p.is_file()
        }

    before = inventory()
    environment = dict(os.environ)
    environment.pop("PYTHONDONTWRITEBYTECODE", None)
    environment.pop("PYTHONPYCACHEPREFIX", None)
    subprocess.run(
        [sys.executable, "-c", "import importlib.util,sys; "
         "sys.dont_write_bytecode=False; "
         "s=importlib.util.spec_from_file_location('author_fixture',sys.argv[1]); "
         "s.loader.exec_module(importlib.util.module_from_spec(s))", str(author)],
        check=True, env=environment,
    )
    assert list(author.parent.glob("__pycache__/*.pyc"))
    assert inventory() == before
    assert not list(inputs.rglob("*.pyc"))
    assert not list(inputs.rglob("*.py"))
    assert module.quant_assets_dir(inputs) in author.resolve().parents


def test_legacy_sources_are_preserved_outside_inputs_after_validation(local_inputs):
    module, _, inputs, _ = local_inputs
    legacy = inputs / "reproduction/Sana"
    legacy.mkdir(parents=True)
    saved = legacy / "local-notes.py"
    saved.write_text("# Preserve local author source changes")
    prepare(local_inputs)
    assert not (inputs / "reproduction").exists()
    backups = list(inputs.parent.glob(inputs.name + "-legacy-*/reproduction/Sana/local-notes.py"))
    assert len(backups) == 1
    assert backups[0].read_text() == "# Preserve local author source changes"
    manifest = json.loads((inputs / "checkpoint-paths.json").read_text())
    assert (inputs / manifest["sana_source"]).resolve() == (
        module.quant_assets_dir(inputs) / module.SOURCES["sana_source"]
    )
    prepare(local_inputs)
    assert len(list(inputs.parent.glob(inputs.name + "-legacy-*"))) == 1


def test_custom_external_source_is_retained_and_internal_source_is_rejected(local_inputs):
    _, _, inputs, _ = local_inputs
    external = inputs.parent / "custom-upscaler.py"
    external.write_text("# User-selected external implementation")
    manifest = json.loads((inputs / "checkpoint-paths.json").read_text())
    manifest["upscaler_source"] = str(external)
    (inputs / "checkpoint-paths.json").write_text(json.dumps(manifest))
    prepare(local_inputs)
    manifest = json.loads((inputs / "checkpoint-paths.json").read_text())
    assert (inputs / manifest["upscaler_source"]).resolve() == external
    internal = inputs / "inline-upscaler.py"
    internal.write_text("# Must be moved outside the fingerprinted inventory")
    manifest["upscaler_source"] = str(internal)
    (inputs / "checkpoint-paths.json").write_text(json.dumps(manifest))
    before = (inputs / "checkpoint-paths.json").read_bytes()
    with pytest.raises(ValueError, match="must be outside"):
        prepare(local_inputs)
    assert (inputs / "checkpoint-paths.json").read_bytes() == before
