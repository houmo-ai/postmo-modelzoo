# Copyright (c) 2026 HOUMO AI
#
# File: test_sol_h3_quant.py
# Description:
#   Validate HMATC static profile selection and Sol-H3 quantization examples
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

from copy import deepcopy
from pathlib import Path
import json
import os
import subprocess
from types import SimpleNamespace
import sys

import pytest
import yaml

from hmatc.lm_runner import XH2LmRunner
from hmatc.model_commands import build_hmatc_description

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "models/media_gen/minimax-h3"
CONFIGS = sorted((EXAMPLE / "configs").glob("sol-h3-*.yml"))


@pytest.fixture
def runner(tmp_path, monkeypatch):
    for name in (
        "HMATC_SAVE_DIR",
        "HMATC_QUANT_OUTPUT_DIR",
        "HMATC_QUANT_INPUT_DIR",
        "HMATC_BUILD_INPUT_DIR",
        "HMATC_BUILD_OUTPUT_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    source = tmp_path / "source"
    source.mkdir()
    return XH2LmRunner(
        {
            "save_dir": str(tmp_path / "output"),
            "model": {"model_id": "sol-h3", "model_dir": str(source)},
            "quant": {"method": "auto"},
        }
    )


@pytest.fixture
def catalog_description():
    return {
        "quant_methods": ["autoround"],
        "default_precision": {"weight": "w4", "activation": "a8"},
        "supported_precisions": [{"weight": "w4", "activation": "a8"}],
    }


def test_omitted_profile_preserves_existing_request(runner, catalog_description):
    request, mode = runner.resolve_model_build_request(
        "sol-h3", {}, catalog_description, "cuda:0"
    )
    assert "profile" not in request
    assert "quant_method" not in request  # auto follows the registered workflow
    assert mode == "quantize_and_export"


@pytest.mark.parametrize("value", [None, "", " ", True, 5, "unknown"])
def test_invalid_profile_is_rejected_before_build(runner, value):
    runner.quant_cfg["profile"] = value
    with pytest.raises(SystemExit):
        runner.resolve_profile({"profile": {"choices": ["small", "large"]}})


def test_profile_is_rejected_for_models_without_profiles(runner):
    runner.quant_cfg["profile"] = "large"
    with pytest.raises(SystemExit):
        runner.resolve_profile({})


@pytest.mark.parametrize("choices", [None, [], "large", [1], [""]])
def test_invalid_catalog_profile_description_is_rejected(runner, choices):
    runner.quant_cfg["profile"] = "large"
    with pytest.raises(SystemExit):
        runner.resolve_profile({"profile": {"choices": choices}})


def test_model_command_exposes_catalog_profile():
    profiles = {"default": "small", "choices": ["small", "large"]}
    result = build_hmatc_description(
        {"model_id": "example"}, {"model_dir": {"required": True}, "profile": profiles}
    )
    assert result["quant"]["profile"] == profiles


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_each_example_uses_real_registered_contract(runner, path):
    api = pytest.importorskip("xhmodel_merak.model_build")
    cfg = yaml.safe_load(path.read_text())
    assert cfg["version"] == 2 and cfg["target"] == "xh2"
    assert cfg["model"]["model_id"] == "sol-h3"
    runner.quant_cfg = cfg["quant"]
    parameters = api.describe_model("sol-h3")
    description = api.describe_model("sol-h3", full=True)
    request, mode = runner.resolve_model_build_request(
        "sol-h3", parameters, description, "cuda:0"
    )
    assert request["profile"] == cfg["quant"]["profile"]
    assert request["profile"] in parameters["profile"]["choices"]
    assert request["precision"] == {"weight": "w4", "activation": "a8"}
    assert request["deployment_precision"] == {"video": "w8a8_sefp"}
    assert request["model_dir"] == runner.model_dir
    assert mode == "quantize_and_export"
    assert "low_memory" not in request


def test_four_distinct_static_outputs_and_profiles():
    assert len(CONFIGS) == 4
    configs = [yaml.safe_load(p.read_text()) for p in CONFIGS]
    assert len({c["save_dir"] for c in configs}) == 4
    assert len({c["quant"]["profile"] for c in configs}) == 4
    assert all(c["model"]["model_dir"].endswith("sol-h3-models") for c in configs)


def test_quant_dispatches_selected_profile_to_public_build_api(
    runner, catalog_description, monkeypatch
):
    """Exercise quant() through publication, mocking only the heavyweight API."""
    runner.quant_cfg["profile"] = "portrait-15s"
    called = []
    parameters = {"profile": {"choices": ["portrait-15s"]}}

    def describe_model(model_id, full=False):
        assert model_id == "sol-h3"
        return deepcopy(catalog_description if full else parameters)

    def build_model(**request):
        called.append(request)
        Path(request["output_dir"]).mkdir(parents=True)
        return SimpleNamespace(
            output_dir=request["output_dir"],
            quant_artifact=None,
            quant_method="autoround",
            precision=SimpleNamespace(
                to_dict=lambda: {"weight": "w4", "activation": "a8"}
            ),
        )

    api = SimpleNamespace(
        build_model=build_model,
        describe_model=describe_model,
        list_models=lambda: [{"model_id": "sol-h3"}],
    )
    monkeypatch.setitem(sys.modules, "xhmodel_merak.model_build", api)
    monkeypatch.setattr(runner, "configure_autoround_pythonpath", lambda: None)
    result = runner.quant(device="cuda:0")
    assert len(called) == 1
    assert called[0]["profile"] == "portrait-15s"
    assert called[0]["device"] == "cuda:0"
    assert called[0]["quant_output_dir"].endswith("quantized_model")
    assert result.output_dir == runner.quant_output_dir


def test_gemma4_request_keeps_existing_behavior(runner):
    api = pytest.importorskip("xhmodel_merak.model_build")
    cfg = yaml.safe_load(
        (ROOT / "models/vlm/gemma4/configs/gemma4-e2b.yml").read_text()
    )
    runner.quant_cfg = cfg["quant"]
    request, mode = runner.resolve_model_build_request(
        "gemma4-e2b",
        api.describe_model("gemma4-e2b"),
        api.describe_model("gemma4-e2b", full=True),
        "cuda:0",
    )
    assert "profile" not in request
    assert request["prefill_chunk_length"] == 320
    assert request["context_length"] == 131072
    assert mode == "quantize_and_export"


def _shell_example(tmp_path):
    """Use the real common parser/dispatcher, replacing installation and GPU work."""
    script = tmp_path / "test.sh"
    script.write_text((EXAMPLE / "test.sh").read_text())
    (tmp_path / "requirements.txt").touch()
    for relative in ("hmodel/gptqmodel", "hmodel/gptqmodel/third_party/auto-round"):
        source = tmp_path / "backend_sources" / relative
        source.mkdir(parents=True, exist_ok=True)
        (source / "setup.py").touch()
    (tmp_path / "model_specs.yml").write_text((EXAMPLE / "model_specs.yml").read_text())
    configs = tmp_path / "configs"
    configs.mkdir()
    for source in CONFIGS:
        (configs / source.name).write_text(source.read_text())
    (tmp_path / "test_common.sh").write_text(
        f'source "{ROOT / "models/test_common.sh"}"\n'
        "setup_python_venv() { TEST_VENV_ACTIVE=1; "
        'TEST_VENV_PYTHON="$SCRIPT_DIR/python_stub"; }\n'
        "check_step_python_packages() { :; }\n"
        "check_gpu() { :; }\n"
        'export HOUMO_EXAMPLES_PATH="$SCRIPT_DIR/backend_sources"\n'
        'cleanup_python_venv() { echo cleanup >> "$SCRIPT_DIR/cleanup.log"; TEST_VENV_ACTIVE=0; }\n'
    )
    stub = tmp_path / "python_stub"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        'if sys.argv[1:3] == ["-m", "pip"]:\n'
        '    Path(__file__).with_name("editable_install.json").write_text(json.dumps({"args": sys.argv[1:], "build_cuda_ext": os.environ.get("BUILD_CUDA_EXT")}))\n'
        '    sys.exit(0)\n'
        'Path(__file__).with_name("command.json").write_text(json.dumps(sys.argv[1:]))\n'
        'with Path(__file__).with_name("commands.jsonl").open("a") as f: f.write(json.dumps(sys.argv[1:]) + "\\n")\n'
        'sys.exit(int(os.environ.get("HMATC_TEST_EXIT", "0")))\n'
    )
    stub.chmod(0o755)
    return script


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shell_quant_uses_selected_config_and_venv(tmp_path, path):
    script = _shell_example(tmp_path)
    # Run outside the example directory to check cwd/config resolution.
    result = subprocess.run(
        [
            "bash",
            str(script),
            "-s",
            "quant",
            "--skip_download",
            "-c",
            f"configs/{path.name}",
        ],
        cwd=tmp_path.parent,
        env={**os.environ, "HOUMO_TARGET": "xh2"},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((tmp_path / "command.json").read_text()) == [
        "-m",
        "hmatc",
        "quant",
        "-c",
        f"configs/{path.name}",
    ]
    install = json.loads((tmp_path / "editable_install.json").read_text())
    assert install["build_cuda_ext"] == "0"
    assert install["args"] == [
        "-m", "pip", "install", "--no-deps", "--no-build-isolation",
        "-e", str(tmp_path / "backend_sources/hmodel/gptqmodel"),
        "-e", str(tmp_path / "backend_sources/hmodel/gptqmodel/third_party/auto-round"),
    ]
    assert (tmp_path / "cleanup.log").read_text().splitlines() == ["cleanup"]


def test_shell_quant_failure_preserves_exit_code_and_cleans_up(tmp_path):
    script = _shell_example(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "-s", "quant", "--skip_download"],
        env={**os.environ, "HOUMO_TARGET": "xh2", "HMATC_TEST_EXIT": "23"},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 23
    assert (tmp_path / "cleanup.log").read_text().strip() == "cleanup"


def test_shell_missing_config_fails_before_environment_setup(tmp_path):
    script = _shell_example(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "-s", "quant", "-c", "missing.yml"],
        env={**os.environ, "HOUMO_TARGET": "xh2"},
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "config file not found" in result.stderr
    assert not (tmp_path / "command.json").exists()
    assert not (tmp_path / "cleanup.log").exists()


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shell_quant_build_share_config(tmp_path, path):
    script = _shell_example(tmp_path)
    selected = f"configs/{path.name}"
    result = subprocess.run(
        ["bash", str(script), "-s", "quant,build", "--skip_download", "-c", selected],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    commands = [json.loads(line) for line in (tmp_path / "commands.jsonl").read_text().splitlines()]
    assert commands[0] == ["-m", "hmatc", "quant", "-c", selected]
    assert commands[1][:5] == ["-m", "hmatc", "build", "-c", selected]
    assert len(commands[1]) == 5
    assert yaml.safe_load(path.read_text())["build"]["parallel_jobs"] == 8
    assert len(commands) == 2


def test_shell_failed_quant_does_not_start_build(tmp_path):
    script = _shell_example(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "-s", "quant,build", "--skip_download"],
        env={**os.environ, "HOUMO_TARGET": "xh2", "HMATC_TEST_EXIT": "23"},
        text=True, capture_output=True,
    )
    assert result.returncode == 23
    commands = (tmp_path / "commands.jsonl").read_text().splitlines()
    assert len(commands) == 1
    assert json.loads(commands[0])[2] == "quant"


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shell_download_and_quant_select_same_config(tmp_path, path):
    script = _shell_example(tmp_path)
    selected = f"configs/{path.name}"
    result = subprocess.run(
        ["bash", str(script), "-s", "quant", "-c", selected],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    commands = [json.loads(line) for line in (tmp_path / "commands.jsonl").read_text().splitlines()]
    assert commands == [
        ["get_model.py", "--model_name", "minimax-h3", "--model_size", "33b", "--config", selected, "--type", "raw"],
        ["-m", "hmatc", "quant", "-c", selected],
    ]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_shell_demo_download_uses_selected_config(tmp_path, path):
    script = _shell_example(tmp_path)
    selected = f"configs/{path.name}"
    result = subprocess.run(
        ["bash", str(script), "-s", "demo", "-c", selected],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    commands = [json.loads(line) for line in (tmp_path / "commands.jsonl").read_text().splitlines()]
    assert commands == [
        ["get_model.py", "--model_name", "minimax-h3", "--model_size", "33b", "--config", selected, "--type", "hmm"],
        ["demo_sol_h3.py", "--config", selected],
    ]


@pytest.mark.parametrize("step", ["build", "demo"])
def test_shell_non_quant_skips_editable_install(tmp_path, step):
    script = _shell_example(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "-s", step, "--skip_download"],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "editable_install.json").exists()


def test_gemma4_script_uses_shared_config_parser(tmp_path):
    script = _shell_example(tmp_path)
    script.write_text((ROOT / "models/vlm/gemma4/test.sh").read_text())
    selected = f"configs/{CONFIGS[0].name}"
    result = subprocess.run(
        ["bash", str(script), "-s", "quant", "--skip_download", "-c", selected],
        env={**os.environ, "HOUMO_TARGET": "xh2", "HOUMO_EXAMPLES_PATH": ""},
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((tmp_path / "command.json").read_text()) == ["-m", "hmatc", "quant", "-c", selected]


def test_gemma4_retains_model_config_exclusion(tmp_path):
    script = _shell_example(tmp_path)
    script.write_text((ROOT / "models/vlm/gemma4/test.sh").read_text())
    result = subprocess.run(
        ["bash", str(script), "--model", "/tmp/model", "-c", "config.yml"],
        text=True, capture_output=True,
    )
    assert result.returncode != 0
    assert "mutually exclusive" in result.stderr
    assert not (tmp_path / "command.json").exists()



def test_shell_raw_failure_stops_quant_and_build(tmp_path):
    script = _shell_example(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "-s", "quant,build"],
        env={**os.environ, "HOUMO_TARGET": "xh2", "HMATC_TEST_EXIT": "23"},
        text=True, capture_output=True,
    )
    assert result.returncode == 23
    commands = [json.loads(line) for line in (tmp_path / "commands.jsonl").read_text().splitlines()]
    assert len(commands) == 1
    assert commands[0][0] == "get_model.py"
    assert (tmp_path / "cleanup.log").read_text().strip() == "cleanup"


@pytest.mark.parametrize("resolution", ["1344x768", "768x1344"])
@pytest.mark.parametrize("duration", ["5s", "15s", "5", "15"])
def test_shell_video_options_bind_config_and_variant(tmp_path, resolution, duration):
    script = _shell_example(tmp_path)
    result = subprocess.run(
        ["bash", str(script), "-s", "demo", "--resolution", resolution, "--duration", duration],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    seconds = int(duration.removesuffix("s"))
    variants = yaml.safe_load((EXAMPLE / "model_specs.yml").read_text())["model_configs"]["minimax-h3"]["33b"]["variants"]
    [(variant, spec)] = [(name, spec) for name, spec in variants.items()
                        if spec["duration"] == seconds and f'{spec["video_width"]}x{spec["video_height"]}' == resolution]
    commands = [json.loads(line) for line in (tmp_path / "commands.jsonl").read_text().splitlines()]
    assert commands == [
        ["get_model.py", "--model_name", "minimax-h3", "--model_size", "33b", "--config", spec["config_path"], "--type", "hmm"],
        ["demo_sol_h3.py", "--config", spec["config_path"]],
    ]
    assert f"Selected variant: {variant}" in result.stdout


@pytest.mark.parametrize("args", [
    ["--resolution", "1920x1080"], ["--duration", "10s"],
    ["--resolution"], ["--duration"],
])
def test_shell_invalid_video_options_fail_before_setup(tmp_path, args):
    script = _shell_example(tmp_path)
    result = subprocess.run(["bash", str(script), *args],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True)
    assert result.returncode != 0
    assert "Error:" in result.stderr
    assert not (tmp_path / "commands.jsonl").exists()
    assert not (tmp_path / "cleanup.log").exists()


def test_shell_quant_build_alias_downloads_before_quant_and_build(tmp_path):
    script = _shell_example(tmp_path)
    result = subprocess.run(["bash", str(script), "--quant,build"],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    commands = [json.loads(line) for line in (tmp_path / "commands.jsonl").read_text().splitlines()]
    assert commands[0][0] == "get_model.py"
    assert commands[0][-2:] == ["--type", "raw"]
    assert commands[1][:3] == ["-m", "hmatc", "quant"]
    assert commands[2][:3] == ["-m", "hmatc", "build"]


def test_explicit_config_takes_precedence_over_video_defaults(tmp_path):
    script = _shell_example(tmp_path)
    selected = "configs/sol-h3-landscape-5s-1344x768.yml"
    result = subprocess.run(
        ["bash", str(script), "-s", "demo", "--skip_download", "--resolution", "768x1344", "-c", selected],
        env={**os.environ, "HOUMO_TARGET": "xh2"}, text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads((tmp_path / "command.json").read_text()) == ["demo_sol_h3.py", "--config", selected]
