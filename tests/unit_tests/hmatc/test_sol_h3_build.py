# Copyright (c) 2026 HOUMO AI
#
# File: test_sol_h3_build.py
# Description:
#   Validate compiler option forwarding and Sol-H3 compilation recipes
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

import json
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType

import onnx
from onnx import TensorProto, helper
import pytest
import yaml

from hmatc.lm_runner import XH2LmRunner
from hmatc.exec.xh2_exec import Xh2Exec

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "models/media_gen/minimax-h3"
CONFIGS = [
    EXAMPLE / "configs" / filename
    for filename in (
        "sol-h3-landscape-5s-1344x768.yml",
        "sol-h3-landscape-15s-1344x768.yml",
        "sol-h3-portrait-5s-768x1344.yml",
        "sol-h3-portrait-15s-768x1344.yml",
    )
]


def make_runner(tmp_path, build):
    runner = XH2LmRunner(
        {"save_dir": str(tmp_path), "model": {"model_id": "sol-h3"}, "build": build}
    )
    runner.validate_build_config()
    return runner


def test_options_inherit_override_without_mutation(tmp_path):
    build = {
        "build_kwargs": {"custom_flag": True, "mlir_compile_extra_args": {"a": 1}},
        "components": {"graph": {"build_kwargs": {"custom_flag": False}}},
    }
    original = deepcopy(build)
    runner = make_runner(tmp_path, build)
    resolved = runner.resolve_component_build_config("graph", "hmonnx")
    kwargs = runner.get_component_build_kwargs(resolved)
    assert kwargs["custom_flag"] is False
    assert kwargs["mlir_compile_extra_args"] == {"a": 1}
    kwargs["mlir_compile_extra_args"]["a"] = 2
    assert build == original
    assert resolved["build_kwargs"]["mlir_compile_extra_args"] == {"a": 1}
    assert (
        runner.get_effective_component_config(resolved, "x.onnx", "x.hmm")[
            "build_kwargs"
        ]
        == resolved["build_kwargs"]
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        [],
        "x",
        {1: True},
        {"": True},
        {"hmm_name": "renamed"},
        {"output": "elsewhere"},
        {"flag": float("nan")},
        {"flag": object()},
    ],
)
def test_invalid_options_rejected(tmp_path, value):
    with pytest.raises(SystemExit):
        make_runner(tmp_path, {"build_kwargs": value})
    with pytest.raises(SystemExit):
        make_runner(tmp_path, {"components": {"x": {"build_kwargs": value}}})


def test_structured_options_cannot_be_duplicated(tmp_path):
    runner = make_runner(tmp_path, {"build_kwargs": {"ncore": 4}})
    with pytest.raises(SystemExit):
        runner.get_component_build_kwargs(
            runner.resolve_component_build_config("x", "hmonnx")
        )


def test_missing_sharding_file_rejected(tmp_path):
    runner = make_runner(
        tmp_path,
        {"build_kwargs": {"device_sharding_config": str(tmp_path / "missing.json")}},
    )
    with pytest.raises(SystemExit):
        runner.resolve_component_build_config("x", "hmonnx")


def expected_components(path):
    """Return the logical components exported for this deployment profile."""
    portrait = "portrait" in path.stem
    long_clip = "-15s-" in path.stem
    canvas = "h672_w384" if portrait else "h384_w672"
    components = {
        "h3_denoiser_base",
        "h3_denoiser_ref",
        "ltx_denoiser",
        "h3_feature_00_50",
        "h3_text_refiner_base",
        "h3_text_refiner_ref",
        "h3_audio_decode",
        "h3_reference_audio_encode",
        f"h3_reference_encode_base_t1_{canvas}",
        f"h3_reference_encode_ref_t17_{canvas}",
        "h3_reference_encode_ref_t1_h448_w672",
        "h3_reference_encode_ref_t1_h672_w448",
        "h3_reference_encode_ref_t1_h512_w512",
        "ltx_audio_encode",
        "ltx_image_encode",
        "h3_to_ltx",
        "h3_upscale_t42",
        "h3_visual_p1280",
    }
    if portrait:
        components.add("h3_reference_encode_ref_t1_h384_w672")
    if long_clip:
        components.update(
            {"h3_upscale_t26", "h3_upscale_t52"}
            | {f"ltx_video_decode_t{frames}" for frames in (8, 16, 17)}
        )
    else:
        components.update({"h3_upscale_t20", "ltx_video_decode"})
    return components


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_compile_recipe_forwards_options_and_uses_logical_names(
    tmp_path, monkeypatch, path
):
    monkeypatch.chdir(EXAMPLE)
    cfg = yaml.safe_load(path.read_text())
    cfg["save_dir"] = str(tmp_path)
    runner = XH2LmRunner(cfg)
    inputs = Path(runner.build_input_dir)
    inputs.mkdir(parents=True)
    components = expected_components(path)
    manifest = {}
    for index, name in enumerate(sorted(components)):
        # Physical graph paths differ from the logical names used for HMM outputs.
        graph_path = inputs / f"graph_{index}.onnx"
        x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
        y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])], name, [x], [y]
        )
        onnx.save(helper.make_model(graph), graph_path)
        manifest[name] = {"path": graph_path.name, "type": "hmonnx"}
    (inputs / "export_meta_info.json").write_text(json.dumps(manifest))
    calls = {}

    def compiler(**kwargs):
        name = kwargs["hmm_name"].removeprefix("sol-h3_")
        calls[name] = kwargs
        extension = ".hmms" if kwargs["ndevice"] > 1 else ".hmm"
        output = Path(kwargs["output"]) / (kwargs["hmm_name"] + extension)
        output.touch()
        return str(output)

    monkeypatch.setattr(Xh2Exec, "build_from_hmonnx", compiler)
    results = runner.build()
    audit = yaml.safe_load(
        (Path(runner.build_output_dir) / "effective_build.yaml").read_text()
    )["build"]["components"]
    assert calls.keys() == results.keys() == audit.keys() == components

    sharded_denoisers = {"h3_denoiser_base", "h3_denoiser_ref", "ltx_denoiser"}
    for name, actual in calls.items():
        sharded = name in sharded_denoisers
        text_encoder = name == "h3_feature_00_50"
        video_decoder = name.startswith("ltx_video_decode")
        ndevice = 2 if sharded or text_encoder else 1
        assert actual["ndevice"] == ndevice, name
        assert actual["ncore"] == 2, name
        assert actual["flash_attn"] == 2, name
        assert actual["parallel_jobs"] == 8, name
        shared_subgraph = not video_decoder and name != "h3_to_ltx"
        assert actual["enable_common_subgraph"] is shared_subgraph, name
        assert actual["enable_xh2_stable_output"] is False, name
        assert actual.get("llm_opt", False) is text_encoder, name
        assert actual.get("subgraph_repeat_hint") == (-49 if sharded else None), name
        assert actual.get("device_sharding_config") == (
            str(EXAMPLE / "query_ffn_tp.json") if sharded else None
        ), name
        assert actual.get("mlir_compile_extra_args") == (
            {"subgraph-level": 1} if video_decoder else None
        ), name
        assert actual["hmm_name"] == f"sol-h3_{name}"
        extension = ".hmms" if ndevice == 2 else ".hmm"
        expected_output = Path(runner.build_output_dir) / f"sol-h3_{name}{extension}"
        assert Path(results[name]) == Path(audit[name]["hmm"]) == expected_output
        assert expected_output.is_file()


@pytest.mark.parametrize("ndevice,extension", [(1, ".hmm"), (2, ".hmms"), (4, ".hmms")])
def test_backend_passthrough_and_multichip_extension(
    tmp_path, monkeypatch, ndevice, extension
):
    calls = []
    api = ModuleType("tcim.builder.api")
    api.build_from_hmonnx = lambda *a, **kw: calls.append(kw)
    monkeypatch.setitem(sys.modules, "tcim.builder.api", api)
    graph = tmp_path / "graph.onnx"
    graph.touch()
    result = Xh2Exec.build_from_hmonnx(
        str(graph),
        hmm_name="sol-h3_x",
        output=str(tmp_path),
        ndevice=ndevice,
        subgraph_repeat_hint=-49,
        mlir_compile_extra_args={"subgraph-level": 1},
        device_sharding_config="query.json",
    )
    assert result.endswith("sol-h3_x" + extension)
    assert calls[0]["subgraph_repeat_hint"] == -49
    assert calls[0]["mlir_compile_extra_args"] == {"subgraph-level": 1}
    assert calls[0]["device_sharding_config"] == "query.json"


@pytest.mark.parametrize("jobs,expected", [(None, 3), (7, 7)])
def test_v2_cli_jobs_override(tmp_path, monkeypatch, jobs, expected):
    import importlib

    entry = importlib.import_module("hmatc.main")
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump({"version": 2, "build": {"parallel_jobs": 3}}))
    argv = ["hmatc", "build", "-c", str(path)]
    if jobs is not None:
        argv += ["-j", str(jobs)]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(entry, "set_random_seed", lambda *args: None)
    observed = []
    monkeypatch.setattr("hmatc.lm_runner.lm_main", lambda args, cfg: observed.append(cfg))
    entry.main()
    assert observed[0]["build"]["parallel_jobs"] == expected
