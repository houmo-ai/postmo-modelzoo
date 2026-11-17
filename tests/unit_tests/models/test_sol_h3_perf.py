# Copyright (c) 2026 HOUMO AI
#
# File: test_sol_h3_perf.py
# Description:
#   Validate Sol-H3 performance scopes, asynchronous replicas and failure
#   cleanup without loading model weights or using accelerator devices.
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
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "models/media_gen/minimax-h3"


@pytest.fixture
def environment(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "utils/python"))
    monkeypatch.syspath_prepend(str(EXAMPLE))
    demo = importlib.import_module("demo_sol_h3")
    tracker = importlib.import_module("postmo_engine.perf.tracker")
    clock = SimpleNamespace(milliseconds=0)

    def advance(milliseconds):
        clock.milliseconds += milliseconds

    monkeypatch.setattr(
        tracker.time, "perf_counter_ns", lambda: clock.milliseconds * 1_000_000
    )
    return demo, tracker.PerfTracker.create(enabled=True, time_unit="s"), advance


class Model:
    def __init__(self, advance, failure=None):
        self.advance = advance
        self.failure = failure

    def get_num_inputs(self):
        return 1

    get_num_outputs = get_num_inputs

    def get_input_name(self, index):
        return "value"

    def get_output_name(self, index):
        return "result"

    def get_input_info(self, name):
        return SimpleNamespace(shape=(1,), dtype="float16")

    def set_input(self, name, value):
        self.value = value.copy()
        self.advance(2)
        self._fail("upload")

    def run(self, *, sync):
        assert sync is False
        self.advance(3)
        self._fail("run")

    def sync(self):
        self.advance(5)
        self._fail("sync")

    def get_dev_output(self, name):
        self.advance(7)
        self._fail("download")
        array = self.value.copy()
        return SimpleNamespace(
            device="cpu", to_host=lambda: SimpleNamespace(numpy=lambda: array)
        )

    def _fail(self, stage):
        if self.failure == stage:
            self.failure = None
            raise RuntimeError(f"{stage} failed")


def session(environment, failure=None):
    demo, perf, advance = environment
    model = Model(advance, failure)
    tcim = SimpleNamespace(runtime=SimpleNamespace(
        Device=SimpleNamespace(CPU="cpu"),
        WeightManager=lambda manager: object(),
        Option=lambda manager: object(),
        load=lambda path, option: model,
    ))
    return demo.HmmSession(
        tcim, None, {"path": "fixture.hmm", "devices": (0,)},
        {"input_names": ["value"], "output_names": ["result"]},
        perf=perf, perf_path="sol_h3.models.fixture",
    )


def test_model_io_scopes_report_latency_and_counts(environment):
    _, perf, _ = environment
    runtime = session(environment)
    for _ in range(2):
        output, = runtime.run({"value": torch.ones(1)})
        torch.testing.assert_close(output, torch.ones(1, dtype=torch.float16))
    scopes = perf.summary().scopes
    for scope, latency in {"set_input": 2, "infer": 8, "get_output": 7, "call": 17}.items():
        stats = scopes[f"sol_h3.models.fixture.{scope}"]
        assert stats.count == 2
        assert stats.avg_ms == latency


def test_replica_calls_overlap_without_inflating_generation_wall(environment):
    _, perf, _ = environment
    first, second = session(environment), session(environment)
    with perf.scope("sol_h3.generation.video_decode"):
        first.submit({"value": torch.ones(1)})
        second.submit({"value": torch.ones(1)})
        first.collect()
        second.collect()
    scopes = perf.summary().scopes
    wall = scopes["sol_h3.generation.video_decode"].total_ms
    calls = scopes["sol_h3.models.fixture.call"]
    assert wall == 34
    assert calls.count == 2
    assert calls.total_ms == 51
    assert calls.avg_ms == 25.5


@pytest.mark.parametrize("failure", ["upload", "run", "sync", "download"])
def test_failed_async_calls_end_spans_and_session_can_be_reused(environment, failure):
    _, perf, _ = environment
    runtime = session(environment, failure)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        runtime.run({"value": torch.ones(1)})
    assert runtime._pending_inputs is None
    # summary() rejects unfinished spans, even if the original operation failed.
    assert perf.summary().scopes["sol_h3.models.fixture.call"].count == 1
    runtime.run({"value": torch.ones(1)})
    assert perf.summary().scopes["sol_h3.models.fixture.call"].count == 2


def test_warmup_does_not_contribute_to_inference_averages(environment, monkeypatch):
    demo, perf, _ = environment
    model = session(environment)
    runtime = demo.SolH3Runtime.__new__(demo.SolH3Runtime)
    runtime.perf = perf
    runtime.sessions = {"fixture": model}
    runtime.entries = {"fixture": {"devices": (0, 1)}}
    runtime.meta = {}
    runtime.print_device_memory = False
    runtime.physical_name = lambda name: name
    runtime._resident_warmup_inputs = lambda *args: {"value": torch.ones(1)}
    monkeypatch.setattr(demo, "deployment_spec", lambda *args: {"group": "resident"})
    runtime.warmup_resident_models()
    assert "sol_h3.models.fixture.call" not in perf.summary().scopes
    model.run({"value": torch.ones(1)})
    scopes = perf.summary().scopes
    assert scopes["sol_h3.warmup.models.fixture.call"].count == 1
    assert scopes["sol_h3.models.fixture.call"].count == 1


def test_release_is_reported_for_both_component_and_lifecycle_phase(environment):
    demo, perf, advance = environment
    runtime = demo.SolH3Runtime.__new__(demo.SolH3Runtime)
    runtime.perf = perf
    runtime.lifecycle_phase = "generation"
    runtime.sessions = {"alias": SimpleNamespace(release=lambda: advance(5))}
    runtime.managers = {}
    runtime.physical_name = lambda name: "physical"
    runtime._release_session("alias")
    scopes = perf.summary().scopes
    assert scopes["sol_h3.models.physical.release"].total_ms == 5
    assert scopes["sol_h3.lifecycle.generation.release"].total_ms == 5


@pytest.mark.parametrize("devices", [1, 2, 4])
@pytest.mark.parametrize("streaming", [False, True])
def test_decoder_waves_preserve_tile_order(environment, devices, streaming):
    demo, perf, _ = environment
    replicas = [session(environment) for _ in range(devices)]
    runtime = SimpleNamespace(
        perf=perf, switch_complete=True, video_decoder_device_ids=tuple(range(devices)),
        entries={"ltx_video_decode": {"devices": (0,)}},
        physical_name=lambda name: name,
        sessions={"ltx_video_decode": replicas[0]},
        _parallel_decoder_sessions=lambda: replicas,
        _decoder_tile_feeds=lambda latent: [{"value": torch.tensor([i])} for i in range(4)],
    )
    consumed = []
    consume = (lambda index, value: consumed.append((index, value.item()))) if streaming else None
    method = "_decode_tiles_serial" if devices == 1 else "_decode_tiles_parallel"
    results = getattr(demo.SolH3Runtime, method)(runtime, None, consume=consume)
    assert (consumed if streaming else [value.item() for value in results]) == (
        list(enumerate(range(4))) if streaming else list(range(4))
    )
    if streaming:
        assert results == []
    scopes = perf.summary().scopes
    assert scopes["sol_h3.models.fixture.call"].count == 4
    if devices > 1:
        assert scopes["sol_h3.decoder.parallel.wave"].count == 4 // devices


def test_parallel_decoder_drains_other_chips_after_blend_failure(environment):
    demo, perf, _ = environment
    replicas = [session(environment), session(environment)]
    runtime = SimpleNamespace(
        perf=perf, video_decoder_device_ids=(0, 1),
        _parallel_decoder_sessions=lambda: replicas,
        _decoder_tile_feeds=lambda latent: [{"value": torch.ones(1)}] * 4,
    )

    def consume(index, value):
        raise RuntimeError("blend failed")

    with pytest.raises(RuntimeError, match="blend failed"):
        demo.SolH3Runtime._decode_tiles_parallel(runtime, None, consume=consume)
    assert all(replica._pending_inputs is None for replica in replicas)
    assert perf.summary().scopes["sol_h3.models.fixture.call"].count == 2


@pytest.mark.parametrize("audio_failure", [False, True])
def test_bridge_scheduler_keeps_device_exclusion_and_drains_on_failure(
    environment, monkeypatch, audio_failure
):
    demo, perf, _ = environment
    monkeypatch.setitem(sys.modules, "tcim_lite", SimpleNamespace(runtime=None))
    names = ("h3_upscale_t42", "h3_to_ltx", "h3_audio_decode", "ltx_audio_encode")
    devices = dict(zip(names, (0, 0, 1, 1)))
    busy, trace, replicas = set(), [], {}
    for name in names:
        replica = session(environment)
        replicas[name] = replica
        original_submit, original_collect = replica.submit, replica.collect

        def submit(values, name=name, call=original_submit):
            device = devices[name]
            assert device not in busy
            busy.add(device)
            trace.append(("submit", name))
            call({"value": next(iter(values.values())).flatten()[:1]})

        def collect(name=name, call=original_collect):
            try:
                return call()
            finally:
                busy.remove(devices[name])
                trace.append(("collect", name))

        replica.submit, replica.collect = submit, collect
        replica.enable_async_polling = lambda runtime: None
        replica.ready = lambda name=name: not audio_failure or devices[name] == 1

    def audio_calls(audio):
        pcm = yield "h3_audio_decode", audio
        if audio_failure:
            raise RuntimeError("audio failed")
        encoded = yield "ltx_audio_encode", pcm
        return pcm, encoded

    def upscale(invoke, video, plans, statistics, *, prepared=None):
        assert prepared is not None
        return sum(invoke() for _ in plans)

    monkeypatch.setattr(demo, "upscale_h3", upscale)
    runtime = SimpleNamespace(
        perf=perf, sessions=replicas, physical_name=lambda name: name,
        entries={name: {"devices": (devices[name],)} for name in names},
        meta={
            "upscaler_segments": [{"input_start": 0, "input_end": 42}] * 2,
            "graphs": {name: {"input_names": ["value"]} for name in names},
        },
        bridge_overlap_plan=lambda: {
            "enabled": True, "video_models": names[:2], "audio_models": names[2:],
            "audio_devices": (1,),
        },
        json_resource=lambda name: {"mean": [0] * 24, "std": [1] * 24},
        _bridge_audio_calls=audio_calls,
    )
    video, audio = torch.zeros(1, 24, 32, 1, 1), torch.tensor([7.0])
    if audio_failure:
        with pytest.raises(RuntimeError, match="audio failed"):
            demo.SolH3Runtime.parallel_bridge_stages(runtime, video, audio)
    else:
        outputs = demo.SolH3Runtime.parallel_bridge_stages(runtime, video, audio)
        assert [output.item() for output in outputs] == [0, 7, 7]
    assert trace[:2] == [("submit", "h3_upscale_t42"), ("submit", "h3_audio_decode")]
    assert not busy
    assert all(replica._pending_inputs is None for replica in replicas.values())
    scopes = perf.summary().scopes
    assert scopes["sol_h3.bridge.parallel"].count == 1
    assert scopes["sol_h3.models.fixture.call"].count == (2 if audio_failure else 5)


def test_generation_scopes_exclude_preload_and_cleanup(environment, monkeypatch, tmp_path):
    demo, perf, advance = environment

    def operation(milliseconds, result=None):
        def call(*args, **kwargs):
            advance(milliseconds)
            return result
        return call

    runtime = SimpleNamespace(
        perf=perf,
        meta={"mode": "t2va", "refiner_frames": 121, "video_decoder_graphs": []},
        host_buffer_pipeline=False,
        single_chip_24g=False,
        parallel_bridge=False,
        residency_plan={"group_a": [], "parallel_reference_video": False},
        select_mode=operation(0), preload=operation(10_000),
        text=operation(2_000, (None, 1)),
        draft=operation(4_000, (None, None)),
        bridge_overlap_plan=lambda: {"enabled": False},
        audio_decode=operation(1_000), bridge=operation(2_000),
        audio_encode=operation(1_000), refine=operation(3_000),
        switch_to_refiner=operation(0), switch_to_video_decoder=operation(0),
        _release_model_buffers=operation(0), video_decode=operation(1_000),
        release_video_decoders=operation(500), close=operation(1_000),
    )
    monkeypatch.setattr(demo, "write_video", operation(1_000))
    monkeypatch.setattr(demo, "_resolve_refiner_options", lambda *args: ("none", "joint"))
    monkeypatch.setattr(demo, "is_dual_chip_15s", lambda meta: False)
    result = demo.SolH3Runtime.generate(runtime, "prompt", output_path=tmp_path / "test.mp4")
    assert result == {"output_path": str(tmp_path / "test.mp4")}
    scopes = perf.summary().scopes
    assert scopes["sol_h3.preload"].total_ms == 10_000
    assert scopes["sol_h3.generation"].total_ms == 15_500
    assert scopes["sol_h3.generation.before_h3_dit"].total_ms == 2_000
    assert scopes["sol_h3.generation.bridge_total"].total_ms == 4_000
    assert scopes["sol_h3.request"].total_ms == 26_500
    assert scopes["sol_h3.request.cleanup"].count == 1
    assert scopes["sol_h3.request.cleanup"].total_ms == 1_000
    assert "sol_h3.cleanup" not in scopes


def test_summary_separates_wall_time_from_overlapping_model_calls(environment):
    _, perf, advance = environment
    formatter = importlib.import_module("sol_h3_py.performance")
    with perf.scope("sol_h3.generation"):
        with perf.scope("sol_h3.generation.video_decode"):
            first, second = session(environment), session(environment)
            first.submit({"value": torch.ones(1)})
            second.submit({"value": torch.ones(1)})
            first.collect()
            second.collect()
        advance(2)
    text = formatter.format_performance(perf.summary())
    assert "Generation [wall]" in text
    assert "Other host/scheduling [derived]" in text
    assert "SubmitSyncAvg(s)" in text
    assert "CallAvg(s)" in text
    assert "concurrent calls overlap" in text
    assert "0.034" in text  # Wave wall time, not the 0.051 sum of calls.
    assert "0.002" in text  # Unscoped host work is shown as a derived remainder.
    assert "models.fixture.infer" not in text  # One component row replaces sub-scope repetitions.
    assert text.count("\nfixture ") == 1


@pytest.mark.parametrize("requests", [1, 2])
def test_summary_shows_measured_solver_steps_without_double_counting(environment, requests):
    _, perf, advance = environment
    formatter = importlib.import_module("sol_h3_py.performance")
    for _ in range(requests):
        with perf.scope("sol_h3.generation"):
            with perf.scope("sol_h3.generation.draft"):
                advance(100)
                for _ in range(4):
                    with perf.scope("sol_h3.draft.step"):
                        advance(1000)
                advance(50)
            with perf.scope("sol_h3.generation.refiner"):
                advance(200)
                for _ in range(3):
                    with perf.scope("sol_h3.refiner.step"):
                        advance(2000)
                advance(50)
            advance(25)
    text = formatter.format_performance(perf.summary())

    def values(label):
        return next(line.split(label, 1)[1].split() for line in text.splitlines() if label in line)

    assert values("H3 draft stage [wall]") == [str(requests), f"{4.150 * requests:.3f}", "4.150"]
    assert values("H3 solver step [included]") == [str(4 * requests), f"{4.000 * requests:.3f}", "1.000"]
    assert values("LTX refinement stage [wall]") == [str(requests), f"{6.250 * requests:.3f}", "6.250"]
    assert values("LTX solver step [included]") == [str(3 * requests), f"{6.000 * requests:.3f}", "2.000"]
    assert values("Other host/scheduling [derived]") == [str(requests), f"{0.025 * requests:.3f}", "0.025"]


def test_h3_step_scope_includes_both_solvers_and_preserves_results(environment, monkeypatch):
    _, perf, advance = environment
    host = importlib.import_module("sol_h3_py.host")

    class Scheduler:
        def set_timesteps(self, *, sigmas):
            self.timesteps = range(len(sigmas) - 1)

        def step(self, velocity, timestep, sample, *, return_dict):
            advance(2)
            return (sample - velocity * 0.25,)

    monkeypatch.setitem(sys.modules, "diffusers.schedulers.scheduling_minimax_h3",
                        SimpleNamespace(MiniMaxH3Scheduler=Scheduler))
    draft = host.RolePartitionedDraft.__new__(host.RolePartitionedDraft)
    draft.video, draft.audio = torch.ones(1, 3, 1), torch.ones(1, 2, 1)
    draft.lengths, draft.text_length, draft.cv, draft.ca = (3, 2, 1), 1, 1, 1
    draft.cos = draft.sin = torch.zeros(1)
    draft.roles = torch.zeros(6, dtype=torch.int32)
    draft.inputs = lambda text, *, video, audio, step: (video, audio, step)

    def invoke(video, audio, step):
        advance(8)
        return torch.ones_like(video), torch.ones_like(audio)

    expected = draft.run(invoke, torch.zeros(1, 1, 1))
    actual = draft.run(invoke, torch.zeros(1, 1, 1),
                       step_scope=lambda: perf.scope("sol_h3.draft.step"))
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference)
    assert torch.equal(draft.video[:, :draft.cv], torch.ones(1, 1, 1))
    stats = perf.summary().scopes["sol_h3.draft.step"]
    assert stats.count == 4
    assert stats.avg_ms == 12  # 8 ms DiT + 2 ms video solver + 2 ms audio solver.


def test_ltx_step_scope_records_three_updates(environment, monkeypatch):
    demo, perf, advance = environment
    monkeypatch.setattr(demo, "_resolve_refiner_options", lambda *args: ("none", "joint"))
    step = demo.static_keyframe_step

    def update(*args):
        advance(2)
        return step(*args)

    monkeypatch.setattr(demo, "static_keyframe_step", update)

    def invoke(name, video, audio, *args):
        advance(8)
        return torch.zeros_like(video), torch.zeros_like(audio)

    runtime = SimpleNamespace(
        perf=perf, meta={"refiner_size": (32, 32), "refiner_frames": 121,
                         "ltx_reference_conditioning": {}},
        invoke=invoke, ltx_image_encode=lambda **kwargs: (),
        numpy_resource=lambda name: nullcontext({f"rope_{i}": np.zeros(1) for i in range(8)}),
    )
    video = demo.SolH3Runtime.refine(runtime, torch.zeros(1, 128, 16, 1, 1),
                                    torch.zeros(1, 8, 126, 16), 42)
    assert video.shape == (1, 128, 16, 1, 1)
    stats = perf.summary().scopes["sol_h3.refiner.step"]
    assert stats.count == 3
    assert stats.avg_ms == 10


def test_prepared_upscale_reuses_inputs_and_preserves_overlapping_fusion(environment, monkeypatch):
    host = importlib.import_module("sol_h3_py.host")
    latent = (torch.arange(5).float() + 0.5).reshape(1, 1, 5, 1, 1).repeat(1, 24, 1, 1, 1)
    plans = [
        dict(input_start=0, input_end=8, crop_start=5, crop_end=8,
             output_start=0, output_end=3, weights=[1, 1, 1]),
        dict(input_start=2, input_end=10, crop_start=5, crop_end=8,
             output_start=2, output_end=5, weights=[1, 1, 1]),
    ]
    statistics = dict(mean=[0.5] * 24, std=[2.0] * 24)

    def invoke(name, value):
        return value.repeat_interleave(2, -2).repeat_interleave(2, -1).half()

    expected = latent.repeat_interleave(2, -2).repeat_interleave(2, -1)
    serial = host.upscale_h3(invoke, latent, plans, statistics)
    assert torch.equal(serial, expected)
    prepared = host.prepare_upscale_h3(latent, plans, statistics)
    # Async outputs may arrive in any order; fusion consumes metadata order.
    outputs = {i: invoke(*prepared[0][i]) for i in (1, 0)}
    ordered = iter(outputs[i] for i in range(len(plans)))

    def unexpected_prepare(*args):
        raise AssertionError("Upscale input preparation must not run twice")

    monkeypatch.setattr(host, "prepare_upscale_h3", unexpected_prepare)
    parallel = host.upscale_h3(
        lambda *args: next(ordered), latent, plans, statistics, prepared=prepared
    )
    assert torch.equal(parallel, serial)


@pytest.mark.parametrize("refiner_frames", [121, 361])
@pytest.mark.parametrize("extra_frames", [-7, 7])
def test_shared_audio_helpers_preserve_channel_scale_and_temporal_gear(
    environment, refiner_frames, extra_frames
):
    host = importlib.import_module("sol_h3_py.host")
    latent = torch.ones(2, 32, 3, dtype=torch.float16)
    config = dict(latents_mean=[0.5] * 32, latents_std=[2.0] * 32)
    assert torch.equal(host.denormalize_h3_audio(latent, config), latent.float() * 2 + 0.5)
    frames = round(refiner_frames / 24 * 25)
    encoded = torch.ones(1, 8, frames + extra_frames, 16, dtype=torch.float16)
    actual = host.fit_ltx_audio(encoded, refiner_frames)
    assert actual.shape == (1, 8, frames, 16)
    assert actual.dtype == torch.float32
    count = min(frames, encoded.shape[2])
    assert torch.equal(actual[:, :, :count], encoded[:, :, :count].float())
    assert not actual[:, :, count:].count_nonzero()
