# CLAUDE.md

## Current Status

This package provides PostMo core contracts, Backend, Perf, Sampling, and
checkpoint primitives.
Model-specific Engine, Process, and Module implementations live in the
corresponding model directory. Do not reintroduce public `engine/`,
`process/`, `module/`, or `examples/` implementations here.

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Workspace

This directory is the shared `postmo_engine` package under
`imodelzoo/utils/python/`. Model-specific implementations and demos live under
their corresponding `models/` directories.

Imports assume the package name `postmo_engine`. Run tools with the **parent** of this directory on `PYTHONPATH`:

```bash
export PYTHONPATH=/hmdd/imodelzoo/utils/python
```

Use the repository environment and dependency setup rather than treating this
directory as a standalone package. `TcimBackend` imports `tcim_lite` only when
constructed without an injected `runtime`.

## What exists

Implemented today:

- `core/` — `PostMoEngine`、`PostMoProcessor`、`PostMoModule` contracts and types
- `backend/` — `PostMoBackend` contract, the TCIM-style `RuntimeBackend`, and
  the injectable HMONNX Runtime adapter
- `perf/` — Houmo-style free-path tracker, report formatter, and PostMo YAML dumper
- `sampling/` — greedy sampling primitives
- `checkpoint/` — model-independent preprocess checkpoint types and atomic writer

Model-local implementations currently include Qwen3.5 text/VLM variants,
Pipeline, MultiBatch, MTP, and Qwen3-ASR/forcedaligner. Their capabilities are
not implied by the minimal contracts in this package.

Do not create empty VLM/ASR/TTS/LALM layers or a product `FakeBackend` in this package.

## Architecture

Implemented call chain:

```text
PostMoEngine  ->  Processor  ->  PostMoModule  ->  PostMoBackend  ->  TCIM Lite
```

Layer rules that implementations must keep:

- **Engine**: e2e orchestration, request-level `SamplingContext`, sampling orchestration, decode outer loop, stop reasons, and streaming. Must not see Prefill chunks, logits layout, TCIM models, or tensors.
- **Processor**: preprocess / construct model inputs / normalize outputs / invoke the stateless Sampler / parse outputs. Must not own real cache length, generated-token history, RNG, or mutable request sampling state.
- **Module**: chunked prefill inner loop, single-step decode, device state. **Only Module may write `context_length`.**
- **Backend**: load / bind / run+sync / read. Must not know Token, EOS, sampling, Prefill/Decode, or `context_length`.

Unsupported request options must fail through direct validation at the owning
layer; never silently drop or downgrade them. Resource-dependent features such
as Vision must be checked by Engine preflight before request state changes and
again by Module as an internal invariant. Product capability documentation is
kept separate from the runtime Engine contract.

## Backend

`PostMoBackend` is a template method. Public methods own validation, opaque `ModelHandle` checks, and the four timed operations. Subclasses implement only the `_prepare_*` / `_load_*` / `_set_*` / `_run_and_sync` / `_copy_*` / `_normalize_*` hooks. Runtime model handles retain `model_category` and `model_role` for scope paths.

Timed vs untimed (must stay this way):

| Public API | Measured scope | Outside the timer |
|---|---|---|
| `load_model` | `_load_prepared_model` | path/option/dummy-input prep |
| `set_host_input` | `_set_prepared_host_input` | host validate/reshape/contiguous |
| `run` | `_run_and_sync` (TCIM `run` **and** `sync`) | — |
| `get_output` | `_copy_output_to_host` | host numpy/copy/normalize |

`ModelHandle` is bound to the creating backend via a private token; another backend cannot unwrap it. `load_model` accepts explicit `model_category` and `model_role` strings rather than a typed registry identity.

`RuntimeBackend` is the official backend bridge. It lazy-imports
`tcim_lite.runtime` by default and also accepts a compatible `runtime=`, such
as `hmonnx_runtime`; `TcimBackend` remains an alias. Host outputs are copied to
a new NumPy array so later `run()` cannot overwrite caller data.

## Perf

Perf currently has one free-path collector and a report model:

- `PerfTracker` — Houmo-compatible free-form scope tracker; disabled trackers do not validate or record paths
- `PerfReport` / `ScopeStats` — aggregate arbitrary scope paths and derived metrics

Backend runtime scopes are `llm.<role>.load_model`, `set_input`, `run`, and `get_output`. Device bind/D2D/ROI/clone/zero and CPU pre/postprocess are not auto-timed. Business-level timings use arbitrary valid paths such as `engine.request.e2e`.

Model-local Engines record business-level scopes such as `llm.e2e`,
`llm.ttft`, and `llm_mtp.e2e`. These are exported by the Dumper as custom
timings. Perf reports retain arbitrary scopes and may derive metrics such as
TTFT/TPOT/tokens-per-sec according to the Houmo rules.

`dump_yaml` / `dumps_yaml` write schema_version 1, `time_unit: ms`, via PyYAML; file write is atomic (`os.replace` / `os.link`).

`PerfTracker` is an independent copy of the Houmo tracker API. `create(enabled=False)` is a no-op, while enabled trackers support `scope`, `start`, `end`, `set_metrics`, `summary`, `reset`, and arbitrary valid custom paths. PostMo-specific `dumps_yaml` / `dump_yaml` export only Runtime Operation records, custom timings, and whitelisted `ttft_ms` / `e2e_ms` derived values.

## License

Apache-2.0 (HOUMO AI). Keep the existing SPDX header on new Python files.
