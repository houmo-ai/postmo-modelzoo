---
name: postmo-perf-model-adaptation
description: Adapt or extend the C++ tools/postmo_perf single-binary performance tool for LLM/VLM, ASR, or TTS models, including CLI/YAML contracts, runtime execution, metrics, platform builds, tests, and device validation. Do not use for Python PostMo Engine migrations.
---

# PostMo Perf Model Adaptation

## Goal

Adapt models to the C++ performance tool without breaking its single executable,
subcommand contracts, metric definitions, or supported platform builds.

The production entry chain is:

```text
postmo_perf.cc
  -> RunLlmPerfMain / RunAsrPerfMain / RunTtsPerfMain
      -> llm_perf/run_perf.h / asr_perf/run_asr.h / tts_perf/run_tts.h
          -> HmllmInfer or HmvllmInfer / PerfAsr / PerfTts
              -> TCIM Runtime
```

`postmo_perf` is one in-process executable. Do not restore installed
`llm_perf`, `asr_perf`, or `tts_perf` child executables and do not implement a
subprocess dispatcher.

This skill is not the Python PostMo Engine contract. Do not require model-local
Python Engine, Process, Module, Signature, `model_loader.py`, or `runner.py` for
this tool.

## Read First

Always inspect:

```text
tools/postmo_perf/README.md
tools/postmo_perf/CMakeLists.txt
tools/postmo_perf/postmo_perf.cc
tools/postmo_perf/postmo_perf_entrypoints.h
tools/postmo_perf/common/cmake/postmo_perf_common.cmake
tools/postmo_perf/common/include/utils/
tools/postmo_perf/common/src/
```

Then inspect only the target subcommand:

- LLM/VLM: `llm_perf/CMakeLists.txt`, `llm_perf.cc`, `run_perf.h`,
  `include/`, `src/`, `perf_config.yaml`, and `convert_embed.py` when embedding
  assets change.
- ASR: `asr_perf/CMakeLists.txt`, `asr_perf.cc`, `run_asr.h`, `include/`,
  `src/`, and `configs/template.yaml`.
- TTS: `tts_perf/CMakeLists.txt`, `tts_perf.cc`, `run_tts.h`, `include/`,
  `src/`, `configs/template.yaml`, and the Qwen3-TTS frontend CMake contract.

Read the target model README, graph preparation scripts, HMM/HMMS metadata,
reference demo, and existing CI entrypoints when they define the model contract.
Use current code and tests as implementation evidence; design documents describe
intent, not proof of current behavior.

## Establish the Contract

Before editing, record:

- target subcommand and supported model variants;
- graph roles, artifact paths, device count, shapes, dtypes, and cache/state;
- CLI options, YAML keys, defaults, validation, and error behavior;
- deterministic simulated-input rules and what input/output counts mean;
- warm-up, formal loop, synchronization, and metric boundaries;
- supported Linux, Windows, Android, and OHOS build/run scope;
- reference output and real-device validation available for the change.

Do not infer ASR or TTS semantics from the LLM implementation. Reject unsupported
models, modes, devices, graph roles, or configurations explicitly rather than
silently accepting them.

## Stable Architecture

### Unified entrypoint

- Keep one `main()` and one `add_executable(postmo_perf ...)`.
- Dispatch `postmo_perf llm|asr|tts` in-process through the public entrypoints.
- Preserve subcommand help, argument shifting, exit codes, and unknown-command
  diagnostics.
- Keep subcommand functions and formerly global helpers uniquely named so all
  sources can link into one executable without symbol collisions.

### CMake and packaging

- Child CMake files contribute source and include lists; the top-level CMake
  owns the executable, common linkage, and installation.
- Keep compile definitions, includes, linked libraries, frontend targets, and
  installed helper assets consistent across platform scripts.
- A successful CMake configure is not a successful build or link. Report
  unavailable SDK, dependency, device, or writable output separately.

### Subcommand ownership

- Each subcommand owns its model-specific parsing, YAML schema, validation,
  simulated input, runtime orchestration, and metric derivation.
- `common/` owns genuinely shared CLI utilities, host/device monitoring, and
  result dumping. Do not move model-specific graph or metric semantics into it.
- A YAML stream belongs to exactly one subcommand. Reject keys or graph roles
  from another modality with an actionable error.

### Runtime and state

- Validate graph paths, metadata, shapes, dtypes, and device selection before
  measured execution when practical.
- Keep runtime objects, weight managers, tensors, and cache state alive for the
  complete interval in which they are referenced.
- Reset all request/session state between warm-up and formal loops as required
  by the model; do not reuse stale cache or counters.
- Include required device synchronization in inference timing.
- Propagate load, set-input, run, sync, and get-output failures through a
  non-zero command result; do not dump a successful report after failure.

For LLM/VLM embedding sharing, immutable weights may be shared, but each worker
or inference instance must retain independent mutable scratch storage and
position pointers. Do not add concurrency merely to justify shared ownership.

## Input and Metric Contracts

- Simulated inputs must be deterministic when the tool claims reproducibility.
- Validate token IDs, mel/features, frame counts, and tensor capacity before
  runtime calls.
- Define whether output counts are forced decode steps, codec frames, or visible
  tokens; do not label one as another.
- Exclude warm-up from formal averages and preserve one independent sample per
  formal loop.
- Use a monotonic clock for elapsed time and reset clock-containing state by
  value initialization rather than byte clearing.
- Preserve existing TTFT, TPOT, TPS, RTF, E2E, stage, and API-operation
  boundaries unless the request explicitly changes the metric contract.
- For the current VLM path, image preprocessing and visual inference remain
  separately reported and are excluded from LLM TTFT unless the product
  contract is explicitly changed.
- Preserve positional LLM input/output case pairing by default; Cartesian
  products require an explicit mode.
- Monitoring, terminal rendering, file I/O, and unrelated host preprocessing
  must not contaminate device inference timing.

## Implementation Workflow

1. Trace the selected CLI/YAML value from parser through settings, runtime
   consumer, report, and README. Parser acceptance alone is not support.
2. Compare the proposed graph and state handling with the target model's working
   demo and metadata.
3. Make the smallest subcommand-local change. Extend `common/` only for a
   modality-independent contract used by multiple subcommands.
4. Update help, YAML templates, README commands, platform build files, and CI
   consumers affected by the change.
5. Add focused host-side tests or assertions for parsing, validation, formulas,
   dispatch, and failure propagation when the repository has a suitable test
   path.
6. Run static checks, then build/link checks for available platforms, then
   real-device smoke and metric validation when assets and hardware exist.

## Validation

At minimum, perform applicable checks:

```text
[ ] Exactly one main() and one add_executable(postmo_perf ...).
[ ] postmo_perf --help and each subcommand --help match README usage.
[ ] Direct CLI and YAML reach the same validated settings and runtime behavior.
[ ] Foreign-modality YAML keys and graph roles are rejected.
[ ] Warm-up is excluded and loop counts are correct.
[ ] Timing uses a monotonic clock and includes required sync.
[ ] Metric formulas and units match their labels and documented boundaries.
[ ] Runtime failures produce non-zero status and no success report.
[ ] Linux build/link is verified or its environmental blocker is reported.
[ ] Windows, Android, and OHOS changes receive appropriate syntax/configure or
    build validation when affected.
[ ] Real-device LLM/VLM, ASR, or TTS smoke validation is complete or explicitly
    marked pending.
[ ] README, templates, install output, and CI use postmo_perf llm|asr|tts.
```

Useful static checks include searches for extra `main()` or `add_executable`,
`bash -n` for changed shell scripts, platform-appropriate CMake configuration,
compiler or formatter checks available in the checkout, and `git diff --check`.
Do not claim runtime correctness from static checks or Fake Runtime tests alone.

## Common Failure Modes

- Reintroducing three installed executables or a subprocess dispatcher.
- Updating parser/help without tracing the value to its runtime consumer.
- Letting one subcommand accept another modality's YAML and ignore fields.
- Copying LLM token/count formulas into ASR RTF or TTS frame metrics.
- Including preprocessing, monitoring, or dump time in an inference metric.
- Counting warm-up as a formal loop or carrying cache across loops.
- Sharing mutable embedding scratch buffers across inference instances.
- Treating configure success as proof that all sources linked.
- Claiming Linux, Windows, Android, OHOS, or device support without validating
  the affected target.
