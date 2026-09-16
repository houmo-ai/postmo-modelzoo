---
name: postmo-perf-model-adaptation
description: Adapt new PostMo models to tools/postmo_perf through Processor, graph signature, Module, model adapter, deterministic fixed-length inputs, runtime timing, progress reporting, tests, and real-device smoke validation. Use when adding a new model to postmo_perf or extending fixed-length device performance beyond Qwen3.5.
---

# PostMo Perf Model Adaptation

## Goal

Use this skill to adapt a new model to the fixed-length Python performance tool without copying Qwen3.5 assumptions into shared code.

The target call chain is:

```text
postmo_perf
  -> tools/postmo_perf/model_loader.py
      -> models/<task>/<model>/<model>_process.py
      -> models/<task>/<model>/<model>_module.py
          -> PostMoBackend
              -> RuntimeBackend
                  -> TCIM Lite or HMONNX Runtime adapter
```

Qwen3.5 fixed-length Perf currently loads:

```text
models/llm/qwen3.5/qwen_process.py
models/llm/qwen3.5/qwen_module.py
models/llm/qwen3.5/qwen_signature.py
```

Do not reintroduce model-specific `engine/`, `module/`, `process/`, or `examples/`
implementations under `utils/python/postmo_engine`. Shared `postmo_engine` only
provides core contracts, Backend, Perf, Sampling, and Tensor primitives.

The first implementation target is device-oriented fixed-length performance:

- deterministic Token IDs;
- one logical Prefill;
- Module-owned Prefill Chunk Loop;
- fixed Decode step count;
- Warmup excluded from formal results;
- single device, Batch 1 unless explicitly extended;
- Runtime Operation, Stage, terminal, YAML, and progress output.

Do not silently turn this workflow into a real-request benchmark. Dataset input, Tokenizer request latency, Sampling, EOS, streaming, and StopReason belong to a separate Engine or DatasetRunner scope.

## Read First

Read these files before editing:

```text
tools/postmo_perf/README.md
tools/postmo_perf/CLAUDE.md
tools/postmo_perf/config.py
tools/postmo_perf/runner.py
tools/postmo_perf/model_loader.py
tools/postmo_perf/result.py
tools/postmo_perf/formatter.py
tools/postmo_perf/dumper.py
models/llm/qwen3.5/qwen_process.py
models/llm/qwen3.5/qwen_module.py
models/llm/qwen3.5/qwen_signature.py
utils/python/postmo_engine/core/types.py
utils/python/postmo_engine/core/processor.py
utils/python/postmo_engine/core/module.py
utils/python/postmo_engine/backend/base.py
utils/python/postmo_engine/backend/runtime_backend.py
utils/python/postmo_engine/backend/hmonnx_runtime.py
utils/python/postmo_engine/perf/tracker.py
utils/python/postmo_engine/perf/dumper.py
```

Then read the target model's:

- README and standard demo;
- tokenizer, embedding, quantization, and compilation preparation scripts;
- graph metadata or HMM/HMMS artifacts;
- `build.py`, `ptq.py`, `get_model.py`, and `test.sh` when present;
- existing model tests and reference output path.

分层职责以飞书职责边界文档为硬合同；开发说明只作落地参考。冲突时以职责边界文档和
当前代码为准。

- https://houmo.feishu.cn/docx/SctBdIBOuohUAyxxHUMczcd3ndg （硬合同）
- https://houmo.feishu.cn/docx/BahQdy5wqoFqhlxhYFTcOZb4n0f （开发参考）

Use the current code and tests as the behavioral source of truth. Design documents describe intent, not proof of implementation. The fixed-length path does not call Engine; the Runner must not own Prefill Chunk Loop or `context_length`. Current support is Qwen3.5 text-only. ASR Encode is out of scope for this tool.

## Decide Scope First

Record one of these scopes before implementation.

### Fixed-length Perf only

Required:

- fixed input Token ID generation;
- Processor logical Prefill/Decode input construction;
- Module Prefill/Decode execution;
- cache and context state;
- Runtime timing;
- fixed Decode count.

Not required in this phase:

- real Prompt Tokenization;
- Sampling;
- EOS and StopReason;
- streamed text;
- user request latency.

### Full Engine plus Perf

Additionally implement and validate:

- tokenizer and chat template;
- Sampling;
- EOS;
- `max_new_tokens`;
- StopReason;
- streaming output;
- reference Token/Text alignment;
- Engine-level TTFT/E2E semantics.

Keep these two scopes separate in code, configuration, metrics, and documentation.

## Establish the Model Baseline

Before writing Process or Module code, extract the target model facts:

- graph files and graph roles;
- number of graphs and auxiliary stages;
- input/output port names;
- Shape and Dtype for every port;
- Prefill sequence length;
- Decode sequence length;
- maximum Context length;
- embedding vocabulary size and width;
- cache/state input and output mapping;
- position encoding rules;
- attention-mask rules;
- padding rules;
- `valid_length`, `current_length`, or equivalent fields;
- output/logit port and valid sampling position;
- EOS and special Token IDs;
- Session reset behavior;
- reference Demo Token and output behavior.

Create fixtures or notes for:

- graph metadata;
- signature compatibility;
- input lengths `1`, `C`, `C + 1`, and `2C`, where `C` is the graph Prefill length;
- cache mapping;
- reset equivalence;
- reference Token/Text alignment if Engine support is included.

Do not infer these facts from Qwen3.5 names or shapes.

## Layer Boundaries

Place Process, Module, and Signature next to the model Demo:

```text
models/<task>/<model>/<model>_process.py
models/<task>/<model>/<model>_module.py
models/<task>/<model>/<model>_signature.py
```

### Process

The model Process owns CPU-side logical input and output preparation:

- tokenizer and prompt formatting, if in scope;
- Token ID validation;
- embedding lookup;
- logical Prefill input construction;
- logical Decode input construction;
- logical positions and masks;
- output/logit normalization;
- invocation of a stateless Sampler when Engine semantics are in scope;
- detokenization only when Engine support is in scope.

The Process must not own:

- Runtime or HMM loading;
- Prefill Chunk Loop;
- fixed graph padding;
- device cache;
- `context_length`;
- Runtime API calls;
- complete generation loops;
- request sampling state/history/RNG, EOS, or StopReason.

For fixed-length Perf, define an explicit model adapter contract equivalent to:

```python
embedding_weight
eos_token_ids
build_prefill_inputs_from_token_ids(token_ids)
build_decode_inputs(token_id)
```

Do not make `PerfRunner` reach into undocumented Process internals. If multiple models need the same contract, formalize a Protocol or adapter interface rather than adding model-specific attribute assumptions.

### Graph Signature

Create a model-specific signature parser in the model directory, for example:

```text
models/llm/qwen3.5/qwen_signature.py
```

The parser must validate by name, Shape, and Dtype. It must not rely on unverified input/output indices.

Validate:

- required inputs and outputs exist;
- supported Dtypes;
- expected ranks and dimensions;
- Prefill and Decode embedding width compatibility;
- Decode sequence length;
- Context capacity;
- logits/output identity;
- cache/state groups and mapping completeness;
- auxiliary inputs required by the target graph.

Do not copy Qwen-specific port names, fallback rules, or cache naming transformations without confirming that the target model uses the same semantics.

### Module

Create a model-specific Module in the model directory, for example:

```text
models/llm/qwen3.5/qwen_module.py
```

The Module must expose the equivalent of:

```python
prefill(inputs)
decode(inputs)
clear_session()
context_max_length
prefill_length
embedding_size
```

The Module owns:

- Runtime model loading;
- cache/device-state binding;
- cache reset;
- Prefill Chunk Loop;
- graph padding;
- Runtime positions, masks, and lengths;
- single-step Decode;
- context update after successful execution;
- Session validity and failure state.

The Module must not own:

- tokenizer;
- user-facing text output;
- Sampling;
- EOS or StopReason;
- terminal printing;
- full request orchestration.

### Backend

Reuse `RuntimeBackend` when the selected Runtime follows the existing TCIM-style model and tensor API. The default Runtime is `tcim_lite.runtime`; HMONNX uses the injectable `hmonnx_runtime`. `TcimBackend` is only a compatibility alias for `RuntimeBackend`.

Only modify or extend Backend when the Runtime contract genuinely differs, such as:

- loading options;
- metadata APIs;
- input/output normalization;
- device tensor binding;
- cache operations;
- output copying.

Keep Backend model-semantic agnostic. Do not move Token, EOS, Sampling, Prefill/Decode business semantics, or `context_length` into Backend.

When one Runtime needs related artifacts declared before load, use the generic
`prepare_model_group(weight_manager, model_paths=(...))` contract. The Module
chooses which artifacts are related; the Backend forwards only opaque paths,
and the Runtime adapter owns any loader-specific interpretation. Keep actual
loader/session creation inside the measured model-load operation. Artifact
discovery must use the selected Backend's `model_suffixes` instead of assuming
all Runtimes consume `.hmm`/`.hmms`.

## Implement the Model Adapter

`PerfRunner` must not import model-local Process or Module classes directly, and
must not import deleted `postmo_engine.module` / `postmo_engine.process` packages.
A new model must not be supported by changing only `model_name`.

Load model-local classes through `tools/postmo_perf/model_loader.py`:

```python
process_class, module_class = load_model_components(case.model_name)
module = module_class(backend, prefill, decode, weight_manager=manager, perf=perf)
process = process_class(tokenizer_path, embedding_path, module.embedding_size)
```

Extend `load_model_components()` with an explicit model identifier. Prefer a
small registry or adapter/factory rather than growing `if model_name == ...`
branches in the Runner:

```python
class PerfModelAdapter:
    def discover_graphs(self, case): ...
    def create_process(self, case, module): ...
    def create_module(self, case, backend, perf): ...
    def vocabulary_size(self, process): ...
    def excluded_token_ids(self, process): ...
```

The loader/adapter owns:

- graph discovery;
- asset discovery;
- Process construction;
- Module construction;
- vocabulary size;
- excluded special/EOS IDs;
- model-specific options.

The common Runner continues to own:

- Warmup;
- formal Loop;
- Session reset before each iteration;
- one logical Prefill call;
- fixed Decode count;
- Stage timing;
- Runtime report collection;
- progress reporting;
- result aggregation and YAML output.

Do not add a growing chain of `if model_name == ...` branches in the Runner.

## Configuration and Assets

Document the target model's asset layout explicitly:

- executable graph paths;
- graph root versus model asset root;
- tokenizer path;
- embedding path;
- graph role names;
- expected Prefill length;
- Context capacity;
- supported input/output range;
- model name in reports.

Use explicit graph paths when directory discovery could select multiple variants. Do not assume that graph files and tokenizer/embedding assets share one directory.

Reject unsupported features explicitly. Do not silently accept or ignore:

- Batch greater than 1;
- multiple devices;
- unsupported graph roles;
- unsupported modalities;
- unsupported cache modes;
- incompatible context lengths.

## Runtime Timing Contract

Preserve these Runtime scopes for the current LLM path:

```text
llm.load.prefill_model
llm.load.decode_model
llm.prefill.set_input
llm.prefill.run
llm.prefill.get_output
llm.decode.set_input
llm.decode.run
llm.decode.get_output
```

The timing boundaries are:

```text
Host validation/reshape/contiguous preparation
  outside set_input timing

All Runtime model.set_input calls for one model execution
  inside one set_input scope

Runtime model.run() + model.sync()
  inside one run scope

Runtime model.get_output()
  inside get_output scope

Host output normalization/copy
  outside get_output timing
```

One logical model execution should normally satisfy:

```text
set_input.count == run.count
get_output.count == run.count
```

`set_input` is a stage for all inputs of one model execution, not one counter per Tensor. This distinction is important because Prefill inputs are much larger than Decode inputs.

Use fixed-length business scopes:

```text
llm.prefill
llm.decode
llm.e2e
```

Never introduce `postmo.e2e`, `postmo.prefill`, or `postmo.decode`. `postmo` is a
package/tool name, not a performance path root.

Do not include Progress rendering, terminal output, or unrelated Host preprocessing inside these performance scopes.

## Warmup, Loop, and Progress

Required semantics:

- Warmup follows the same execution path but is excluded from formal averages;
- each formal Loop has an independent report;
- initialization/model Load is recorded once and not repeated as loop samples;
- `clear_session()` runs before every Warmup and formal Loop;
- Prefill progress uses actual Chunk count;
- Decode progress uses actual Decode step count;
- Progress writes to stderr and does not enter performance scopes;
- non-interactive output must not require terminal control sequences;
- provide a `--no-progress` escape hatch.

For Prefill Chunk length `C`:

```text
prefill_chunk_count = ceil(input_tokens / C)
```

Initialize the progress bar with the real total before execution. Do not initialize it with a placeholder such as `1` and then change the total, because that produces misleading output like `0/1 -> 0/2`.

## Input Generation

For fixed-length device Perf:

- generate deterministic input IDs from a fixed seed;
- generate Decode IDs from a separate deterministic seed or sequence;
- validate IDs against the target vocabulary;
- explicitly define whether EOS and special IDs are excluded;
- use contiguous arrays with the dtype expected by the Process;
- record that `output_tokens` means fixed Decode steps, not necessarily visible generated tokens.

Do not call real Sampling or EOS logic unless the benchmark scope explicitly includes Engine semantics.
When Engine semantics are included, Process invokes the stateless Sampler while
Engine/sequence state owns `SamplingContext`. Sampling is the default;
deterministic regression runs must opt into `do_argmax=True`/`--do-argmax`.
Do not infer generated-token correctness from fixed Decode IDs.

## Module Tests and State Gates

For target Prefill Chunk length `C`, verify:

```text
input 1   -> 1 Prefill Run
input C   -> 1 Prefill Run
input C+1 -> 2 Prefill Runs
input 2C  -> 2 Prefill Runs
```

Also verify for every relevant boundary:

- final partial Chunk padding;
- positions;
- attention mask;
- valid/current length fields;
- context-relative offsets;
- logits/output selection.

State tests must cover:

- capacity failure performs no Backend work;
- Runtime Run/Sync/GetOutput failure invalidates the Session;
- invalid Session cannot continue silently;
- `clear_session()` resets context to zero;
- cache/state tensors are reset or zeroed;
- reset is idempotent;
- the same request after reset matches a fresh Session;
- reset does not generate request-level SetInput timing.

## Perf and Report Gates

For `L` formal loops, `I` input Tokens, `O` Decode steps, and Chunk length `C`, verify when the model has ordinary two-stage LLM semantics:

```text
llm.prefill.count = L
llm.decode.count  = L
llm.e2e.count     = L

llm.prefill.run.count = L * ceil(I / C)
llm.decode.run.count  = L * O
set_input.count       = run.count
get_output.count      = run.count
```

If the target model has multiple graphs, speculative Decode, multi-Token Decode, or auxiliary stages, define new formulas explicitly instead of reusing these assumptions.

Validate all of the following:

- Warmup is absent from formal reports;
- Load appears once in the Average report;
- Runtime Run includes Run and Sync;
- Host preparation is outside Runtime scopes;
- Stage timers cover the intended work only;
- derived TPS/TTFT/TPOT/E2E formulas use formal-loop average times;
- Runtime scope paths satisfy the Dumper's three-component rule;
- YAML is safe-loadable, deterministic, and atomically written;
- terminal output contains Stage, Runtime Operation, and Derived Metric sections.

## Required Tests

Add model-specific Process, Signature, and Module tests next to the model
implementation or in the existing shared test location. Do not add them under
`utils/python/postmo_engine`. Add Engine tests only when full Engine support is
in scope.

At minimum, test:

- deterministic input generation;
- vocabulary and special-ID validation;
- logical complete Prefill inputs;
- Decode input shape and dtype;
- graph signature validation;
- Prefill Chunk boundaries;
- cache bind/reset;
- context capacity;
- Runtime failure state;
- SetInput/Run/GetOutput count equality;
- Warmup exclusion;
- result aggregation;
- terminal formatting;
- YAML export;
- CLI direct and config modes;
- progress totals and `--no-progress`.

Do not weaken existing common tests to make a model pass.

## Real-Device Smoke Validation

Only after offline tests pass:

1. Confirm the selected Runtime (`tcim_lite` or HMONNX/XHQuant) and device availability.
2. Load graph metadata without executing inference.
3. Validate all required port names, Shapes, and Dtypes.
4. Create Backend and WeightManager.
5. Load the graph roles.
6. Bind cache/state tensors.
7. Run `clear_session()`.
8. Execute the smallest valid Prefill.
9. Retrieve Prefill output.
10. Execute one Decode.
11. Retrieve Decode output.
12. Run `1`, `C`, `C+1`, and `2C` input cases.
13. Run reset-equivalence checks.
14. Run the requested benchmark cases.
15. Check Runtime scope counts and values.
16. Check terminal progress and YAML output.
17. Compare output/logits or Tokens with the reference Demo when Engine semantics are in scope.

Do not claim real-device support from FakeBackend or offline tests alone.

## Common Failure Modes

### The Runner still imports deleted engine packages

`postmo_engine.module`, `postmo_engine.process`, and `postmo_engine.engine` are
gone. Import model-local classes through `load_model_components()`, not those
packages.

### The Runner is still Qwen-specific

Changing `model_name` does not change Process or Module construction. Extend
`model_loader.py` with an explicit Adapter/Factory and model-specific tests.

### Graph discovery selects the wrong artifact

Glob patterns select multiple variants or an auxiliary graph. Prefer explicit paths and validate metadata roles.

### Graph root and asset root are conflated

Executable HMM files load, but tokenizer or embedding assets are searched in the wrong directory. Make asset paths explicit.

### Tokenizer and embedding vocabulary disagree

Validate tokenizer IDs, embedding row count, embedding width, and graph embedding width before running the device.

### Process owns Chunking or Context

This causes double offsets, wrong Chunk counts, and double-counted context. Process returns a complete logical sequence; Module owns Chunking and `context_length`.

### Port indices are hard-coded

Graph metadata ordering changes silently route inputs incorrectly. Parse by name, Shape, and Dtype.

### Cache aliasing or reset is incomplete

Decode observes stale Prefill state or a second request differs from a fresh Session. Test every cache/state group and reset equivalence.

### Warmup contaminates averages

Reset the tracker after each Warmup and preserve only explicit initialization data.

### SetInput timing contains Host construction

Prepare/reshape/contiguous conversion must happen before entering the Runtime SetInput scope.

### SetInput is counted once per Tensor

Batch all inputs for one model execution under one SetInput scope. The normal invariant is `set_input.count == run.count`.

### Prefill progress starts with the wrong total

Compute `ceil(input_tokens / prefill_length)` before rendering the first progress frame. Do not start at `0/1` and change to `0/N` later.

### Offline tests pass but the device fails

Fake Runtime tests do not prove real Runtime tensor lifetime, cache binding, synchronization, or output alignment. Run the selected TCIM Lite or HMONNX Runtime on the real device.

### Fixed Decode steps are mistaken for generated output Tokens

The fixed-length benchmark deliberately bypasses Sampling and EOS. Report `output_tokens` as Decode steps unless real Engine semantics are explicitly measured.

## Completion Checklist

Before declaring a model adapted:

```text
[ ] Scope is explicitly fixed-length Perf or full Engine plus Perf.
[ ] Graph metadata and asset layout are documented.
[ ] Process/Module/Signature live in the model directory, not postmo_engine.
[ ] Process is implemented without Runtime/chunk/state ownership.
[ ] Signature parser validates names, Shapes, and Dtypes.
[ ] Module owns Chunking, cache, reset, and context state.
[ ] model_loader.py loads the model-local Process and Module classes.
[ ] Model Adapter/Factory replaces Qwen-specific Runner construction.
[ ] Deterministic fixed input IDs are validated.
[ ] Prefill boundaries 1/C/C+1/2C are tested.
[ ] Decode single-step behavior is tested.
[ ] Cache bind/reset and reset equivalence are tested.
[ ] Context capacity and failure state are tested.
[ ] SetInput/Run/GetOutput timing boundaries are tested.
[ ] SetInput count matches model execution count.
[ ] Warmup is excluded from formal averages.
[ ] Progress uses actual Prefill Chunk and Decode totals.
[ ] Runtime scope counts and formulas are checked.
[ ] Terminal and YAML output are checked.
[ ] Offline common and model-specific tests pass.
[ ] Real-device smoke validation is complete or explicitly marked pending.
[ ] Reference Demo output alignment is complete or explicitly marked pending.
[ ] README, model config, and known limitations are updated.
```
