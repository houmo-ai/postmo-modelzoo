---
name: postmo_engine_python_v2
description: 将现有模型 Demo 迁移为模型目录内自包含的 PostMo Engine 实现。模型专属 Engine、Process、Module、Types 和阶段逻辑放在模型目录，公共 `utils/python/postmo_engine` 只提供跨模型基础 contract、Backend、Perf、Sampling 和 Tensor 原语。Use when migrating Qwen3-ASR, Qwen3.5, VLM, TTS or other multimodal demos to a model-local PostMo implementation.
---

# 模型目录内 PostMo Engine

## 目标

将现有 Demo 按 PostMo contract 落到模型目录。职责边界由具体类和调用关系决定，不由文件
数量决定；实现既可以按职责拆成多个文件，也可以在模型目录内合并为一个模型专属模块：

```text
models/<task>/<model>/
├── demo.py
└── <model>.py
```

拆分布局仍然允许使用 `<model>_engine.py`、`<model>_process.py`、
`<model>_module.py`、`<model>_types.py` 和 `<model>_signature.py`。Qwen3.5 当前采用合并布局：
普通模式为 `qwen.py`，Prefix Cache 为 `qwen_prefix.py`，DFlash 为 `qwen_dflash.py`，MTP 为
`qwen_mtp.py`，Pipeline 为 `qwen_pipeline/qwen_pipeline.py`，MultiBatch 为
`qwen_multibatch/qwen_multibatch.py`。

调用链为：`demo.py -> XxxEngine -> XxxProcess -> XxxModule -> PostMoBackend -> Runtime`。
具体类直接继承 `PostMoEngine`、`PostMoProcessor`、`PostMoModule`。模型专属实现默认不放回
`utils/python/postmo_engine`，不为了注册模型修改公共导出。

## 适用范围

- Qwen3.5 文本/视觉、MTP、Prefix Cache 等模型本地实现。
- Qwen3-ASR 的 Encode、音频 feature chunk、Prefill、Decode 和流式转写。
- Qwen3-ForcedAligner 的 Encode、一次性 Prefill 和词级时间戳。
- 有音频、视觉、扩散、Flow、Vocoder、VAD 或多图阶段的模型。

不适用于 C++ Engine、只有量化/编译/下载改动的任务，或没有可审计行为基线的全新模型。

## 开始前阅读

分层职责以飞书职责边界文档为硬合同；开发说明只作落地参考。冲突时以职责边界文档和
当前代码为准。

1. https://houmo.feishu.cn/docx/SctBdIBOuohUAyxxHUMczcd3ndg （硬合同）
2. https://houmo.feishu.cn/docx/BahQdy5wqoFqhlxhYFTcOZb4n0f （开发参考）
3. `utils/python/postmo_engine/CLAUDE.md`。
4. 原始 Demo 及直接调用的模型脚本。
5. 目标模型的 `config.yaml`、`test.sh`、`README.MD`。
6. `.github/skills/imodelzoo-postmo_engine-review/SKILL.md` 及 references。

不得带入旧 Houmo Engine 的路径、基类或接口。不要把模型专属实现写回公共
`engine/`、`process/`、`module/` 或 `examples/`。

## 硬规则

这些规则来自职责边界硬合同，不得弱化。

1. 原始 Demo 是行为真值源；第一阶段只做等价分层，原入口默认保留。
2. Engine 负责直接请求/资源校验、session reset、阶段编排、一次逻辑 Prefill、Decode 外循环、
   SamplingContext/调用时机、EOS/停止、最大长度、流式 yield 和请求级 E2E/TTFT。Engine 可以读取
   `context_length`，但不能写入。
3. Engine 不调用 Backend/Runtime，不接触 HMM/Tensor handle/图端口，不切分或 padding
   语言模型 Runtime Prefill chunk，不构造 Runtime `valid_length/current_length`。
4. Process 负责 raw input、Tokenizer/Processor、chat template、音频/视觉 CPU 前处理、
   CPU embedding、完整逻辑 Prefill/Decode 输入、模型输出布局解析、调用无状态 Sampler 和文本
   增量；不调用 Backend，不绑定设备 cache，不持有真实 `context_length`、生成历史、RNG 或
   可变请求采样状态，不实现 EOS/完整生成循环。
5. Module 独占模型加载、Runtime signature、输入输出适配、设备 tensor、cache/session
   state、Prefill Runtime chunk loop 和单步 Decode；只有 Module 能写真实
   `context_length`，且只在对应执行成功后提交。`clear_session()` 必须同时清设备和逻辑状态。
6. Module 不做 tokenizer、音频/图片业务处理、Sampling、EOS、流式输出或用户打印。
7. Backend 只负责 load、host input、run+sync、output copy/read 及 opaque Tensor/cache
   原语，不知道 Token、EOS、Sampling、业务阶段语义或 `context_length`。
8. 请求状态归 Engine；设备状态归 Module。层间使用 `PrefillInputs`、`DecodeInputs`、
   `PrefillOutputs`、`DecodeOutputs` 和模型专用 dataclass，不传无语义裸 tuple。
9. Demo 只组合一个 Engine，对外统一使用 `generate()`；不创建 Runner，不直接调用
   Process、Module 或 Runtime。
10. Engine、Process、Module/Backend 共享同一个 `PerfTracker`；scope 使用稳定的
     `<model_type>.<stage>` 或 `<model_type>.<stage>.<operation>`，Runtime scope 不包含 CPU
     准备、normalize 或 NumPy copy。
11. 不恢复运行时 `capabilities`/`CapabilityAccess`/`EngineCapabilities` 接口。不支持的请求
    选项在所属层直接拒绝；Vision 等资源依赖功能由 Engine 在状态改变前预检，并由 Module
    保留内部不变量检查。产品能力列表放在文档中，不作为 Engine 抽象方法。
12. Process 持有无状态 Sampler 并负责模型输出布局解析和采样；Engine/sequence state 持有
    `SamplingContext`（Sampling 参数、生成历史和 RNG），只决定采样时机、停止和调度。不得
    让 Process 保存共享的 `previous_tokens`、RNG 或可变请求采样状态。
13. `SamplingParams` 默认使用概率 Sampling；只有显式 `do_argmax=True` 或 `--do-argmax`
    才使用确定性 Argmax。需要与历史 Demo/远程基线做结果回归的 `test.sh` 必须显式传入
    `--do-argmax`，不能依赖默认值。

## ASR 专属规则

Qwen3-ASR 的 feature chunk loop 可以由 Engine 编排，但前提是每个 feature chunk 都是独立
session，并在 chunk 间按 contract 清理 session：

```text
Process.preprocess(audio) -> feature chunks
Engine: for each independent feature chunk
  -> Process.build_encode_inputs -> Module.encode
  -> Process.merge_encode -> Module.prefill(full logical chunk input)
       -> Module internal language Runtime chunk loop
  -> Engine Decode loop
       -> Process.build_decode_inputs -> Module.decode(one step)
```

Engine 不得根据 `prefill_length` 遍历语言模型 Runtime chunks，也不得构造
`valid_length/current_length`。Process 可以产生未 padding 的逻辑 feature chunk；Module
负责 Encoder 固定 shape padding、Runtime length 和设备 cache。ASR 有效 scope 为
`asr.init`、`asr.load`、`asr.encode`、`asr.prefill`、`asr.decode`、`asr.e2e`、`asr.ttft`。

ForcedAligner 可使用 `Encode -> one-shot Prefill -> word-level output`，不强行增加
Decode/EOS；其 session、错误失效和性能边界仍须符合 PostMo contract。

## VLM / TTS / LALM 规则

- VLM 的 Vision 循环在 Module 内；主 Prefill/Decode 与 LLM 共用。
- TTS 和 LALM 的各 Prefill Chunk Loop 与对应 context 由 Module 维护。
- FunAudioChat 不归类为 ASR。
- 独立 C++ `tools/postmo_perf` 不属于本 Python Engine 迁移 skill；涉及该工具时使用
  `postmo-perf-model-adaptation`，只有存在直接 Python Engine 耦合时才联合检查边界。

## 类职责与文件布局

以下职责约束作用于对应类，无论这些类位于独立文件还是同一个模型专属模块。不得仅因
Engine、Process、Module、Types 和 signature 合并在同一文件中判定分层违规；应根据类定义、
调用关系、状态写入点和 Backend 边界判断。

### Types / signature

定义请求、准备结果、阶段输入输出、生成状态、采样参数和结果事件。Runtime handle、设备
tensor、真实 cache 不放入 Engine CPU state。

### Process

放置 tokenizer/processor、chat template、音频/视觉 CPU 前处理、CPU embedding、逻辑输入、
输出解析、无状态 Sampler 调用、detokenization 和稳定增量。应可在无 NPU 环境做纯 CPU 验证，不得导入
`tcim_lite` 或调用 Backend。

### Module

放置图加载、signature、`set_input`/`run`/`get_output`、Runtime padding/length、cache
bind/reset/copy/commit 和 session invalidation。`prefill(inputs)` 可在内部执行 Runtime
chunk loop；`decode(inputs)` 一次只执行一个逻辑 Decode step。

### Engine

放置请求校验、session 时机、阶段顺序、Decode 外循环、SamplingContext 管理、停止、流式结果和
请求级性能。普通阶段显式执行 Process prepare -> Module set/run/get。

Engine 不应直接解析模型 logits 或持有共享 Process 的 Sampler；应调用 Process 的
`sample_prefill_outputs()` / `sample_decode_outputs()` 等模型专属后处理接口。MTP 的
Draft/Verify 接受逻辑仍属于 Engine 调度，但 logits 位置解析和 proposal/target 分布处理
属于 Process。MTP 随机模式必须使用正确的 speculative acceptance sampling，不能用普通
Argmax 的 Token 相等比较替代。

### `demo.py`

放置 CLI、动态默认值、唯一 Engine 创建、`generate()` 调用、终端输出和报告展示。重依赖
延迟到 Engine 构造；`--help` 不加载模型、Runtime、Tokenizer 或 NPU。

## 迁移和验证

1. 记录原始入口、CLI、图签名、阶段顺序、cache、Sampling、输出和 TTFT/E2E 边界。
2. 建立职责映射，创建本地 Types/Process/Module/Engine。
3. 先做 CPU Process 验证，再做 Fake Backend/Module 调用顺序验证。
4. 验证逻辑 Prefill 调用次数、Module 内 Runtime chunk 次数、Decode 单步次数和
   `context_length` 的唯一写入点。
5. 无硬件运行语法和 `--help`；有资产/NPU 时做新旧 Demo 对照。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m compileall models/<task>/<model>
PYTHONDONTWRITEBYTECODE=1 python models/<task>/<model>/demo.py --help
git diff --check
```

缺少资产、Runtime 或 NPU 时，只能报告静态迁移和无硬件验证完成，不能声称输出、cache 或
性能已经对齐。

## 交付清单

- [ ] 原始 Demo 基线已记录且未被无必要修改。
- [ ] Engine、Process、Module、Types 位于模型目录；适用的具体类直接继承对应 PostMo 基类。
- [ ] Engine 不调用 Runtime，Process 不调用 Backend，Module 独占设备状态。
- [ ] Prefill Runtime chunk loop 在 Module，Decode token loop 在 Engine。
- [ ] ASR feature chunk 与 Runtime Prefill chunk 的边界明确。
- [ ] `context_length` 只有 Module 写入，成功提交和失败失效语义明确。
- [ ] Perf scope、计时边界、yield 暂停和 count 语义明确。
- [ ] `--help`、语法、Fake 调用顺序和 `git diff --check` 已验证。
- [ ] 真实设备回归与未完成项如实报告。
