---
name: imodelzoo-postmo_engine-review
description: "Perform static semantic review of Python PostMo Engine changes, including model-local Engine, Process, Module, Backend boundaries, Prefill/Decode ownership, context_length state, multimodal stages, and Python PerfTracker contracts. Do not use for the standalone C++ tools/postmo_perf implementation unless it directly couples to Python PostMo Engine."
---

# iModelzoo PostMo Engine Review

## 定位

先加载 `imodelzoo-code-review`，继承其 exclusions、finding 门槛、定位方式和输出模板。
本 skill 专门补充 PostMo Engine 的职责边界、循环归属、session 状态和性能 contract。

适用于 `utils/python/postmo_engine/**`、模型目录中的 Python PostMo
Engine/Process/Module/Types/Demo 及直接耦合的配置、README 和测试。这些职责类可以拆分在
多个文件中，也可以共置于一个模型专属模块。生产入口必须根据 changed paths、类定义、import、
工厂和调用关系动态枚举，不按文件名推断职责，也不把某个模型目录当成永久白名单。

独立 C++ `tools/postmo_perf/**` 不使用本 skill；它由 `postmo-perf-model-adaptation` 覆盖。
只有 C++ 工具的变更同时直接调用或修改 Python PostMo Engine 时，才审查这条跨边界耦合。

开始评审时说明：`我正在使用 imodelzoo-postmo_engine-review skill 来评审代码。`

## 必读上下文

分层职责以飞书职责边界文档为硬合同；开发说明只作落地参考。冲突时以职责边界文档和
当前代码为准。

1. `imodelzoo-code-review/SKILL.md` 及适用 references。
2. `.github/guidance/review-guidelines.md`。
3. https://houmo.feishu.cn/docx/SctBdIBOuohUAyxxHUMczcd3ndg （硬合同）
4. https://houmo.feishu.cn/docx/BahQdy5wqoFqhlxhYFTcOZb4n0f （开发参考）
5. `utils/python/postmo_engine/CLAUDE.md`。
6. `references/postmo-engine-review-rules.md`。
7. 受影响模型的实际 Demo，以及拆分或合并布局中的 Engine、Process、Module、Types、
   signature 和 Backend 调用链。

若同时涉及模型示例、README、测试配置、HMATC 或根 README，叠加对应专项 skill，不以本
skill 替代所属专项 review。

## 参考调用链

Qwen3.5：

```text
models/llm/qwen3.5/python/demo*.py
 -> HmQwen35*Engine -> HmQwen35*Process -> HmQwen35*Module -> PostMoBackend -> Runtime
```

Qwen3.5 当前实现分布在 `qwen.py`、`qwen_prefix.py`、`qwen_dflash.py`、`qwen_mtp.py`、
`qwen_pipeline/qwen_pipeline.py` 和 `qwen_multibatch/qwen_multibatch.py`。文件合并不改变
层间 contract，也不得仅因多个职责类位于同一文件形成 finding。

Qwen3-ASR：

```text
models/asr/qwen3-asr/demo.py
 -> Qwen3AsrEngine -> Qwen3AsrProcess -> Qwen3AsrModule
 -> PostMoBackend -> RuntimeBackend -> TCIM Lite or HMONNX Runtime adapter
```

同一 Demo 的 ForcedAligner 分支为：
`Qwen3ForceAlignerEngine -> Qwen3ForceAlignProcess -> Qwen3ForceAlignerModule`。
共享 Demo 或音频前处理不代表两套模型拥有相同的阶段 contract。

## 强制职责

### Engine

必须负责直接请求/资源校验、每请求 session reset、阶段编排、Decode token 外循环、
SamplingContext/调用时机、
EOS/停止、最大长度、流式结果和请求级 E2E/TTFT。Engine 禁止调用 Backend/Runtime，接触
HMM/Tensor handle/图端口，写 Module 的 `context_length`，或切分、padding、构造 Runtime
`valid_length/current_length`。
Engine 不应直接解析模型 logits 或持有共享 Process 的 Sampler；应调用 Process 的采样后处理
接口。默认 Sampling 必须由 `SamplingParams` 的 `do_argmax=False` 表达，只有显式
`do_argmax=True` 才使用 Argmax；需要基线对齐的回归入口应显式传 `--do-argmax`。
不要求也不允许恢复已删除的运行时 `capabilities`、`CapabilityAccess` 或
`EngineCapabilities` 合同；不支持的选项必须由所属层直接拒绝。Vision 等资源依赖功能应在
Engine 改变请求/session/perf 状态前预检，Module 同时保留内部不变量检查。

### Process

必须负责 raw input、Tokenizer/Processor、chat template、音频/视觉 CPU 前处理、CPU
embedding、逻辑输入、request-relative position/mask、输出布局解析、调用无状态 Sampler 和
增量文本。ASR 的音频
加载/重采样、feature 准备及 ForcedAligner 词级时间戳解析属于 Process。Process 禁止调用
Backend/Runtime、绑定或清零设备 cache、持有真实 `context_length`、生成历史、RNG、可变
请求采样状态、EOS 或完整生成循环。
Process 的 Sampler 必须是无状态策略对象；模型输出布局、有效 logits 位置和 MTP
proposal/target 分布由 Process 解析。MTP 的 Draft/Verify 接受与 Cache commit 仍由 Engine
调度，随机模式不得退化为普通 Argmax 的 Token 相等比较。

### Module

必须负责模型加载、Runtime signature、输入输出适配、设备 tensor、cache/session state、
Runtime padding/length、Prefill 内部 chunk loop 和单步 Decode。只有 Module 能写真实
`context_length`，且必须在对应执行成功后提交；`clear_session()` 必须同步重置设备状态。
Module 禁止 tokenizer、业务音频/图片处理、Sampling、EOS、流式输出和用户打印。

### Backend

只负责 model load、host input、run+required sync、output copy/read 及 opaque Tensor/cache
原语。Backend 禁止知道 Token、EOS、Sampling、Prefill/Decode 语义、请求调度、文本后处理
或 `context_length`。Module 决定 cache 生命周期和绑定对象，Backend 只提供 Runtime 原语。
`RuntimeBackend` 可把通用模型路径组转交给 Runtime adapter，但不得按 `model_role` 推导或
硬编码 Prefill/Decode 业务策略；HMONNX 的共享 loader、设备配置和 artifact metadata 属于
Runtime adapter。模型目录发现必须服从 Backend 的 artifact suffix contract，不得注入
HMONNX 后仍固定搜索 `.hmm/.hmms`。

## 循环和状态

- 一次请求对语言模型只调用一次逻辑 `module.prefill(full logical inputs)`。
- `Module.prefill()` 内部根据模型 `prefill_length` 完成 Runtime chunk loop。
- Engine 的循环围绕 Decode token；`Module.decode()` 一次只执行一个逻辑 Decode step。
- EOS 不得提交到下一轮 cache；达到 max token 或 context capacity 时由 Engine 停止。
- `context_length` 只能由 Module 写入，且只能在执行成功后更新。
- ASR 的 feature-chunk loop 是允许的模型专属例外：只有当每个音频 chunk 是独立 session，
  Engine 才能编排 chunk 并在 chunk 间 `clear_session()`。这不允许 Engine 遍历语言模型
  Runtime chunks，也不允许 Engine 构造 Runtime length。
- ForcedAligner 可以是 Encode 后的一次性 Prefill，不强行套用 Decode/EOS；仍须检查
  session、错误失效和状态提交语义。
- VLM 的 Vision 循环在 Module 内；主 Prefill/Decode 与 LLM 共用。
- TTS 和 LALM 的各 Prefill Chunk Loop 与对应 context 由 Module 维护；FunAudioChat
  不归类为 ASR。
- 禁止恢复公共 `postmo_engine.module`、`postmo_engine.process` 或 `postmo_engine.engine`。
- 若其他 Python Perf/benchmark 入口复用模型目录 Process/Module，应按真实 import 和调用链
  检查职责边界；不要套用已删除的固定长度 Python Perf 入口或 Runner 架构。

## Perf contract

scope 必须使用稳定的 `<model_type>.<stage>` 或 `<model_type>.<stage>.<operation>`。
Text-only 使用 `llm.*`；ASR/ForcedAligner 使用：

```text
asr.init       asr.load       asr.encode       asr.prefill
asr.decode     asr.e2e        asr.ttft
asr.encode.set_input   asr.encode.run   asr.encode.get_output
asr.prefill.set_input  asr.prefill.run  asr.prefill.get_output
asr.decode.set_input   asr.decode.run   asr.decode.get_output
```

Runtime scope 只计实际 Runtime load、Host-to-device set、run+sync 或 Device-to-host copy；
不得混入 CPU 准备、reshape、normalize、NumPy copy，不能漏计 sync、重复计时或用 token/
chunk/request 手工伪造 timing count。`e2e`/`ttft` 的流式 yield 必须用 handle-based span
暂停和恢复，异常路径必须关闭或取消 span。固定长度工具用 Encode/Prefill 近似 TTFT 时，
报告必须明确写出 approximation。

## 审查方法和输出

按 changed paths 还原每个入口的数据流：raw request -> Process -> Module -> Backend ->
Process output -> Engine stop/stream。搜索所有 `context_length` 赋值、prefill/decode/ASR
feature chunk 循环、Backend 调用和 Perf scope。只有本次变更引入、静态可达且违反上述硬
contract 的问题才报告；确认的职责或 Perf contract 违规统一为 `[P0]`，并写明触发条件、
影响和最小修复方向。

没有问题时必须输出：

```markdown
## Findings

No actionable findings.
```
