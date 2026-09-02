---
name: imodelzoo-postmo_engine-review
description: "Perform static semantic review of PostMo Engine changes, with mandatory checks for model-local Engine, Process, Module, shared Backend responsibility boundaries, Prefill/Decode loop ownership, context_length state ownership, and PostMo Perf scope and timing contracts. Any confirmed violation of these hard contracts is P0. Use for changes under utils/python/postmo_engine/**, model-local PostMo implementations under models/**, tools/postmo_perf/**, and directly coupled examples or documentation."
---

# iModelzoo PostMo Engine Review

## 定位与严重程度

先加载 `imodelzoo-code-review`，继承其 Review Exclusions、静态评审能力边界、finding 写法和输出模板。本 skill 只补充 PostMo Engine 的强制职责与 Perf 规则。

本 skill 适用于：

- `utils/python/postmo_engine/**` 中的公共 core、Backend、Perf、Sampling 和基础 contract。
- `models/**` 中直接使用 PostMo contract 的模型本地 Engine、Process、Module、Types 和 Demo。
- `tools/postmo_perf/**` 中直接调用 PostMo Engine/Module/Process/Backend/Perf 的集成。
- 直接调用 `postmo_engine` 的模型示例、性能工具或部署入口。
- 影响 PostMo Engine 公共协议、Engine/Process/Module/Backend 数据流的跨目录变更。

PostMo Engine 的生产调用入口由各模型目录的实际 Demo/Example 定义，通常位于
`models/<task>/<model>/**`；公共 `utils/python/postmo_engine/examples/**` 不是固定的
生产入口约定。评审时必须根据 changed paths、import、工厂方法和直接调用关系发现本次
受影响的全部模型入口，不能把某一个模型示例永久视为唯一入口。当前 Qwen3.5 本地
`models/llm/qwen3.5/python/demo.py`、`demo_mtp.py` 和 `demo_prefix_caching.py` 可作为
参考实现，但不限制后续新增其他模型或模态入口。`tests/unit/` 只作为简单离线单元测试
和回归上下文，不是生产调用入口；测试可用于确认 contract、调用次数、错误语义和 Perf
scope，但不能替代对受影响生产示例的静态审查。

**本专项的 P0 规则：**

- 只要本次变更使 Engine、Process、Module 或 Backend 违反下述职责边界，直接报告 `[P0]`。
- 只要本次变更违反下述 Perf scope 命名、计时边界、配对机制或计数语义，直接报告 `[P0]`。
- 不因问题只影响非默认参数、测试路径、性能报告或“可以通过调用方绕过”而降级；这些 contract 是 PostMo Engine 的硬规范。
- P0 finding 必须仍然满足通用 finding 门槛：由本次变更引入或扩大、具有静态可确定的触发条件、说明具体行为影响，并定位到最窄 changed line。
- 仅有架构偏好、未被当前 contract 约束的命名建议、外部 Runtime 未提供证据的猜测，不形成 finding。

开始评审时说明：`我正在使用 imodelzoo-postmo_engine-review skill 来评审代码。`

## 必读上下文

评审前按以下顺序读取：

1. `imodelzoo-code-review/SKILL.md` 和适用的 references。
2. `.github/guidance/review-guidelines.md`，应用全局 Review Exclusions。
3. `utils/python/postmo_engine/CLAUDE.md`。
4. 本 skill 的 [`references/postmo-engine-review-rules.md`](references/postmo-engine-review-rules.md)。
5. 根据 changed paths 和 import 关系枚举模型目录中与本次变更直接耦合的生产入口，
   并读取这些入口实际调用的 Engine、Process、Module、Backend 和模型适配代码。
   如果变更新增入口，将新入口纳入评审；如果公共 contract 变化，搜索并检查所有受影响入口。
   `tools/postmo_perf/**` 若直接消费公共或模型本地实现，也纳入同一 review unit。

如果当前变更还涉及模型目录、模型 README、测试生成配置、HMATC 公共行为或根 README，叠加 `imodelzoo-model-review` 或 `imodelzoo-hmatc-review`，不以本 skill 替代所属专项 review。

## 评审单元与数据流

不要孤立评审单个类或单个方法。将以下内容作为一个 PostMo Engine review unit：

- `models/**` 中本次新增、修改或受公共 contract 影响的模型生产入口，以及直接耦合的 `tools/postmo_perf/**` 入口。
- `engine/**`、`process/**`、`module/**`、`core/**`、`backend/**` 和 `sampling/**` 的 changed files。
- 直接耦合的模型目录、Runtime adapter、Perf 集成、配置、README 和测试定义。
- 每个受影响示例都应还原实际调用链。当前 Qwen3.5 Text-only 的参考链路为：

```text
models/llm/qwen3.5/python/demo.py
    -> Qwen35Engine
    -> Qwen35Process
    -> Qwen35Module
    -> TcimBackend
    -> TCIM Lite
```

沿下面的请求数据流追踪每个 changed identifier、字段、状态和调用：

```text
raw request
    -> Engine request validation / clear_session
    -> Process preprocess / logical Prefill input
    -> Module.prefill(full logical input)
       -> Module internal Prefill Chunk Loop
       -> Backend set / run + sync / get
    -> Process Prefill output processing / sampling
    -> Engine Decode outer loop
       -> Process Decode input construction
       -> Module.decode(one step)
       -> Process output processing / sampling
    -> Engine EOS / max length / streaming / final result
```

## 强制职责检查

### Engine

Engine 必须负责：

- 请求校验、能力校验和每请求 session reset。
- 调用一次逻辑 `Module.prefill(full_inputs)`。
- 控制 Decode token 的外循环。
- 判断 EOS、`max_new_tokens`、context capacity 和 StopReason；如果本次变更引入或修改取消能力，取消状态必须由 Engine 处理。
- 调用 Process 构造下一轮 Decode 输入、处理输出和采样。
- 管理流式输出、最终结果和请求级 E2E/TTFT/TPOT 语义。

Engine 禁止：

- 计算或遍历 Prefill Chunk 数量、切分 Chunk、Padding 到固定图 Shape、构造 Runtime `valid_length/current_length`。
- 直接调用 Backend 的 `set_input`、`run`、`sync`、`get_output` 或 Tensor/Cache API。
- 导入或暴露 TCIM Model、Tensor Handle、图端口名称或 Runtime-specific signature。
- 写入、递增、重置或复制 Module 的真实 `context_length`。
- 把完整 Decode 循环封装进 Module，或让 Module 为了循环反向依赖 Process/Sampler。

上述任一违规由本次变更引入时报告 P0。

### Process

Process 必须负责：

- Raw input、Chat Template、Tokenizer、CPU Embedding Lookup。
- 构造完整逻辑 Prefill 输入，而不是按 Runtime Chunk 构造输入。
- 请求内相对 Position、逻辑 Attention Mask、Decode Token Embedding。
- Prefill/Decode 输出解析、Token 到文本的增量处理。
- 仅在当前具体实现明确规定时执行输出处理；Qwen3.5 当前的 Greedy Sampling 由 Engine 调用 Sampler 完成。

Process 禁止：

- 持有或计算设备真实 Cache 的 `context_length`、`context_max_length` 或下一步写入位置。
- 实现 Prefill Chunk Loop、固定图 Shape Padding、Runtime `valid_length/current_length` 的 Session 叠加。
- 绑定、清零或操作 KV/Conv/Recurrent Cache。
- 调用 Backend、TCIM Runtime 或直接执行模型。
- 把 sampling、EOS、`max_new_tokens` 或完整生成循环偷偷放入输入输出处理层。

### Module

Module 必须负责：

- Prefill/Decode 模型加载、签名适配、Cache 绑定和 session/device state。
- `prefill()` 接收完整逻辑输入，并在内部根据模型 `prefill_length` 完成 Chunk Loop。
- Chunk Slice、Padding、Mask、`valid_length/current_length` 和 Runtime 输入准备。
- 每次 `decode()` 只执行一个逻辑 Decode Step。
- 只有模型执行成功后才提交 `context_length`；Prefill 完成后提交本次有效输入长度，Decode 成功后提交本次有效 Token 数。
- `clear_session()` 同时重置 `context_length` 和相关设备状态。
- 失败状态和 session invalidation。

Module 禁止：

- 控制 EOS、`max_new_tokens`、取消、流式文本或完整 Decode token 外循环。取消仅在当前实现声明支持时检查，不因现有版本未提供取消字段而单独形成 finding。
- 依赖 Tokenizer、Sampler 或用户请求状态来决定完整生成流程。
- 将 Prefill Chunk Loop 暴露给 Engine，要求 Engine 逐 Chunk 调用 Module。
- 让 Engine 或 Process 成为 `context_length` 的第二个可写真值来源。

### Backend

Backend 必须负责：

- Runtime model load、Host input set、run + required sync、output copy/read。
- 必要的 opaque Model/Tensor handle、device bind、zero、copy、clone 等 Runtime 原语。
- 稳定的 Runtime Perf boundary 和底层错误传播。

Backend 禁止知道或实现：

- Token、Tokenizer、EOS、Sampling、StopReason、Streaming。
- Prefill/Decode 流程语义、Chunk 数量或 `context_length`。
- 请求级调度、最大生成长度或文本后处理。

Module 决定 Cache 的绑定对象和生命周期策略；Backend 只执行对应 Runtime 原语。仅因 Backend 存在 Tensor/Cache primitive 不得报告越界，只有 Backend 承担模型语义时才报告 P0。

## Prefill / Decode 循环硬规则

必须确认：

- Engine 对一次请求只发起一次逻辑 `module.prefill()`。
- Module 的 `prefill()` 内部计算 `nchunk = ceil(input_length / prefill_length)` 并执行每个 Chunk。
- Engine 不知道 Chunk 数量，也不接收 Chunk-level Runtime 输入。
- Engine 的 `while`/等价控制结构围绕 Decode token 迭代，并在每一轮经过 Process、Module 单步 Decode 和采样。
- Module 的 `decode()` 没有 token 生成外循环；一次调用对应一次模型 Decode 执行。
- EOS 不提交到下一轮 Cache；达到 `max_new_tokens` 或 context capacity 时 Engine 停止。若变更涉及取消能力，取消判断也必须留在 Engine。
- `context_length` 只能由 Module 写入，且只能在对应执行成功后更新。

如果变更造成循环归属反转、重复循环、漏掉 Process 往返、或使 `context_length` 与设备提交状态失配，均报告 P0。

## Perf 硬规则

### Scope 命名

所有新增或修改的 Perf path 必须符合：

```text
<model_type>.<model_stage>
<model_type>.<model_stage>.<model_operation>
```

当前 Text-only LLM 使用 `llm` 根路径。允许的稳定语义包括：

```text
llm.load
llm.prefill
llm.decode
llm.e2e
llm.ttft
llm.load.prefill_model
llm.load.decode_model
llm.prefill.set_input
llm.prefill.run
llm.prefill.get_output
llm.decode.set_input
llm.decode.run
llm.decode.get_output
```

禁止使用 `postmo.e2e`、`postmo.prefill`、`postmo.decode`、`llm.inference`、`llm.generate` 等未定义替代名，除非同一变更同时更新规范和所有消费者。Scope 名称不得编码模型路径、token 数、request ID、Chunk 序号或其他动态维度；这些必须放入 attributes 或报告 metadata。

### Runtime 计时边界

必须检查实际计时边界，而不是只检查 scope 字符串：

| API | 计时内容 | 不得计入该 Runtime scope |
|---|---|---|
| `load_model` | 实际 `_load_prepared_model` Runtime load | path、option、dummy input 准备 |
| `set_host_input(s)` | 实际 Host-to-device set API | host 校验、reshape、contiguous、CPU 准备 |
| `run` | Runtime `run` 和必要的 `sync` | 不得漏掉 sync |
| `get_output` | 实际 Device-to-host copy API | NumPy copy、host normalize |

违反上述边界、漏计 Runtime sync、重复计时同一 Runtime 操作或把 CPU 准备混入 Runtime scope，直接 P0。

### Engine / stage timing

- `llm.e2e` 必须覆盖完整请求阶段；若流式 yield 会暂停生命周期，使用 handle-based `start/end` 成对管理，不能把路径字符串当作新的配对机制。
- `llm.ttft` 只能表示请求开始到首 Token 的真实生命周期；固定长度性能工具用 Prefill 作为 TTFT 近似时，报告必须显式声明 approximation。
- `llm.decode`、`llm.prefill` 等 stage scope 必须覆盖定义的连续阶段，不得只包围任意 CPU 操作或遗漏对应阶段。
- Process、Sampler、Module 控制逻辑不得自行自动打点；只有明确批准且符合命名契约的阶段/操作 scope 才能新增。
- `count` 表示该 exact path 已完成的 timing sample 数，不是 token 数、Chunk 数或 request 数。不得通过手工累加 token/Chunk 伪造 timing count。
- failed sample 是否保留必须与正常聚合的 status 过滤一致，不能把失败执行当作成功性能样本。

### Perf data and reporting

- PerfTracker 只记录原始 timing facts；P50/P95/P99、TTFT/TPOT/TPS 聚合和最终 PostMo 报告属于 `tools/postmo_perf` 或既定报告层，不得将单一报告格式的聚合逻辑塞入 Engine/Module tracker。
- 新增原始字段必须进入标准 `PerfSample`/`PerfSnapshot` 数据模型，不得只写入某个 formatter 的临时字段。
- `snapshot()` 必须独立于后续 `reset()`；嵌套 mapping 不能被后续 reset 修改。
- Legacy YAML serialization 只能作为兼容行为；新代码不得从 Engine internals 手工拼接标准 PostMo report。

上述任一违反现有 PostMo Perf contract 的变更直接报告 P0。

## 静态审查方法

1. 先应用全局 exclusions；排除路径只作为只读上下文，不定位 finding。
2. 动态枚举受影响模型目录中的生产入口并还原各自直接调用链，确认本次 changed path 属于哪一层；不要默认所有模型都经过 Qwen3.5 类，也不要默认具体实现位于公共 `postmo_engine/engine|module|process` 目录。
3. 对每个 changed method 追踪调用者、被调用者、输入输出对象和状态写入点。
4. 搜索所有 `context_length` 赋值、`prefill`/`decode` 循环、Backend 调用和 Perf scope，确认只有规定层承担对应职责。
5. 对每个 Perf path 核对名称、scope 嵌套、start/end 配对、异常路径、count 语义和报告消费者。
6. 检查文档、所有受影响模型入口、`tools/postmo_perf`、tests/unit 和实现是否把同一职责描述成不同层；若本次变更造成任一生产入口与 contract 不一致，报告 P0。
7. 测试只用于验证 contract 和覆盖定义；不把 `tests/unit/` 当作生产入口，也不声称执行测试、设备推理或 Perf。
8. 对外部 TCIM/HMM contract 不足的行为不做经验猜测；只有代码已违反本仓库明确 contract 时报告 P0。

## Findings 要求

除继承通用 finding 要求外，PostMo P0 finding 必须明确写出：

- 被违反的层职责或 Perf contract。
- 可触发条件，例如某个合法 prompt 长度、一次 Decode、某个 scope 或异常路径。
- 具体影响，例如 Chunk 被重复/遗漏、Cache/context_length 失配、EOS/长度控制失效、性能指标不可解释或报告聚合错误。
- 最小修复方向，例如把循环移回 Module/Engine、删除第二个状态写入点、调整 scope 边界或改用 handle-based timing。

不要把“职责不够优雅”“可以抽象”“缺少真实设备测试”单独写成 finding。测试缺口只有在本次变更造成 contract 失效且已有可达错误路径时才报告，并按本专项规则定 P0。

## 输出

使用 `imodelzoo-code-review` 的标准模板，且 findings 按 P0 优先、文件和行号排序。没有问题时必须写：

```markdown
## Findings

No actionable findings.
```

普通 code review 不修改代码、不运行命令、不发布评论。只有用户明确要求修复或发布时才进入实施或 Gerrit 流程。
