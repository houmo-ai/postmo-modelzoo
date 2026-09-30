# PostMo Engine Review Rules

本文件是 `imodelzoo-postmo_engine-review` 的核对表。它固化 PostMo Engine 的稳定
分层职责和 Perf contract。Qwen3.5 仅作为当前参考实现；新增模型或模态时，应沿对应
模型目录的生产入口识别具体类和阶段，不得机械要求使用 Qwen3.5 类名或拓扑。

## 当前参考锚点

| Layer | Current responsibility | Hard prohibition |
|---|---|---|
| `HmQwen35Engine` 及 `HmQwen35*Engine` 变体 | 请求编排、一次逻辑 Prefill、Decode 外循环、SamplingContext、停止和流式输出 | Chunk loop、Runtime API、写 `context_length`、接触 logits 布局/TCIM/Tensor |
| `HmQwen35Process` 及 `HmQwen35*Process` 变体 | Chat Template、Tokenize、CPU Embedding、逻辑 Position/Mask、输出布局解析、调用无状态 Sampler、文本增量 | 生成历史/RNG/可变请求采样状态、真实 Cache 长度、Runtime Chunk、Cache binding、Runtime execution |
| `HmQwen35Module` 及 `HmQwen35*Module` 变体 | 图加载、Cache/session、Prefill Chunk Loop、Padding/Mask/Length、单步 Decode、`context_length` | EOS/max token/streaming/完整 Decode loop |
| `RuntimeBackend` (`TcimBackend` compatibility alias) | Load、Host input、Run+Sync、Output，以及 Tensor/Cache Runtime primitives；转发通用 artifact group | Token、EOS、Sampling、Prefill/Decode 业务语义、请求调度、`context_length` |

Qwen3-ASR 的模型本地实现补充以下职责：

| Layer | Current responsibility | Hard prohibition |
|---|---|---|
| `Qwen3AsrEngine` | 音频 feature chunk 编排、每 chunk session reset、Encode/Prefill/Decode 阶段、SamplingContext、EOS、流式输出和 ASR 指标 | logits 布局、Runtime chunk loop、Backend API、写 Module `context_length` |
| `Qwen3AsrProcess` | 音频加载/重采样、特征切分、CPU embedding、Encode/Prefill/Decode 输入输出、调用无状态 Sampler 和增量文本 | 生成历史/RNG/可变请求采样状态、Runtime cache、Backend、设备真实 context、完整生成循环 |
| `Qwen3AsrModule` | Encode 图、语言模型 Prefill/Decode、Runtime padding/length、KV cache 和 session state | Token sampling、EOS、流式输出、音频业务处理 |
| `Qwen3ForceAlignerEngine` | 一次 Encode + Prefill 编排、词级结果交付和请求级计时 | 把一次性对齐伪装成 Token Decode 循环、Backend API |

ASR Engine 的 feature-chunk loop 仅适用于每个音频 chunk 都是独立模型 session 的已声明
contract，不得扩大为允许 Engine 遍历语言模型 Runtime Prefill chunks。

## 必查源码证据

先枚举 `models/**` 中本次变更直接影响的 Python PostMo Engine 生产入口，并检查直接耦合的
Python benchmark 或测试入口。按每个入口的 import、构造和调用关系确定具体 Engine、
Process、Module 与 Backend。独立 C++ `tools/postmo_perf/**` 使用
`postmo-perf-model-adaptation`，不套用本规则。下面的 Qwen3.5 路径只用于当前 Text-only
LLM 的参考，不是未来入口白名单。Qwen3.5 当前允许多个职责类共置于一个模型专属文件，审查
必须定位类和调用点，不得用旧文件名是否存在判断 contract 是否满足：

- 普通模式的 Engine、Process、Module 和 signature：`models/llm/qwen3.5/qwen.py`。
- Prefix Cache Engine：`models/llm/qwen3.5/qwen_prefix.py`；共享普通模式的 Process/Module。
- DFlash：`models/llm/qwen3.5/qwen_dflash.py`。
- MTP：`models/llm/qwen3.5/qwen_mtp.py`。
- Pipeline：`models/llm/qwen3.5/qwen_pipeline/qwen_pipeline.py`。
- MultiBatch：`models/llm/qwen3.5/qwen_multibatch/qwen_multibatch.py`。
- Engine 的一次逻辑 Prefill：上述文件中对应 `HmQwen35*Engine` 的 `module.prefill(...)` 调用点。
- Engine 的 Decode 外循环：上述文件中对应 Engine 围绕 `module.decode(...)` 的 `while` 或等价控制流。
- Module 的 Prefill Chunk Loop：上述文件中对应 `HmQwen35*Module` 根据 `prefill_length` 计算和遍历 Chunk 的代码。
- Module 的状态提交：Prefill 成功后和 Decode 成功后的 `context_length` 写入。
- Processor 的完整逻辑输入：上述文件中对应 `HmQwen35*Process` 不包含 Chunk/runtime context 的 Prefill 构造。
- Backend 的 Runtime boundary：`backend/base.py` 和 `backend/runtime_backend.py` 中 load/set/run+sync/get 的计时与调用顺序；HMONNX 变更还需检查 `backend/hmonnx_runtime.py`。
- 当前 Text-only LLM 参考入口：`models/llm/qwen3.5/python/demo.py`。
- 当前 ASR 参考入口：`models/asr/qwen3-asr/demo.py`，包含 ASR 和 ForcedAligner 两个
  生产调用分支。
- 若存在直接复用模型目录 Process/Module 的 Python Perf 入口，按实际 import 检查；不得
  import 已删除的 `postmo_engine.module/process/engine`，也不得套用已删除的固定长度
  Python Perf 入口架构。

## P0 触发矩阵

| 违规 | 典型静态证据 | 影响 |
|---|---|---|
| Engine 切 Prefill Chunk | Engine 出现按 `prefill_length`/Chunk index 遍历并多次调用 Runtime 或 Chunk API | Engine 与模型图细节耦合，逻辑 Prefill 语义被拆散 |
| Process 维护真实上下文 | Process 写入 `context_length`、Cache length 或 Session offset | Processor 与设备 Cache 状态形成第二真值 |
| Module 控制完整 Decode | Module 内出现 EOS/max-token/token sampling 外循环 | Module 不能回到 Process 构造下一轮 Embedding，层职责反转 |
| Engine 写 Module 状态 | Engine 对 `context_length` 或设备 session state 赋值/递增 | 请求状态与设备状态失配 |
| 恢复运行时 capability map | 重新引入 `capabilities`/`CapabilityAccess`/`EngineCapabilities`，用恒真 `require()` 代替直接校验 | 公共接口膨胀，资源检查可能晚于状态改变且能力声明与真实资源漂移 |
| Backend 承担模型语义 | Backend 判断 EOS、Token、Prefill/Decode 或 Sampling | Runtime adapter 与模型/任务语义耦合 |
| Sampling 所有权越界 | Process 保存共享请求历史/RNG，或 Engine 直接解析模型 logits 并绕过 Process 采样后处理 | 多请求/MTP/MultiBatch 状态串扰，模型输出布局泄漏到流程层 |
| Sampling 默认值漂移 | `SamplingParams` 默认 Argmax，或回归入口未显式声明 `--do-argmax` | 默认行为违反 Sampling contract，回归结果无法稳定对齐历史基线 |
| MTP 随机算法错误 | 随机 MTP 仍用 Draft/Verify 的 Argmax Token 相等比较，而非 proposal/target acceptance | 输出分布错误，speculative decoding 结果不正确 |
| 输出过滤掩盖差异 | 未定位 Prompt、Tokenizer、首 Token 或远程基线前，直接过滤模型生成的角色标记/控制文本 | 真实模型行为被篡改，回归问题被隐藏 |
| Runtime 选择与 artifact 漂移 | 注入 HMONNX Runtime 后仍固定发现 `.hmm/.hmms`，或忽略 Backend `model_suffixes` | 选择了正确 Backend 但加载错误格式或找不到模型 |
| Model group 越过 load 计时 | `prepare_model_group` 提前创建真实 loader/session，实际模型加载工作落在 load scope 外 | 初始化耗时和 Runtime load 指标失真 |
| Runtime scope 越界 | Scope 把 CPU prep/normalize 算入，或 `run` 漏掉 sync | 指标口径错误，Perf 数据不可比较 |
| Scope 名称不合约 | 使用未定义 root、动态路径或不稳定 synonym | 下游报告无法稳定分类 |
| Timing 配对错误 | 非连续生命周期使用 path string 配对、异常路径泄漏 open span | E2E/TTFT 样本错误或状态污染 |
| Count 伪造 | 手工把 token/chunk/request 数写成 timing count | 性能报告统计含义错误 |
| 恢复已删除公共实现 | 新增或恢复 `postmo_engine.module`、`postmo_engine.process`、`postmo_engine.engine`，或任何 Python benchmark 直接 import 这些包 | 模型实现回到公共包，破坏模型目录合同 |

以上问题均为 `[P0]`，不按影响范围降级。

## 允许的层间关系

- Module 可以调用 Backend 的 Tensor bind/zero/copy/clone 原语；这是 Runtime primitive，不等于 Backend 拥有 Cache 语义。
- Module 可以声明通用 `model_paths` group；只有 Runtime adapter 可以解释其 loader/session 关系。Backend 不得根据 `model_role` 猜测分组。
- Engine 可以读取 `module.remaining_context` 或 `module.context_length` 做停止判断；只能读，不能写。
- Engine/sequence state 持有 `SamplingContext`（参数、历史、RNG）并决定调用时机；Process 持有无状态 Sampler、解析模型输出布局并返回 `SampleResult`。Process 不得把请求采样状态保存为实例字段。
- `SamplingParams.do_argmax` 默认必须为 `False`；`TokenSampler.sample()` 默认执行概率 Sampling，`argmax()` 或显式 `do_argmax=True` 才执行 Argmax。回归脚本应显式传递 Argmax 开关。
- Engine 应对请求选项和已加载资源做直接 preflight；Module 对设备资源保留第二道内部不变量检查。产品能力矩阵属于文档，不属于运行时 Engine contract。
- Process 可以生成 request-relative positions；Module 负责叠加当前真实 `context_length` 并生成 Runtime-specific position/length。
- Engine 可以使用 `PerfTracker` 记录请求级 E2E/TTFT；Backend public API 负责 Runtime operation timing。
- 离线测试可以使用 Fake Process/Module/Backend 验证调用次数和 contract；这不改变生产链路的职责归属。不要把模型专属测试写回公共 `postmo_engine`。
- 新模型可以在模型目录中增加新的 Demo/Example、具体 Engine/Process/Module 类和模型阶段；只要遵守稳定分层职责和对应模型已声明的阶段 contract，就不因名称或拓扑不同形成 finding。
- 公共 `utils/python/postmo_engine` 保留跨模型复用的 core、Backend、Perf、Sampling 和 Tensor 原语；具体模型实现默认放在对应模型目录，不要求恢复公共具体 Engine/Process/Module。

## 误报排除

不要仅因为以下情况报告 finding：

- `backend/` 有 Tensor handle 或 Cache binding primitive。
- 测试没有替代真实设备验证，除非本次变更已经静态引入 contract 错误。
- 历史设计文档或 `docs/*.mmd` 描述未来 VLM/ASR/TTS/LALM 能力，且本次变更未把它们宣称为当前实现。
- Module 内部有一次 Decode 的 `set/run/get` 调用；硬规则是 Module 只能执行单步，而不是禁止底层 Runtime 调用。
- Engine、Process、Module、Types 和 signature 共置于同一个模型专属 Python 文件；只要类职责、
  状态所有权和调用边界仍满足 contract，文件合并本身不是 finding。
- 纯 scope 名称风格偏好，若名称符合已声明的 PostMo 命名 contract 且没有消费者错误。
