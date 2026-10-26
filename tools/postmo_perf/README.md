# postmo_perf 性能测试工具

本代码用于在后摩系列芯片（XH2）的设备上测试 llm、vlm、asr、tts 和 embedding 模型推理性能。当前支持 linux、windows11 和 android native 环境（使用 adb 运行）。

项目只生成一个 `postmo_perf` 可执行文件。LLM/VLM、ASR、TTS、Embedding 按子命令组织，共享 `common` 监控与 dump 代码，并在同一进程内分发到对应实现。

| 工具 | 目录 | 命令 | 职责 |
| --- | --- | --- | --- |
| LLM/VLM | `llm_perf/` | `postmo_perf llm` | 大语言模型和视觉语言模型性能测试 |
| ASR | `asr_perf/` | `postmo_perf asr` | ASR 模拟性能测试 |
| TTS | `tts_perf/` | `postmo_perf tts` | Qwen3-TTS 模拟性能测试 |
| Embedding | `embedding_perf/` | `postmo_perf embedding` | GTE、Qwen3、Qwen3-VL、WeMM 模拟 Prefill 性能测试 |

统一入口按子命令分发，子命令之后的参数保持不变：

```bash
postmo_perf llm --prefill model_prefill.hmm --decode model_decode.hmm --embedding quant_embedding.bin --input 256 --output 100
postmo_perf asr --config asr_perf/configs/template.yaml
postmo_perf tts --config tts_perf/configs/template.yaml
postmo_perf embedding --config embedding_perf/configs/template.yaml
```

安装产物在 `tools/bin/`，仅包含一个 `postmo_perf` 可执行文件。各子命令的 YAML 不支持混合 Streams：每个子命令只接受自己类型的配置。例如，`postmo_perf llm` 遇到 `--encode` 或 `--tts_audio_length` 会报错并提示改用 `postmo_perf asr` / `postmo_perf tts`。

Embedding 首版支持单 device、batch=1、分块 Prefill 和可选的单规格 Vision；不执行真实图像预处理、特征融合或向量后处理。输入契约、完整命令和计时边界见 [Embedding 使用说明](#embedding-性能测试)。四个模型已使用 v1.6.0 制品完成 Linux XH2 单设备回归；具体输入长度、视觉规格及未验证范围见该说明的验收章节。

## 目录

- [postmo\_perf 性能测试工具](#postmo_perf-性能测试工具)
  - [目录](#目录)
  - [1.工具说明](#1工具说明)
    - [1.1 文件及功能支持度说明](#11-文件及功能支持度说明)
    - [1.2 流程说明](#12-流程说明)
    - [1.3 参数说明](#13-参数说明)
    - [1.4 用法说明](#14-用法说明)
      - [1.4.1 embedding模型转换](#141-embedding模型转换)
      - [1.4.2 指令启动](#142-指令启动)
      - [Embedding 性能测试](#embedding-性能测试)
      - [OCR 模型的 VLM 性能测试方式](#ocr-模型的-vlm-性能测试方式)
      - [1.4.3 配置文件启动](#143-配置文件启动)
  - [2.快速开始](#2快速开始)
    - [2.1 环境准备](#21-环境准备)
    - [2.2 一键运行](#22-一键运行)
  - [3.免责声明](#3免责声明)

## 变更日志
- [20260928]
  - 统一为单一 `postmo_perf` 可执行文件，LLM/VLM、ASR、TTS 通过 `llm`、`asr`、`tts` 子命令在进程内分发
  - 不再生成或依赖 `llm_perf`、`asr_perf`、`tts_perf` 子可执行文件

## 1.工具说明

### 1.1 文件及功能支持度说明

文件目录如下：
| 文件名称                | 说明                                                |
| ----------------------- | --------------------------------------------------- |
| CMakeLists.txt          | 顶层构建，编译唯一的 `postmo_perf` 可执行文件         |
| postmo_perf.cc          | `postmo_perf <llm\|asr\|tts\|embedding>` 统一进程内分发入口    |
| common/                 | 各子命令共享的 CLI、device_monitor、host_monitor、perf_dumper |
| llm_perf/llm_perf.cc    | LLM/VLM 子命令入口                                  |
| llm_perf/src/utils/HmEmbedding.cc | embedding类实现                                     |
| llm_perf/src/llm/HmllmInfer.cc  | 实现llm模型单batch具体推理流程                      |
| llm_perf/src/vlm/HmvllmInfer.cc | 实现vlm模型单batch具体推理流程                      |
| llm_perf/src/llm/HmllmInferMultiBatch.cc | 实现llm多batch具体推理流程，仅支持xh2     |
| asr_perf/asr_perf.cc    | ASR 子命令入口                                      |
| asr_perf/src/PerfAsr.cc     | 实现ASR模拟性能测试（PerfAsr）流程                  |
| tts_perf/tts_perf.cc    | TTS 子命令入口                                      |
| embedding_perf/ | Embedding 模拟输入、分块 Prefill、可选 Vision 与结果输出 |
| tts_perf/src/PerfTts.cc     | 实现Qwen3-TTS模拟性能测试流程                       |
| convert_embed.py        | 将普通单表token embedding转换为原始FP16 `.bin`，供LLM/VLM/ASR及Embedding使用；Qwen3-TTS使用专用转换流程 |
| device_monitor          | 监控设备温度、功率、IPU频率的类实现                 |
| perf_tracker            | 性能采集类功能实现                                  |
| perf_dumper             | 性能数据落盘及性能数据可视化类功能实现              |
| host_monitor            | 主机侧内存监控类实现                                |
| build_linux.sh          | Linux平台 postmo_perf 编译脚本                      |
| build_ndk.sh            | Android平台 postmo_perf 编译脚本                    |
| build_win.bat           | Win11平台 postmo_perf 编译脚本                      |
| build_OHOS.sh           | OHOS平台 postmo_perf 交叉编译脚本                   |

LLM/VLM、ASR、TTS、Embedding 会共同链接进 `postmo_perf`，当前不提供按子命令裁剪的 CMake 选项。

功能支持度说明：
  - 具体支持的模型参考models目录下llm和vlm模型支持的平台。
  - 支持的芯片型号为：xh2。
  - 支持的大道软件版本要求如下：xh2≥v0.6.0 。
  - 支持device的温度、功率、IPU频率监控，仅监控本次推理最终选中的device，日志保存在`./logs/device_<id>_<YYYY_MM_DD_HH_MM_SS>.log`。LLM/VLM、ASR和TTS性能日志统一保存在`./logs/perf_dumper_<dev1_dev2>_<YYYY_MM_DD_HH_MM_SS>.log`，`logs/`目录会自动创建；多设备ID以下划线连接。同一秒内重复或多进程运行发生设备或性能日志文件名冲突时，时间戳会顺延到首个未占用秒值，已有日志不会被覆盖。
  - 温度监控带告警功能，当温度大于80℃时，程序会打印警告信息，温度大于100℃时，程序会强制退出。
  - 主机侧的内存监控仅支持linux平台。
  - **配置文件启动方式为yaml文件。**
  - TTS首版本固定为streaming fixed-frame模式，固定Chinese、vivian、seed 42和单device，不处理真实文本，不支持用户设置mode、language、speaker或seed。
  - TTS使用随机正文token执行TextEmbedding、TextProjection、Talker、CodePredictor和StatefulDecoder完整链路；`token_per_second`默认3，`output_wav`可选。

Qwen3-TTS支持度如下：

| 项目 | 当前支持情况 |
| --- | --- |
| 模型类型 | 仅支持Qwen3-TTS CustomVoice；不支持Base voice clone |
| 模型规格 | 支持CustomVoice模型的相同HMM接口，已验证`0.6b-customvoice`；`1.7b-customvoice`需使用对应规格的完整HMM和embedding资产 |
| 推理模式 | 仅支持streaming fixed-frame，不支持oneshot和自然EOS停止 |
| 输入 | 不接收真实文本和tokenizer；根据`tts_audio_length * token_per_second`生成固定seed的随机正文token |
| 音频长度 | `ceil(tts_audio_length / 0.08)`得到目标codec frame数；实际nominal时长可能向上取整到0.08秒的整数倍 |
| Prompt条件 | language固定Chinese，speaker固定vivian，seed固定42 |
| 设备 | 仅支持单device；不支持TTS `.hmms`多device运行 |
| 平台 | 当前TTS perf已在Linux XH2验证；postmo_perf的其他平台构建不等同于TTS运行已验证 |
| 模型链路 | TextEmbedding、TextProjection、Talker Prefill/Decode、CodePredictor Prefill/Decode、StatefulDecoder |
| 指标 | E2E、RTF、TTFA、Codec Frames/s及各阶段总耗时/调用次数/平均耗时 |
| 进度与日志 | Warmup和每个正式loop显示codec frame进度条；每个loop写入`logs/perf_dumper_<dev1_dev2>_<YYYY_MM_DD_HH_MM_SS>.log`，终端和YAML展示Average结果 |
| WAV输出 | `--output_wav`可选，每组保存最后一个正式loop；多组文件名增加case和token速率后缀，写盘耗时不计入E2E和RTF |
| Embedding准备 | 不支持使用`tools/postmo_perf/convert_embed.py`转换；必须使用Qwen3-TTS demo目录的`get_model.py`准备 |

### 1.2 流程说明

程序按以下流程进行：

1. 解析用户设置的perf参数
2. 依据所选二进制创建对应模型推理Module
3. 准备模型输入输出数据和输入输出内存
4. 根据设定的次数执行输入数据->推理->获取结果循环，统计单次推理的性能和平均性能
5. 输出性能评估结果指标参考如下多表：
- 表一：Prefill模型指标
  | Prefill Stage 指标                      | 说明                                                                |
  | --------------------------------------- | ------------------------------------------------------------------- |
  | Prefill Total Time                      | Prefill阶段总耗时，单位（ms）                                       |
  | Prefill Total Speed                     | Prefill阶段总速度，单位（tokens/s）                                 |
  | Tokenization total Time                 | Tokenization耗时，单位（ms）                                        |
  | Embedding total Time                    | Embedding操作总耗时，单位（ms）                                     |
  | API SetInput  total Time                | tcim runtime setinput API总耗时，单位（ms）                           |
  | API Inference total Time                | tcim runtime run+sync API总耗时，单位（ms）                           |
  | API Inference Speed                     | tcim runtime run+sync API速度，单位（tokens/s）                     |
  | API GetOutput total Time                | tcim runtime GetOutput API总耗时，单位（ms）                          |

- 表二：Decode模型指标
  | Decode Stage 指标                       | 说明                                                                |
  | --------------------------------------- | ------------------------------------------------------------------- |
  | Decode Total Time                       | Decode阶段耗时，单位（ms）                                          |
  | Decode Total Speed                      | Decode阶段速度，单位（tokens/s）                                    |
  | Tokenization total Time                 | Tokenization耗时，单位（ms）                                        |
  | Embedding total Time                    | Embedding操作总耗时，单位（ms）                                     |
  | API SetInput  avg Time                  | tcim runtime setinput API平均耗时，单位（ms/token）                 |
  | API Inference avg Time                  | tcim runtime run+sync API平均耗时，单位（ms/token）                 |
  | API Inference avg Speed                 | tcim runtime run+sync API速度，单位（tokens/s）                     |
  | API GetOutput avg Time                  | tcim runtime GetOutput API平均耗时，单位（ms/token）                |

- 表三：Vision模型指标
  | Vision Stage 指标                       | 说明                                                                |
  | --------------------------------------- | ------------------------------------------------------------------- |
  | Vision Total Time                       | Vision阶段耗时，单位（ms）                                          |
  | Vision Total Speed                      | Vision阶段速度，单位（tokens/s）                                    |
  | Preprocessing Time                      | Preprocessing耗时，单位（ms）                                       |
  | API SetInput  total Time                | tcim runtime setinput API总耗时，单位（ms）                         |
  | API Inference total Time                | tcim runtime run+sync API总耗时，单位（ms）                         |
  | API Inference Speed                     | tcim runtime run+sync API速度，单位（images/s）                     |
  | API GetOutput total Time                | tcim runtime GetOutput API总耗时，单位（ms）                        |

- 表四：总体性能指标
  | Overall 指标                            | 说明                                                                |
  | --------------------------------------- | ------------------------------------------------------------------- |
  | TTFT (Time to First Token)              | 输出第一个token的耗时，单位（ms）                                   |
  | TPOT (Time Per Output Token)            | Decode模型每秒输出的token数，单位（tokens/s）                       |
  | E2E Latency (End-to-End Latency)        | 端到端总时间，单位（s）                                             |
  | E2E TPS (End-to-End Tokens Per Second)  | 端到端每秒输出的token数，单位（tokens/s）                           |

- 表五：ASR模拟性能测试指标（`asr_perf`）
  | ASR Stage 指标                          | 说明                                                                |
  | --------------------------------------- | ------------------------------------------------------------------- |
  | encode preprocess                       | encode预处理耗时，单位（ms）                                        |
  | encode inference                        | encode推理耗时，单位（ms）                                          |
  | encode postprocess                      | encode后处理耗时，单位（ms）                                        |
  | prefill preprocess                      | Prefill预处理耗时，单位（ms）                                       |
  | prefill inference                       | Prefill推理耗时，单位（ms）                                         |
  | prefill postprocess                     | Prefill后处理耗时，单位（ms）                                       |
  | decode preprocess                       | Decode预处理耗时，单位（ms），括号内为调用次数和平均耗时             |
  | decode inference                        | Decode推理耗时，单位（ms），括号内为调用次数和平均耗时               |
  | decode postprocess                      | Decode后处理耗时，单位（ms），括号内为调用次数和平均耗时             |
  | transcribe total                        | ASR转录总耗时，单位（ms）                                           |
  | E2E                                     | 端到端总耗时，单位（ms）                                            |
  | TTFT                                    | 首个token耗时，单位（ms）                                           |
  | Prefill TPS                             | Prefill阶段吞吐量，单位（tokens/s）                                 |
  | Decode TPS                              | Decode阶段吞吐量，单位（tokens/s）                                  |
  | Overall TPS                             | 整体吞吐量，单位（tokens/s）                                        |
  | Avg Decode Latency                      | 平均Decode延迟，单位（ms/token）                                    |
  | Simulated Audio                         | 模拟音频时长，单位（s）                                             |
  | Chunks                                  | 分块数量（由 `--chunk` 指定，audio_len=chunk×encoder_window×0.01s） |
  | Output Tokens                           | 输出token总数（=Σ每chunk的decode轮数）                              |
  | Overall RTF                             | 整体实时因子（Real-Time Factor），小于1表示快于实时                  |
  | Inference RTF                           | 推理实时因子                                                        |
  | Encode Per Chunk                        | 每个chunk的encode阶段平均耗时，单位（s）                            |
  | Prefill Per Chunk                       | 每个chunk的prefill阶段平均耗时，单位（s）                           |
  | Decode Per Chunk                        | 每个chunk的decode阶段平均耗时，单位（s）                            |

- 表六：TTS模拟性能测试指标（`tts_perf`）
  | TTS指标                                 | 说明                                                                |
  | --------------------------------------- | ------------------------------------------------------------------- |
  | E2E                                     | 本轮请求开始到完整waveform在host侧可用的端到端耗时，单位（ms）；YAML字段为`e2e_latency` |
  | RTF                                     | 实时因子，`E2E_seconds / nominal_audio_length`，小于1表示快于实时    |
  | TTFA                                    | 本轮请求开始到第一个非空waveform chunk在host侧可用的耗时，单位（ms）|
  | Text Embedding                          | role、正文和TTS special token的embedding耗时，单位（ms）             |
  | Text Projection                         | TextProjection总耗时，包含调用次数和平均耗时，单位（ms）             |
  | Prompt Prepare                          | streaming prompt和codec prompt准备耗时，单位（ms）                   |
  | Talker Prefill                          | Talker Prefill耗时，包含调用次数和平均耗时，单位（ms）               |
  | Talker Decode                           | Talker Decode耗时，包含调用次数和平均耗时，单位（ms）                |
  | Talker Sampling                         | Talker采样耗时，包含调用次数和平均耗时，单位（ms）                   |
  | Codec Frame Prepare                     | codec frame组装耗时，单位（ms）                                     |
  | CodePredictor Prepare                   | CodePredictor逐帧准备耗时，单位（ms）                               |
  | CodePredictor Prefill                   | CodePredictor Prefill耗时，包含调用次数和平均耗时，单位（ms）        |
  | CodePredictor Decode                    | CodePredictor Decode耗时，包含调用次数和平均耗时，单位（ms）         |
  | CodePredictor Sampling                  | CodePredictor采样耗时，包含调用次数和平均耗时，单位（ms）            |
  | StatefulDecoder                         | StatefulDecoder耗时，包含调用次数和平均耗时，单位（ms）              |
  | Other                                   | E2E中未被上述阶段单独计量的耗时，单位（ms）                          |
  | Codec Frames/s                          | codec生成速度，单位（frames/s）                                     |

TTS使用以下固定换算和指标公式：

```text
body_text_tokens = max(1, ceil(tts_audio_length * token_per_second))
text_projection_tokens = body_text_tokens + 6
target_codec_frames = ceil(tts_audio_length / 0.08)
nominal_audio_length = target_codec_frames * 0.08
expected_audio_samples = target_codec_frames * 1920
decoder_chunks = ceil(target_codec_frames / 12)
RTF = E2E_seconds / nominal_audio_length
codec_generation_seconds = Talker Prefill + Talker Decode + Talker Sampling
                           + Codec Frame Prepare + CodePredictor Prepare
                           + CodePredictor Prefill + CodePredictor Decode
                           + CodePredictor Sampling
codec_frames_per_second = target_codec_frames / codec_generation_seconds
```

其中采样率固定为24000 Hz，每个codec frame固定1920个采样点，即0.08秒。E2E包含TextEmbedding、TextProjection、prompt准备、Talker、CodePredictor、StatefulDecoder和必要host处理，不包含模型/embedding加载、监控线程启动、WAV写盘和性能结果yaml写盘。TTFA包含首批codec frame生成和第一次StatefulDecoder调用。

相关指标可以对照表一、表二、表三、表四、表五、表六的指标含义。

### 1.3 参数说明
1. 命令行 `postmo_perf llm` 以指定参数启动
- --prefill         : 指定prefill模型路径，支持相对/绝对路径。
- --decode          : 指定decode模型路径，支持相对/绝对路径。
- --visual          : 指定visual模型路径，支持相对/绝对路径，仅vlm需要指定，不指定时默认模型为llm模型。
- --embedding       : 指定embedding模型路径，需要转换成bin文件，支持相对/绝对路径。
- --input           : 指定prefill阶段输入token数量，支持单值或逗号分隔的多组参数，例如`256,512,1024`。
- --output          : 指定decode阶段输出token数量，支持单值或逗号分隔的多组参数，组数必须与--input一致。
- --devices         : 指定模型使用的device_id，不指定时优先从`HOUMO_VISIBLE_DEVICES`环境变量读取，如果环境变量未设置则默认为0；支持单值或逗号分隔的多个device_id，例如`0`或`0,1`。DeviceMonitor仅监控最终选中的device。
- --loop            : 指定循环执行单个模型次数，不指定默认为1。
- --batch           : 指定模型的batch数，不指定则--batch的值为1。多batch模型必须指定，会校验从模型读取到的batch和用户指定的值是否一致。目前多batch仅支持xh2.
- --no_warm_up      : 默认执行warm_up，配置后会跳过warm_up流程。
- --warm_up_input   : 配置warm_up的输入数据长度，不指定时默认使用第一组input的值。
- --warm_up_output  : 设置warm_up阶段decode模型输出的token数量，不指定时默认使用第一组output的值。
- --LazyMode        : 默认关闭LazyMode，配置后会打开LazyMode，开启LazyMode后，模型加载实际会变长，内存占用会变小。
- --interval        : 配置DeviceMonitor(温度、IPU频率、功率)、HostMonitor(physical、virtual memory)监控线程的采样间隔时间，单位毫秒(ms)，默认为500ms，范围100-60000。DeviceMonitor在模型初始化阶段按该间隔采样，初始化完成后采样间隔最小为3000ms（即取该值与3000ms的较大值）；HostMonitor始终按该间隔采样。
- --model_name      : 可选，指定模型名称，用于dump yaml和日志展示。
- --skip_perf       : 默认执行性能评估，配置后会跳过性能评估。
- --dump_file       : 默认关闭dump性能数据到yaml文件，配置后会将性能数据保存到yaml文件中。
- --help, -h        : 打印帮助信息

2. `postmo_perf asr` 模拟性能测试相关参数
- --encode           : 指定ASR编码器模型路径，支持相对/绝对路径。必填。
- --prefill          : 指定prefill模型路径。
- --decode           : 指定decode模型路径。
- --chunk            : 模拟encoder分块数，默认1。程序加载模型后根据encoder_window计算audio_len（audio_len=chunk×encoder_window×0.01s）。
- --token_per_second : 模拟每秒decode token数，默认3。每个chunk的decode轮数=该chunk音频时长×token_per_second。
- --devices          : 指定模型使用的device_id，不指定时优先从`HOUMO_VISIBLE_DEVICES`环境变量读取，如果环境变量未设置则默认为0。DeviceMonitor仅监控最终选中的device。
- --loop             : 指定循环执行次数，不指定默认为1。
- --no_warm_up       : 默认执行warm_up，配置后会跳过warm_up流程。
- --interval         : 配置DeviceMonitor和HostMonitor监控线程的采样间隔时间，单位毫秒(ms)，默认为500ms。DeviceMonitor在模型初始化阶段按该间隔采样，初始化完成后采样间隔最小为3000ms；HostMonitor始终按该间隔采样。
- --model_name       : 可选，指定模型名称，用于日志展示。
- --dump_file        : 可选，将ASR性能结果保存到yaml文件。

说明：ASR性能测试使用模拟数据（随机mel特征+随机embedding），无需真实音频文件、Tokenizer和Embedding。自动支持GLM-ASR和Qwen3-ASR模型，根据模型元数据动态推断差异（encoder输入dtype、是否有input_lengths等），无需手动指定模型类型。

> **关于 `token_per_second` 参数的说明**：该参数指的是**文本文字 token**（语音转文字后，ASR 输出文字 token），而不是音频声学 token（语音编码）。
>
> **人类正常说话语速基准：**
> - 中文日常闲聊：180~220 字/分钟 = 3~3.6 汉字/秒
> - 中文正式演讲：240~280 字/分钟 = 4~4.7 汉字/秒
> - 英文日常：130~160 单词/分钟 ≈ 2~2.7 词/秒
>
> **换算成文本 token（通用分词规则）：**
> - 中文：1 token ≈ 1.5 个汉字 → 闲聊 ≈ 2 token/s，演讲快语速 ≈ 3.1 token/s
> - 英文：1 token ≈ 0.75 单词 → 日常英文 ≈ 3.6 token/s
>
> **综合结论（含自然停顿）：**
> - 正常普通人对话（含停顿换气）：2～3 文本 token/秒
> - 无停顿快速朗读：3～4 token/s

3. `postmo_perf tts` 模拟性能测试相关参数
- --text_projection        : 指定TextProjection模型路径，必填。
- --talker_prefill         : 指定Talker Prefill模型路径，必填。
- --talker_decode          : 指定Talker Decode模型路径，必填。
- --code_predictor_prefill : 指定CodePredictor Prefill模型路径，必填。
- --code_predictor_decode  : 指定CodePredictor Decode模型路径，必填。
- --stateful_decoder       : 指定StatefulDecoder模型路径，必填。
- --embedding              : 指定Talker codec token embedding文件，即`quant_embedding.bin`，必填。
- --code_embedding         : 指定CodePredictor 15组codebook embedding文件，即`quant_embedding_code_predictor.bin`，必填。
- --text_embedding         : 指定文本token embedding文件，即`text_embedding.bin`，必填。
- --tts_audio_length       : 请求音频时长，单位秒，必填，必须是有限且大于0的单值。
- --token_per_second       : 每秒模拟正文token数，支持单个正整数或逗号分隔的多组正整数（如`3,4,5`），默认3。
- --devices                : 指定单个device_id，不指定时优先从`HOUMO_VISIBLE_DEVICES`读取，环境变量未设置时默认0。TTS不支持多device，DeviceMonitor仅监控最终选中的device。
- --loop                   : 指定正式性能测试轮数，默认1，范围1-1000000。
- --no_warm_up             : 每组速率默认执行一次完整TTS warm_up，配置后跳过warm_up。
- --interval               : 配置DeviceMonitor和HostMonitor采样间隔，单位毫秒(ms)，默认500ms。DeviceMonitor在模型初始化阶段按该间隔采样，初始化完成后采样间隔最小为3000ms；HostMonitor始终按该间隔采样。
- --model_name             : 指定日志和性能结果中的模型名称，默认`qwen3-tts`。
- --output_wav             : 可选，每组保存最后一个成功正式loop的waveform；多组文件名增加case和速率后缀。采样率固定24000 Hz，写盘耗时不计入E2E和RTF。
- --dump_file              : 可选，将TTS性能结果保存到yaml文件。

TTS固定条件：仅支持streaming fixed-frame模式；language固定Chinese；speaker固定vivian；seed固定42；StatefulDecoder chunk固定12 frames；每个codec frame固定0.08秒；`token_per_second`默认3；仅支持单device；`output_wav`可选。正文token由固定seed随机生成，不依赖真实文本或tokenizer。TTS不支持`--mode`、`--input`、`--output`、`--text`、`--tokenizer`、`--language`、`--speaker`、`--seed`、`--chunk_size`、`--max_new_tokens`、`--max_frames`、`--greedy`、`--temperature`、`--top_k`和`--top_p`。

TTS运行期间，Warmup和每个正式loop通过codec frame进度条显示当前生成进度。每个正式loop的E2E、RTF、TTFA、Codec Frames/s和阶段明细写入`logs/perf_dumper_<dev1_dev2>_<YYYY_MM_DD_HH_MM_SS>.log`（TTS当前仅有一个设备ID）；终端按组展示正式loop的Average结果；`--dump_file`指定的YAML同样按组保存Average结果。TTS多速率能力已完成Linux编译链接，实机多组回归待完成。

4. `postmo_perf embedding` 模拟性能测试相关参数

- `--prefill`、`--embedding`：必填，分别指定 `.hmm` 和原始 FP16 `.bin` 权重。
- `--visual`：可选，每个请求执行一次指定规格的 Vision。
- `--input`：必填，支持 `255,256,257,513` 等多组有效输入长度；每组独立 warmup、loop 和汇总，共用一次模型加载。embedding 没有 Decode，不接受 `--output`。
- `--devices`、`--batch`：当前仅支持单设备和 batch=1。
- `--loop`、`--no_warm_up`、`--LazyMode`、`--interval`、`--dump_file`：控制循环、预热、加载、监控与结果输出；完整说明见 [Embedding 使用说明](#embedding-性能测试)。

YAML 复用 LLM 的 `PerfMetrics/PerfSettings/PerfResults` 和监控节点。推荐比较 `PerfResults.e2e_latency`（剔除 reset，单位秒）、`prefill_speed` 与 `prefill_infer_speed_avg`（tokens/s）；reset、execution 及包含 reset 的请求明细仍在终端/日志中记录，不增加 YAML 字段。

5. 以配置文件启动

- --config, -c      : 使用配置文件启动对应工具，需要提前准备好配置文件，配置文件模板参考1.4节。

6. 目前支持通过DEBUG_DEV_INPUT宏开启SetInput输入的Debug模式，须在顶层CMakeLists.txt为`postmo_perf`添加如下编译选项：`target_compile_definitions(postmo_perf PRIVATE DEBUG_DEV_INPUT)`。

### 1.4 用法说明

#### 1.4.1 embedding模型转换

对于普通 LLM/VLM/ASR 及 Embedding 的单表 token 权重，可以使用`tools/postmo_perf/convert_embed.py`将一个 `.pt` 权重统一转换为同名的原始 FP16 `.bin` 文件。支持 Tensor、包含 `weight`/单 Tensor/`.weight` 项的字典以及带 Tensor `weight` 的对象；要求非空二维 `[vocabulary, hidden]`。安装后仍名为 `convert_embed.py`：

```bash
python3 tools/postmo_perf/convert_embed.py --path <embedding_weight_path>
```

当前asr_perf的ASR模拟性能测试直接使用随机输入，不要求通过命令行传入embedding；但ASR模型的其他推理或资产准备流程如果使用单表`.pt` embedding，仍可使用该脚本转换。

> **Qwen3-TTS限制：**`tools/postmo_perf/convert_embed.py`暂时不支持Qwen3-TTS。Qwen3-TTS perf同时依赖三类不同结构的embedding，其中CodePredictor权重包含15组按codebook排列的embedding，不能按普通单表embedding方式转换。

Qwen3-TTS需要以下三个二进制文件：

| tts_perf参数 | 文件 | 内容 |
| --- | --- | --- |
| `--embedding` | `quant_embedding.bin` | Talker codec token embedding |
| `--code_embedding` | `quant_embedding_code_predictor.bin` | CodePredictor的15组codebook embedding |
| `--text_embedding` | `text_embedding.bin` | 文本token embedding |

请进入Qwen3-TTS demo目录，通过`get_model.py`下载预编译HMM并自动准备C++/tts_perf所需的embedding资产：

```bash
cd ${HOUMO_EXAMPLES_PATH}/models/tts/qwen3-tts

python3 get_model.py \
  --type hmm \
  --model_name qwen3-tts \
  --model_size 0.6b-customvoice
```

如需使用1.7B CustomVoice，将`--model_size`改为：

```bash
--model_size 1.7b-customvoice
```

对于CustomVoice，`get_model.py --type hmm`下载预编译模型后会调用demo目录的Qwen3-TTS专用转换逻辑，一次性生成三份`.bin`文件。默认产物位置为：

```text
models/tts/qwen3-tts/output/${HOUMO_TARGET}/
  qwen3-tts-<model_size>_text_projection.hmm
  qwen3-tts-<model_size>_talker_prefill.hmm
  qwen3-tts-<model_size>_talker_decode.hmm
  qwen3-tts-<model_size>_code_predictor_prefill.hmm
  qwen3-tts-<model_size>_code_predictor_decode.hmm
  qwen3-tts-<model_size>_stateful_decoder.hmm
  hmquant/
    quant_embedding.bin
    quant_embedding_code_predictor.bin
    text_embedding.bin
```

这些文件和tts_perf参数的对应关系如下：

| tts_perf参数 | 默认产物 |
| --- | --- |
| `--text_projection` | `output/${HOUMO_TARGET}/qwen3-tts-<model_size>_text_projection.hmm` |
| `--talker_prefill` | `output/${HOUMO_TARGET}/qwen3-tts-<model_size>_talker_prefill.hmm` |
| `--talker_decode` | `output/${HOUMO_TARGET}/qwen3-tts-<model_size>_talker_decode.hmm` |
| `--code_predictor_prefill` | `output/${HOUMO_TARGET}/qwen3-tts-<model_size>_code_predictor_prefill.hmm` |
| `--code_predictor_decode` | `output/${HOUMO_TARGET}/qwen3-tts-<model_size>_code_predictor_decode.hmm` |
| `--stateful_decoder` | `output/${HOUMO_TARGET}/qwen3-tts-<model_size>_stateful_decoder.hmm` |
| `--embedding` | `output/${HOUMO_TARGET}/hmquant/quant_embedding.bin` |
| `--code_embedding` | `output/${HOUMO_TARGET}/hmquant/quant_embedding_code_predictor.bin` |
| `--text_embedding` | `output/${HOUMO_TARGET}/hmquant/text_embedding.bin` |

TTS perf不使用SpeechTokenizer HMM、真实文本tokenizer或模型目录中的`tokenizer.json`。如果上述三个`.bin`文件缺失，不要使用通用`convert_embed.py`逐个转换，应重新执行Qwen3-TTS目录下的`get_model.py --type hmm`，确保CodePredictor embedding的15组权重顺序正确。

#### 1.4.2 指令启动

手动输入参数启动模型测试，仅支持单个模型的loop测试，参考如下：
``` shell
# --devices 指定使用0,1运行2chip模型
./postmo_perf llm --prefill prefill_model.hmms --decode decode_model.hmms --embedding quant_embedding.bin --input 100 --output 2048 --devices 0,1 --loop 2 --batch 1 --no_warm_up
# 环境变量HOUMO_VISIBLE_DEVICES指定使用device 1
HOUMO_VISIBLE_DEVICES=1 ./postmo_perf llm --prefill prefill_model.hmm --decode decode_model.hmm --embedding quant_embedding.bin --input 100 --output 2048 --loop 2 --batch 1 --no_warm_up
# 禁用warm_up
./postmo_perf llm --prefill prefill_model.hmms --decode decode_model.hmms --embedding quant_embedding.bin --input 100 --output 2048 --devices 0,1 --loop 2 --batch 1 --no_warm_up
# 开启warm_up
./postmo_perf llm --prefill prefill_model.hmm --decode decode_model.hmm --embedding quant_embedding.bin --input 100 --output 2048 --devices 0 --loop 2 --batch 1 --warm_up_output 10
# 使能dump_file
./postmo_perf llm --prefill prefill_model.hmm --decode decode_model.hmm --embedding quant_embedding.bin --input 100 --output 2048 --devices 0 --loop 2 --batch 1 --dump_file model.yaml
# 多组input/output，按组依次测试并分别dump到yaml文件中
./postmo_perf llm --model_name qwen3_8b --prefill prefill_model.hmm --decode decode_model.hmm --embedding quant_embedding.bin --input 256,512 --output 100,200 --loop 2 --dump_file model.yaml
```

ASR模拟性能测试使用示例：
``` shell
# GLM-ASR模型性能测试（默认1个chunk，audio_len由encoder_window推导）
./postmo_perf asr --encode glm_encode.hmm --prefill glm_prefill.hmm --decode glm_decode.hmm --chunk 1 --token_per_second 3 --devices 0
# Qwen3-ASR模型性能测试（多个chunk模拟更长音频）
./postmo_perf asr --encode qwen3-asr_encode.hmm --prefill qwen3-asr_prefill.hmm --decode qwen3-asr_decode.hmm --chunk 10 --token_per_second 4 --devices 0 --loop 3
# 跳过warm_up的短测
./postmo_perf asr --encode glm_encode.hmm --prefill glm_prefill.hmm --decode glm_decode.hmm --chunk 1 --token_per_second 3 --devices 0 --no_warm_up
```

TTS模拟性能测试使用示例：
``` shell
# 首次运行前先在models/tts/qwen3-tts目录执行get_model.py --type hmm，
# 准备六个HMM和quant_embedding.bin、quant_embedding_code_predictor.bin、text_embedding.bin。
# 使用默认token_per_second=3、默认warm_up和单device 0，不保存WAV
./postmo_perf tts --model_name qwen3-tts --text_projection qwen3-tts/text_projection.hmm --talker_prefill qwen3-tts/talker_prefill.hmm --talker_decode qwen3-tts/talker_decode.hmm --code_predictor_prefill qwen3-tts/code_predictor_prefill.hmm --code_predictor_decode qwen3-tts/code_predictor_decode.hmm --stateful_decoder qwen3-tts/stateful_decoder.hmm --embedding qwen3-tts/quant_embedding.bin --code_embedding qwen3-tts/quant_embedding_code_predictor.bin --text_embedding qwen3-tts/text_embedding.bin --tts_audio_length 10.0
# 依次测试3/4/5 token/s，每组保存最后一个正式loop的WAV并落盘性能结果
./postmo_perf tts --model_name qwen3-tts --text_projection qwen3-tts/text_projection.hmm --talker_prefill qwen3-tts/talker_prefill.hmm --talker_decode qwen3-tts/talker_decode.hmm --code_predictor_prefill qwen3-tts/code_predictor_prefill.hmm --code_predictor_decode qwen3-tts/code_predictor_decode.hmm --stateful_decoder qwen3-tts/stateful_decoder.hmm --embedding qwen3-tts/quant_embedding.bin --code_embedding qwen3-tts/quant_embedding_code_predictor.bin --text_embedding qwen3-tts/text_embedding.bin --tts_audio_length 10.0 --token_per_second 3,4,5 --devices 0 --loop 3 --output_wav qwen3-tts/output.wav --dump_file qwen3-tts/perf_result.yaml
```

TTS 的 `token_per_second` 支持单值或逗号分隔的多组速率，例如 `--token_per_second 3,4,5`。YAML 支持 `token_per_second: [3, 4, 5]` 或 `token_per_second: "3,4,5"`。各组共用 `tts_audio_length`，依次重新加载模型并独立执行 warmup、正式 loop 和平均值统计；日志与 YAML 使用 `perf_case_index`、`perf_case_total` 和本组 `token_per_second` 标识结果。所有组汇总到同一性能结果文件。

多组指定 `--output_wav output.wav` 时，各组分别保存为 `output_case1_tps3.wav`、`output_case2_tps4.wav`、`output_case3_tps5.wav`；单组保持原文件名。每组的正文 token 数仍按 `ceil(tts_audio_length * token_per_second)` 推导，并受原有 fixed-frame 容量约束。

#### Embedding 性能测试

Embedding 使用 `postmo_perf embedding`，根据 HMM 输入输出处理数据和状态，无需模型类型参数。当前要求 XH2、单设备、batch=1、静态 `.hmm` 和小于 4 GiB 的原始 FP16 单表权重。

在仓库根目录先转换对应模型权重，例如：

```bash
python3 tools/postmo_perf/convert_embed.py \
  --path models/embedding/gte/output/xh2/hmquant/quant_embedding.pt
```

以下依次展示 GTE、Qwen3-Embedding、Qwen3-VL-Embedding 和 WeMM 的运行方式；制品路径及视觉规格按实际编译结果调整：

```bash
export HOUMO_TARGET=xh2

tools/bin/postmo_perf embedding \
  --model_name gte-1.5b \
  --prefill models/embedding/gte/output/xh2/gte-1.5b_prefill.hmm \
  --embedding models/embedding/gte/output/xh2/hmquant/quant_embedding.bin \
  --input 255,256,257,513 --devices 0 --loop 3 \
  --dump_file embedding_result.yaml

tools/bin/postmo_perf embedding \
  --prefill models/embedding/qwen3-embedding/output/xh2/qwen3-embedding-8b_prefill.hmm \
  --embedding models/embedding/qwen3-embedding/output/xh2/hmquant/quant_embedding.bin \
  --input 255,256,257,513 --devices 0 --loop 3

tools/bin/postmo_perf embedding \
  --prefill /path/to/prefill.hmm --embedding /path/to/quant_embedding.bin \
  --visual /path/to/visual.hmm --input 1024 --devices 0 --loop 3

tools/bin/postmo_perf embedding \
  --prefill /path/to/prefill.hmm --embedding /path/to/quant_embedding.bin \
  --visual /path/to/visual_m96.hmm --input 1024 --devices 0 --loop 3

# 配置文件路径相对于当前工作目录；先修改模板中的制品路径。
tools/bin/postmo_perf embedding --config tools/postmo_perf/embedding_perf/configs/template.yaml
```

`--input 255,256,257,513` 表示四组顺序测试；每组独立 warmup、正式 loop 和汇总，每个 Stream 共用一次模型加载。YAML 可用 `input: [255, 256, 257, 513]` 或逗号字符串。Embedding 没有 Decode，不接受 `--output`。

参数和负载约定：

- `input` 为有效 Prefill token 总数，必须大于 0 且严格小于图的 KV context 容量；包括模拟视觉占位和提示词位置。Prefill 长度、hidden width 和 dtype 由图读取。
- token 使用 mt19937 固定 seed 42，每轮相同；执行 Host embedding 查表，末块无效区域补零。多模态三轴使用相同递增位置，padding 位置重复最后一个有效位置，DeepStack 为零，linear attention mask 按有效长度填充。
- 可选 Vision 每请求执行一次完整编译容量，使用固定像素模式、零位置/rotary 索引、0.25 插值权重和零 additive attention mask。输出会取回，但不融合进独立的模拟 Prefill 输入；不传 `visual` 时仅测 Prefill。
- 每个请求重置 KV/局部状态；显式 conv/recurrent 输出使用独立输入输出缓冲，并在 Run+Sync 成功后交换。没有对应输出的 recurrent 输入遵循编译图的内部更新协议。
- 每个 Prefill 块获取 hidden/embedding 输出；不执行 tokenizer、真实图片处理、pooling、normalize、检索、视觉缓存或视频调度。
- `--devices` 优先于 `HOUMO_VISIBLE_DEVICES`，否则默认 0，最终只允许一个设备；`--batch` 只能为 1。`--no_warm_up` 关闭每组预热，`--LazyMode` 开启 Host lazy loading，`--interval` 为 300～60000 ms，默认 500；DeviceMonitor在模型初始化完成后采样间隔最小为3000ms，HostMonitor始终按 `--interval` 采样。
- YAML 路径相对于当前工作目录。flag 可写 true/false 或空值。所有 Stream 必须使用相同 dump_file，禁止在 root 和 Stream 两层同时设置。

计时和结果：

- 使用单调时钟；模型与权重加载、token ID 生成、固定辅助输入准备不计入请求耗时。逐块输入准备、查表/复制、状态绑定、SetInput、Run+Sync、GetOutput 计入对应执行阶段。
- reset、execution、包含 reset 的请求时间及 requests/s 在终端和每轮/平均值日志中记录；YAML 按 LLM 结构输出每组正式 loop 的平均值。
- YAML 仅使用 LLM 已有节点和字段：`PerfMetrics` 下包含 `PerfSettings`、`PerfResults`、`HostMonitor`（Linux）、`DeviceMonitor`、`ModelLoadMemory`。不再输出 `ModelMetadata`、`Loops`、`Average`、`Monitoring`，也不新增字段。
- 不适用的 Decode、output、TTFT、TPOT、`e2e_tps` 字段省略；不会用输入 token 吞吐冒充 LLM 的输出 token 吞吐。可通过 `--model_name` 指定 `ModelName`，YAML 支持 `model_name` 或 `ModelName`；未指定时使用 Prefill 文件名（去除扩展名）。
- `PerfSettings` 的设备、batch、loop、warmup、LazyMode、`monitor_interval` 和 `perf_case_index/perf_case_total` 与 LLM 一致；字段类型、监控单位和性能数值格式复用同一输出函数。
- `e2e_latency` 使用排除 reset 的 execution 时间，单位秒；Prefill/Vision 时间单位 ms，输入速度单位 tokens/s，Vision 速度单位 images/s；`kvcache_mem` 为 KV 和局部状态输入的总容量，单位 MiB（与 LLM 相同，额外双缓冲不重复计入）。
- `prefill_infer_time_avg` 沿用 LLM 的公式，即 Prefill Run+Sync 总时间除以有效输入 token 数（ms/token），不是每个 Prefill 调用的平均时间；`vision_infer_time_avg` 为本请求的一次 Vision Run+Sync 时间（ms）。
- 使用公共 `logs/perf_dumper_<device>_<timestamp>.log` 和设备监控；监控统计覆盖当前 Stream 的加载、预热及正式测试，Linux 额外记录主机内存。日志/终端/YAML 写出不在请求计时内；监控在独立线程运行。
- YAML 在全部测试成功后写出；出错返回非零，已经产生的日志可作为部分执行的诊断记录。

| 原 embedding YAML 指标 | 对齐后的 LLM 字段 | 单位 |
| --- | --- | --- |
| `valid_input_tokens` | `PerfResults.input_token` | token |
| `prefill_ms` / `visual_ms` | `prefill_time` / `vision_time` | ms |
| `prefill_tokens_per_second` | `prefill_speed` | tokens/s |
| `prefill_infer_tokens_per_second` | `prefill_infer_speed_avg` | tokens/s |
| `embedding_ms` | `prefill_embedding_time` | ms |
| `execution_ms` | `e2e_latency`（除以 1000） | s |
| Prefill/Vision 加载时间 | `prefill_load_time` / `vision_load_time` | ms |

`reset_ms`、`simulated_request_ms`、requests/s、调用次数及逐轮细项保留在日志/终端；不映射为含义不同的 LLM 字段。以上是 YAML 格式变更，不保留原 embedding 专属节点；LLM 原有输出保持不变。


2026-10-15 使用 v1.6.0 制品、Linux XH2 device 0、batch=1 完成实机回归：

| 模型 | 已验证负载 |
| --- | --- |
| GTE-Qwen2-1.5B-Instruct | 255/256/257/513/2047 tokens |
| Qwen3-Embedding-8B | 255/256/257/513/8191 tokens |
| Qwen3-VL-Embedding-2B | 1024 tokens，Prefill-only 和 896x896x2 Vision |
| WeMM-Embedding-2B | 1024 tokens、256K context，Prefill-only 和 m96/m1536 Vision |

context 越界和截断权重均已验证报错并返回 1，无 SIGABRT；先前 execution 指标已通过实机核对。此后仅对齐 YAML 序列化：execution 秒值改用 LLM 的 `e2e_latency`，新的输出结构待复测。WeMM m196/m384/m704、其他制品版本及其他平台未在此次验收中逐一验证。

Embedding 目录使用 `include/embedding/` 存放头文件、`src/` 存放实现、`configs/` 存放配置；`embedding_perf.cc` 为入口。

#### OCR 模型的 VLM 性能测试方式

PaddleOCR-VL-1.6 和 GLM-OCR 的识别模型由 Vision、Prefill 和 Decode 组成，性能测试复用 `postmo_perf llm --visual` 入口，无需单独的 OCR 子命令或模型类型参数。

**当前状态：以下命令说明制品与现有 VLM 参数的对应关系。当前 VLM 实现尚未完成这两个 OCR 的位置张量 shape/dtype、输入名称等图接口适配，也未完成实机验证；这些示例不代表当前版本已支持直接运行。**

在仓库根目录准备对应模型的 HMM 和 embedding 权重后，可按以下方式组织测试命令。所有 HMM 和 embedding 必须来自同一模型、同一套匹配的制品；视觉文件名按实际编译规格调整。

```bash
export HOUMO_TARGET=xh2

# PaddleOCR-VL-1.6：将单表 embedding 转为原始 FP16 .bin
python3 tools/postmo_perf/convert_embed.py \
  --path models/ocr/paddleocr-vl-1.6/output/xh2/hmquant/quant_embedding.pt

# PaddleOCR-VL-1.6：896x896 Vision + 模拟 Prefill/Decode
./tools/bin/postmo_perf llm \
  --visual models/ocr/paddleocr-vl-1.6/output/xh2/paddleocr-vl-1.6-0.9b_visual_896x896.hmm \
  --prefill models/ocr/paddleocr-vl-1.6/output/xh2/paddleocr-vl-1.6-0.9b_prefill.hmm \
  --decode models/ocr/paddleocr-vl-1.6/output/xh2/paddleocr-vl-1.6-0.9b_decode.hmm \
  --embedding models/ocr/paddleocr-vl-1.6/output/xh2/hmquant/quant_embedding.bin \
  --input 1024 --output 128 --devices 0 --batch 1 --loop 3 \
  --dump_file paddleocr_vl_perf.yaml

# GLM-OCR：将单表 embedding 转为原始 FP16 .bin
python3 tools/postmo_perf/convert_embed.py \
  --path models/ocr/glm-ocr/output/xh2/hmquant/quant_embedding.pt

# GLM-OCR：672x672x2 Vision + 模拟 Prefill/Decode
./tools/bin/postmo_perf llm \
  --visual models/ocr/glm-ocr/output/xh2/glm-ocr-0.9b_visual_672x672x2.hmm \
  --prefill models/ocr/glm-ocr/output/xh2/glm-ocr-0.9b_prefill.hmm \
  --decode models/ocr/glm-ocr/output/xh2/glm-ocr-0.9b_decode.hmm \
  --embedding models/ocr/glm-ocr/output/xh2/hmquant/quant_embedding.bin \
  --input 1024 --output 128 --devices 0 --batch 1 --loop 3 \
  --dump_file glm_ocr_perf.yaml
```

测试负载与结果的含义：

- `--visual` 指定实际编译的视觉规格，每轮执行一次 Vision；本入口使用模拟张量，不读取真实图片。
- `--input` 是语言部分的总有效输入 token 数，包含模拟视觉占位和提示词位置。若希望接近某张图片的 Demo 负载，可参考该 Demo 报告的输入 token 数。
- 现有 `llm` 路径的 `--output` 控制 Decode 执行次数，不包含 Prefill 产生的首 token；上例表示执行 128 次 Decode。输入与输出需预留足够的 context 容量，避免现有实现缩短输出负载。
- 分别查看 Vision、Prefill 和 Decode 的总耗时以及 SetInput、Run+Sync、GetOutput 耗时。现有 TTFT 仅表示 Prefill 总耗时，不包含 Vision。
- Vision 输出不会融合进模拟文本输入；结果用于描述指定负载下的阶段模型性能，不代表真实图片识别的完整端到端耗时，也不评估识别准确率。
- GLM-OCR 的 layout/full pipeline 不在该测试范围内。需要真实图片识别及其前后处理耗时时，请使用各模型目录的 `demo.py`。

#### 1.4.3 配置文件启动

用户可以使用如下任一指令指定配置文件：
``` shell
./postmo_perf llm -c llm_perf/perf_config.yaml
./postmo_perf llm --config llm_perf/perf_config.yaml
./postmo_perf asr -c asr_perf/configs/template.yaml
./postmo_perf tts -c tts_perf/configs/template.yaml
./postmo_perf embedding -c embedding_perf/configs/template.yaml
```
配置文件启动等效于多次指令启动。每个工具只接受自己类型的 Streams，混合不同子命令的参数会报错。LLM/VLM、ASR、TTS、Embedding 的每个Stream都按相同优先级确定运行和监控设备：优先使用Stream中的`devices`；未配置时读取`HOUMO_VISIBLE_DEVICES`；环境变量也未设置时默认使用device 0。DeviceMonitor只监控该Stream最终选中的device。

LLM/VLM 配置文件参考 `llm_perf/perf_config.yaml`：
``` yaml
# Configuration for multiple LLM/VLM performance tests
Streams:
  # Configuration for a single model test
  - ModelName: deepseek_8b_256_4k_b1_1chip_2cores_v0.5.0
    prefill: deepseek/deepseek_prefill.hmm                 # Path to prefill model file
    decode: deepseek/deepseek_decode.hmm
    embedding: deepseek/hmquant/quant_embedding.bin
    input: "256,512"                                       # Single value or comma-separated groups
    output: "100,200"                                     # Must match input group count
    devices: 1                                            # device ids to use for inference
    loop: 2                                                # Number of times to repeat each input/output group
    batch: 1                                               # Batch size for the model
    no_warm_up: ''                                         # If present (any value), skip warm-up phase
  - ModelName: qwen2.5_7b_256_8k_b1_1chip_2cores_v0.5.0
    prefill: qwen2.5/qwen2.5_prefill.hmm
    decode: qwen2.5/qwen2.5_decode.hmm
    embedding: qwen2.5/hmquant/quant_embedding.bin
    input: 256
    output: 100
    devices: 1
    loop: 2
    batch: 1
  - ModelName: qwen3_8b_256_8k_b4_1chip_2cores_v0.5.0
    prefill: qwen3/qwen3_prefill.hmm
    decode: qwen3/qwen3_decode.hmm
    embedding: qwen3/hmquant/quant_embedding.bin
    input: 256
    output: 100
    devices: 1
    loop: 1
    batch: 4
  - ModelName: qwen3_14b_256_8k_b1_1chip_2cores_v0.5.0
    prefill: qwen3-14b/qwen3_prefill.hmm
    decode: qwen3-14b/qwen3_decode.hmm
    embedding: qwen3-14b/hmquant/quant_embedding.bin
    input: 256
    output: 100
    devices: 1
    loop: 1
  - ModelName: qwen3_30b-a3b
    prefill: qwen3-30b-a3b/qwen3_prefill.hmm
    decode: qwen3-30b-a3b/qwen3_decode.hmm
    embedding: qwen3-30b-a3b/hmquant/quant_embedding.bin
    input: 256
    output: 100
    devices: 1
    loop: 1
  - ModelName: qwen2.5-vl
    prefill: qwen2.5-vl/qwen2.5-vl_prefill.hmm
    decode: qwen2.5-vl/qwen2.5-vl_decode.hmm
    visual: qwen2.5-vl/qwen2.5-vl_visual.hmm              # Path to visual processing model file (VLM only)
    embedding: qwen2.5-vl/hmquant/quant_embedding.bin
    input: 256
    output: 100
    devices: 1
    loop: 1
  - ModelName: qwen3-vl
    prefill: qwen3-vl/qwen3-vl_prefill.hmms
    decode: qwen3-vl/qwen3-vl_decode.hmms
    visual: qwen3-vl/qwen3-vl_visual.hmms
    embedding: qwen3-vl/hmquant/quant_embedding.bin
    input: 256
    output: 100
    devices: 0,1
    loop: 1

# Global output file for all performance results
# Note: This has higher priority than individual dump_file settings in Streams
dump_file: perf_result.yaml
```

ASR 配置文件参考 `asr_perf/configs/template.yaml`：
``` yaml
Streams:
  - ModelName: glm_asr_perf
    encode: glm-asr/glm-asr_encode.hmm
    prefill: glm-asr/glm-asr_prefill.hmm
    decode: glm-asr/glm-asr_decode.hmm
    chunk: 1
    token_per_second: 3
    devices: "0"
    loop: 3
  - ModelName: qwen3_asr_perf
    encode: qwen3-asr/qwen3-asr_encode.hmm
    prefill: qwen3-asr/qwen3-asr_prefill.hmm
    decode: qwen3-asr/qwen3-asr_decode.hmm
    chunk: 10
    token_per_second: 4
    devices: "0"
    loop: 1

dump_file: asr_perf_result.yaml
```

TTS 配置文件参考 `tts_perf/configs/template.yaml`：
``` yaml
Streams:
  - ModelName: qwen3-tts
    text_projection: qwen3-tts/text_projection.hmm
    talker_prefill: qwen3-tts/talker_prefill.hmm
    talker_decode: qwen3-tts/talker_decode.hmm
    code_predictor_prefill: qwen3-tts/code_predictor_prefill.hmm
    code_predictor_decode: qwen3-tts/code_predictor_decode.hmm
    stateful_decoder: qwen3-tts/stateful_decoder.hmm
    embedding: qwen3-tts/quant_embedding.bin
    code_embedding: qwen3-tts/quant_embedding_code_predictor.bin
    text_embedding: qwen3-tts/text_embedding.bin
    tts_audio_length: 10.0
    token_per_second: [3, 4, 5]
    devices: "0"
    loop: 3
    output_wav: qwen3-tts/output.wav

dump_file: tts_perf_result.yaml
```

**LLM/ASR/TTS 的 dump_file 最外层优先级高于 Streams 下的 dump_file：外层不存在时使用 Stream 的值，外层存在时忽略 Stream 的值。Embedding 禁止在两层同时设置，并要求所有 Stream 使用同一 dump_file。**

上述模板等效于同时执行多次指令启动，用户可以根据实际需求自行配置。
LLM/VLM 的多组 input/output 在单次模型加载和单次 warm_up 后按组执行；Embedding 的多组 input 共用模型加载，每组分别 warmup；TTS 的多组 token_per_second 每组重新加载并分别 warmup。各组结果均分别写入 YAML。

## 2.快速开始

### 2.1 环境准备

进入houmo-examples根目录，先检查 `env.sh` 里的环境变量，并且执行以下命令：

```bash
source env.sh
```

如果需要使用其他平台编译链进行交叉编译需要自行下载交叉编译链并设置TCIM_RUNTIME_PATH到目标平台runtime库目录, 以android平台为例：

下载官方NDK[https://developer.android.google.cn/ndk/downloads/index.html?hl=ro]解压到toolchains目录下（也可通过NDK_PATH自由指定路径）。

本例在android-ndk-r28c版本上验证通过，用户的环境如果不一致请自行修改适配。

设置完成后进入程序目录编译：

如果是Linux版本请执行：

```bash
cd tools/postmo_perf/
./build_linux.sh
```

编译生成的唯一可执行文件 `postmo_perf` 位于tools/bin目录下。

如果是编译android版本请执行：

```bash
# 1. 需要下载Android NDK，并设置NDK_PATH。
# 2. 需要下载Android版本houmo-drv-xh2，设置HOUMO_SDK_PATH为当前Android版本路径。
# 3. 需要下载Android版本runtime-sdk，设置TCIM_RUNTIME_PATH为当前Android版本路径。
# 示例如下：
# export NDK_PATH={the_path_of_android}/android-ndk-r28c
# export HOUMO_SDK_PATH={the_path_of_android}/houmo-drv-xh2
# export TCIM_RUNTIME_PATH={the_path_of_android}/houmo-tcim-runtime-xh2
./build_ndk.sh
```

编译生成的可执行文件在tools/android目录下。

如果是OHOS版本请执行：

```bash
# 1. 需要下载 OpenHarmony SDK，并设置 OHOS_SDK。
# 2. 需要下载 OHOS 版本 houmo-sdk，设置 HOUMO_SDK_PATH 为当前 OHOS 版本路径。
# 3. 需要下载 OHOS 版本 runtime-sdk，设置 TCIM_RUNTIME_PATH 为当前 OHOS 版本路径。
# 示例如下：
# export OHOS_SDK={the_path_of_ohos}/release/6.0-Release/linux/native
# export HOUMO_TARGET=xh2
# export HOUMO_SDK_PATH={the_path_of_ohos}/houmo-sdk
# export TCIM_RUNTIME_PATH={the_path_of_ohos}/houmo
./build_OHOS.sh
```

编译生成的可执行文件在tools/bin目录下。

如果是windows11版本请执行：

```bat
rem 首次构建会自动构建并安装 houmo-llm-engine Windows 产物到 utils/lib
build_win.bat
```

**编译生成的可执行文件在tools/bin目录下，在win11运行前需要参考 `tools/win_envs` 正确设置Windows环境变量：**
1. 推荐在根目录执行 `env.bat --set`，该脚本会调用 `tools/win_envs/set_environs.py` 根据 `tools/win_envs/env.json` 配置环境变量。
2. 执行完成后需要重新打开cmd窗口，使新的环境变量生效。
3. 确认 `PATH` 中包含 `%HOUMO_EXAMPLES_PATH%\utils\lib`，该目录保存 `houmo_infer.dll`、`tokenizer_lib.dll`、`kaldi-native-fbank-core.dll`、`samplerate.dll` 等运行时依赖。
4. 确认 `HOUMO_TARGET=xh2`、`TCIM_BACKEND=Xh2HalBackend`、`TCIM_RUNTIME_PATH`、`HOUMO_SDK_PATH` 等变量已按 `tools/win_envs/env.json` 正确设置。
5. C++样例依赖 `libhal_xh2a.dll` 和 `tcim_runtime_lite.dll`，可通过 `env.bat --set` 加入PATH，或和可执行文件放在同一目录。

### 2.2 一键运行
``` shell
#单次启动 LLM/VLM perf
./postmo_perf llm --prefill prefill_model.hmm --decode decode_model.hmm --embedding quant_embedding.bin --input 100 --output 2048 --devices 2 --loop 2 --batch 1
#多次启动 LLM/VLM perf
./postmo_perf llm -c llm_perf/perf_config.yaml
./postmo_perf llm --config llm_perf/perf_config.yaml
# ASR / TTS
./postmo_perf asr -c asr_perf/configs/template.yaml
./postmo_perf tts -c tts_perf/configs/template.yaml
./postmo_perf embedding -c embedding_perf/configs/template.yaml
```

结果示例：
./postmo_perf llm --prefill qwen3-8b/qwen3_prefill.hmm --decode qwen3-8b/qwen3_decode.hmm --embedding qwen3-8b/hmquant/quant_embedding.bin  --input 256 --output 200 --warm_up_output 100 --loop 2
```bash
[HostMonitorImpl] Monitoring thread has started, interval: 500ms
[2026-03-09 09:42:52.227] [tid 4651] [warning] Using TCIM_BACKEND = Xh2HalBackend as default backend
[2026-03-09 09:42:52.352] [info] DEVICE-0 Logger initialization complete, log file: ./logs/device_0_2026_03_09_09_42_52.log
========================= Perf Settings =========================
prefill path : qwen3-8b/qwen3_prefill.hmm
decode path : qwen3-8b/qwen3_decode.hmm
embedding path : qwen3-8b/hmquant/quant_embedding.bin
input token len : 256
stop token len : 200
devices : 1
loop : 2
batch : 1
warm_up : enable
LazyMode : disable
skip_perf : disable
=================================================================
Use Devices 0
[2026-03-09 09:42:52.392] [tid 4651] [warning] Using TCIM_BACKEND = Xh2HalBackend as default backend
[2026-03-09 09:42:52.392] [tid 4651] [warning] Empty backend name, use Xh2HalBackend instead.
[2026-03-09 09:42:52.539] [info] DEVICE-1 Logger initialization complete, log file: ./logs/device_1_2026_03_09_09_42_52.log

==============================(v)LLM Perf WarmUp: input 256, output 100==============================
 Device temperature: 42.048 °C
Prefill: 100% |**************************************************|
Decode: 100% |**************************************************| 100/100
==================================================================================

==============================(v)LLM Perf Loop Progress: 1/2==============================
 Device temperature: 42.338 °C
Prefill: 100% |**************************************************|
Decode: 100% |**************************************************| 200/200
==================================================================================

==============================(v)LLM Perf Loop Progress: 2/2==============================
 Device temperature: 44.074 °C
Prefill: 100% |**************************************************|
Decode: 100% |**************************************************| 200/200
==================================================================================

==================================================================================
                    Model Inference Performance Summary Report
----------------------------------------------------------------------------------
                            Configuration Details
----------------------------------------------------------------------------------
  Batch Size:      1
  Input Length per Sample:    256 tokens
  Output Length per Sample:    200 tokens
----------------------------------------------------------------------------------
                            Inference Performance
----------------------------------------------------------------------------------
  Prefill API Inference total Time: 113.08 ms | Speed: 2263.93 tokens/s
  Decode  API Inference total Time: 9870.75 ms | Speed: 20.26 tokens/s
  Vision  API Inference total Time: 0.00 ms | Speed: 0.00 images/s
----------------------------------------------------------------------------------
                            Overall Performance
----------------------------------------------------------------------------------
  Prefill Model Load Time: 95552.91ms
  Decode Model Load Time: 3530.92ms
  Vision Model Load Time:    0.00ms
  TTFT (Time To First Token):  114.49 ms
  TPOT (Time Per Output Token): 49.97 ms/token
  E2E Latency (End-to-End):     10.11 seconds
  E2E TPS (Throughput):         19.78 tokens/s
----------------------------------------------------------------------------------
                            Memory Usage (Max Values)
----------------------------------------------------------------------------------
  Physical Memory: 2.30 GB
  Virtual Memory: 2.53 GB
  Max Physical Memory: 3.99 GB
  Max Virtual Memory: 4.66 GB
----------------------------------------------------------------------------------
                            Device Stats (Max Values)
----------------------------------------------------------------------------------
Device 1:
Temperature    |  30.06°C(Min)      |  39.63°C(Max)      |  37.18°C(Avg)      |
Power          |  0.00 W(Min)       |  0.00 W(Max)       |  0.00 W(Avg)       |
IPU Freq       |  1400.00 Mhz(Min)  |  1400.00 Mhz(Max)  |  1400.00 Mhz(Avg)  |
Mem Info       |  24448 MB(Total)   |  0 MB(Used)        |  24448 MB(Avail)   |
Device 0:
Temperature    |  26.88°C(Min)      |  42.05°C(Max)      |  36.20°C(Avg)      |
Power          |  8.61 W(Min)       |  23.87 W(Max)      |  15.83 W(Avg)      |
IPU Freq       |  1400.00 Mhz(Min)  |  1400.00 Mhz(Max)  |  1400.00 Mhz(Avg)  |
Mem Info       |  24448 MB(Total)   |  8897 MB(Used)     |  15551 MB(Avail)   |
----------------------------------------------------------------------------------
                            Prefill Stage Performance
----------------------------------------------------------------------------------
  Total Time: 114.49 ms | Speed: 2236.00 tokens/s
  Tokenization total Time: Skipped (No operation)
  Embedding total Time: 0.32   ms
  API SetInput  total Time: 0.62  ms
  API Inference total Time: 113.08ms | Speed: 2263.93 tokens/s
  API GetOutput total Time: 0.12 ms
----------------------------------------------------------------------------------
                            Decode Stage Performance
----------------------------------------------------------------------------------
  Total Time: 9995.00ms | Speed: 20.01   tokens/s
  Tokenization total Time: Skipped (No operation)
  Embedding total Time: 0.03   ms
  API SetInput  avg Time: 0.20  ms/token
  API Inference avg Time: 49.35ms/token | Speed: 20.26   tokens/s
  API GetOutput avg Time: 0.15 ms/token
==================================================================================
Every Loop Performance Result has been written to logs/perf_dumper_0_2026_01_01_00_00_00.log
```

## 3.免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
