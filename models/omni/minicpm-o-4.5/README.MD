# MiniCPM-o-4.5

本示例展示如何把 MiniCPM-o-4.5 模型量化和编译，部署到后摩芯片的设备上，并提供两种推理方式：

- `offline`：非流式 omni 推理（`demo.py`），一次输入图像/音频/文本，输出完整文本和语音。
- `stream`：全双工流式推理（`demo_stream.py`），按 1 s 为单位持续输入音频（和可选图像），模型自主决定倾听或说话，边说边输出语音。

[TOC]

## 1 模型说明

本例使用的模型实现来源于 ModelScope 的预训练模型：

- 模型名称: MiniCPM-o-4.5
- 来源: https://www.modelscope.cn/models/OpenBMB/MiniCPM-o-4_5
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

预训练模型（含 tokenizer 和 `assets/token2wav` 下的 Token2Wav 资产）在运行时由使用者从官方渠道下载，工程发布**不包含**该模型。

`local_processor/processing_minicpmo.py` 基于上游 `OpenBMB/MiniCPM-o-4_5` 的 `processing_minicpmo.py`（revision `ed1892166c319f460d571d2f8e78c4b761dd65a1`）改编，遵循 Apache License 2.0（Copyright 2026 The OpenBMB Team），文件保留原始版权声明并标注了修改。修改点：

- `MiniCPMVImageProcessor.get_sliced_images`：每个图像切片按比例缩放并补零到固定的 `STATIC_SLICE_MAX_SIZE` 画布，匹配静态形状的 vision 图。
- `MiniCPMOProcessor.audio_feature_extract`：mel 特征补齐/截断到 `nb_max_frames`，匹配静态形状的 audio 图。
- 新增 `MiniCPMOProcessor.from_local`，从本地文件构建 processor，不加载模型自带的 remote code。
- `AutoImageProcessor.register` 容忍重复注册。

本示例只提供集成代码，不对上述第三方模型、权重、tokenizer、运行时依赖或其生成内容授予或扩展任何权利。使用者应从官方渠道获取运行时资产，并遵守其原始许可和使用条款；`requirements.txt` 中的依赖由使用者自行安装并负责遵守其原始许可。

本例只适用于 xh2。

当前目录使用 `config.yaml` 作为默认值来源，默认模型为：

- `model_name=minicpm-o-4.5`
- `model_size=9b`
- `context_length=32k`
- `prefill_length=256`
- `ndevice=1`

两种模式的量化导出、编译和下载均通过 `--mode` 选择（不指定时为 `offline`），产物统一放在 `output/xh2`（导出的 HMONNX 在 `output/xh2/hmquant`）。两种模式的产物会互相覆盖，切换模式时需要重新导出编译或重新下载对应的预编译模型。

| mode    | 演示脚本         |
|---------|------------------|
| offline | `demo.py`        |
| stream  | `demo_stream.py` |

## 2 快速开始

芯片模型只能在 linux 环境下量化和编译，目前仅提供 python 脚本流程。

### 2.1 环境准备

安装示例运行所需的 python 依赖，建议使用 venv：

```bash
pip3 install -r requirements.txt
```

### 2.2 获取模型

通过 `get_model.py` 下载模型，`--mode` 选择下载的预编译包（默认 `offline`），统一解压到 `output/xh2`。

```bash
# 下载原始模型，用于量化
python3 get_model.py --type raw

# 下载 offline 预编译模型
python3 get_model.py --type hmm --mode offline

# 下载 stream 预编译模型（包含默认音色缓存 output/xh2/ref_audio_cache/system_ref_audio_2.pt）
python3 get_model.py --type hmm --mode stream
```

### 2.3 量化

量化需要使用 GPU，并在宿主机安装与 CUDA12.8 兼容的 CUDA 和驱动。进入 docker 后 source 环境变量，并进入本目录执行 `ptq.py`。`--mode` 决定导出 offline 还是 stream 图，两者共用同一份 GPTQ 量化权重，导出到 `output/xh2/hmquant`。

```bash
source env.sh
cd models/omni/minicpm-o-4.5
python3 ptq.py --mode offline
python3 ptq.py --mode stream
```

- 量化工作目录默认为 `./work_dirs`，GPTQ 权重保存在 `work_dirs/minicpm_o_4_5_quant/gptq_llm`。
- 已有 GPTQ 权重时，可加 `--export-from-quanted-model` 只做导出，例如先 `--mode offline` 完整量化，再用 `--mode stream --export-from-quanted-model` 导出 stream 图。
- 导出目录已存在时需要加 `--overwrite`（会替换上一次导出的另一种模式）。

### 2.4 编译

将导出的 HMONNX 编译为在芯片上运行的模型：

```bash
python3 build.py --mode offline
python3 build.py --mode stream
```

编译产物输出到 `output/xh2`。offline：

- `minicpm-o-4.5-9b_visual.hmm`、`minicpm-o-4.5-9b_audio.hmm`
- `minicpm-o-4.5-9b_prefill.hmm`、`minicpm-o-4.5-9b_decode.hmm`
- `minicpm-o-4.5-9b_tts_prefill.hmm`、`minicpm-o-4.5-9b_tts_decode.hmm`
- `minicpm-o-4.5-9b_speaker.hmm`、`minicpm-o-4.5-9b_speech2tokenizer.hmm`
- `minicpm-o-4.5-9b_token2wav_flow_frontend.hmm`、`minicpm-o-4.5-9b_token2wav_flow_decoder.hmm`
- `minicpm-o-4.5-9b_token2wav_hift_part1.hmm`、`minicpm-o-4.5-9b_token2wav_hift_part2.hmm`

stream 与 offline 的区别：

- 音频编码器拆为流式的 `audio_prefill` / `audio_decode`
- Token2Wav Flow 拆为音色 prompt 图（`token2wav_flow_frontend_prompt`、`token2wav_flow_decoder_prompt`）和逐块推理图（`token2wav_flow_frontend_frontend`、`token2wav_flow_decoder_estimator`）
- HiFT 为流式 `part1` / `part2`

`--stage test` 或 `--stage all` 会在编译后用导出时 dump 的 golden 数据逐个比对。

### 2.5 演示

两种模式共用相同的 `example_idx`：

| example_idx | 模式      | 说明                                           |
|-------------|-----------|------------------------------------------------|
| 0           | omni      | 图像 + 音频 + 文本 -> 文本 + 语音（默认）       |
| 1           | conv      | 两轮语音对话                                   |
| 2           | vlm       | 图像 + 文本 -> 文本 + 语音（需要 `--ref_audio`） |
| 3           | music     | 乐曲音频 + 文本 -> 文本 + 语音                  |
| 4           | asr       | 中文语音识别                                   |
| 5           | translate | 英文语音翻译为中文                             |

语音相关说明：

- 默认开启 `--generate_audio`，`--no-generate_audio` 只输出文本。
- 音色默认使用 `--ref_audio`（`MiniCPM-o-4_5/assets/system_ref_audio_2.wav`）；`--ref_audio none` 时改用输入音频的音色，vlm 没有输入音频，必须提供参考音色。
- asr/translate 的参考音色只用于 TTS，不放进 system prompt，避免模型转写或翻译参考音频的内容。

#### 2.5.1 offline

```bash
python3 demo.py --generate_audio                 # omni
python3 demo.py --generate_audio --example_idx 1 # 两轮语音对话
python3 demo.py --no-generate_audio --example_idx 4
```

输出保存在 `demo_output/`：`<mode>_output.wav`（多轮为 `<mode>_output_<turn>.wav`）、`output.txt` 和 `metadata.json`。

#### 2.5.2 stream（全双工）

```bash
python3 demo_stream.py --generate_audio                 # omni
python3 demo_stream.py --generate_audio --example_idx 1 # 两轮语音对话
python3 demo_stream.py --no-generate_audio              # 只输出文本
```

输出保存在 `demo_stream_output/`：

- `<mode>_turn<i>.wav` / `<mode>_turn<i>.txt`：每个模型回合的语音和文本
- `<mode>_duplex_ai.wav`：按会话时间轴排列的模型语音
- `<mode>_duplex_mix.wav`：用户音频与模型语音的混合
- `metadata.json`：每个 unit 的决策、文本、各阶段耗时，以及汇总的 `performance`

运行结束会打印性能报告：会话准备（引擎加载、音色、system prefill 等）只统计一次；每个 1 s unit 统计 audio encoder、LLM prefill/decode/采样、TTS、Token2Wav Flow/HiFT 耗时。全双工达到实时要求每个 unit 在 1 s 内完成，报告中的 `Real time` 行给出超时的 unit 数和 RTF。

#### 2.5.3 音色缓存（stream）

每次会话开始时，参考音色要先经过 ref audio 流程：离线音频编码得到 LLM 的音频 embedding，speaker / speech tokenizer / Flow prompt 图得到 Token2Wav 的流式 base cache（约 2–3 s，另需加载 4 个 prompt 引擎）。同一音色可以缓存为 pt 复用：

```bash
# 生成音色缓存（完整运行一次 ref audio 流程并保存）
python3 demo_stream.py --generate_audio \
    --save_ref_audio_cache output/xh2/ref_audio_cache/system_ref_audio_2.pt

# 读取音色缓存，跳过 ref audio 流程，也不加载 speaker / speech2tokenizer / Flow prompt 引擎
python3 demo_stream.py --generate_audio \
    --ref_audio_cache output/xh2/ref_audio_cache/system_ref_audio_2.pt
```

- 缓存记录了音色 wav 的 sha256、`--seed` 和相关 6 个引擎的编译标识。文件不存在或任一项不匹配（换了音色、seed 或重新编译了引擎）时会打印提示并自动回退到完整的 ref audio 流程，结果不受影响。
- 换音色时用 `--ref_audio <wav> --save_ref_audio_cache <pt>` 重新生成；不传这两个参数时，每次都完整运行 ref audio 流程。
- stream 预编译包已带 `system_ref_audio_2.wav` 在默认 seed 下的缓存，`test.sh --mode stream` 会自动使用。

> **提示**：offline 和 stream 默认都在单个 device 上加载全部引擎，需要 device 空闲内存约 20 GB 以上；内存不足时可用 `--run_device_num 2` 把 LLM 与其他引擎分到两个 device。

## 3 一键评估

以上步骤可以通过 `test.sh` 执行，`--mode`（默认 `offline`）同时决定量化导出、编译、下载的模型和演示脚本（`offline` 调用 `demo.py`，`stream` 调用 `demo_stream.py`），演示均开启 `--generate_audio`。

```bash
# 默认：下载 offline 预编译模型并运行 demo.py
bash test.sh

# 下载 stream 预编译模型并运行 demo_stream.py（自动使用音色缓存）
bash test.sh --mode stream

# 完整流程：下载原始模型 + 量化 + 编译 + 演示
bash test.sh -s all --mode offline
bash test.sh -s all --mode stream

# 只编译，要求已有对应 mode 的量化导出
bash test.sh -s build --mode stream

# 跳过下载，使用本地已有的预编译模型
bash test.sh -s demo --skip_download --mode stream
```

test.sh 支持以下参数：

```bash
Usage: test.sh [options]
  -s, --step              Step to run. Default: demo. Choices: demo, build, quant, all.
                          Supports comma-separated values or repeated flags, e.g. -s quant,build or -s quant -s build.
  -name, --model_name     Optional release/download model name; default is example-specific.
  -size, --model_size     Optional release/download model size; default is example-specific.
                          Name/size is fixed to minicpm-o-4.5-9b.
  --mode                  offline (demo.py) or stream (full-duplex demo_stream.py). Default: offline.
                          Selects the exported/compiled/downloaded models and the demo script.
  --skip_download         Skip model download steps.
  -h, --help              Show this help message.
```

## 4 参考结果

### 4.1 offline（example_idx=0）

```
[Question] 结合图像和音频内容，用一句话简述你看到和听到了什么？
[Answer] 我看到四张汽车图片，听到有人咳嗽的声音。
```

### 4.2 stream（example_idx=1，使用音色缓存）

```
[Turn 0] units 6-12: 春风拂柳绿，燕语花间闹。溪水潺潺流，山青画中绕。
[Turn 1] units 19-33: 这首诗描绘了春天到来时的美景。春风拂过，柳树变得翠绿，燕子在花丛间欢快鸣叫……
========================================================================
          MiniCPM-o-4.5 Full-Duplex HMM Performance
========================================================================
Session setup (once):
  Engine load                  14068.71 ms
  Voice prompt (Token2Wav)         0.05 ms | cache
  Ref audio encoder                0.10 ms | 106 tokens | cache
  LLM cache reset               6217.80 ms
  System prefill                 402.44 ms | 116 tokens | 288.24 tokens/s
------------------------------------------------------------------------
Units: 34 (22 speaking, 12 listening)
  Stage                        total    per unit  per spk unit   throughput
  Audio encoder           2077.64 ms    61.11 ms      56.57 ms
  LLM prefill             9253.92 ms   272.17 ms     272.12 ms   44.09 tokens/s
  LLM decode              7128.89 ms   209.67 ms     295.97 ms   19.22 tokens/s
  LLM sampling            2140.09 ms    62.94 ms      90.46 ms
  TTS                     8813.72 ms   259.23 ms     400.62 ms   62.29 codes/s
  Token2Wav Flow         43564.53 ms  1281.31 ms    1980.21 ms   14.25 codes/s
  Token2Wav HiFT          1353.93 ms    39.82 ms      61.54 ms   819.83 frames/s
    (HiFT host)            477.54 ms    14.05 ms      21.71 ms
------------------------------------------------------------------------
Unit wall:    mean 2194.09 ms | speaking mean 3168.70 ms p90 3277.56 ms max 5221.60 ms
Real time:    22/34 units exceed their 1 s budget | RTF 2.194
First audio:  unit 6, ready 2773.77 ms after its input
E2E:          74606.70 ms for 34 s of session (excludes session setup)
========================================================================
```

当前 stream 尚未达到实时，主要瓶颈是 Token2Wav Flow 每个 CFM 步在 Host 与 device 之间搬运完整的 attention cache。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
