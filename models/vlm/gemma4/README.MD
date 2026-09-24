# Gemma4

本示例展示如何把Gemma4模型量化和编译，部署到后摩芯片的设备上。

[TOC]

## 1 模型说明

本例支持 Gemma4 系列以下规格：

> 注意：Gemma4 原模型具备视频理解能力，但当前示例仅覆盖文本、图片和音频输入，暂未提供视频处理支持。

- `26b-a4b` / `31b`: 图文模型，运行时统一使用 `Gemma4`。
- `e2b` / `e4b`: 图文音频模型，运行时使用 `Gemma4E`，需要 `hmquant/per_layer_input_embedding.pt`。

模型实现来源于 ModelScope 的预训练模型：

| model_size | ModelScope 模型 | MTP assistant 模型（如支持） |
|---|---|---|
| `26b-a4b` | https://www.modelscope.cn/models/google/gemma-4-26B-A4B-it | https://www.modelscope.cn/models/google/gemma-4-26B-A4B-it-assistant |
| `31b` | https://www.modelscope.cn/models/google/gemma-4-31B-it | https://www.modelscope.cn/models/google/gemma-4-31B-it-assistant |
| `e2b` | https://www.modelscope.cn/models/google/gemma-4-E2B-it | - |
| `e4b` | https://www.modelscope.cn/models/google/gemma-4-E4B-it | - |

> 支持 MTP 的规格会提供对应的量化/编译配置。Demo 在模型目录存在 `*_mtp_draft_decode.hmm(s)` 或 `*_assistant.hmm(s)` 时加载 draft 模型。当前已验证可运行的 MTP runtime 只有 `26b-a4b`；其余规格的 MTP 配置只覆盖量化与编译，不表示设备端已跑通。

许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

预训练模型在运行时下载，工程发布**不包含**该模型。

本例只适用于xh2。

当前目录将工具配置与发布配置分开维护：

- `configs/${model_id}.yml` 只描述 HMATC 量化、导出和编译；附加 workflow 使用 `${model_id}-${variant}.yml`，例如 `gemma4-26b-a4b-mtp.yml`。文件名来自 xh2modelzoo 的不透明 `model_id` 和显式 variant，不来自发布用的 `model_name/model_size`。
- `model_specs.yml` 描述 ModelScope 下载源和 HMM 发版身份，并通过 `config_path` 显式绑定对应的 HMATC 配置，供 `get_model.py`、`test.sh` 与发版系统使用；HMATC 不读取它。

`test.sh` 默认使用 `./configs/gemma4-e2b.yml`，可通过 `-c/--config` 选择其他配置：

| 配置文件 | model_id / variant | 量化方法 | Context Length | 输出目录 |
|---|---|---|---:|---|
| `configs/gemma4-e2b.yml` | `gemma4-e2b` / full | `auto` | 131072 | `output/e2b/${HOUMO_TARGET}` |
| `configs/gemma4-e4b.yml` | `gemma4-e4b` / full | `auto` | 131072 | `output/e4b/${HOUMO_TARGET}` |
| `configs/gemma4-26b-a4b.yml` | `gemma4-26b-a4b` / full | `auto` | 262144 | `output/26b-a4b/${HOUMO_TARGET}` |
| `configs/gemma4-26b-a4b-mtp.yml` | `gemma4-26b-a4b` / mtp | `auto` | 262144 | `output/26b-a4b-mtp/${HOUMO_TARGET}` |
| `configs/gemma4-31b.yml` | `gemma4-31b` / full | `auto` | 262144 | `output/31b/${HOUMO_TARGET}` |
| `configs/gemma4-31b-mtp.yml` | `gemma4-31b` / mtp | `auto` | 262144 | `output/31b-mtp/${HOUMO_TARGET}` |

`model.model_id`、原始模型目录、量化方法、context length、prefill chunk length、组件开关和输出目录由 HMATC 配置决定。发布使用的 `model_name`、`model_size`、下载仓库、量化标识和设备数由 `model_specs.yml` 决定，两套身份不互相推导。

## 2 快速开始

Gemma4 模型通过 HMATC CLI 完成量化和编译。芯片模型只能在 Linux 环境下量化和编译。

### 2.1 环境准备

`test.sh` 会在 Gemma4 目录下创建或复用 `gemma4_venv`，激活该虚拟环境，并安装 `requirements.txt`。如果环境变量 `HOUMO_EXAMPLES_PATH` 指向包含 `hmodel/gptqmodel/requirements.txt` 的示例仓库目录，脚本还会安装该 GPTQModel requirements 文件。首次运行 `test.sh` 需要可访问 Python 包源；也可以提前手动准备依赖：

```bash
python3 -m venv --system-site-packages gemma4_venv
source gemma4_venv/bin/activate
python3 -m pip install -r requirements.txt
```

### 2.2 获取模型和数据

通过 `get_model.py` 下载原始模型或预编译芯片模型。下载和发版参数从 `model_specs.yml` 读取：

```bash
# 下载 e2b 原始模型，用于后续量化
python3 get_model.py --config ./configs/gemma4-e2b.yml --type raw

# 下载 e2b 预编译模型，用于直接运行 Demo
python3 get_model.py --config ./configs/gemma4-e2b.yml --type hmm

# 下载 26b-a4b 原始模型及其 MTP assistant 模型
python3 get_model.py --config ./configs/gemma4-26b-a4b-mtp.yml --type raw
```

`get_model.py` 会将 `--config` 规范化为绝对路径，并在 `model_specs.yml` 中查找唯一的 `config_path` 绑定；不会解析配置文件名。原始模型默认下载到每个仓库对应的 `local_dir`；目录通过完整性校验后会直接复用，如需强制刷新可传入 `--force_download`。预编译模型默认解压到 `output/<model_size>/${HOUMO_TARGET}`。`--download_dir` 会把所有原始仓库下载到指定根目录下，同时保留各自的目录名。

### 2.3 量化

量化需要使用 GPU，并在宿主机安装与 CUDA 12.8 兼容的 CUDA 和驱动。完成环境准备并进入 `models/vlm/gemma4` 后，通过 HMATC version 2 配置执行量化：

```bash
# 默认 e2b 配置
hmatc quant -c ./configs/gemma4-e2b.yml

# 26b-a4b MTP 配置
hmatc quant -c ./configs/gemma4-26b-a4b-mtp.yml
```

量化产物保存在配置 `save_dir` 对应的 `${HOUMO_TARGET}/hmquant` 目录，供后续编译和 Demo 使用。MTP 是否启用由配置中的 `quant.speculative.mode: mtp` 决定，assistant 路径通过 `quant.speculative.model_dir` 提供，无需额外传递 MTP 开关。

### 2.4 编译

使用同一份配置将量化产物编译为芯片模型：

```bash
# 默认 e2b 配置
hmatc build -c ./configs/gemma4-e2b.yml

# 26b-a4b MTP 配置
hmatc build -c ./configs/gemma4-26b-a4b-mtp.yml
```

编译参数由配置中的 `build` 段控制，主要包括 `ndevice`、`context_length`、`prefill_chunk_length`、`flash_attention`、`enable_common_subgraph` 以及各模型组件的构建开关。编译结果位于 `<save_dir>/${HOUMO_TARGET}`，prefill/decode 组件可能生成 `.hmm` 或 `.hmms`。

### 2.5 演示

Gemma4 模型使用 Python API 进行演示。将 HMM/HMMS 模型及其 `hmquant` 目录放在同一个模型目录下，然后执行：

```bash
# 文本模式；默认模型目录为 output/e2b/${HOUMO_TARGET}
python3 demo.py --question "你好，请介绍一下你自己。" --image "" --audio ""

# 从 HMATC 配置的 save_dir/target 定位已编译模型
python3 demo.py -c ./configs/gemma4-31b.yml --question "你好，请介绍一下你自己。" --image "" --audio ""

# 图片模式
python3 demo.py --model /path/to/gemma4-model --image ../../../data/pic/beach.jpeg --audio "" --question "描述这张图片的内容"

# 音频模式
python3 demo.py --model /path/to/gemma4-e-model --audio ../../../data/audio/0.wav --image "" --question "请描述这个音频的内容"

# MTP 文本模式
python3 demo.py --model /path/to/gemma4-mtp-model --question "你好，请介绍一下你自己。" --image "" --audio ""
```

演示程序扫描最终模型目录第一层，自动发现 `*_prefill.hmm(s)`、`*_decode.hmm(s)`、`*_visual.hmm(s)`、`*_audio.hmm(s)`、`*_mtp_draft_decode.hmm(s)` 或 `*_assistant.hmm(s)`。prefill 和 decode 为必需组件，同一类组件最多只能匹配一个文件；visual、audio 和 assistant 为可选组件。

模型目录还必须包含 `hmquant/quant_embedding.pt` 和 `hmquant/hf_config`。只有存在 `hmquant/per_layer_input_embedding.pt` 时才使用 `Gemma4E`，这对应 `e2b` / `e4b`。存在 draft 模型时加载 MTP 路径，无需显式传入模型规格或 MTP 开关；除 `26b-a4b` 外不表示设备端已验证。

演示参数说明：
- `--model`: 模型目录，默认 `output/e2b/${HOUMO_TARGET}`
- `-c/--config`: 从 HMATC 配置中的 `save_dir` 和 `target` 定位模型目录；与 `--model` 互斥。相对 `save_dir` 与 HMATC 一致，按当前工作目录解析；`HMATC_SAVE_DIR` 可覆盖配置值
- `-d/--device`: 逗号分隔的实际设备 ID，默认 `0`，最多支持 4 芯，例如 `0`、`1`、`0,1` 或 `0,1,2,3`
- `--question`: 输入问题
- `--system_prompt`: system prompt
- `--image`: 图片路径，默认 `data/pic/beach.jpeg`；文件不存在或 visual 模型不存在时输出 warning 并忽略图片
- `--audio`: 音频路径，默认 `data/audio/0.wav`；文件不存在或 audio 模型不存在时输出 warning 并忽略音频
- `--max-new-tokens`: 最大生成 token 数，默认 `2048`
- `--enable-thinking`: 在 chat template 渲染阶段启用 thinking 模式

只运行文本输入时，应显式传入 `--image "" --audio ""`。输入文件会先按当前路径查找，再按 `${HOUMO_EXAMPLES_PATH}/<path>` 查找。

## 3 一键运行

以上步骤可以通过 `test.sh` 执行。脚本默认选择 `demo` 步骤和 `./configs/gemma4-e2b.yml`。执行 `demo`（包括 `all`）时，脚本将 `-c/--config` 传给 `demo.py`，由配置中的 `save_dir` 和 `target` 定位编译产物；也可以单独使用 `--model` 指定已有产物目录，但不能与 `-c/--config` 同时显式传入：

```bash
# 下载并运行 e2b 预编译模型
bash test.sh

# 使用指定配置完成下载、量化、编译和演示
bash test.sh -s all -c ./configs/gemma4-e2b.yml
```

各步骤行为如下：

- `quant`：未指定 `--skip_download` 时，先按配置下载 raw 模型，再执行 `hmatc quant -c <config>`。
- `build`：执行 `hmatc build -c <config>`。
- `demo`：单独运行该步骤且未指定 `--skip_download` 时，先按配置下载预编译模型，再执行 `demo.py`。
- `all`：依次执行 raw 模型下载、量化、编译和 Demo，不再额外下载预编译模型。

`test.sh` 支持以下参数：

```text
Usage: test.sh [options]
Options:
  -s, --step              Step to run. Default: demo. Choices: demo, build, quant, all.
  -c, --config            Configuration file path relative to the Gemma4 directory.
                          Default: ./configs/gemma4-e2b.yml.
  --model_specs           Download/release specification. Default: ./model_specs.yml.
  --model                 Explicit Demo model directory; mutually exclusive with --config.
  -d, --device            Comma-separated runtime device IDs passed to demo.py. Default: 0.
  --question              Question passed to demo.py.
  --image                 Image path passed to demo.py; pass an empty string for text-only input.
  --audio                 Audio path passed to demo.py; pass an empty string for text-only input.
  --max-new-tokens        Maximum generated tokens passed to demo.py.
  --enable-thinking       Enable thinking mode in demo.py.
  --ndevice               Override get_model.py device count. Not forwarded to demo.py.
  --context_length        Override the context length used by get_model.py.
  --prefill_length        Override the prefill length used by get_model.py.
  --skip_download         Skip model download.
  --system_prompt         System prompt passed through to demo.py.
  -h, --help              Show this help message.
```

`-c/--config` 选择量化和编译配置，并通过 `model_specs.yml` 中显式声明的 `config_path` 选择下载/发版规格；脚本不会解析文件名。也可额外传入 `--model_name/--model_size`，此时它们必须与 `config_path` 的绑定一致，否则报错。`--context_length`、`--prefill_length` 和 `--ndevice` 只覆盖发布 HMM 的查找参数。Demo 直接从同一配置的 `save_dir/target` 定位产物，不读取 `model_specs.yml`；`--model` 则直接使用指定目录，并与显式的 `-c/--config` 互斥。`-d/--device` 是传给 `demo.py` 的实际设备 ID，多芯模型需显式传入（如 `-d 0,1`）。`--question`、`--image`、`--audio`、`--max-new-tokens` 和 `--enable-thinking` 也会原样传给 `demo.py`。

```bash
# 仅量化 e4b
bash test.sh -s quant -c ./configs/gemma4-e4b.yml

# 编译 26b-a4b MTP
bash test.sh -s build -c ./configs/gemma4-26b-a4b-mtp.yml

# 下载并运行 31b 预编译模型
bash test.sh -s demo -c ./configs/gemma4-31b.yml -d 0,1

# 使用已有 e2b 模型运行 Demo
bash test.sh -s demo --skip_download --model output/e2b/${HOUMO_TARGET}

# 完整执行 26b-a4b MTP 流程
bash test.sh -s all -c ./configs/gemma4-26b-a4b-mtp.yml
```

## 4 HMM 内存占用参考

可使用 `readhmm` 查看编译后 HMM 的内存占用：

```bash
readhmm "output/e2b/${HOUMO_TARGET}/gemma4-e2b_prefill.hmm" --mem_usage
```

以下数据来自一组历史编译产物，单位为二进制单位 GiB / MiB，仅用于内存占用参考；表中的 context length 和 ndevice 以该组产物的实际编译参数为准，不一定与当前 `configs/*.yml` 完全一致。`InOut(no KV)` 为 `mem_usage.inout` 中去除 KV cache 后的输入/输出占用，`Shared KV Cache` 为 LLM prefill/decode HMM 共享的 KV cache 输入占用；同一模型的 prefill 和 decode 使用同一份 KV cache，不需要把两行重复累加。`Workspace` 为 `mem_usage.workspace` 列表求和。`.hmms` 多设备模型的内存占用按单设备子模型统计。

| HMM | Context Length | ndevice | Total | Weights | Kernel | InOut(no KV) | Shared KV Cache | Workspace | Core | Args |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma4-26b-a4b_decode.hmm` | 131072 | 1 | 15.128 GiB | 13.647 GiB | 48.011 MiB | 188.008 MiB | 1.250 GiB | 0.182 MiB | 2 | 66 |
| `gemma4-26b-a4b_prefill.hmm` | 131072 | 1 | 17.718 GiB | 13.647 GiB | 192.284 MiB | 190.000 MiB | 1.312 GiB | 2.385 GiB | 2 | 67 |
| `gemma4-26b-a4b_visual.hmm` | - | 1 | 1.108 GiB | 580.271 MiB | 369.423 MiB | 6.570 MiB | 0.000 MiB | 178.454 MiB | 2 | 6 |
| `gemma4-31b_decode.hmms` | 262144 | 2 | 13.904 GiB | 8.503 GiB | 33.859 MiB | 375.263 MiB | 5.000 GiB | 0.613 MiB | 2 | 126 |
| `gemma4-31b_prefill.hmms` | 262144 | 2 | 24.204 GiB | 8.504 GiB | 689.624 MiB | 378.500 MiB | 5.125 GiB | 9.532 GiB | 2 | 127 |
| `gemma4-31b_visual.hmm` | - | 1 | 2.406 GiB | 583.018 MiB | 1.669 GiB | 7.937 MiB | 0.000 MiB | 163.735 MiB | 2 | 6 |
| `gemma4-e2b_audio.hmm` | - | 1 | 473.248 MiB | 380.184 MiB | 78.550 MiB | 2.972 MiB | 0.000 MiB | 11.543 MiB | 2 | 6 |
| `gemma4-e2b_decode.hmm` | 131072 | 1 | 1.964 GiB | 1.543 GiB | 39.768 MiB | 7.271 MiB | 384.000 MiB | 0.380 MiB | 2 | 37 |
| `gemma4-e2b_prefill.hmm` | 131072 | 1 | 2.020 GiB | 1.543 GiB | 80.391 MiB | 12.750 MiB | 384.000 MiB | 10.938 MiB | 2 | 37 |
| `gemma4-e2b_visual.hmm` | - | 1 | 416.669 MiB | 179.658 MiB | 64.887 MiB | 5.886 MiB | 0.000 MiB | 166.238 MiB | 2 | 6 |
| `gemma4-e4b_audio.hmm` | - | 1 | 476.259 MiB | 381.708 MiB | 78.571 MiB | 4.437 MiB | 0.000 MiB | 11.543 MiB | 2 | 6 |
| `gemma4-e4b_decode.hmm` | 131072 | 1 | 4.239 GiB | 2.883 GiB | 84.944 MiB | 23.027 MiB | 1.000 GiB | 256.693 MiB | 2 | 55 |
| `gemma4-e4b_prefill.hmm` | 131072 | 1 | 4.303 GiB | 2.883 GiB | 134.347 MiB | 29.875 MiB | 1.000 GiB | 265.750 MiB | 2 | 55 |
| `gemma4-e4b_visual.hmm` | - | 1 | 418.003 MiB | 180.422 MiB | 64.910 MiB | 6.433 MiB | 0.000 MiB | 166.238 MiB | 2 | 6 |

## 5 参考结果

### 5.1 演示结果

```bash
question: 你好，请介绍一下你自己。
response: 你好！我是 **Gemma 4**，是由 Google DeepMind 开发的大型语言模型。

作为一个开放权重的模型，我旨在通过自然语言交互来协助用户完成各种任务。以下是关于我的一些详细介绍：

### 1. 我的核心能力
* **文本处理**：我可以进行创作、翻译、总结、问答以及逻辑推理。
* **多模态理解**：除了文本，我还可以理解和处理**图像**信息。
* **音频处理**：在 Gemma 4 系列中，2B 和 4B 模型还具备处理**音频**输入的能力。
* **知识范围**：我的知识截止日期是 **2025 年 1 月**。

### 2. 我的输出形式
虽然我可以接收多种形式的输入（文本、图像、部分型号支持音频），但我**仅能生成文本**作为输出。我无法生成图像或音频文件。

### 3. 我的工作方式
* **工具使用**：除非在对话上下文中明确为我提供了特定的工具定义和端点，否则我无法直接访问互联网（如 Google 搜索）或使用外部工具。
* **基于上下文**：我非常擅长根据你提供的上下文信息进行回答，这有助于我提供更精准、更具针对性的帮助。

**你可以尝试这样问我：**
* “请帮我写一封正式的商务邮件。”
* “解释一下量子力学的基本概念。”
* “（上传一张图片）请描述一下这张图片里的内容。”

请问今天有什么我可以帮你的吗
```

## 6 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
