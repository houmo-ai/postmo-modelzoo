# MiniCPM-V 4.7

本示例展示如何获取 MiniCPM-V 4.7 预编译模型，并通过 Python Demo 在后摩设备上执行文本和图片推理。本次仅支持 `get_model + demo`。

[TOC]

## 1 模型说明

### 模型来源

| 模型名称 | 来源 | 许可 |
| --- | --- | --- |
| OpenBMB/MiniCPM-V-4.7-1B | [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-1B) | 权重许可见模型发布页及随附 LICENSE |
| OpenBMB/MiniCPM-V-4.7-35B-A3B | [ModelScope](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B) | 权重许可见模型发布页及随附 LICENSE |

模型实现保留原始 OpenBMB / Hugging Face 版权声明；源码许可参考官方仓库的 [Apache License 2.0](https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE)。预训练权重在运行时下载，工程发布不包含模型权重。

本例只适用于xh2。

### 默认配置

当前目录使用 `config.yaml` 作为模型默认配置来源：

| 配置 | 默认值 |
| --- | --- |
| model_name | minicpm-v-4.7 |
| model_size | 35b-a3b，可选 1b |
| context_length | 256k |
| prefill_length | 256 |
| batch / ndevice / ncore | 1 / 1 / 2 |
| 1B 量化规格 | W8A8 |
| 35B-A3B 量化规格 | LLM W4A8，Visual W8A8 |

本次仅开放预编译模型下载和 `demo.py`，不提供量化、编译及实验 Demo 的使用流程。

### 资源要求

**后摩设备运行要求：**

- 1B：使用单设备预编译模型，最低设备内存待实测确认。
- 35B-A3B：使用单设备预编译模型，最低设备内存待实测确认。

CI 统一调度到 `ndevice_1`、`dev_mem_48g` 资源组；该调度配置不代表最低内存要求已经验证。

**量化硬件要求：** 1B、35B-A3B 均不在本次支持范围。

**编译时 host 内存要求：** 1B、35B-A3B 均不在本次支持范围。

## 2 快速开始

### 2.1 环境准备

在已安装后摩工具链（包含 `hmatc` 和 `tcim_lite`）的 Linux 环境中，加载工具链环境并进入本目录：

```bash
source env.sh
cd models/vlm/minicpm-v-4.7
export HOUMO_TARGET=xh2
python3 -m venv --system-site-packages minicpm_venv
source minicpm_venv/bin/activate
pip3 install -r requirements.txt
```

### 2.2 获取模型和数据

下载预编译 HMM 及 tokenizer、processor 等配套资源：

```bash
# 默认规格：35B-A3B
python3 get_model.py --type hmm

# 1B
python3 get_model.py --type hmm --model_size 1b
```

默认 HMM 解压到 `output/xh2`，配套 Hugging Face 资源保存到当前目录的 `MiniCPM-V-4.7-1B` 或 `MiniCPM-V-4.7-35B-A3B`。

每种规格的 Demo 使用以下制品，`<size>` 为 `1b` 或 `35b-a3b`：

- `minicpm-v-4.7-<size>_prefill.hmm`
- `minicpm-v-4.7-<size>_decode.hmm`
- `minicpm-v-4.7-<size>_visual_4x.hmm`
- `minicpm-v-4.7-<size>_visual_16x.hmm`
- `hmquant/quant_embedding.pt`（也兼容制品根目录的 `quant_embedding.pt`）

`--download_dir` 指定下载及配套资源目录，`--extract_dir` 指定 HMM 解压目录。自定义目录后，运行 Demo 时须同步指定 `--model-dir` 和 `--tokenizer-dir`。

### 2.3 量化

本次不支持量化流程。

### 2.4 编译

本次不支持编译流程，直接使用预编译 HMM。

### 2.5 演示

Demo 默认从 `config.yaml` 选择规格，从 `output/xh2` 读取 HMM 和 embedding，从对应模型资源目录读取 tokenizer、processor。

```bash
# 默认 35B-A3B，纯文本推理
python3 demo.py --question "介绍下存算一体的技术优势。" --max-new-tokens 50

# 1B，4x 图片推理
python3 demo.py --model_size 1b --image-path "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg" \
  --downsample-mode 4x --question "介绍下图片" --max-new-tokens 50

# 35B-A3B，16x 图片推理
python3 demo.py --model_size 35b-a3b --image-path "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg" \
  --downsample-mode 16x --question "介绍下图片" --max-new-tokens 50
```

仅传入 `--image-path` 时加载 Visual HMM。当前预编译包对应 `--ndevice 1`；运行后输出生成文本和性能统计。可用 `--system-prompt` 指定系统提示词，`--perf false` 关闭性能统计。

## 3 一键评估

`test.sh` 自动准备 Python 环境、下载所选规格的预编译模型及配套资源，再运行纯文本 Demo：

```bash
bash test.sh
bash test.sh --model_size 1b
bash test.sh --model_size 1b --skip_download
bash test.sh --system-prompt "请使用中文回答。"
bash test.sh --help
```

```bash
Usage: test.sh [options]
  -s, --step              仅支持 demo，默认 demo。
  -name, --model_name     minicpm-v-4.7。
  -size, --model_size     1b 或 35b-a3b，默认 35b-a3b。
  --ndevice               仅支持 1，默认 1。
  --system_prompt, --system-prompt
                          传递给 demo.py 的系统提示词。
  --skip_download         使用本地已有 HMM 和 tokenizer/processor 资源。
  -h, --help              显示帮助。
```

`quant`、`build`、`all` 会在安装依赖和下载之前报错退出。

### CI 测试

CI 通过 `tests/models_tests` 的 JSON 配置注册，仅支持 `get_model`、`demo`。下载覆盖 1B 和 35B-A3B；标准 Demo 每种规格保留一组纯文本推理，每例最多生成 32 tokens。`test.sh` 用例也执行纯文本推理，CI 不测试图片输入。

从仓库根目录执行：

```bash
pytest tests/models_tests --collect-only -q -m minicpm_v_4dot7
pytest -s -v tests/models_tests -m "minicpm_v_4dot7 and get_model"
pytest -s -v tests/models_tests -m "minicpm_v_4dot7 and demo"
```

## 4 参考结果

### 4.1 演示结果

暂无本次迁移后的设备实测结果，待后续补充。

### 4.2 性能结果

暂无可提供的参考性能数据，待后续实测补充。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
