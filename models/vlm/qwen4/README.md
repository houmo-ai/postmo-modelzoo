# Qwen3.8-Flash-Next

本示例使用 XH2 HMM Runtime 对 Qwen3.8-Flash-Next 进行文本推理，并在 Host 侧读取 PLE 表。

[TOC]

## 1 模型说明

- 模型名称：Qwen3.8-Flash-Next
- 来源：[ModelScope 官方模型仓库](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next)、[Qwen 官方项目页](https://github.com/QwenLM/Qwen3.8-Flash-Next)
- 许可：Qwen Community License 1.0（[模型权重随附的 LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)）

预训练模型权重由第三方提供，模型权重不随本工程发布。本例下载 XH2 HMM 发布包进行推理，不包含模型量化或编译流程。

本例只适用于 xh2。

### 默认配置

本目录使用 `config.yaml` 作为默认配置来源：

- `model_name=qwen3.8`
- `model_size=flash-next`
- `ndevice=4`，`ncore=2`
- `context_length=256k`，`prefill_length=256`
- `batch=1`，`quant_type=w4a8`
- HMM 产物目录：`output/xh2`

### 资源要求

**后摩设备运行要求：**

- Qwen3.8-Flash-Next 默认配置需要 4 个 XH2 设备（chips），每个设备使用 2 个核心。默认 `python demo.py` 会按此配置启动；单设备环境不满足默认配置。可以通过 `--ndevice` 和 `--device_ids` 显式指定设备，但需确保与 HMM 产物的编译规格兼容。

**量化硬件要求：**

- 本目录不提供量化流程，暂无数据。

**编译时 host 内存要求：**

- 本目录不提供编译流程，暂无数据。

## 2 快速开始

在仓库根目录配置运行环境后，进入 `models/vlm/qwen4`，运行 `test.sh` 获取 HMM 发布包并启动 Demo：

```bash
source env.sh
cd models/vlm/qwen4
bash test.sh
```

`test.sh` 默认先下载 HMM 发布包，再以确定性 argmax 运行 Demo。默认从 `output/xh2` 查找 Prefill/Decode HMMS，并使用以下资源：

- tokenizer 配置：`output/xh2/hmquant/hf_config`
- 量化 embedding：`output/xh2/hmquant/quant_embedding.pt`
- PLE packed 表：`output/xh2/qwen4_exp_text.ple1.packed.bin`
- PLE exponent 表：`output/xh2/qwen4_exp_text.ple1.exponent.bin`

默认运行需要 4 个 XH2 设备、每设备 2 个核心。可显式指定设备，例如：

```bash
python demo.py \
  --ndevice 4 \
  --device_ids 0,1,2,3 \
  --question "你好，请介绍一下自己。" \
  --max-new-tokens 32
```

### 指定 PLE 路径

`--ple_path` 接收 PLE 文件名前缀，不包含 `.packed.bin` 或 `.exponent.bin`。默认值为：

```text
output/xh2/qwen4_exp_text.ple1
```

程序会在该前缀后拼接后缀，并检查文件是否存在：

```text
output/xh2/qwen4_exp_text.ple1.packed.bin
output/xh2/qwen4_exp_text.ple1.exponent.bin
```

如果 PLE 文件位于其他目录，传入该目录下的文件名前缀即可：

```bash
python demo.py \
  --ple_path /path/to/ple/qwen4_exp_text.ple1 \
  --question "你好，请介绍一下自己。" \
  --max-new-tokens 32
```

PLE 哈希参数从 tokenizer 资源中的 `config.json` 按模型配置生成；PLE 表数据由 packed/exponent 文件提供。

## 3 一键评估

`test.sh` 只提供模型获取和 HMM Demo 推理，不包含量化或编译步骤。支持以下用法：

```bash
# 只下载 HMM 发布包
bash test.sh --step get_model

# 下载发布包并运行 Demo（默认行为）
bash test.sh --step demo

# 使用已下载的模型运行 Demo
bash test.sh --step demo --skip_download

# 完整执行获取和推理
bash test.sh --step all
```

可通过 `--model_dir` 指定下载和推理目录，通过 `--device_ids` 指定 4 个 XH2 设备 ID。当前发布包需要 4 个设备、每设备 2 个核心。仓库 CI 也包含该 Demo 的模型测试接入。

## 4 参考结果

### 4.1 演示结果

暂无可核对的当前版本演示结果，待后续实测补充。

### 4.2 性能结果

暂无可提供的参考性能数据，待后续实测补充。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
