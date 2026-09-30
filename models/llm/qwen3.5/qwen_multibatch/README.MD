# Qwen3.5 Multi-Batch

本示例展示如何将 Qwen3.5-9B 编译并部署到后摩 xh2 设备，执行多模态连续批处理推理。

[TOC]

## 1 模型说明

本例使用的模型实现来源于 ModelScope 的预训练模型：

- 模型名称: Qwen3.5-9B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.5-9B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

预训练模型在运行时下载，工程发布**不包含**该模型。

本例只适用于xh2。

当前目录使用 `config.yaml` 管理 `get_model.py` 和 `build.py` 的模型默认值。`qwen3.5` / `9b` 节点通过 `workflow_config` 指定 `configs_merak` 中的量化导出配置。当前默认模型为：

- `model_name=qwen3.5`
- `model_size=9b`
- `context_length=256k`
- `prefill_length=256`
- `ndevice=1`
- `ncore=2`
- `quant_type=w4a8`
- 编译图 `batch=4`

当前示例仅支持以下模型组合：

- `qwen3.5`: `9b`

标准流程编译产物命名统一为：

- `${model_name}-${model_size}_prefill.hmm`
- `${model_name}-${model_size}_decode.hmm`
- `${model_name}-${model_size}_visual_m1536.hmm`
- `${model_name}-${model_size}_visual_m704.hmm`
- `${model_name}-${model_size}_visual_m384.hmm`
- `${model_name}-${model_size}_visual_m196.hmm`
- `${model_name}-${model_size}_visual_m96.hmm`

本示例使用连续批处理方式运行：编译图的 `batch=4` 表示 HMM 中包含四个独立的 decode 槽位；Demo 的 `--request 8` 表示总请求数，这些请求由最多四个活跃槽位连续调度。`--request` 不改变编译图的 batch 大小。

### 用于校准的数据集

本项目引用 wikitext 数据集仅用于**研究和评估目的**。

- 数据集许可: CC BY-NC 4.0
- 来源: https://www.modelscope.cn/datasets/modelscope/wikitext

⚠️ 重要提示:

- 本数据集**不作为本仓库的一部分进行分发**。
- 本数据集**不受本项目 Apache License 2.0 许可的约束**。
- 任何对数据集的使用都必须遵守其原始许可 (CC BY-NC 4.0)，包括**非商业用途限制**。
- 用户有责任确保在使用本数据集时遵守相关规定。

## 2 快速开始

当前模型提供 Python 编译和推理脚本。芯片模型只能在 Linux 环境下编译和运行。

### 2.1 环境准备

进入 Dadao xh2 环境，加载仓库环境变量并进入当前目录：

```bash
source env.sh
cd models/llm/qwen3.5/qwen_multibatch
```

手动运行 Python 脚本时，安装当前目录依赖：

```bash
pip3 install -r requirements.txt
```

通过 `test.sh` 运行时，脚本会自动创建或复用 `qwen_multibatch_venv`。

### 2.2 获取模型和数据

当前 `get_model.py` 支持下载预编译 HMM：

```bash
python3 get_model.py \
  --type hmm \
  --model_name qwen3.5 \
  --model_size 9b \
  --context_length 256k \
  --batch 4 \
  --ndevice 1 \
  --quant_type w4a8
```

默认从 JFrog 下载，也可以通过 `--source_type modelscope` 从 ModelScope 下载。使用 `--download_dir` 指定下载目录，使用 `--extract_dir` 指定解压目录。

### 2.3 量化

当前目录不提供 `ptq.py`。如需生成用于 multi-batch 编译的 HMONNX，请复用上级目录的量化流程，并确保导出的 decode 图规格与 `batch=4` 匹配。

量化需要使用 GPU，并在宿主机安装与 CUDA 12.8 兼容的 CUDA 和驱动。启动 Docker 时需要将 GPU 映射到容器内：

```bash
docker run -it --gpus all --pid=host -w /hmdd -v $PWD:/hmdd --shm-size 64g harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
```

进入容器后，在仓库根目录加载环境变量，再进入上级 Qwen3.5 目录下载原始模型并执行量化：

```bash
source env.sh
cd models/llm/qwen3.5
python3 get_model.py --type raw --model_name qwen3.5 --model_size 9b
python3 ptq.py --model_name qwen3.5 --model_size 9b
```

量化参数和输出目录说明请参考 [Qwen3.5 README](../README.MD)。

### 2.4 编译

使用量化模型编译 batch 4 HMM：

```bash
python3 build.py \
  --model_dir /path/to/hmquant \
  --output_dir ./output/xh2 \
  --model_name qwen3.5 \
  --model_size 9b \
  --context_length 262144 \
  --prefill_length 256 \
  --batch 4 \
  --ndevice 1
```

主要输出包括：

- `output/xh2/qwen3.5-9b_prefill.hmm`
- `output/xh2/qwen3.5-9b_decode.hmm`
- `output/xh2/qwen3.5-9b_visual_m96.hmm`
- `output/xh2/qwen3.5-9b_visual_m196.hmm`
- `output/xh2/qwen3.5-9b_visual_m384.hmm`
- `output/xh2/qwen3.5-9b_visual_m704.hmm`
- `output/xh2/qwen3.5-9b_visual_m1536.hmm`

### 2.5 演示

当前 `demo.py` 使用模型目录本地的 `qwen_multibatch.py`，入口类为
`HmQwen35MultiBatchEngine`，MultiBatch 的 Engine、Process、Module、Types 和 signature
集中在该模块中。

Demo 默认从 `output/xh2` 加载 prefill、decode、visual HMM，以及 `hmquant/hf_config` 和 `hmquant/quant_embedding.pt`。默认提交 8 个请求，最多使用四个活跃 decode 槽位，每个请求最多生成 1024 个 token：

```bash
python3 demo.py --request 8 --ndevice 1
```

可以使用 `--model-dir` 指定完整模型目录，或分别使用 `--prefill-path`、`--decode-path`、`--tokenizer-dir`、`--embedding-path` 和可重复的 `--vision-path` 指定资源。图文请求默认按官方 ModelScope / Hugging Face 约定构造：**图片在前，文本在后**。官方 chat template 按 `content` 列表顺序展开，Qwen3.5 / Qwen3.6 / Qwen3.8 的 VL 示例均为图像或视频项在前、文本项在后。

## 3 一键评估

`test.sh` 默认下载 batch 4 预编译模型并运行 8 请求 Demo：

```bash
bash test.sh
```

复用当前目录已有模型并跳过下载：

```bash
bash test.sh --step demo --skip_download
```

仅执行编译时，需要提前准备量化模型：

```bash
bash test.sh --step build
```

已提前准备量化 HMONNX 时，可以依次执行编译和 Demo：

```bash
bash test.sh --step all --batch 4 --request 8
```

当前脚本不提供量化流程，因此不支持 `--step quant`，也不支持 MTP、LoRA 或多设备模式。

`test.sh` 在本模型流程中使用以下参数：

```text
Usage: test.sh [options]
  -s, --step              执行步骤，默认为 demo；支持 demo、build 或 all。
  -name, --model_name     模型名称，固定为 qwen3.5。
  -size, --model_size     模型规格，固定为 9b。
  -b, --batch             模型图支持的 batch 数，固定为 4。
  --request               Demo 请求总数，默认为 8；不改变编译图 batch。
  --ndevice               设备数量，固定为 1。
  --context_length        build 阶段使用的上下文长度。
  --prefill_length        build 阶段使用的 prefill 长度。
  --quant_type            下载预编译模型时使用的量化类型，默认读取 config.yaml。
  --skip_download         跳过预编译模型下载，要求本地已准备完整模型文件。
  -h, --help              显示帮助信息。
```

## 4 参考结果

### 4.1 演示结果

默认示例会连续调度图文与纯文本请求，并在所有请求结束后依次输出问题和回答。已有实测日志中的部分输出如下：

```text
=== Final Answers ===

Question 0: 描述这些图片
Answer 0:
这张图片展现了一个温馨、宁静的海滩日落场景，充满人与宠物之间的亲密互动。

Question 2: 1+1=？
Answer 2:
1 + 1 = **2**
```

### 4.2 性能结果

现有实测日志使用 8 个请求、batch 4 编译图和单张 xh2 设备，性能结果如下：

```text
Input Tokens: 3251
Output Tokens: 3547
Prefill Speed: 1165.65 tokens/s
Decode Speed: 53.33 tokens/s
TTFT (Time To First Token): 9454.409 ms
E2E Latency (End-to-End): 87798.823 ms
E2E TPS (Throughput): 40.40 tokens/s
TPOT (Time Per Output Token): 18.752 ms/token
```

实际性能会受到输入长度、输出长度、软件版本及设备状态影响。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型相关的背书、担保或推荐行为。您进一步了解并同意，使用第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用第三方软件、数据或者模型可能导致的所有风险将由您自行承担。
