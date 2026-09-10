# Qwen3.8 Pipeline

本示例展示 Qwen3.8-27B 在后摩 xh2 设备上的两级流水并行编译和推理流程。

[TOC]

## 1 模型说明

本例使用的模型来源于 ModelScope：

- 模型名称: Qwen3.8-27B
- 来源: [Qwen/Qwen3.8-27B](https://www.modelscope.cn/models/Qwen/Qwen3.8-27B)
- 许可: Apache License 2.0 ([LICENSE](https://www.apache.org/licenses/LICENSE-2.0))

预训练模型在运行时下载，工程发布**不包含**该模型。

本例只适用于 xh2。

### 默认配置

当前目录使用 `config.yaml` 作为默认值的单一真值来源。当前默认配置为：

- `model_name=qwen3.8-pipeline`
- `model_size=27b`
- `quant_type=w4a8`
- `context_length=128k`
- `prefill_length=256`
- `batch=1`
- 单个 HMM 分片的 `ndevice=1`
- 流水级数量为 2

### 资源要求

**后摩设备运行要求：**

- Qwen3.8-27B Pipeline 需要 2 张 xh2 设备，每张设备显存不低于 24GB。
- 每个流水级独占一张设备，并分别加载对应的 prefill 和 decode HMM 分片。

**量化硬件要求：**

- 本目录不提供独立的量化脚本。
- 如需自行量化和导出 HMONNX，请参考上级目录 [Qwen3.5 README](../README.MD) 中 Qwen3.8-27B 的量化说明及 `../ptq.py`。

**编译时 host 内存要求：**

- 暂无可提供的明确数据。

## 2 快速开始

### 2.1 环境准备

进入 Dadao xh2 环境，加载仓库环境变量并进入当前目录：

```bash
source env.sh
cd models/llm/qwen3.5/qwen_pipeline
```

手动运行 Python 脚本时，可以安装当前目录依赖：

```bash
pip3 install -r requirements.txt
```

通过 `test.sh` 运行时，脚本会自动创建或复用当前目录下的 `qwen_pipeline_venv`，并安装 `requirements.txt`。脚本结束后会退出该虚拟环境，但默认保留目录以便后续复用。

### 2.2 获取预编译模型

当前 `get_model.py` **仅支持下载预编译 HMM 模型**：

```bash
python3 get_model.py --type hmm
```

默认从 JFrog 下载模型。也可以从 ModelScope 下载：

```bash
python3 get_model.py --type hmm --source_type modelscope
```

可以使用 `--download_dir` 指定下载目录，使用 `--extract_dir` 指定解压目录：

```bash
python3 get_model.py \
  --type hmm \
  --download_dir ./downloads \
  --extract_dir ./output/xh2
```

下载内容包括两级流水所需的 prefill/decode HMM、visual HMM、embedding 和 tokenizer 配置。`get_model.py` 不支持 `--type raw`。

### 2.3 量化

本目录不提供 `ptq.py`，量化流程复用上级 Qwen3.5 示例。

如需从 Qwen3.8-27B 原始权重自行量化并导出 HMONNX，请参考：

- [Qwen3.5 / Qwen3.6 / Qwen3.8 量化说明](../README.MD#23-量化)
- `models/llm/qwen3.5/ptq.py`
- `models/llm/qwen3.5/config.yaml` 中的 `qwen3.8/27b` 配置

量化导出完成后，将 HMONNX 目录作为 `build.py --model_dir` 的输入。目录应包含：

```text
hmquant/
|-- prefill/
|   `-- *.onnx
|-- decode/
|   `-- *.onnx
|-- visual_m96/
|   `-- *.onnx
|-- visual_m196/
|   `-- *.onnx
|-- visual_m384/
|   `-- *.onnx
|-- visual_m704/
|   `-- *.onnx
|-- visual_m1536/
|   `-- *.onnx
`-- quant_embedding.pt
```

### 2.4 编译

执行以下命令完成模型切分和编译：

```bash
python3 build.py
```

默认行为如下：

- prefill ONNX 拆分为 2 个流水分片，然后分别编译。
- decode ONNX 拆分为 2 个流水分片，然后分别编译。
- visual ONNX 不做拆分，每个 image token gear 直接编译为完整 HMM。
- 已存在的 HMM 默认跳过；使用 `--overwrite` 强制重新切分和编译。

默认输出文件包括：

- `output/xh2/qwen3.8-pipeline-27b_prefill_part0.hmm`
- `output/xh2/qwen3.8-pipeline-27b_prefill_part1.hmm`
- `output/xh2/qwen3.8-pipeline-27b_decode_part0.hmm`
- `output/xh2/qwen3.8-pipeline-27b_decode_part1.hmm`
- `output/xh2/qwen3.8-pipeline-27b_visual_m96.hmm`
- `output/xh2/qwen3.8-pipeline-27b_visual_m196.hmm`
- `output/xh2/qwen3.8-pipeline-27b_visual_m384.hmm`
- `output/xh2/qwen3.8-pipeline-27b_visual_m704.hmm`
- `output/xh2/qwen3.8-pipeline-27b_visual_m1536.hmm`

常用编译命令：

```bash
# 指定量化模型和输出目录
python3 build.py \
  --model_dir /path/to/hmquant \
  --output_dir ./output/xh2

# 只编译 visual，visual 不会被拆分
python3 build.py --build_type visual

# 使用已有的 prefill/decode split ONNX，跳过重新切分
python3 build.py --skip_split

# 强制重新切分并编译
python3 build.py --overwrite
```

### 2.5 演示

当前 `demo.py` 是基于模型目录内 PostMo Engine 实现的图文生成示例。默认问题和图片输入与上级 Qwen3.5 示例保持一致，运行时会启动两个持久化子进程，每个子进程独占一张设备和一个流水级。

```bash
python3 demo.py --ndevice 2
```

默认读取：

- `output/xh2/qwen3.8-pipeline-27b_prefill_part0.hmm`
- `output/xh2/qwen3.8-pipeline-27b_prefill_part1.hmm`
- `output/xh2/qwen3.8-pipeline-27b_decode_part0.hmm`
- `output/xh2/qwen3.8-pipeline-27b_decode_part1.hmm`
- `output/xh2/hmquant/quant_embedding.pt`
- `Qwen3.8-27B/` tokenizer 目录

指定问题：

```bash
python3 demo.py \
  --ndevice 2 \
  --question "请介绍一下存算一体技术的优势"
```

默认不设置人工生成 token 数上限，生成在遇到 EOS 或达到模型 context capacity 时停止。如需限制生成长度，可以显式传入：

```bash
python3 demo.py --ndevice 2 --max-new-tokens 128
```

当前 demo 支持默认图片输入和文本问题，会自动选择对应 image token gear 的 visual HMM，并将视觉特征融合到语言模型 prefill 流程中。图文输入默认按官方 ModelScope / Hugging Face 约定构造：**图片在前，文本在后**。官方 chat template 按 `content` 列表顺序展开，Qwen3.5 / Qwen3.6 / Qwen3.8 的 VL 示例均为图像或视频项在前、文本项在后。

## 3 一键评估

当前目录提供独立的 `test.sh`，默认执行双设备 demo，并在 demo 前下载预编译 HMM。当前脚本不提供量化步骤；量化请参考上级 Qwen3.5 示例。

```bash
# 默认执行 demo，会先下载预编译 HMM
bash test.sh

# 使用当前目录已有模型，跳过下载
bash test.sh --skip_download

# 下载预编译 HMM 并执行 demo
bash test.sh --step all

# 只执行编译。需要当前目录已有 HMONNX 量化输出
bash test.sh --step build
```

步骤语义如下：

- `demo`：下载预编译 HMM 后执行 demo；指定 `--skip_download` 时跳过下载。
- `all`：与默认流程一致，执行 `get_model + demo`，不会执行 build。
- `build`：仅可作为单独步骤调用，执行 ONNX split 和 HMM 编译，不能与其他步骤组合。

脚本固定使用 `qwen3.8-pipeline-27b` 和 2 张推理设备，不支持 `quant`、`--mtp`、`--lora` 或多 batch。

## 4 参考结果

### 4.1 演示结果

```text
Q: 请介绍一下存算一体技术的优势
A: **存算一体（Processing-in-Memory, PIM / Compute-in-Memory, CIM）** 是一种旨在打破传统冯·诺依曼架构中“存储”与“计算”物理分离限制的新型计算架构。
```

### 4.2 性能结果

本次实测使用默认图片和问题，并执行 `python3 demo.py --max-new-tokens 128`。实测结果如下：

```text
Input Tokens: 1529
Output Tokens: 128
Prefill Speed: 914.81 tokens/s
Decode Speed: 5.90 tokens/s
TTFT: 8760.922 ms
E2E Latency: 30311.767 ms
E2E TPS: 4.22 tokens/s
TPOT: 169.538 ms/token
```

本结果用于当前 Qwen3.8-27B Pipeline 的性能基线参考。实际 CI 性能门禁使用 `Prefill Speed`、`Decode Speed` 和 `E2E TPS` 三项指标。

#### 流水并行统计口径

`demo.py` 的 Performance Summary 按流水并行的实际 wall time 统计，而不是将两张设备的执行时间简单相加。

prefill 会按 `prefill_length=256` 将输入拆成多个 micro-batch。两个流水级的调度方式如下：

```text
stage0(chunk0)
stage0(chunk1) || stage1(chunk0)
stage0(chunk2) || stage1(chunk1)
...
                  stage1(last_chunk)
```

标准 `Performance Summary` 中的各项含义为：

- `prefill`：从第一个 stage0 prefill 请求开始，到最后一个 stage1 prefill 输出返回的完整 wall time，包含队列通信、`set_input`、NPU `run` 和 `get_output`。
- `vision`：从视觉请求提交到 visual HMM 输出返回的完整 wall time。
- `decode`：每个 token 完整经过 stage0 和 stage1 的 wall time。

标准 Summary 后的 `Pipeline Backend Details` 来自两个 worker 各自的 `TcimBackend` 性能快照，分别展示：

- `stage0 prefill/decode set_input/run/get_output`
- `stage1 prefill/decode set_input/run/get_output`
- `stage0 vision set_input/run/get_output`

这些明细由 Backend 公共 API 按标准 Runtime 边界采集，不包含 Module 手工计时。stage0 与 stage1 的累计 `run` 时间可能在时间线上重叠，因此不能相加后作为流水总耗时。例如：

```text
stage0 prefill.run = 1325 ms
stage1 prefill.run = 1392 ms
prefill wall time  = 1651 ms
```

错误计算方式：

```text
1325 + 1392 = 2717 ms
```

正确计算方式是使用标准 Summary 中的 prefill wall time：

```text
Prefill Speed = Input Tokens / prefill wall time
```

例如输入为 1529 tokens、`prefill.run` 为 1651 ms 时：

```text
Prefill Speed = 1529 / 1.651 = 926 tokens/s
```

decode 阶段与 prefill 不同。每个新 token 依赖前一个 token 的完整 stage0 和 stage1 结果，因此单请求、batch 1 下不能像 prefill micro-batch 一样跨 token 重叠。性能表中的 `decode` 表示每个 token 完整经过两个流水级后的 wall time，`TPOT` 根据该时间和实际 decode token 数计算。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
