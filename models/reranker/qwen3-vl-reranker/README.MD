# Qwen3-VL-Reranker

本示例展示如何将 Qwen3-VL-Reranker 量化、导出和编译，部署到后摩芯片，完成文本、图片及图文文档的相关性排序。

[TOC]

## 1 模型说明

- 模型名称：Qwen3-VL-Reranker-2B
- 来源：https://www.modelscope.cn/models/Qwen/Qwen3-VL-Reranker-2B
- 许可：Apache License 2.0，具体以原始模型仓库的许可文件为准。

预训练模型在运行时下载，工程发布**不包含**该模型。本例只适用于xh2。

### 默认配置

默认值来自 `config.yaml`：`model_name=qwen3-vl-reranker`、`model_size=2b`、`context_length=32k`、`prefill_length=256`、`ndevice=1`、`ncore=2`。

模型包含 Prefill 打分图和 `visual_m96/m196/m384/m704/m1536` 视觉图，不使用 Decode。量化配置通过 `workflow_config` 从所安装 `xhmodel_merak` 对应的 `configs_merak` 目录加载。默认语言权重使用 AutoRound W4G64，具体视觉和打分头精度以 workflow 配置为准。

### 资源要求

- 后摩运行：2B 规格，CI 按单卡 24GB 配置。
- 量化 GPU 最低显存：暂无数据。
- 编译所需最低空闲 host 内存：暂无数据。

### 校准数据

默认 workflow 引用 `xh2modelzoo://data/calib_data/NeelNanda-pile-10k.jsonl`。数据的使用须遵守来源许可，模型示例不额外下载或分发该数据集。

## 2 快速开始

量化需要 CUDA GPU；HMM 编译在 Linux x86_64 主机运行，HMM 推理需要后摩设备。

### 2.1 环境准备

从仓库根目录加载环境，再进入模型目录：

```bash
source env.sh
cd models/reranker/qwen3-vl-reranker
python -m pip install -r requirements.txt
```

PTQ 需要环境中已安装 `xhmodel_merak`、`xhquant` 和对应 AutoRound 依赖。

### 2.2 获取模型

```bash
python get_model.py --type raw
```

以下命令假设原始模型位于 `./qwen3-vl-reranker-2b`，请按实际下载目录调整。已有对应发布包时，也可使用 `python get_model.py --type hmm` 获取预编译模型，具体可用版本由模型服务决定。

### 2.3 量化、导出和 Golden

执行 `ptq.py` 需要使用具备 CUDA GPU 环境的开发容器。宿主机需安装支持容器内 CUDA 12.8 的 NVIDIA 驱动，并配置 NVIDIA Container Toolkit；仅在宿主机执行 `source env.sh` 不能替代容器内的 GPU 映射和环境初始化。

在宿主机的仓库根目录启动容器，将 GPU 和仓库目录映射进去：

```bash
docker run -it --gpus all --pid=host \
  --shm-size 64g \
  -v "$PWD:/hmdd/postmo-modelzoo" \
  -w /hmdd/postmo-modelzoo \
  harbor.houmo.ai/toolchain/dev:Dadao-xh2-1.6.0-ubuntu2404-x86.64.latest \
  /bin/bash
```

容器需包含项目匹配的 `xhmodel_merak`、`xhquant`、AutoRound 和 CUDA 12.8 运行环境；容器内可用 `nvidia-smi` 检查 GPU 映射。

进入已映射 CUDA GPU 的开发容器后，先在容器内切换到仓库根目录，加载环境，再进入模型目录。以下假设仓库挂载在 `/hmdd/postmo-modelzoo`，请按实际挂载路径调整；原始模型需已按第 2.2 节下载。

一次执行量化、导出全部 HMONNX 图并保存 Golden：

```bash
cd /hmdd/postmo-modelzoo
source env.sh
cd models/reranker/qwen3-vl-reranker
python -m pip install -r requirements.txt

python ptq.py \
  --model_dir ./qwen3-vl-reranker-2b \
  --work_dir ./work_dirs \
  --output_dir ./output/xh2/hmquant \
  --device cuda:0 \
  --dump-golden
```

量化 checkpoint 默认位于 `work_dirs/qwen3_vl_reranker_quant/checkpoint`。复用 checkpoint，仅导出并生成 Golden：

```bash
python ptq.py \
  --model_dir ./work_dirs/qwen3_vl_reranker_quant/checkpoint \
  --export-from-quanted-model \
  --output_dir ./output/xh2/hmquant \
  --device cuda:0 --dump-golden
```

已有 HMONNX，仅生成 Golden：

```bash
python ptq.py --golden-only --output_dir ./output/xh2/hmquant --device cuda:0
```

`--input-json` 可指定包含 `query`、`documents` 和可选 `instruction` 的 Golden 输入。默认使用“存算一体有什么优势？”和两条中文候选文档，由标准 reranker 模板拼接系统提示词和任务指令。导出完成后自动展开长名称目录，`prefill`、`visual_m*`、`hf_config`、`quant_embedding.pt` 和 `golden_meta_info.json` 直接位于 `output/xh2/hmquant`。已有非空导出目录不会自动覆盖。

### 2.4 编译

```bash
python build.py \
  --model_name qwen3-vl-reranker --model_size 2b \
  --model_dir ./output/xh2/hmquant \
  --output_dir ./output/xh2 \
  --ndevice 1 --stage build
```

输出 `qwen3-vl-reranker-2b_prefill.hmm` 和 `qwen3-vl-reranker-2b_visual_m{96,196,384,704,1536}.hmm`。多个视觉档位通过公共子图配置编译。已有匹配 Golden 时可执行 `--stage test`；`--stage all` 依次编译和对比。

### 2.5 演示

```bash
# 纯文本和图文两组样例
python demo.py --test-case all

# 分别运行
python demo.py --test-case text
python demo.py --test-case multimodal --image ../../../data/pic/beach.jpeg

# 输出原始打分，而不执行 sigmoid
python demo.py --test-case text --sigmoid false
```

默认使用仓库根目录的 `data/pic/beach.jpeg`，可通过 `HOUMO_PIC_PATH` 覆盖图片目录。`--image` 支持本地路径或图片 URL，`--instruction` 可覆盖任务指令。默认输出 sigmoid 分数，范围为 0～1；排序按分数降序显示文档内容及图片路径。该分数用于相关性排序，不代表经过概率校准。

TTFT 统计每组请求开始到第一个文档分数可用的时间，包含预处理、视觉推理、Prefill 和后处理，不包含模型加载。E2E 统计该组全部文档处理时间。

## 3 一键评估

在当前模型目录使用 `test.sh`，默认执行 `demo`（下载预编译模型并运行文本和图文样例）：

```bash
bash test.sh
bash test.sh -s quant
bash test.sh -s build
bash test.sh -s all
bash test.sh -s quant,build
bash test.sh -s demo --skip_download
```

`quant` 下载原始模型并完成量化、导出，不默认生成 Golden；`build` 使用已有的 `output/xh2/hmquant` 编译；`all` 依次执行量化、编译、推理，不下载预编译模型。`--skip_download` 仅跳过模型下载，其他选定步骤仍执行。输出非空时 PTQ 不会自动覆盖，请先保存或移走已有导出目录。Golden 的生成和对比使用第 2 节的 Python 命令。

支持 `-name qwen3-vl-reranker -size 2b`，当前仅支持单设备。脚本复用 `models/test_common.sh` 的环境和依赖检查；量化前需准备 CUDA 及 PTQ 依赖。

从仓库根目录也可通过统一测试框架运行：

```bash
pytest -s -v tests/models_tests -m qwen3_vl_reranker
```

CI 覆盖下载、量化、编译和文本/图文 Demo，不自动生成 Golden。运行本地量化及编译测试需设置 `USE_RELEASED_MODELS=OFF`；默认 release 模式会跳过相应开发流程。

## 4 参考结果

### 4.1 演示结果

纯文本样例中，“存算一体减少数据搬运，降低功耗并提高计算效率。”排在“今天的天气很好。”之前。图文样例输出每条文档内容、图片路径和对应分数；分数会随量化配置及输入图片变化，不应与原始模型示例数值直接等同。

## 5 免责声明

本示例引用的第三方软件、模型和数据由其提供方维护，使用须遵守各自的许可和使用条款。第三方名称、商标和链接不构成背书、担保或推荐。用户应自行评估使用模型、数据及推理结果的适用性与风险。
