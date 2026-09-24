# WeMM-Embedding

本示例展示如何将 WeMM-Embedding 多模态向量模型量化、编译并部署到后摩芯片设备上。模型可以把文本、图片、视频以及图文视频组合编码为归一化 embedding，并通过余弦相似度完成 query 和 document 的检索匹配。

[TOC]

## 1 模型说明

本例支持以下 ModelScope 预训练模型：

- 模型名称: WeMM-Embedding-2B
- 来源: [tencent-community/WeMM-Embedding-2B](https://www.modelscope.cn/models/tencent-community/WeMM-Embedding-2B)
- 许可: [Apache License 2.0](https://huggingface.co/tencent/WeMM-Embedding-2B/blob/main/LICENSE)

- 模型名称: WeMM-Embedding-4B
- 来源: [tencent-community/WeMM-Embedding-4B](https://www.modelscope.cn/models/tencent-community/WeMM-Embedding-4B)
- 许可: [Apache License 2.0](https://huggingface.co/tencent/WeMM-Embedding-4B/blob/main/LICENSE)

- 模型名称: WeMM-Embedding-9B
- 来源: [tencent-community/WeMM-Embedding-9B](https://www.modelscope.cn/models/tencent-community/WeMM-Embedding-9B)
- 许可: [Apache License 2.0](https://huggingface.co/tencent/WeMM-Embedding-9B/blob/main/LICENSE)

预训练模型在运行时下载，工程发布**不包含**上述模型。

本例只适用于xh2。

### 默认配置

当前目录使用 `config.yaml` 作为默认值单一真值来源。当前默认配置为：

- `model_name=wemm-embedding`
- `model_size=9b`
- `quant_type=w4a8`
- `ncore=2`
- `ndevice=1`
- `batch=1`
- `prefill_length=256`
- `context_length=256k`

`config.yaml` 同时提供 `2b`、`4b` 和 `9b` 三种模型规格。

量化模型由以下组件组成：

- `prefill`: 对融合后的文本和视觉 token 分块编码，并输出 embedding 所需的最终 hidden state。
- `visual_m*`: 一组支持不同视觉 token 容量的 visual gear 模型。运行时选择能够容纳当前图片或视频帧的最小 gear。
- `quant_embedding.pt`: 在 host 侧执行的 token embedding 权重。
- `hf_config`: tokenizer、processor 和模型配置。

### 资源要求

**后摩设备运行要求：**

- `2b`: 单卡12GB可运行
- `4b`: 单卡12GB可运行
- `9b`: 单卡12GB可运行

**量化硬件要求：**

- `2b`: 需要 GPU，显存最小 12 GB；
- `4b`: 需要 GPU，显存最小 16 GB；
- `9b`: 需要 GPU，显存最小 20 GB；

**编译时 host 内存要求：**

- `2b`: 需要空闲 host 内存最小 35 GB；
- `4b`: 需要空闲 host 内存最小 40 GB；
- `9b`: 需要空闲 host 内存最小 50 GB；

## 2 快速开始

WeMM-Embedding 目前提供 Python 脚本完成模型下载、量化、编译和推理。芯片模型只能在 Linux 环境下量化和编译。

以下命令均在 iModelzoo 仓库根目录执行 `source env.sh` 后，进入当前模型目录运行：

```bash
source env.sh
cd models/embedding/wemm-embedding
```

### 2.1 环境准备

使用 `test.sh` 时，脚本会在首次运行时自动创建 `wemm_embedding_venv`，并根据 `requirements.txt` 安装依赖。用户不需要提前创建或激活该 venv，直接执行第 3 章中的 `test.sh` 命令即可。

如果不使用 `test.sh`，而是手动执行 `get_model.py`、`ptq.py`、`build.py` 或 `demo.py`，需要先在当前 Python 环境中安装依赖：

```bash
pip3 install -r requirements.txt
```

也可以自行创建其他名称的 venv，再安装上述依赖。

### 2.2 获取模型和数据

通过 `get_model.py` 下载原始模型或预编译芯片模型。未指定 `--model_size` 时使用 `config.yaml` 中的默认规格 `9b`。

如果需要自行量化，下载原始模型：

```bash
python3 get_model.py --type raw --model_size 9b
```

原始模型默认下载到当前目录下的 `WeMM-Embedding-9B`。

如果只运行芯片演示，下载预编译模型：

```bash
python3 get_model.py --type hmm --model_size 9b
```

也可以通过 `--model_size 2b` 或 `--model_size 4b` 选择其他规格。

### 2.3 量化

量化需要使用 GPU，并在宿主机安装与 CUDA 12.8 兼容的 CUDA 和驱动。启动 Docker 时需要将 GPU 映射到容器内，并指定可用的 GPU ID。参考命令：

```bash
docker run -it --gpus all --pid=host -w /hmdd -v $PWD:/hmdd --shm-size 64g harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
```

进入 Docker 后配置环境变量，进入模型目录并执行量化。下面以 `9b` 和 `256k` 上下文为例：

```bash
source env.sh
cd models/embedding/wemm-embedding
python3 ptq.py --model_size 9b --context_length 262144
```

量化和 HMONNX 导出完成后，产物默认存放在 `output/${HOUMO_TARGET}/hmquant_9b`：

```text
output/xh2/hmquant_9b/
|-- hf_config/
|-- prefill/
|-- visual_m96/
|-- visual_m196/
|-- visual_m384/
|-- visual_m704/
|-- visual_m1536/
|-- quant_embedding.pt
`-- ...
```

visual gear 目录由量化配置动态生成，实际数量和名称以当前量化产物为准。

如果已经存在量化 checkpoint，可以通过 `--skip_quant` 和 `--quant_model_dir` 跳过重复量化：

```bash
python3 ptq.py \
  --model_size 9b \
  --context_length 262144 \
  --skip_quant \
  --quant_model_dir work_dirs/9b
```

### 2.4 编译

将量化导出的 HMONNX 模型编译为在后摩芯片上运行的 HMM 模型：

```bash
python3 build.py \
  --model_size 9b
```

`build.py` 会根据 `config.yaml` 中确定的模型规格，默认读取
`output/<target>/hmquant_<model_size>`；也可以通过 `--model_dir` 覆盖该路径。

当前 `9b` 量化配置对应的默认输出为：

- `output/xh2/wemm-embedding-9b_prefill.hmm`
- `output/xh2/wemm-embedding-9b_visual_m96.hmm`
- `output/xh2/wemm-embedding-9b_visual_m196.hmm`
- `output/xh2/wemm-embedding-9b_visual_m384.hmm`
- `output/xh2/wemm-embedding-9b_visual_m704.hmm`
- `output/xh2/wemm-embedding-9b_visual_m1536.hmm`

`build.py` 会遍历量化目录下所有 `visual_*` 目录，因此 visual 输出文件以实际发现的 gear 为准。可以使用 `--component prefill` 或 `--component visual` 只编译指定组件。

### 2.5 演示

#### 芯片推理

`demo.py` 默认从 `config.yaml` 获取模型名称、规格和设备数，并读取：

- `output/${HOUMO_TARGET}/wemm-embedding-<size>_prefill.hmm`
- `output/${HOUMO_TARGET}/wemm-embedding-<size>_visual_m*.hmm`
- `output/${HOUMO_TARGET}/hmquant_<size>/quant_embedding.pt`
- `output/${HOUMO_TARGET}/hmquant_<size>/hf_config`

如果不存在 `hmquant_<size>`，host 资源会兼容读取 `output/${HOUMO_TARGET}/hmquant`。

直接运行默认检索演示：

```bash
python3 demo.py --model_size 9b
```

默认输入包括 5 条文本 query，以及以下 document 输入：

- 一条内置文本描述。
- `${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg`。
- `${HOUMO_EXAMPLES_PATH}/data/video/beach.mp4`。

因此默认会生成 `text`、`image`、`video`、`text+image`、`text+video` 和 `text+image+video` 六种 document。`HOUMO_EXAMPLES_PATH` 通常由仓库根目录下的 `env.sh` 设置；如果没有设置，demo 会根据自身位置回退到当前 iModelzoo 根目录。

也可以显式替换 document 输入：

```bash
python3 demo.py \
  --model_size 2b \
  --document_image "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg" \
  --document_video "${HOUMO_EXAMPLES_PATH}/data/video/beach.mp4" \
  --output retrieval_results_hmm.json
```

如果只需要文本 document，可以将图片和视频参数显式置空：

```bash
python3 demo.py --model_size 2b --document_image --document_video
```

模型路径参数均指向具体模型或资源，不接收其父目录：

- `--prefill_path`：单个 prefill `.hmm` 模型路径；多设备模型使用 `.hmms`。
- `--visual_paths`：一个或多个 `visual_m*` `.hmm` 模型路径；多设备模型使用 `.hmms`。
- `--embedding_path`：`quant_embedding.pt` 路径。
- `--tokenizer_dir`：包含 tokenizer、processor 和 `config.json` 的 `hf_config` 目录。

未显式传入上述参数时，demo 会根据 `--model_name`、`--model_size` 和 `config.yaml` 自动拼接默认路径。默认部署到 device 0，可以通过 `--devices` 指定一个或多个 device ID。

主要参数如下：

| 参数 | 说明 |
| --- | --- |
| `--config` | 配置文件路径，默认为当前目录下的 `config.yaml`。 |
| `--model_name` | 模型名称；未指定时读取配置文件默认值。 |
| `--model_size` | 模型规格，可选 `2b`、`4b`、`9b`；未指定时读取配置文件默认值。 |
| `--devices` | 部署使用的一个或多个 device ID，默认为 `0`。 |
| `--query` / `--text` | 一条或多条文本 query。 |
| `--document_text` | 按 index 对齐的文本来源；可用 `""`、`null` 或 `none` 占位。 |
| `--document_image` / `--image` | 按 index 对齐的图片路径；可用 `""`、`null` 或 `none` 占位。 |
| `--document_video` / `--video` | 按 index 对齐的视频路径；可用 `""`、`null` 或 `none` 占位。 |
| `--video_nframes` | 显式指定视频采样帧数，必须是正偶数。 |
| `--top_k` | 每条 query 展示的最高分 document 数量，默认 `3`。 |
| `--output` | JSON 结果路径，默认 `hmm_retrieval_results.json`。传入空字符串可关闭 JSON 写入。 |

当同时提供 `--document_text`、`--document_image` 和 `--document_video` 时，demo 会生成以下 document 类型：

- `text`
- `image`
- `video`
- `text+image`
- `text+video`
- `text+image+video`

三个来源列表先按相同 index 组成输入组，再在每组内部生成上述 document 类型；不同 index 的素材不会交叉组合。所有非空列表的长度必须一致，完全省略的模态会为每组自动补空。`""`、`null` 或 `none` 表示当前组不包含该模态，同一组不能全部为空。多组输入的表格标签只显示来源序号，例如 `Doc 2 [image 1]`。图片和视频路径会在表格前面的 `Document inputs` 中单独打印，每个 document 的真实输入会以 `text`、`image`、`video` 三个字段记录到输出 JSON，缺失模态记录为 `null`。

例如下面两组输入不会产生 `text 0+image 1` 之类的跨组组合：

```bash
python3 demo.py \
  --document_text "A dog on the beach." "" \
  --document_image "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg" "/path/to/image1.jpg" \
  --document_video "${HOUMO_EXAMPLES_PATH}/data/video/beach.mp4" ""
```

第 0 组生成六种 document，第 1 组只生成独立的 image document。

视频默认遵循 `qwen-vl-utils` 的采样策略。如果自动采样后的输入超过 prefill 模型的 context，demo 会计算模型能够容纳的最大偶数帧数，并重新执行视频预处理。可以通过 `--video_nframes` 指定正偶数帧数；显式指定后不再自动裁剪，输入仍然超限时会直接报错。

同一进程中，相同媒体路径、文件状态、resize 参数和视觉 grid 对应的 visual embedding 会被缓存。组合 document 再次使用相同媒体时仍会重新执行 processor 和 prefill，但不会重复执行 visual HMM。缓存命中数、未命中数、条目数和命中率由 demo 单独打印，并写入输出 JSON 的 `visual_cache` 字段。

#### HMONNX 验证

`demo_hmonnx.py` 使用 xhquant API 验证量化导出的 HMONNX。下面以 `2b` 为例：

```bash
python3 demo_hmonnx.py \
  --prefill_path output/xh2/hmquant_2b/prefill/*_prefill_with_act.onnx \
  --visual_paths output/xh2/hmquant_2b/visual_m*/*_visual_m*_with_act.onnx \
  --embedding_path output/xh2/hmquant_2b/quant_embedding.pt \
  --tokenizer_dir output/xh2/hmquant_2b/hf_config \
  --image ../../../data/pic/beach.jpeg \
  --video ../../../data/video/beach.mp4
```

该入口还支持通过 `--print_tensors`、`--save_tensors` 和 `--export_golden` 调试指定的 `prefill` 或 `visual` 组件。

## 3 一键评估

以上步骤可以通过 `test.sh` 执行。默认执行 demo，并先下载预编译模型：

```bash
# 默认下载并运行 9B 芯片模型
bash test.sh

# 完整流程：下载原始模型、量化、编译和演示
bash test.sh -s all
```

`test.sh` 当前实际使用以下参数：

```text
Usage: test.sh [options]
  -s, --step              执行步骤，默认 demo；可选 demo、build、quant、all。
                          支持逗号分隔或重复传入，例如 -s quant,build。
  -name, --model_name     模型名称，默认 wemm-embedding。
  -size, --model_size     模型规格，默认 9b；可选 2b、4b、9b。
  --skip_download         跳过模型下载，使用当前目录已有产物。
  -h, --help              显示帮助信息。
```

常用示例：

```bash
# 下载原始 2B 模型并执行量化
bash test.sh -s quant -size 2b

# 使用已有量化产物编译 2B 模型
bash test.sh -s build -size 2b

# 下载预编译 2B 模型并运行 demo
bash test.sh -s demo -size 2b

# 跳过下载，运行当前已有的 9B 芯片模型
bash test.sh -s demo -size 9b --skip_download

# 组合执行量化和编译
bash test.sh -s quant,build -size 4b
```

## 4 参考结果

以下内容为 2B、4B 和 9B 模型的芯片实测日志。每个模型均完整展示 demo 检索输出和 demo 各阶段的性能统计数据。

### 4.1 Wemm-Embedding 2B

#### Demo 执行日志

```bash
Queries:
  Q0 [text]: A woman playing with her dog on a beach at sunset.
  Q1 [text]: Pet owner training dog outdoors near water.
  Q2 [text]: Woman surfing on waves during a sunny day.
  Q3 [text]: City skyline view from a high-rise building at night.
  Q4 [text]: A woman high-fives her golden labrador before hugging it on the beach at sunset.

Document inputs:
  Text: A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust.
  Image: ../../../data/pic/beach.jpeg
  Video: ../../../data/video/beach.mp4

Similarity matrix:
======================================================================================
Document                            Q0          Q1          Q2          Q3          Q4
======================================================================================
Doc 0 [text]                    0.6961      0.4037      0.2922     -0.0003      0.7315
Doc 1 [image]                   0.6392      0.4086      0.3126      0.0540      0.6406
Doc 2 [video]                   0.5928      0.3760      0.2808      0.0358      0.6959
Doc 3 [text+image]              0.6372      0.3967      0.3124      0.0417      0.6836
Doc 4 [text+video]              0.5743      0.3960      0.2852      0.0538      0.6591
Doc 5 [text+image+video]        0.5844      0.3859      0.2871      0.0552      0.6609
======================================================================================

Top matches:
  Q0 [text]: A woman playing with her dog on a beach at sunset.
    1. score: 0.6961  Doc 0 [text]
    2. score: 0.6392  Doc 1 [image]
    3. score: 0.6372  Doc 3 [text+image]
  Q1 [text]: Pet owner training dog outdoors near water.
    1. score: 0.4086  Doc 1 [image]
    2. score: 0.4037  Doc 0 [text]
    3. score: 0.3967  Doc 3 [text+image]
  Q2 [text]: Woman surfing on waves during a sunny day.
    1. score: 0.3126  Doc 1 [image]
    2. score: 0.3124  Doc 3 [text+image]
    3. score: 0.2922  Doc 0 [text]
  Q3 [text]: City skyline view from a high-rise building at night.
    1. score: 0.0552  Doc 5 [text+image+video]
    2. score: 0.0540  Doc 1 [image]
    3. score: 0.0538  Doc 4 [text+video]
  Q4 [text]: A woman high-fives her golden labrador before hugging it on the beach at sunset.
    1. score: 0.7315  Doc 0 [text]
    2. score: 0.6959  Doc 2 [video]
    3. score: 0.6836  Doc 3 [text+image]
2026-09-22 12:27:07.361 | INFO     | __main__:main:1119 - JSON report: ./hmm_retrieval_results.json
2026-09-22 12:27:07.361 | INFO     | __main__:main:1126 - [Visual Cache] hits=4 misses=2 entries=2 hit_rate=66.67%
```

#### 性能数据

```bash
Performance Summary: embedding

Timing
Scope             Count  Total(ms)   Avg(ms)   Min(ms)   Max(ms)             Speed
----------------  -----  ---------  --------  --------  --------  ----------------
init                  -   2386.505         -         -         -                 -
  load_embedding      1    430.243   430.243   430.243   430.243                 -
  processor           1   1414.726  1414.726  1414.726  1414.726                 -
  runtime             1    541.536   541.536   541.536   541.536                 -
prefill               -   5513.981         -         -         -                 -
  set_input          94    185.816     1.977     0.945     7.236                 -
  infer              94   4780.801    50.860    48.737    54.297  4654.66 tokens/s
  get_output         94     45.028     0.479     0.320     0.811                 -
  load                1    372.371   372.371   372.371   372.371                 -
  postprocess        11      3.186     0.290     0.169     0.505                 -
  preprocess         11    126.780    11.525     0.391    47.461                 -
pipeline              -   1048.979         -         -         -                 -
  postprocess         1      0.691     0.691     0.691     0.691                 -
  preprocess         11   1048.288    95.299     4.192   319.941                 -
visual_m1536          -  18200.550         -         -         -                 -
  set_input           9    230.879    25.653    24.733    26.491                 -
  infer               9  16795.041  1866.116  1865.521  1866.931                 -
  get_output          9     23.607     2.623     1.987     3.311                 -
  load                1   1111.074  1111.074  1111.074  1111.074                 -
  postprocess         9      1.045     0.116     0.102     0.176                 -
  preprocess          9     38.904     4.323     1.724     8.542                 -
visual_m196           -    140.137         -         -         -                 -
  load                1    140.137   140.137   140.137   140.137                 -
visual_m384           -    239.043         -         -         -                 -
  load                1    239.043   239.043   239.043   239.043                 -
visual_m704           -   1292.184         -         -         -                 -
  load                1   1292.184  1292.184  1292.184  1292.184                 -
visual_m96            -    126.949         -         -         -                 -
  load                1    126.949   126.949   126.949   126.949                 -

Overall Performance Metrics
Input Tokens: 22253
E2E Latency (End-to-End): 23318.242 ms
```

### 4.2 Wemm-Embedding 4B

#### Demo 执行日志

```bash
Queries:
  Q0 [text]: A woman playing with her dog on a beach at sunset.
  Q1 [text]: Pet owner training dog outdoors near water.
  Q2 [text]: Woman surfing on waves during a sunny day.
  Q3 [text]: City skyline view from a high-rise building at night.
  Q4 [text]: A woman high-fives her golden labrador before hugging it on the beach at sunset.

Document inputs:
  Text: A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust.
  Image: ../../../data/pic/beach.jpeg
  Video: ../../../data/video/beach.mp4

Similarity matrix:
======================================================================================
Document                            Q0          Q1          Q2          Q3          Q4
======================================================================================
Doc 0 [text]                    0.7034      0.3445      0.3013      0.0007      0.7789
Doc 1 [image]                   0.5660      0.3731      0.2276     -0.0090      0.5805
Doc 2 [video]                   0.5136      0.3098      0.2344      0.0639      0.5795
Doc 3 [text+image]              0.5998      0.3136      0.2645     -0.0032      0.6711
Doc 4 [text+video]              0.5995      0.3304      0.2756      0.0391      0.7167
Doc 5 [text+image+video]        0.6045      0.3216      0.2686      0.0119      0.7189
======================================================================================

Top matches:
  Q0 [text]: A woman playing with her dog on a beach at sunset.
    1. score: 0.7034  Doc 0 [text]
    2. score: 0.6045  Doc 5 [text+image+video]
    3. score: 0.5998  Doc 3 [text+image]
  Q1 [text]: Pet owner training dog outdoors near water.
    1. score: 0.3731  Doc 1 [image]
    2. score: 0.3445  Doc 0 [text]
    3. score: 0.3304  Doc 4 [text+video]
  Q2 [text]: Woman surfing on waves during a sunny day.
    1. score: 0.3013  Doc 0 [text]
    2. score: 0.2756  Doc 4 [text+video]
    3. score: 0.2686  Doc 5 [text+image+video]
  Q3 [text]: City skyline view from a high-rise building at night.
    1. score: 0.0639  Doc 2 [video]
    2. score: 0.0391  Doc 4 [text+video]
    3. score: 0.0119  Doc 5 [text+image+video]
  Q4 [text]: A woman high-fives her golden labrador before hugging it on the beach at sunset.
    1. score: 0.7789  Doc 0 [text]
    2. score: 0.7189  Doc 5 [text+image+video]
    3. score: 0.7167  Doc 4 [text+video]
2026-09-22 12:38:36.658 | INFO     | __main__:main:1124 - JSON report: ./hmm_retrieval_results.json
2026-09-22 12:38:36.658 | INFO     | __main__:main:1131 - [Visual Cache] hits=4 misses=2 entries=2 hit_rate=66.67%
```

#### 性能数据

```bash
Performance Summary: embedding

Timing
Scope             Count  Total(ms)   Avg(ms)   Min(ms)   Max(ms)             Speed
----------------  -----  ---------  --------  --------  --------  ----------------
init                  -   2631.340         -         -         -                 -
  load_embedding      1    722.806   722.806   722.806   722.806                 -
  processor           1   1364.330  1364.330  1364.330  1364.330                 -
  runtime             1    544.204   544.204   544.204   544.204                 -
prefill               -  11979.555         -         -         -                 -
  set_input          94    287.954     3.063     1.190    15.099                 -
  infer              94  10635.754   113.146   107.771   122.822  2092.28 tokens/s
  get_output         94     60.573     0.644     0.457     0.955                 -
  load                1    836.141   836.141   836.141   836.141                 -
  postprocess        11      3.102     0.282     0.200     0.375                 -
  preprocess         11    156.031    14.185     0.469    64.552                 -
pipeline              -   1153.290         -         -         -                 -
  postprocess         1      0.684     0.684     0.684     0.684                 -
  preprocess         11   1152.606   104.782     3.888   339.394                 -
visual_m1536          -  18207.439         -         -         -                 -
  set_input           9    234.136    26.015    24.736    29.443                 -
  infer               9  16731.375  1859.042  1858.612  1859.769                 -
  get_output          9     30.081     3.342     2.418     4.146                 -
  load                1   1161.921  1161.921  1161.921  1161.921                 -
  postprocess         9      1.131     0.126     0.100     0.224                 -
  preprocess          9     48.795     5.422     1.662     7.519                 -
visual_m196           -    141.922         -         -         -                 -
  load                1    141.922   141.922   141.922   141.922                 -
visual_m384           -    253.096         -         -         -                 -
  load                1    253.096   253.096   253.096   253.096                 -
visual_m704           -   1395.538         -         -         -                 -
  load                1   1395.538  1395.538  1395.538  1395.538                 -
visual_m96            -    142.117         -         -         -                 -
  load                1    142.117   142.117   142.117   142.117                 -

Overall Performance Metrics
Input Tokens: 22253
E2E Latency (End-to-End): 29385.310 ms
```

### 4.3 Wemm-Embedding 9B

#### Demo 执行日志

```bash
Queries:
  Q0 [text]: A woman playing with her dog on a beach at sunset.
  Q1 [text]: Pet owner training dog outdoors near water.
  Q2 [text]: Woman surfing on waves during a sunny day.
  Q3 [text]: City skyline view from a high-rise building at night.
  Q4 [text]: A woman high-fives her golden labrador before hugging it on the beach at sunset.

Document inputs:
  Text: A woman shares a joyful moment with her golden retriever on a sun-drenched beach at sunset, as the dog offers its paw in a heartwarming display of companionship and trust.
  Image: ../../../data/pic/beach.jpeg
  Video: ../../../data/video/beach.mp4

Similarity matrix:
======================================================================================
Document                            Q0          Q1          Q2          Q3          Q4
======================================================================================
Doc 0 [text]                    0.7056      0.3701      0.3529      0.0854      0.8000
Doc 1 [image]                   0.6473      0.4954      0.3630      0.1256      0.6638
Doc 2 [video]                   0.5962      0.4153      0.3187      0.1311      0.6909
Doc 3 [text+image]              0.6500      0.4872      0.3877      0.1479      0.6779
Doc 4 [text+video]              0.5908      0.4353      0.3704      0.1659      0.6395
Doc 5 [text+image+video]        0.5974      0.4369      0.3721      0.1618      0.6393
======================================================================================

Top matches:
  Q0 [text]: A woman playing with her dog on a beach at sunset.
    1. score: 0.7056  Doc 0 [text]
    2. score: 0.6500  Doc 3 [text+image]
    3. score: 0.6473  Doc 1 [image]
  Q1 [text]: Pet owner training dog outdoors near water.
    1. score: 0.4954  Doc 1 [image]
    2. score: 0.4872  Doc 3 [text+image]
    3. score: 0.4369  Doc 5 [text+image+video]
  Q2 [text]: Woman surfing on waves during a sunny day.
    1. score: 0.3877  Doc 3 [text+image]
    2. score: 0.3721  Doc 5 [text+image+video]
    3. score: 0.3704  Doc 4 [text+video]
  Q3 [text]: City skyline view from a high-rise building at night.
    1. score: 0.1659  Doc 4 [text+video]
    2. score: 0.1618  Doc 5 [text+image+video]
    3. score: 0.1479  Doc 3 [text+image]
  Q4 [text]: A woman high-fives her golden labrador before hugging it on the beach at sunset.
    1. score: 0.8000  Doc 0 [text]
    2. score: 0.6909  Doc 2 [video]
    3. score: 0.6779  Doc 3 [text+image]
2026-09-22 12:39:43.092 | INFO     | __main__:main:1124 - JSON report: ./hmm_retrieval_results.json
2026-09-22 12:39:43.092 | INFO     | __main__:main:1131 - [Visual Cache] hits=4 misses=2 entries=2 hit_rate=66.67%
```

#### 性能数据

```bash
Performance Summary: embedding

Timing
Scope             Count  Total(ms)   Avg(ms)   Min(ms)   Max(ms)             Speed
----------------  -----  ---------  --------  --------  --------  ----------------
init                  -   3029.240         -         -         -                 -
  load_embedding      1   1128.814  1128.814  1128.814  1128.814                 -
  processor           1   1367.031  1367.031  1367.031  1367.031                 -
  runtime             1    533.395   533.395   533.395   533.395                 -
prefill               -  15710.054         -         -         -                 -
  set_input          94    310.939     3.308     1.557    15.435                 -
  infer              94  13674.958   145.478   140.257   155.093  1627.28 tokens/s
  get_output         94     88.168     0.938     0.711     1.410                 -
  load                1   1400.613  1400.613  1400.613  1400.613                 -
  postprocess        11      3.230     0.294     0.194     0.536                 -
  preprocess         11    232.147    21.104     0.488    93.954                 -
pipeline              -   1109.871         -         -         -                 -
  postprocess         1      0.656     0.656     0.656     0.656                 -
  preprocess         11   1109.215   100.838     4.015   328.111                 -
visual_m1536          -  25030.283         -         -         -                 -
  set_input           9    233.929    25.992    23.532    29.473                 -
  infer               9  23357.028  2595.225  2594.653  2595.855                 -
  get_output          9     40.109     4.457     4.049     4.833                 -
  load                1   1347.507  1347.507  1347.507  1347.507                 -
  postprocess         9      0.924     0.103     0.100     0.107                 -
  preprocess          9     50.786     5.643     1.675     7.479                 -
visual_m196           -    238.001         -         -         -                 -
  load                1    238.001   238.001   238.001   238.001                 -
visual_m384           -    429.672         -         -         -                 -
  load                1    429.672   429.672   429.672   429.672                 -
visual_m704           -   1218.051         -         -         -                 -
  load                1   1218.051  1218.051  1218.051  1218.051                 -
visual_m96            -    232.013         -         -         -                 -
  load                1    232.013   232.013   232.013   232.013                 -

Overall Performance Metrics
Input Tokens: 22253
E2E Latency (End-to-End): 39157.427 ms
```

### 4.4 性能指标说明

性能表由 `postmo_engine.perf.PerfTracker` 生成。`Scope` 使用缩进表示父子关系，未缩进的行是组件汇总，缩进的行是该组件内的具体阶段。

| 字段 | 含义 |
| --- | --- |
| `Scope` | 统计范围。`init`、`prefill`、`pipeline` 和各个 `visual_m*` 表示不同组件或阶段。 |
| `Count` | 该阶段实际执行次数。值为 `-` 时表示父级汇总行，由直接子项累计得到。 |
| `Total(ms)` | 该阶段所有执行次数的累计耗时。 |
| `Avg(ms)` | 单次平均耗时，即 `Total / Count`。 |
| `Min(ms)` | 单次执行的最短耗时。 |
| `Max(ms)` | 单次执行的最长耗时。 |
| `Speed` | 吞吐率。目前在 `prefill.infer` 行显示有效输入 token 的处理速度。 |

各个 Scope 的统计边界如下：

| Scope | 统计内容 |
| --- | --- |
| `init.runtime` | 创建设备管理器和初始化 TCIM Runtime。 |
| `init.load_embedding` | 从 `quant_embedding.pt` 加载 host 侧 token embedding。这里只是加载权重，不代表执行了一次 embedding。 |
| `init.processor` | 加载 Hugging Face tokenizer、processor 及其配置。 |
| `prefill.load` | 加载 prefill HMM 及其权重。 |
| `prefill.preprocess` | host 侧 token embedding、视觉特征替换、RoPE position IDs 构造、分块输入和 mask 准备。执行 visual HMM、`set_input`、`infer`、`get_output` 时该计时会暂停，避免重复统计。 |
| `prefill.set_input` | 重置或更新 cache，并将当前 chunk 输入设置到 prefill HMM。 |
| `prefill.infer` | prefill HMM 的 `run` 和 `sync` 时间。一个 embedding 输入可能按 `prefill_length` 拆成多个 chunk，因此 `Count` 可能大于 query 和 document 的总数。 |
| `prefill.get_output` | 从 prefill HMM 获取当前 chunk 的 `hidden_states`。 |
| `prefill.postprocess` | 取最后一个有效 token 的 hidden state，并执行 L2 normalize。 |
| `visual_m*.load` | 加载对应 visual gear HMM。各 gear 依次加载，耗时不重叠。 |
| `visual_m*.preprocess` | 根据 visual gear 补齐输入，生成 position IDs、position weights、rotary IDs 和 attention mask。 |
| `visual_m*.set_input` | 将视觉输入设置到对应 visual HMM。 |
| `visual_m*.infer` | 对应 visual HMM 的 `run` 和 `sync` 时间。只有实际选中的 gear 才会出现推理统计。 |
| `visual_m*.get_output` | 从 visual HMM 获取视觉特征。 |
| `visual_m*.postprocess` | 移除 gear padding，并整理有效视觉 token。 |
| `pipeline.preprocess` | chat template、tokenizer、图片读取与缩放、视频解码与采样，以及 `qwen-vl-utils` 和 processor 的处理时间。即使 visual cache 命中，这部分前处理仍会执行。 |
| `pipeline.postprocess` | 计算 query-document 相似度、Top-K 排名并构造结果数据。 |

`prefill.infer` 的 `Speed` 计算方式为：

```text
Prefill Speed = Input Tokens / prefill.infer Total Time
```

其中 `Input Tokens` 是所有 query 和 document 在每次 prefill chunk 中实际处理的有效 token 总数，不包含最后一个 chunk 为对齐 `prefill_length` 而补充的 padding token。速度使用所有 prefill 推理的累计 token 数除以累计推理时间，并非各次速度的算术平均值。

`E2E Latency (End-to-End)` 从模型全部加载完成后开始计时，包含：

- query 和 document 构造；
- 文本、图片和视频前处理；
- visual HMM 推理；
- prefill HMM 分块推理；
- embedding 后处理；
- 相似度和 Top-K 计算；
- 内存中的结果报告构造。

E2E 不包含 TCIM Runtime、processor、token embedding 和各 HMM 的初始化或加载时间，也不包含终端表格打印、JSON 序列化与文件写入、Visual Cache 汇总日志和性能表格打印。完整初始化耗时需要结合 `init`、`prefill.load` 以及所有 `visual_m*.load` 查看。

Visual Cache 命中后会跳过重复的 visual HMM 推理，因此 visual 的 `Count` 可能小于包含图片或视频的 document 数量；每个 document 仍会独立执行 prefill，以获得各自的联合 embedding。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。

## 附录 A：demo.py 推理流程

### A.1 模型组件

`demo.py` 使用以下组件共同生成 embedding：

1. **Hugging Face processor**
   - 应用 chat template，生成文本 `input_ids`。
   - 读取并预处理图片。
   - 读取视频，通过 `qwen-vl-utils` 解码和采样视频帧。
   - 生成 `pixel_values`、`pixel_values_videos`、`image_grid_thw` 和 `video_grid_thw` 等视觉输入。

2. **Host token embedding**
   - 从 `quant_embedding.pt` 加载。
   - 根据 `input_ids` 将文本 token 和视觉占位 token 转换为初始 embedding。
   - 该步骤在 host 上通过 PyTorch 执行，不是独立 HMM 模型。

3. **Visual HMM gears**
   - 图片和视频帧首先拆分为视觉 patch。
   - 根据有效视觉 token 数量，选择能够容纳当前输入的最小 `visual_m*` 模型。
   - 输入不足 gear 容量的部分补零，visual HMM 输出后再移除 padding。
   - visual HMM 的输出替换 token embedding 中对应的图片或视频占位 embedding。
   - 相同媒体路径、文件状态、resize 参数和视觉 grid 对应的 visual embedding 会缓存在当前进程中。后续组合 document 命中缓存时直接复用，不再执行 visual HMM。

4. **Prefill HMM**
   - 接收已经融合文本和视觉特征的 `inputs_embeds`。
   - 根据多模态输入生成文本、时间、高度和宽度方向的 RoPE position IDs。
   - 以 `prefill_length` 为单位分块推理，通过 KV cache 和 convolution cache 连接前后 chunk。
   - 取最后一个有效 token 对应的 hidden state，并进行 L2 normalize，得到最终 embedding。

visual 和 prefill 是两个独立模型，各自使用独立的 HMM 权重。多个 visual gear 之间共享一套 visual WeightManager，但不与 prefill 共享权重。

整体串联关系如下：

```text
文本、图片、视频
      |
      v
Hugging Face processor
      |
      +------------------------+
      |                        |
      v                        v
input_ids               visual pixel values
      |                        |
      v                        v
quant_embedding.pt       选择 visual_m* HMM
      |                        |
      |                        v
      |                  visual embeddings
      |                        |
      +-----------替换视觉占位 embedding
                               |
                               v
                    multimodal inputs_embeds
                               |
                               v
                    RoPE position IDs
                               |
                               v
                    prefill HMM 分块推理
                               |
                               v
                  最后一个有效 hidden state
                               |
                               v
                         L2 normalize
                               |
                               v
                        最终 embedding
```

### A.2 Query 的 embedding

当前 query 只使用文本输入。每条 query 独立执行以下流程：

```text
query text
  -> chat template 和 tokenizer
  -> quant_embedding.pt
  -> RoPE position IDs
  -> prefill HMM
  -> 最后一个有效 hidden state
  -> L2 normalize
  -> query embedding
```

多条 query 顺序执行，最后拼接为形状为 `[query_count, hidden_size]` 的 query embedding 矩阵。

### A.3 不同 Document 的 embedding

`--document_text`、`--document_image` 和 `--document_video` 先按 index 对齐为输入组，demo 再在每组内部根据有效模态构造六种 document。

#### text

仅包含文本，不调用 visual HMM：

```text
text -> token embedding -> prefill HMM -> document embedding
```

#### image

仅包含图片。processor 会在 token 序列中生成图片占位 token：

```text
image -> image processor -> visual_m* HMM
                            |
图片占位 token -> token embedding -> 替换为 visual embedding
                            |
                            v
                       prefill HMM
                            |
                            v
                   document embedding
```

#### video

仅包含视频。视频首先经过解码和采样，然后按照 temporal patch 分成多次 visual 推理：

```text
video -> 解码和采样 -> 多个 temporal patch
                         -> 分别选择 visual_m* HMM
                         -> 拼接 visual embeddings
                         -> 替换视频占位 embedding
                         -> prefill HMM
                         -> document embedding
```

默认由 `qwen-vl-utils` 决定采样帧数。如果处理后的 token 数超过 prefill context，demo 会将采样帧数向下裁剪到模型能够支持的最大偶数帧数，并重新执行视频预处理。显式指定 `--video_nframes` 时使用用户给出的正偶数帧数，并跳过自动裁剪；如果最终输入仍然超过 context，demo 会直接报错。

#### text+image

文本 token embedding 和图片 visual embedding 会被放入同一序列，再共同进入 prefill：

```text
text token embeddings + image visual embeddings
                    -> prefill HMM
                    -> joint document embedding
```

生成的是整个“文本加图片”输入的联合 embedding，不会分别输出文本 embedding 和图片 embedding。

#### text+video

文本 token embedding 和视频各 temporal patch 的 visual embedding 会被放入同一序列：

```text
text token embeddings + video visual embeddings
                    -> prefill HMM
                    -> joint document embedding
```

#### text+image+video

文本、图片和视频特征全部写入同一个 token 序列：

```text
text token embeddings
image visual embeddings
video visual embeddings
        |
        v
联合 multimodal inputs_embeds
        |
        v
prefill HMM
        |
        v
text+image+video document embedding
```

每个组合 document 都独立执行 prefill，因此产生独立的联合 embedding。组合只发生在相同 index 的输入组内部，不同 index 的 text、image 或 video 不会相互组合。

### A.4 相似度和 Top-K

query embedding 和 document embedding 都已经经过 L2 normalize。相似度通过矩阵乘法计算：

```text
scores = query_embeddings @ document_embeddings.T
```

因此每个分数等价于对应 query 和 document embedding 的余弦相似度。`score_matrix` 的形状为：

```text
[query_count, document_count]
```

最后对每条 query 的所有 document 分数降序排列，输出 `--top_k` 个匹配结果。完整分数矩阵、Top-K 排名和每个 document 的真实输入会同时保存到 `--output` 指定的 JSON 文件。
