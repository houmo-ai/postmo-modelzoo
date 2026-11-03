# DeepSeek-V4 Flash

本示例通过 HMATC 统一接口量化、导出和编译 DeepSeek-V4 Flash，并在 XH2 上推理。

[TOC]

## 1 模型说明

- 模型：DeepSeek-V4-Flash-0731，284B 参数、13B 激活参数。
- 原始模型：[ModelScope](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731)。
- 许可：以原始模型仓库中的许可证为准；模型权重不随本项目分发。
- 本例只适用于 xh2。

### 默认配置

`configs/deepseek-v4-flash-0731.yml` 是 HMATC 执行配置；`model_specs.yml` 保存下载和发版信息。默认使用四芯、每芯两核、batch 1、prefill 256、上下文 256K。

量化与导出精度为 `wmix/amix`，对应 W8/W4 混合权重及混合激活精度。

### 资源要求

- 后摩设备：四芯 XH2；所需设备显存暂无实测数据。
- 量化 GPU 显存：暂无本示例的实测数据。
- 编译 host 内存：暂无本示例的实测数据。

## 2 快速开始

### 2.1 环境准备

安装依赖，环境还需提供与本模型兼容的 GPTQModel、xh2modelzoo、HMATC 和 XH2 编译及运行工具链：

```bash
source env.sh
cd models/llm/deepseek-v4-flash-0731
pip install -r requirements.txt
```

导出和编译在支持工具链的 Linux 环境执行；使用 GPU 时，宿主机需安装与 CUDA 12.8 兼容的 CUDA 驱动，并将 GPU 映射到容器。

```bash
docker run -it --gpus all --pid=host -w /hmdd -v "$PWD:/hmdd" --shm-size 64g \
  harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
source env.sh
cd models/llm/deepseek-v4-flash-0731
```

镜像中的 `x.y.z` 需替换为实际工具链版本。

### 2.2 获取模型

```bash
python get_model.py --type raw --config configs/deepseek-v4-flash-0731.yml
```

默认原始模型目录为 `models/DeepSeek-V4-Flash-0731`。完整快照包含配置、tokenizer 和权重分片。也可使用 `python get_model.py --type hmm` 获取已发布的芯片模型，前提是对应版本的发布包存在。

### 2.3 量化与导出

确认配置中的 `model.model_dir` 指向已下载的模型目录，然后执行量化与 HMONNX 导出：

```bash
hmatc quant -c configs/deepseek-v4-flash-0731.yml
```

### 2.4 编译

```bash
hmatc build -c configs/deepseek-v4-flash-0731.yml
```

预期产物为 `output/xh2/deepseek-v4-flash-0731_prefill.hmms` 和 `output/xh2/deepseek-v4-flash-0731_decode.hmms`，运行资产位于 `output/xh2/hmquant/`。

### 2.5 演示

```bash
python demo.py -c configs/deepseek-v4-flash-0731.yml -d 0,1,2,3 \
  --question "请介绍一下你自己。"
```

也可用 `--model output/xh2` 指定已编译产物目录；它与 `-c/--config` 互斥。设备 ID 必须与编译拓扑一致。

## 3 一键评估

```bash
# 下载原始模型并执行量化和导出；已有原始模型时可加 --skip_download。
bash test.sh -s quant
# 编译已有 HMONNX。
bash test.sh -s build
# 运行已有芯片模型。
bash test.sh -s demo --skip_download --model output/xh2 -d 0,1,2,3
# 下载原始模型并执行量化、导出、编译和演示。
bash test.sh -s all
```

`-c/--config` 指定统一配置；`--model` 直接指定 demo 产物目录，二者不能同时显式传入。默认 demo 会尝试下载已发布的芯片模型。

## 4 参考结果

### 4.1 演示结果

```bash
python demo.py --model output/xh2 -d 0,1,2,3 \
  --question "请用一句话介绍你自己。" --max-new-tokens 64
```

示例输出：

```text
我是 DeepSeek，由深度求索公司创造的 AI 助手，专注于通过精准、高效的回答帮你解决各类问题。
```

### 4.2 性能结果

四芯 XH2，batch 1，模型上下文容量 256K，prefill chunk 为 256 token。以下为 793-token 输入、160-token 输出的实测数据：

```shell
Performance Summary: llm

Timing
Scope              Count  Total(ms)    Avg(ms)    Min(ms)    Max(ms)            Speed
-----------------  -----  ---------  ---------  ---------  ---------  ---------------
init                   1  51245.743  51245.743  51245.743  51245.743                -
prefill.set_input      4     16.583      4.146      3.217      5.314                -
prefill.infer          4   5929.390   1482.348   1414.801   1547.279  133.74 tokens/s
prefill.embedding      4      3.453      0.863      0.504      1.827                -
prefill.sample         1      1.432      1.432      1.432      1.432                -
prefill.state          4      8.307      2.077      1.697      3.151                -
decode.set_input     159    140.416      0.883      0.861      0.964                -
decode.infer         159  13371.262     84.096     81.651    128.677   11.89 tokens/s
decode.embedding     159     36.562      0.230      0.224      0.343                -
decode.sample        159    167.225      1.052      0.987      3.480                -
decode.state         159    281.456      1.770      1.728      1.936                -

Overall Performance Metrics
Input Tokens: 793
Output Tokens: 160
TTFT (Time To First Token): 5960.24 ms
E2E Latency (End-to-End): 20016.44 ms
E2E TPS (Throughput): 7.99 tokens/s
```

模型执行速度不包含主机处理时间；TTFT 和端到端延迟不包含模型初始化时间。

## 5 免责声明

本示例仅供参考。模型、数据集及相关权重的使用须遵守各自的许可证和使用条款。
