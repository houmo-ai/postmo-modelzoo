# Qwen3.8-Flash-Next

本示例支持 Qwen3.8-Flash-Next 的量化、HMONNX 导出、XH2 编译和图像/文本推理。包含 Visual、Prefill、Decode，不包含 MTP。

[TOC]

## 1 模型说明

- 支持版本：1.6.0；本例只适用于 xh2。
- 来源：[ModelScope 官方模型仓库](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next)、[Qwen 官方项目页](https://github.com/QwenLM/Qwen3.8-Flash-Next)。
- 许可：Qwen Community License 1.0（[模型 LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)）。模型权重由第三方提供，不随本工程发布。

默认参数来自 `config.yaml`：4 个 XH2 设备、每设备 2 核、batch=1、context=256k、Prefill chunk=256。Visual 使用单设备，档位为 96、196、384、704、1536，多个档位共用一个 WeightManager。量化配置为 attention 等 W8、MoE experts W4、Host PLE SEFP4。

量化需要 CUDA GPU 和已安装的 xh2modelzoo/GPTQModel；编译需要 Linux x86_64 和 XH2 编译器。完整量化、编译的内存要求暂无实测数据。

### 用于校准的数据集

默认 workflow 使用 xh2modelzoo 提供的 `data/calib_data/NeelNanda-pile-10k.jsonl`，用于量化校准。

- 名称与来源：[NeelNanda/pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k)，包含 The Pile 的前 10,000 条样本。
- 许可：上游[数据集卡](https://huggingface.co/datasets/NeelNanda/pile-10k/blob/main/README.md)标注为 `bigscience-bloom-rail-1.0`。
- 数据不随本示例发布包分发，也不受本工程 Apache License 2.0 覆盖；使用时须遵守上游许可及原始数据来源的适用条款。

## 2 快速开始

以下命令从本目录执行，先在仓库根目录加载环境：

```bash
source env.sh
cd models/vlm/qwen4
```

### 获取模型并推理

```bash
# 下载 HMM 发布包，使用默认图片进行描述
bash test.sh

# 已有发布包时直接运行
python demo.py --max-new-tokens 32

# 自定义图片
python demo.py --image-path /path/to/image.jpg \
  --question "请描述这张图片。" --max-new-tokens 32

# 纯文本，不加载 Visual
python demo.py --mode text --question "介绍一下存算一体技术的优势。" \
  --max-new-tokens 32 --do-argmax
```

默认图片为仓库的 `data/pic/beach.jpeg`。默认模型目录为 `output/xh2`，可通过 `--model_dir` 修改；`--device_ids 0,1,2,3` 指定设备。Demo 默认使用采样，`--do-argmax` 使用确定性生成。

### 量化与导出

量化需要 NVIDIA GPU，宿主机驱动需兼容 CUDA 12.8，并配置 NVIDIA Container Toolkit。在仓库根目录启动 GPU 容器（镜像版本替换为实际安装版本）：

```bash
docker run -it --gpus all --pid=host --shm-size 64g \
  -w /hmdd -v "$PWD":/hmdd \
  harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
```

进入容器后加载环境，再进入模型目录；以下下载和 `ptq.py` 命令均在此目录执行：

```bash
source env.sh
cd models/vlm/qwen4
```

原始 HF 权重默认放在当前目录的 `Qwen3.8-Flash-Next/`。需要下载时执行：

```bash
python get_model.py --type raw
```

`ptq.py` 调用 xh2modelzoo 的 `AutoLLMWorkflow.quant/export`。默认 workflow 为 `config.yaml` 中的 `workflow_config`，从已安装 xh2modelzoo 的 `configs_merak` 查找。

```bash
# 从本地原始 HF checkpoint 量化并导出
python ptq.py --model_dir ./Qwen3.8-Flash-Next \
  --output_dir output-hmonnx/xh2/hmquant

# 已有量化 HF checkpoint，跳过量化直接导出
python ptq.py --model_dir /path/to/quantized-checkpoint \
  --export-from-quanted-model --output_dir output-hmonnx/xh2/hmquant
```

`--quant-only` 只量化，之后可将其 checkpoint 路径传给 `--model_dir`，配合 `--export-from-quanted-model` 继续导出；`--dump-golden` 在导出后生成 Golden，`--golden-image` 指定图片。量化和临时导出目录默认位于 `work_dirs/`。`--context_length`、`--prefill_length` 控制导出长度；`--overwrite` 替换已有非空输出目录，符号链接目录不覆盖。校准数据、量化精度及 MTP 等配置均由 `workflow_config` 指向的 xh2modelzoo workflow YAML 决定；`quant_type` 仅作规格标识，不覆盖 workflow 配置。

### 编译

**HMONNX 转 HMM 时禁止修改 Prefill 长度和 context 长度，必须保持与 HMONNX 静态图一致。只有在量化导出阶段，才能通过 `ptq.py --prefill_length`、`--context_length` 设置长度；修改后必须重新导出 HMONNX，再编译 HMM。**

```bash
# 编译所有 Visual 档位及 Prefill、Decode
python build.py --model_dir output-hmonnx/xh2/hmquant \
  --output_dir output/xh2-local --ndevice 4 --ncore 2

# 只编译 Prefill；也可选择 decode 或 visual
python build.py --model_dir output-hmonnx/xh2/hmquant \
  --output_dir output/xh2-local --component prefill
```

`--component` 为单选，默认 `all`；`--dry-run` 查看任务，`--j` 控制编译并行度，`--flash_attention 2 2` 分别控制 LLM 和 Visual。编译保持 ONNX 的静态长度，不设置 `prefill_length`、`context_length` 或 `modify_llm`；修改长度必须重新导出。

编译入口直接扫描 `prefill/`、`decode/`、`visual_m<gear>/`，不读取导出 manifest。Visual 支持单图和 ABI2 的 `stem.onnx`、`block_*.onnx`、`merger.onnx` 布局；组件图和外置权重在 `fused/<模型名>/` 下拼接，编译临时目录独立使用 `tcim/<模型名>/`，最终生成 Demo 使用的单个 HMM。编译 LLM 后会复制 tokenizer、embedding 和 PLE 资源，输出可直接用于 Demo：

```text
output/xh2-local/
├── qwen3.8-flash-next_prefill.hmms
├── qwen3.8-flash-next_decode.hmms
├── qwen3.8-flash-next_visual_m<gear>.hmm
├── qwen3.8-flash-next_text.ple1.packed.bin
├── qwen3.8-flash-next_text.ple1.exponent.bin
└── hmquant/
    ├── hf_config/
    └── quant_embedding.pt
```

LLM 单设备产物后缀为 `.hmm`。PLE 优先从导出包的 `ple/` 查找，再回退到 `prefill/`、`decode/`；配对并校验大小后复制为上面的固定名称，不使用硬链接。

```bash
python demo.py --model_dir output/xh2-local --max-new-tokens 32
```

### 可选 Golden 验证

已有匹配的 Golden `.npy` 时：

```bash
python build.py --model_dir output-hmonnx/xh2/hmquant \
  --output_dir output/xh2-local --stage test --component prefill \
  --golden_dir /path/to/golden/request_123
```

未指定 `--golden_dir` 时选择最新的 `golden/request_*`。请求内使用 `prefill/`、`decode/`、`visual/` 子目录；Visual 必须匹配档位 shape，单次请求不能覆盖全部档位。`--stage all` 要求选中组件的 Golden 齐备。整数/布尔输出要求完全一致，浮点输出使用 0.98 的余弦阈值。

### Cache 与计时

| Cache | 管理方式 |
| --- | --- |
| `delta_conv_state_*`、`delta_recurrent_state_*`、`qsa_indexer_key_cache_*` | Prefill/Decode 共享 buffer；有状态输出时采用 ping-pong，没有输出时原地更新 |
| `past_key_cache_*`、`past_value_cache_*` | 两阶段输入输出共用一份 inplace buffer |
| PLE 状态、QSA tails 等其他状态 | 保留各阶段输入 buffer，执行后写回，阶段切换时复制 |

新请求会重置 cache。Prefill/Decode 必须使用配套产物，状态名称、shape、dtype 和设备布局需兼容。Host PLE 默认读取模型目录下的固定前缀；自定义位置可传 `--ple_path /path/to/qwen3.8-flash-next_text.ple1`。

性能表中的 `prefill/decode → run` 统计模型执行及同步时间，不含 set_input、get_output 和 Host PLE；外层阶段耗时包含这些操作。速度按有效 token 数除以累计耗时计算，不包含 padding token。

## 3 一键执行

```bash
# 量化导出：自动下载 raw 权重后执行；已有本地权重可加 --skip_download
bash test.sh -s quant --raw-model-dir ./Qwen3.8-Flash-Next \
  --hmonnx-dir output-hmonnx/xh2/hmquant

# 仅编译本地 HMONNX
bash test.sh -s build --model_dir output/xh2-local \
  --hmonnx-dir output-hmonnx/xh2/hmquant

# 下载 raw → 量化 → 编译 → 推理，不下载 HMM 覆盖
bash test.sh -s all --raw-model-dir ./Qwen3.8-Flash-Next \
  --hmonnx-dir output-hmonnx/xh2/hmquant --model_dir output/xh2-local
```

`--model_dir` 指定 HMM 输出/推理目录，`--hmonnx-dir` 指定导出/编译输入目录，`--raw-model-dir` 指定 HF checkpoint。quant/all 会先下载 raw 到 `--raw-model-dir`，Demo 单独执行时会先下载 HMM；已有本地模型可加 `--skip_download` 跳过下载。`--export-from-quanted-model` 直接使用本地量化 checkpoint，不下载 raw。`--step get_model` 只下载 HMM。`--context_length`、`--prefill_length` 仅用于导出或选择下载包，不用于编译改写。

支持逗号分隔或重复指定 `--step`，参数如下（与 `bash test.sh --help` 一致）：

```text
Usage: bash test.sh [options]
  -s, --step              Step to run: get_model, quant, build, demo (default), or all.
                          all = quant + build + demo; uses the freshly built models.
                          quant/all download raw weights unless --skip_download is set.
                          Demo downloads the HMM package first unless --skip_download is set.
  -name, --model_name     Model name. Default: qwen3.8.
  -size, --model_size     Model size. Default: flash-next.
  -c, --config            Model configuration. Default: models/vlm/qwen4/config.yaml.
  --ndevice               Number of XH2 devices for LLM compilation/inference. Default: 4.
  --device_ids            Comma-separated runtime device IDs. Default: 0,1,2,3.
  --model_dir             HMM package extraction/demo directory. Default: output/xh2.
  --raw-model-dir         Local raw/quantized HF checkpoint. Default: Qwen3.8-Flash-Next.
  --hmonnx-dir            Quantized ONNX package. Default: <model_dir>/hmquant.
  --context_length        Export/download context capacity, e.g. 256k; compilation keeps ONNX capacity.
  --prefill_length        Export/download Prefill chunk length; compilation keeps ONNX length.
  --ncore                 Compiler core count only. Default: 2; HMM download uses config.yaml.
  --j                     Compiler parallel jobs.
  --component             Build all (default), visual, prefill, or decode. Visual uses one device.
  --export-from-quanted-model  Skip quantization and export the HF checkpoint.
  --dump-golden           Generate Golden after export.
  --overwrite             Replace existing PTQ export/output directories.
  --mode                  image (default) or text. Text mode does not load Vision HMMs.
  --image_path            Image path; may be repeated. Default: data/pic/beach.jpeg.
  --question              Image description instruction or text prompt passed to demo.py.
  --max-new-tokens        Maximum generated tokens. Default: 32.
  --skip_download         Skip implicit raw/HMM downloads.
  -h, --help              Show this help message.
```

## 4 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
