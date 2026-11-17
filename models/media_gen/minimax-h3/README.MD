# MiniMax Sol-H3

本示例展示如何将 MiniMax Sol-H3 音视频生成流水线量化、导出并编译，部署到后摩 XH2 设备上，通过 Python demo 生成带音频的视频。

[TOC]

## 1 模型说明

Sol-H3 使用 MiniMax-H3 生成草稿，经潜变量上采样与转换后，由 LTX-2.5 完成视频精炼。当前固定流程包含 4 步 MiniMax-H3 和 3 步 LTX 更新；最终音轨来自 MiniMax-H3 PCM。

本例使用以下预训练模型及配套权重，下载来源由 `model_specs.yml` 定义：

模型权重与示例代码的许可证分别适用，以下链接指向原作者发布的模型卡或协议。

### MiniMax-H3

- 模型名称：MiniMax-H3，提供 H3、Qwen3-VL 条件编码器和参考 VAE。
- 来源：[MiniMax/MiniMax-H3](https://www.modelscope.cn/models/MiniMax/MiniMax-H3)。
- 许可：MiniMax H3 Community License Agreement，见下载仓库的 [LICENSE](MiniMax-H3/LICENSE)。

### MiniMax-H3 Turbo LoRA

- 模型名称：Minimax-h3-Turbo，提供 Ref2VA 分支 LoRA。
- 来源：[lightx2v/Minimax-h3-Turbo](https://www.modelscope.cn/models/lightx2v/Minimax-h3-Turbo)。
- 许可：MiniMax H3 Community License Agreement，见下载仓库的 [LICENSE](Minimax-h3-Turbo/LICENSE)。

### FastH3 四步 LoRA

- 模型名称：FastVideo-FastH3-4-step-Preview-v1-LoRA，提供四步蒸馏 LoRA。
- 来源：[FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA](https://www.modelscope.cn/models/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA)。
- 许可：MiniMax H3 Community License Agreement，见下载仓库的 [LICENSE](FastVideo-FastH3-4-step-Preview-v1-LoRA/LICENSE)。

### LTX-2.5

- 模型名称：LTX-2.5，使用其 transformer、蒸馏 LoRA、视频 VAE 和音频 VAE。
- 来源：[Lightricks/LTX-2.5](https://www.modelscope.cn/models/Lightricks/LTX-2.5)。
- 权重许可：LTX-2.x Community License Agreement（2026-08-11 发布，2026-10-29 修订），见[官方模型卡](https://huggingface.co/Lightricks/LTX-2.5/blob/main/README.md)与[原始协议 `LICENSE-2_x`](https://github.com/Lightricks/LTX-2/blob/c1b4675863c07c59c92e502446cccdaedbe5889c/LICENSE-2_x)。作者明确标为 Apache License 2.0 的推理、训练源码单独适用 Apache 2.0，不包含模型权重。
- 使用条件：协议第 2.1、2.2 节规定，年营收达到 1,000 万美元的实体，除协议定义的非商业用途外，需要另行取得付费许可；营收按共同控制的关联实体合并计算。权重及衍生物的再分发须遵守第 3 节，包括附带协议、保留归属与修改声明，以及衍生物转让的许可条件。

### MiniMax-H3 Latent Upscaler

- 模型名称：Minimax_h3_latent_Upscaler，使用 3D 卷积上采样器。
- 来源：[LBH-123-AI/Minimax_h3_latent_Upscaler](https://www.modelscope.cn/models/LBH-123-AI/Minimax_h3_latent_Upscaler)。
- 许可：Apache License 2.0。作者在[官方模型卡](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/blob/85a0187096046badc0a71ab6bd6be182ab06c0f4/README.md)的 `license: apache-2.0` 元数据和 `License` 小节中均明确标注；本例使用该仓库的 `3d_conv_v1` 权重。

### H3-to-LTX Latent Adapter

- 模型名称：H3-to-LTX-Latent-Adapter，转换 H3 与 LTX 潜变量。
- 来源：[Efficient-Large-Model/H3-to-LTX-Latent-Adapter](https://www.modelscope.cn/models/Efficient-Large-Model/H3-to-LTX-Latent-Adapter)。
- 权重许可状态：作者尚未单独指定 Adapter 权重的许可证。[官方模型卡](https://huggingface.co/Efficient-Large-Model/H3-to-LTX-Latent-Adapter/blob/1792c42689a0f22de880eaf57a187c6a373a636d/README.md)明确说明未赋予新的权重许可，且该版本仓库未提供独立 `LICENSE` 文件；配合使用的 MiniMax-H3、LTX 组件仍分别受各自协议约束。
- 授权边界：不能将配套 Sana 推理代码的许可证直接视为 Adapter 权重的授权；该权重的商业使用及再分发许可仍需向原作者确认。

预训练模型在运行时下载，工程发布**不包含**上述原始权重。本目录示例代码使用 Apache License 2.0，模型权重和配套作者源码遵循各自许可证。

本例只适用于xh2。

### 默认配置

下载身份由 `model_specs.yml` 管理，量化、编译参数由 `configs/` 下的 HMATC YAML 管理，不使用单一 `config.yaml`。

- `model_name=minimax-h3`，`model_size=33b`；`33b` 是下载、发布身份，不代表整条流水线参数量之和。
- 默认配置：`configs/sol-h3-landscape-5s-1344x768.yml`，5s 横屏，输出 `1344×768`。
- 默认量化输入目录：`./sol-h3-models`，包含校准数据、固定 prompt 缓存和权重路径索引。相关源码保留在同级的 `./sol-h3-models-assets`。
- 默认双芯：Qwen 特征图、H3 base/ref DiT、LTX DiT 使用 `ndevice: 2`；其他组件使用单芯图。

| 规格 / variant | HMATC 配置 | save_dir |
| --- | --- | --- |
| `landscape-5s-1344x768` | `configs/sol-h3-landscape-5s-1344x768.yml` | `output/landscape_5s` |
| `landscape-15s-1344x768` | `configs/sol-h3-landscape-15s-1344x768.yml` | `output/landscape_15s` |
| `portrait-5s-768x1344` | `configs/sol-h3-portrait-5s-768x1344.yml` | `output/portrait_5s` |
| `portrait-15s-768x1344` | `configs/sol-h3-portrait-15s-768x1344.yml` | `output/portrait_15s` |

分辨率均按宽×高表示。5s/15s、横屏/竖屏是不同的静态导出档位，不能通过交换输出尺寸或仅修改 demo 的 `--duration` 转换。

支持的五种输入模式：

| 模式 | 输入 |
| --- | --- |
| T2VA | 文本 |
| I2VA | 文本＋首帧 `--image` |
| L2VA | 文本＋尾帧 `--last-image` |
| FL2VA | 文本＋首尾帧 |
| Ref2VA | 文本＋有序图片、视频、音频参考 |

### 资源要求

默认运行配置采用双芯 24 GB/device 部署表；实际模型驻留量由 demo 读取 HMM 头部检查，不能仅根据模型文件大小判断。

内存信息通过 SDK `tcim_lite.runtime.load_model_info()` 读取，demo 无需外部 `readhmm` 命令。单芯、双芯、15s 及竖屏场景要求 SDK 返回逐芯内存数据；四芯 5s 横屏在缺少数据时仍保留历史静态内存表兜底。`--check-only` 可在推理前检查接口和内存预算，不创建设备推理会话。

| 规格 | 后摩设备运行配置 | 最低量化 GPU 显存 | 最低量化 host 内存 | 最低编译空闲 host 内存 |
| --- | --- | --- | --- | --- |
| 5s 横屏 | 2×24 GB；4×24 GB；单芯 24/48 GB | 32 GB | 256 GB | 300 GB |
| 15s 横屏 | 2×24 GB；4×24 GB | 32 GB | 256 GB | 300 GB |
| 5s 竖屏 | 2×24 GB；4×24 GB | 32 GB | 256 GB | 300 GB |
| 15s 竖屏 | 2×24 GB；4×24 GB | 32 GB | 256 GB | 300 GB |

量化需要 CUDA GPU。表中的 host 内存列用于量化和编译，不代表 demo 的最低 Host RAM。demo 默认启用 mmap + memoryview host buffer pipeline，并行预读后续阶段模型以隐藏加载时间；文件缓存仍占用 Host RAM，实际内存需求还取决于模型、参考素材和运行环境。

## 2 快速开始

当前标准流程使用 HMATC v2 和 Python demo。芯片模型只能在 Linux 环境下量化和编译。

### 2.1 环境准备

安装示例所需依赖，建议使用虚拟环境：

```bash
source env.sh
export HOUMO_TARGET=xh2
cd models/media_gen/minimax-h3

# demo 环境。
python3 -m pip install -r requirements.txt

# 需要量化时，再安装增量依赖。
python3 -m pip install -r requirements_ptq.txt
```

`test.sh` 在当前示例目录创建或复用 `minimax_h3_venv`。只运行 demo 时安装 `requirements.txt`；包含 quant 时同时安装 `requirements_ptq.txt`。

### 2.2 获取模型和数据

以下命令均在 `models/media_gen/minimax-h3` 目录执行。`get_model.py --config` 接受 HMATC YAML，用于选择 `model_specs.yml` 中对应的 variant；省略时选择 5s 横屏。

```bash
# 原始权重＋量化资产包＋量化输入准备。
python3 get_model.py --type raw \
  --config configs/sol-h3-landscape-5s-1344x768.yml

# 15s 竖屏的原始输入。
python3 get_model.py --type raw \
  --config configs/sol-h3-portrait-15s-768x1344.yml

# 下载对应规格的已发布芯片模型，以及默认 demo 素材。
python3 get_model.py --type hmm \
  --config configs/sol-h3-landscape-5s-1344x768.yml
```

按上述命令运行时，原始权重按仓库名下载到示例目录，不嵌套 `models/`。四种规格共用六组原始权重，`--download_dir` 可覆盖权重下载根目录；默认 `.` 表示调用命令时的工作目录。

```text
minimax-h3/
├── MiniMax-H3/
├── Minimax-h3-Turbo/
├── FastVideo-FastH3-4-step-Preview-v1-LoRA/
├── LTX-2.5/
├── Minimax_h3_latent_Upscaler/
├── H3-to-LTX-Latent-Adapter/
├── prompt_configs/                     # 各规格、输入模式的默认 JSON
├── assets/                             # --type hmm 自动下载的默认 demo 素材
├── sol-h3-models-assets/
│   ├── calibration.pt
│   ├── calibration_inputs.json
│   ├── media/
│   ├── assets/quant_calibration_portrait_15s/media/
│   └── reproduction/
│       ├── Sana/
│       ├── LTX-2/
│       ├── upscaler-source.py
│       └── fixed-prompt-int8-a100.pt
└── sol-h3-models/
    ├── calibration.pt
    ├── calibration_inputs.json
    ├── media/
    ├── fixed-prompt-int8-a100.pt
    ├── config.json
    └── checkpoint-paths.json
```

`get_model.py` 通过公共 `hmatc_get_file` 下载、解压 `raw_files.raw_path`：

```text
models/raw/other/sol-h3-hmquant-assets-20261116.zip
```

资产包解压到输入目录同级的独立资产目录，名称为输入目录名追加 `-assets`；默认是 `sol-h3-models-assets`。包内同时包含共用校准数据、横屏素材及竖屏素材。

随后 `prepare_quant_inputs.py` 仅将校准数据、素材和固定 prompt 缓存复制到 `model.model_dir`，再应用所选规格的校准素材补充，校验权重分片与源码，生成 `checkpoint-paths.json` 并同步 Qwen `config.json`。`sana_source`、`ltx_source`、`upscaler_source` 指向输入目录外的作者源码，支持相对路径和绝对路径；原始权重仍通过索引引用。

显式 `--extract_dir` 在 `--type raw` 时指定最终量化输入目录，资产包仍解压到该目录同级的 `<目录名>-assets`；在 `--type hmm` 时仍指定 HMM 解压目录。脚本不会改写量化 YAML，后续量化配置的 `model.model_dir` 应指向实际输入目录。

`--type hmm` 通过一次 `hmatc_get_file` 调用下载芯片模型及 `default_files` 中的 `models/dataset/sol-h3-hmm-demo-assets-20261116.zip`。素材包内带 `assets/` 目录，脚本在示例目录执行下载后恢复调用者的工作目录，确保素材与 `prompt_configs/` 平级。素材 ZIP 缓存位于 `--download_dir`，素材解压位置不随 HMM 的 `--extract_dir` 改变，默认 JSON 中的 `../assets/...` 可直接使用。重复下载会校验已有 ZIP 和解压文件，内容一致时复用。

### 2.3 量化

量化需要 GPU，宿主机须安装与 CUDA 12.8 兼容的驱动和 CUDA 环境，并将 GPU 映射到容器。镜像中的 `x.y.z` 为待确认的 SDK 标签，不是可直接使用的版本号。

```bash
docker run -it --gpus all --pid=host \
  -w /hmdd -v "$PWD":/hmdd --shm-size 64g \
  harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 \
  /bin/bash
```

进入容器后，在仓库根目录加载环境，再进入示例目录：

```bash
source env.sh
export HOUMO_TARGET=xh2
cd models/media_gen/minimax-h3

# 下载输入、安装量化依赖并在 GPU 0 上量化、导出。
CUDA_VISIBLE_DEVICES=0 ./test.sh -s quant \
  -c configs/sol-h3-landscape-5s-1344x768.yml

# 已完成输入准备且已激活完整量化环境时，可直接使用 HMATC。
CUDA_VISIBLE_DEVICES=0 python3 -m hmatc quant \
  -c configs/sol-h3-landscape-5s-1344x768.yml
```

以默认规格为例：

- `output/landscape_5s/xh2/hmquant/`：HMONNX、运行元数据及 tokenizer/processor 等 host resources。
- `output/landscape_5s/xh2/quantized_model/`：新生成的 Qwen 量化 checkpoint。
- `model.quantized_model_dir` 可显式指定已有 Qwen 量化 checkpoint；该方式是复用权重，不是重新量化。

### 2.4 编译

使用与量化相同的配置，通过 HMATC 编译。

```bash
./test.sh -s build -c configs/sol-h3-landscape-5s-1344x768.yml

# 或在已准备环境中直接调用 HMATC
python3 -m hmatc build -c configs/sol-h3-landscape-5s-1344x768.yml
```

编译输出位于 `<save_dir>/xh2/`，组件命名为 `sol-h3_<逻辑组件名>`。多芯入口使用 `.hmms`，单芯组件使用 `.hmm`。组件集合由静态规格决定：

| 组件 | 输出文件名 |
| --- | --- |
| Qwen 特征编码 | `sol-h3_h3_feature_00_50.hmms` |
| H3 base/ref 文本精炼 | `sol-h3_h3_text_refiner_base.hmm`、`sol-h3_h3_text_refiner_ref.hmm` |
| H3 base/ref DiT | `sol-h3_h3_denoiser_base.hmms`、`sol-h3_h3_denoiser_ref.hmms` |
| Qwen 视觉编码各档位 | `sol-h3_h3_visual_p<capacity>.hmm` |
| 首尾帧参考 VAE | `sol-h3_h3_reference_encode_base_t1_h<height>_w<width>.hmm` |
| Ref2VA 参考 VAE 各档位 | `sol-h3_h3_reference_encode_ref_t<frames>_h<height>_w<width>.hmm` |
| 参考音频编码 | `sol-h3_h3_reference_audio_encode.hmm` |
| H3 音频解码 | `sol-h3_h3_audio_decode.hmm` |
| H3 上采样各档位 | `sol-h3_h3_upscale_t<frames>.hmm` |
| H3→LTX 潜变量转换 | `sol-h3_h3_to_ltx.hmm` |
| LTX 音频编码 | `sol-h3_ltx_audio_encode.hmm` |
| LTX 图像编码 | `sol-h3_ltx_image_encode.hmm` |
| LTX DiT | `sol-h3_ltx_denoiser.hmms` |
| 5s 视频解码 | `sol-h3_ltx_video_decode.hmm` |
| 15s 视频解码 | `sol-h3_ltx_video_decode_t8.hmm`、`sol-h3_ltx_video_decode_t16.hmm`、`sol-h3_ltx_video_decode_t17.hmm` |

`<...>` 表示由对应 bundle 确定的档位。完整组件及编译路径以 `hmquant/runtime_meta_info.json` 和编译生成的 `effective_build.yaml` 为准。

四份 YAML 在 `build.components` 中显式列出物理组件，默认均为 `enable_build: true`；关闭已有组件可改为 `false`。当前 5s 横屏、15s 横屏、5s 竖屏、15s 竖屏分别包含 20、23、21、24 个组件。可编译组件名以 `hmquant/export_meta_info.json` 为准，配置中的名称必须存在于该清单。

### 2.5 演示

HMM demo 使用 `demo_sol_h3.py`；同级 `sol_h3_py/` 提供 host 处理、部署表和后端实现，分发时需一起携带。

`--hmm-dir` 指定编译模型目录，host bundle 固定从该目录下的 `hmquant/` 读取。
`--config` 根据 YAML 配置的 `save_dir` 和 `target` 定位模型目录，显式 `--hmm-dir` 优先。两者均未指定时，模型目录默认为本示例下的 `output/landscape_5s/xh2`。

```bash
# 检查所选模型的接口、静态规格和内存预算。
python3 demo_sol_h3.py --config configs/sol-h3-landscape-5s-1344x768.yml \
  --device-ids 0 1 --check-only

# 默认 T2VA
python3 demo_sol_h3.py --config configs/sol-h3-landscape-5s-1344x768.yml \
  --device-ids 0 1 --output output_landscape_5s.mp4

# 从 JSON 读取 prompt 和参考素材，示例使用项目内的 T2VA 请求。
python3 demo_sol_h3.py --config configs/sol-h3-portrait-15s-768x1344.yml \
  --references-file prompt_configs/references_15s_portrait_t2va_ink_crane.json \
  --device-ids 0 1 --output output_portrait_15s.mp4
```

**单芯与四芯命令参考（5s 横屏 T2VA）**

将以下目录替换为实际路径。单芯 24 GB 和 48 GB 使用同一套全单芯 HMM，由 `--single-chip-memory-gib` 选择加载方案；四芯使用对应的四芯 HMM。每个模型目录的 `hmquant/` 中须包含匹配其量化版本和静态规格的 host bundle，也可将该子目录软链接到匹配的资源目录。

```bash
H3_HMM_1CHIP_DIR=/path/to/landscape_5s_1chip
H3_HMM_4CHIP_DIR=/path/to/landscape_5s_4chip

# 单芯 24 GB：仅使用 device 0，按 24 GB 方案轮换加载模型。
python3 demo_sol_h3.py \
  --hmm-dir "$H3_HMM_1CHIP_DIR" \
  --duration 5 --device-ids 0 --single-chip-memory-gib 24 \
  --references-file prompt_configs/references_5s_landscape_t2va_cyberpunk_shrine.json \
  --output output_landscape_5s_1chip_24g.mp4

# 单芯 48 GB：仅使用 device 0，采用 48 GB 加载方案。
python3 demo_sol_h3.py \
  --hmm-dir "$H3_HMM_1CHIP_DIR" \
  --duration 5 --device-ids 0 --single-chip-memory-gib 48 \
  --references-file prompt_configs/references_5s_landscape_t2va_cyberpunk_shrine.json \
  --output output_landscape_5s_1chip_48g.mp4

# 四芯 24 GB × 4：使用 device 0、1、2、3。
python3 demo_sol_h3.py \
  --hmm-dir "$H3_HMM_4CHIP_DIR" \
  --duration 5 --device-ids 0 1 2 3 \
  --references-file prompt_configs/references_5s_landscape_t2va_cyberpunk_shrine.json \
  --output output_landscape_5s_4chip.mp4
```

单芯当前仅支持 5s 横屏；四芯运行其他时长或方向时，需同时更换匹配的 host bundle、HMM、`--duration` 和请求 JSON。

默认输出为本示例目录的 `output_sol_h3_hmm.mp4`，重复运行前应归档已有结果或通过 `--output` 指定新文件。未指定 prompt 时，根据 bundle 的时长、方向和输入模式选择 `prompt_configs/` 中的默认 JSON。

默认文件名格式为 `references_<时长>s_<landscape|portrait>_<模式>_<场景>.json`，当前场景如下，模式字段使用小写：

| 规格 | T2VA | I2VA | L2VA | FL2VA | Ref2VA |
| --- | --- | --- | --- | --- | --- |
| 5s 横屏 | `cyberpunk_shrine` | `astronaut` | `mountain_gate` | `desert` | `fairyland` |
| 15s 横屏 | `underwater_temple` | `medusa` | `mermaid` | `cybercity` | `ancient_lady` |
| 5s 竖屏 | `mechanical_whale` | `glowing_mushroom` | `neon_alley` | `lake_thaw` | `steampunk_balloon` |
| 15s 竖屏 | `ink_crane` | `kitsune` | `coral_mermaid` | `tree_spring` | `aroma` |

`prompt_configs/` 保留这 20 份默认 JSON，所需素材位于同级 `assets/`。请求字段优先级为命令行参数、显式请求 JSON、对应模式的默认 JSON。

首尾帧条件分别使用 `--image`、`--last-image`。Ref2VA 使用 `--references-file` 或有序 `--references` JSON，不能与首尾帧混用。JSON 中的素材路径相对于 JSON 文件解析。

- `--ltx-audio-mode frozen|joint`：选择 LTX 音频潜变量策略；Ref2VA 默认 `joint`，其他模式使用 bundle 默认值（当前为 `frozen`）；最终输出音频仍是 H3 PCM。
- `--ltx-guide-policy midguide|none`：Ref2VA 默认 `midguide`，其他模式默认 `none`；midguide 仅适用于 Ref2VA。`none` 关闭中间引导，首尾帧条件仍生效。
- `--duration 5|15`：检查静态 bundle 的时长，不进行动态切换。
- `--interactive`：在同一输入模式内重复生成，可更新 prompt、seed 和该模式的参考素材；切换 T2VA/Ref2VA 等输入模式或静态规格需要重新启动。
- `--device-memory-budget-gib`：每芯模型内存预算，双芯、四芯默认为 `23.5` GiB；单芯 24/48 GB 档位分别默认为 `23.5`/`47.5` GiB。
- `--single-chip-memory-gib 24|48`：选择单芯 5s 横屏的加载方案，默认 `48`；单芯 24 GB 需显式传入 `--single-chip-memory-gib 24`。

`--device-ids` 指后摩设备 ID，默认 `0 1`，支持一、二、四个不同设备；HMM 必须与所选芯片数匹配。`CUDA_VISIBLE_DEVICES` 仅限制量化时可见的 CUDA GPU，二者不是同一组设备编号。

推理退出并释放模型后，基于 `postmo_engine.perf.PerfTracker` 报告打印阶段总览、逐模型平均时延和并行/后台细分表，时间单位为秒。
`--interactive` 在退出时汇总本次进程的所有请求。

| scope（省略 `sol_h3.` 前缀） | 计时范围 |
| --- | --- |
| `request` | 一次请求，包含预加载、生视频和该请求的清理；不含 CLI 和 Runtime 构造 |
| `preload` / `warmup` | 预加载（含首次预热）/ 预热操作；预热模型调用单独归入 `warmup.models.*` |
| `generation` | 生视频 wall time，含阶段模型轮换、预处理、推理、解码和 MP4 保存；不含预加载及最终清理 |
| `generation.before_h3_dit` | group A 加载、文本/参考条件准备、H3 模型切换及必要的 buffer 操作 |
| `generation.bridge_total` | bridge 模型切换、视频上采样/转换与音频解码/编码的总 wall time |
| `generation.draft` / `generation.refiner` | 完整 H3/LTX 阶段，每个请求各记录 1 次，包含初始化、全部迭代和结果整理 |
| `draft.step` / `refiner.step` | H3/LTX 单步，完整请求分别记录 4/3 次；包含 DiT 调用与 host solver 更新，不含阶段初始化和结果整理 |
| `models.<组件>.load` / `release` | 各实际模型的加载/释放，同组件的副本合并统计 |
| `lifecycle.<阶段>.load` / `release` | 按 `preload`、`generation`、`cleanup` 汇总模型加载/释放操作 |
| `models.<组件>.set_input` / `infer` / `get_output` | 输入准备与上传 / SDK 提交至同步完成 / 输出下载与校验 |
| `models.<组件>.call` | 完整单次调用，包含输入准备、推理及输出下载 |
| `host.*` | 对应 host/setup 代码块的完整 wall time，可能包含嵌套模型调用，不是独占 CPU 耗时 |
| `request.setup` / `request.cleanup` | 请求入口准备 / 本次请求的最终清理 |
| `exit_cleanup` | 进程退出时的兜底清理，不计入 `request` |
| `reference_video.wave` / `decoder.parallel.wave` | 每批并行参考视频编码/视频解码的 wall time |
| `next_resident.reload` / `next_resident.wait` | 后台 resident 重载执行 / 等待并接管重载结果 |

并行调用的 `infer` 包含等待收集的时间，不代表纯设备 kernel 时延。
模型调用、buffer 预取和嵌套 scope 的时间可能重叠，不能相加当成总耗时；生视频总耗时读取阶段总览中的 `Generation [wall]`。
总览的阶段行互不重叠；其下缩进的 `solver step [included]` 行已包含在对应阶段中，不能再次相加。`Other host/scheduling [derived]` 是总耗时减去阶段总耗时后的差额。阶段 `Count=1` 表示一次完整阶段，单步行分别显示 H3 的 4 次和 LTX 的 3 次迭代；交互模式按实际请求累计。
逐模型表的 `SubmitSyncAvg` 包含等待收集的时间，`CallAvg` 包含输入准备、推理和输出下载；`LoadSum`/`ReleaseSum` 及细分表是累计操作时间，可能与总览重叠，不能再次相加。

## 3 一键评估

`test.sh` 默认运行 demo，并下载所选规格的已发布 HMM 和默认 demo 素材。所有命令在本示例目录执行：

只有单独选择默认的 `demo` 步骤且未传 `--skip_download` 时，脚本会调用 `get_model.py --type hmm`。`all`、`quant,build,demo` 等组合使用本次量化、编译的产物，运行前需准备默认 JSON 引用的 `assets/` 素材；量化资产目录中的校准素材与这里的 demo 素材用途不同。

```bash
# 默认 5s 横屏双芯 demo。
./test.sh

# 下载原始权重和量化资产、组装输入、量化、编译、demo。
CUDA_VISIBLE_DEVICES=0 ./test.sh -s all

# 15s 竖屏双芯全流程。
CUDA_VISIBLE_DEVICES=0 ./test.sh -s all --resolution 768x1344 --duration 15s

# 只量化和编译；编译 jobs 使用 YAML 中的 8。
CUDA_VISIBLE_DEVICES=0 ./test.sh -s quant,build --resolution 1344x768 --duration 5s

# 已完整准备权重和资产时跳过下载。
CUDA_VISIBLE_DEVICES=0 ./test.sh -s quant,build --skip_download \
  -c configs/sol-h3-portrait-15s-768x1344.yml
```

| 参数 | 作用及默认值 |
| --- | --- |
| `-s/--step` | 默认 `demo`；支持 `quant`、`build`、`demo`、`all`，可逗号组合或重复传入 |
| `-name/--model_name` | 默认 `minimax-h3` |
| `-size/--model_size` | 默认 `33b` |
| `-c/--config` | 显式指定 HMATC YAML；也支持 `--config_path`、`--config-path` |
| `--resolution` | 默认 `1344x768`，支持 `768x1344` |
| `--duration` | 默认 `5s`，支持 `15s`，也接受 `5`、`15` |
| `--references-file` | 指定 demo 的 prompt/参考素材 JSON；也支持 `--references_file`。JSON 文件路径相对于本示例目录，内部素材路径相对于 JSON 文件 |
| `--skip_download` | 跳过下载；量化需准备原始权重、量化资产及路径索引，demo 需准备匹配的 HMM、host resources 和所用 JSON 的素材 |
| `-h/--help` | 查看帮助 |

显式 `--config` 优先，否则按分辨率、时长绑定配置。脚本使用同一配置完成下载、量化、编译和 demo。原始文件下载到已有软链接目录时仍应核对缓存与实际文件，不能仅凭目录存在认定下载完整。

`--resolution`、`--duration`、`--references-file` 均由 Sol-H3 自己的 `test.sh` 解析，设备 ID、内存预算等 demo 参数请直接传给 `demo_sol_h3.py`。

`test.sh` 可通过 `--references-file` 传入完整的 prompt/参考素材 JSON，仅作用于 demo 阶段；不指定时仍使用默认 JSON。时长和横竖屏由所选 HMATC 配置决定，JSON 请求须与该静态规格匹配。例如：

```bash
./test.sh -s demo --skip_download \
  -c configs/sol-h3-landscape-5s-1344x768.yml \
  --references-file prompt_configs/references_5s_landscape_ref2va_fairyland.json
```

自定义输出路径或后摩设备 ID 时，直接使用 `demo_sol_h3.py`。一键步骤会重复使用默认输出视频文件名，测试多组时需及时归档。指定 `--skip_download` 的运行不属于下载入口验证。

## 4 参考结果

### 4.1 运行日志示例

以下为 5s 横屏 T2VA、四芯场景的一次成功运行日志节选，已去除时间戳和日志定位前缀，省略重复信息及性能明细，输出路径做了简写。

```text
[HMM ABI] h3_denoiser_base: 9 inputs, chips=4, total_GiB=[10.998, 10.998, 10.998, 10.998]
[HMM ABI] h3_feature_00_50: 108 inputs, chips=2, total_GiB=[6.468, 6.471]
[HMM ABI] ltx_denoiser: 14 inputs, chips=4, total_GiB=[16.527, 16.578, 16.596, 16.511]
[Execution] decoder=parallel 4 instances; reference-video=batched (Ref2VA only); bridge=automatic chip-aware scheduling
[Mode] t2va; PyTorch host=cpu; model execution=HOUMO XH2
[LTX Audio] mode=frozen, frozen=True; final soundtrack=H3 PCM
[LTX Guide] policy=none
[Host Setup] t2va dependencies/resources ready
[Host Buffers] 2 configured buffer files; total=53.469 GiB; pipeline phase=preload
[Preload] 6 resident models; deferred=4-chip LTX and video decoders; estimated_GiB={0: 3.179, 1: 0.0, 2: 1.542, 3: 2.171}
[Preload] Resident=['h3_upscale_t42', 'h3_upscale_t20', 'h3_audio_decode', 'h3_text_refiner', 'h3_to_ltx', 'ltx_audio_encode']; group A=['h3_denoiser', 'h3_feature_00_50']; group B=['ltx_denoiser']; group C=video decoders
[Device Memory] resident preload/warmup complete; weight managers=shared; device-wide, SDK units=MB
[Stage] group_a_load started
[HMM] h3_denoiser_base loaded phase=generation source=buffer
[HMM] h3_feature_00_50 loaded phase=generation source=buffer
[Stage] group_a_load completed
[Stage] text started
[HMM] h3_feature_00_50 chunk start=0 valid_length=217
[HMM] h3_text_refiner completed
[Stage] text completed
[Buffer Pipeline] prefetch generation:B/C started
[Stage] draft started
[HMM] h3_denoiser step=0 started
[HMM] h3_denoiser completed
[HMM] h3_denoiser step=1 started
[HMM] h3_denoiser completed
[HMM] h3_denoiser step=2 started
[HMM] h3_denoiser completed
[HMM] h3_denoiser step=3 started
[HMM] h3_denoiser completed
[Stage] draft completed
[Stage] bridge_parallel started
[Bridge Parallel] three-way scheduling; t42=(0,) other_upscalers=[('h3_upscale_t20', (2,))] audio=[3]; shared chips are serialized
[HMM] h3_upscale_t20 completed (parallel)
[HMM] h3_upscale_t42 completed (parallel)
[HMM] h3_to_ltx completed (parallel)
[HMM] h3_audio_decode completed (parallel)
[HMM] ltx_audio_encode completed (parallel)
[Bridge Parallel] completed
[Stage] bridge_parallel completed
[Buffer Pipeline] prefetch joined
[Stage] model_switch started
[HMM] Released h3_feature_00_50
[HMM] Released h3_denoiser_base
[HMM] ltx_denoiser loaded phase=generation source=buffer
[Stage] model_switch completed
[Stage] refiner started
[HMM] ltx_denoiser step=0 started
[HMM] ltx_denoiser completed
[HMM] ltx_denoiser step=1 started
[HMM] ltx_denoiser completed
[HMM] ltx_denoiser step=2 started
[HMM] ltx_denoiser completed
[Stage] refiner completed
[Stage] decoder_model_switch started
[HMM] Released ltx_denoiser
[HMM] ltx_video_decode@0 loaded phase=generation source=buffer
[Stage] decoder_model_switch completed
[Stage] video_decode started
[CPU] Video decoder streamed blending enabled
[HMM] ltx_video_decode parallel started; devices=(0, 1, 2, 3); tiles=4; instances=4
[HMM] ltx_video_decode parallel completed
[CPU] Video decoder tile blending completed
[Stage] video_decode completed
[Stage] mux started
[Stage] mux completed
[Stage] decoder_release started
[Stage] decoder_release completed
[HMM] Released h3_upscale_t42
[HMM] Released ltx_audio_encode
{
  "output_path": ".../output.mp4"
}
Performance Summary: sol_h3 (PerfTracker; seconds)
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   342.672  342.672
  Preload, including warmup [wall]                1    59.630   59.630
  Generation [wall]                               1   281.458  281.458
  Request cleanup [wall]                          1     1.505    1.505
Process-exit cleanup [wall, outside request]      1     0.106    0.106
```

生成完成后会打印视频输出路径和性能汇总，随后正常退出。不同规格和部署方式的模型分配、耗时以实际运行日志为准。

### 4.2 性能结果

#### 四芯：24 GB × 4 / 双芯：24 GB × 2，1.4 GHz

T2VA/FL2VA 使用 `frozen + none`，Ref2VA 使用 `joint + midguide`。

单位：秒，保留 3 位小数。请求包含预加载、生视频和请求清理；生视频不含预加载与最终清理。H3/LTX 单次均值取 PerfTracker 的 `CallAvg`，包含输入准备、推理和输出下载，不含预热。

| 规格 | T2VA 生视频 | FL2VA 生视频 | REF2VA 生视频 | H3 Base 单次均值 | H3 Ref 单次均值 | LTX 单次均值 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **双芯：24 GB × 2，1.4 GHz** | | | | | | |
| 5s 横屏 | 310.271 | 310.708 | 598.774 | 32.452 | 98.133 | 42.343 |
| 5s 竖屏 | 311.327 | 309.907 | 597.995 | 32.263 | 98.114 | 42.270 |
| 15s 横屏 | 1408.888 | 1408.146 | 1899.932 | 151.613 | 269.483 | 208.892 |
| 15s 竖屏 | 1392.378 | 1399.268 | 1894.978 | 151.533 | 269.515 | 209.028 |
| **四芯：24 GB × 4，1.4 GHz** | | | | | | |
| 5s 横屏 | 273.918 | 278.592 | 479.859 | 28.846 | 73.299 | 35.866 |
| 5s 竖屏 | 273.091 | 266.455 | 478.797 | 26.033 | 73.277 | 35.912 |
| 15s 横屏 | 1271.830 | 1258.379 | 1536.399 | 131.759 | 193.851 | 185.493 |
| 15s 竖屏 | 1163.683 | 1157.310 | 1466.137 | 122.659 | 193.808 | 165.805 |

H3 Base 单次均值为 T2VA、FL2VA 两个场景原始单次均值的等权平均；H3 Ref 单次均值对应 REF2VA。LTX 单次均值为 T2VA、FL2VA、REF2VA 三个场景原始单次均值的等权平均。各场景调用次数相同；汇总值按原表数据计算并保留 3 位小数，各场景明细保留在下方性能表中。

<!-- sol-h3-two-chip-perf-details:start -->
##### 双芯各场景的 PerfTracker 完整性能表

<details>
<summary>双芯 · 5s 横屏 T2VA · references_5s_landscape_t2va_cyberpunk_shrine.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   356.378  356.378
  Request setup [wall]                            1     0.057    0.057
  Preload, including warmup [wall]                1    44.769   44.769
  Generation [wall]                               1   310.271  310.271
    Before H3 DiT                                 1    13.552   13.552
    H3 draft stage [wall]                         1   129.931  129.931
      H3 solver step [included]                   4   129.882   32.470
    Bridge (video + audio)                        1     7.470    7.470
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    11.961   11.961
    LTX refinement stage [wall]                   1   127.694  127.694
      LTX solver step [included]                  3   126.993   42.331
    Switch to decoder                             1     1.074    1.074
    Video decode + host blending                  1    15.323   15.323
    MP4 encoding/mux                              1     2.639    2.639
    Release decoder                               1     0.608    0.608
    Other host/scheduling [derived]               1     0.020    0.020
  Request cleanup [wall]                          1     1.280    1.280
Process-exit cleanup [wall, outside request]      1     0.107    0.107

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       1.048          0.201        0.001             5.381         0.003       5.385
h3_denoiser_base          4       8.157          0.393        0.120            32.329         0.010      32.459
h3_feature_00_50          2       2.994          0.467        0.077             0.247         0.003       0.328
h3_text_refiner_base      1       0.355          0.251        0.062             0.111         0.018       0.191
h3_to_ltx                 1       0.112          0.201        0.062             0.694         0.040       0.796
h3_upscale_t20            1       0.367          0.203        0.008             2.004         0.012       2.023
h3_upscale_t42            1       0.859          0.214        0.016             4.084         0.015       4.116
ltx_audio_encode          1       0.015          0.205        0.001             0.010         0.001       0.012
ltx_denoiser              3      11.567          0.512        0.838            41.466         0.017      42.321
ltx_video_decode          4       0.560          0.497        0.008             6.345         0.353       6.706

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    5          2.403   0.481
Generation model loads [sum]                 6         23.635   3.939
Generation model releases [sum]              6          2.121   0.354
Cleanup model releases [sum]                 5          1.024   0.205
File prefetch [worker sum]                   2         68.427  34.213
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               2         13.960   6.980
Qwen cache reset/upload [wall sum]           1          0.346   0.346
Decoder CPU buffers [wall sum]               1          0.182   0.182
Decoder CPU blending [wall sum]              4          0.279   0.070
Decoder CPU uint8 conversion [wall sum]      1          1.105   1.105

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 5s 横屏 FL2VA · references_5s_landscape_fl2va_desert.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   357.419  357.419
  Request setup [wall]                            1     0.058    0.058
  Preload, including warmup [wall]                1    45.126   45.126
  Generation [wall]                               1   310.708  310.708
    Before H3 DiT                                 1    14.422   14.422
    H3 draft stage [wall]                         1   129.941  129.941
      H3 solver step [included]                   4   129.827   32.457
    Bridge (video + audio)                        1     7.475    7.475
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    10.086   10.086
    LTX refinement stage [wall]                   1   128.484  128.484
      LTX solver step [included]                  3   127.083   42.361
    Switch to decoder                             1     1.243    1.243
    Video decode + host blending                  1    15.523   15.523
    MP4 encoding/mux                              1     2.906    2.906
    Release decoder                               1     0.609    0.609
    Other host/scheduling [derived]               1     0.019    0.019
  Request cleanup [wall]                          1     1.527    1.527
Process-exit cleanup [wall, outside request]      1     0.097    0.097

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       0.901          0.200        0.001             5.380         0.003       5.384
h3_denoiser_base                           4       6.535          0.494        0.115            32.321         0.008      32.444
h3_feature_00_50                           4       2.874          0.457        0.090             0.248         0.005       0.344
h3_reference_encode_base_t1_h384_w672      2       0.035          0.238        0.017             0.192         0.002       0.211
h3_text_refiner_base                       1       0.292          0.242        0.119             0.111         0.017       0.247
h3_to_ltx                                  1       0.112          0.198        0.055             0.694         0.042       0.791
h3_upscale_t20                             1       0.381          0.199        0.009             2.008         0.006       2.023
h3_upscale_t42                             1       0.797          0.218        0.021             4.082         0.018       4.121
h3_visual_p1280                            2       0.441          0.235        0.016             0.153         0.013       0.182
ltx_audio_encode                           1       0.014          0.200        0.002             0.010         0.001       0.013
ltx_denoiser                               3       9.591          0.499        0.871            41.462         0.018      42.351
ltx_image_encode                           2       0.287          0.202        0.045             0.286         0.011       0.342
ltx_video_decode                           4       0.743          0.499        0.008             6.380         0.359       6.747

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    6          2.492   0.415
Generation model loads [sum]                 8         20.511   2.564
Generation model releases [sum]              8          2.665   0.333
Cleanup model releases [sum]                 6          1.216   0.203
File prefetch [worker sum]                   2         67.574  33.787
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               2         14.158   7.079
Qwen cache reset/upload [wall sum]           1          0.223   0.223
Decoder CPU buffers [wall sum]               1          0.188   0.188
Decoder CPU blending [wall sum]              4          0.419   0.105
Decoder CPU uint8 conversion [wall sum]      1          1.103   1.103

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 5s 横屏 REF2VA · references_5s_landscape_ref2va_fairyland.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   646.049  646.049
  Request setup [wall]                            1     0.058    0.058
  Preload, including warmup [wall]                1    45.339   45.339
  Generation [wall]                               1   598.774  598.774
    Before H3 DiT                                 1    39.797   39.797
    H3 draft stage [wall]                         1   392.758  392.758
      H3 solver step [included]                   4   392.635   98.159
    Bridge (video + audio)                        1     7.481    7.481
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    10.928   10.928
    LTX refinement stage [wall]                   1   127.472  127.472
      LTX solver step [included]                  3   127.114   42.371
    Switch to decoder                             1     1.460    1.460
    Video decode + host blending                  1    15.682   15.682
    MP4 encoding/mux                              1     2.514    2.514
    Release decoder                               1     0.653    0.653
    Other host/scheduling [derived]               1     0.029    0.029
  Request cleanup [wall]                          1     1.879    1.879
Process-exit cleanup [wall, outside request]      1     0.173    0.173

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       0.922          0.320        0.001             5.381         0.013       5.396
h3_denoiser_ref                            4       7.527          0.415        0.175            97.944         0.015      98.133
h3_feature_00_50                          11       2.987          0.251        0.091             0.269         0.005       0.365
h3_reference_audio_encode                  2       0.141          0.244        0.009             0.308         0.001       0.318
h3_reference_encode_base_t1_h384_w672      0       0.034          0.247            -                 -             -           -
h3_reference_encode_ref_t17_h384_w672      7       1.401          0.452        0.164             2.494         0.005       2.663
h3_reference_encode_ref_t1_h448_w672       1       0.035          0.250        0.021             0.222         0.002       0.246
h3_reference_encode_ref_t1_h512_w512       1       0.035          0.247        0.018             0.159         0.002       0.180
h3_reference_encode_ref_t1_h672_w448       1       0.036          0.248        0.020             0.215         0.007       0.242
h3_text_refiner_ref                        1       0.490          0.246        0.189             0.267         0.047       0.504
h3_to_ltx                                  1       0.109          0.332        0.046             0.694         0.052       0.792
h3_upscale_t20                             1       0.347          0.259        0.008             2.007         0.010       2.026
h3_upscale_t42                             1       0.843          0.240        0.020             4.082         0.026       4.128
h3_visual_p1280                            8       0.426          0.241        0.017             0.153         0.017       0.188
ltx_audio_encode                           1       0.015          0.342        0.002             0.009         0.000       0.011
ltx_denoiser                               3      10.513          0.555        0.902            41.441         0.014      42.357
ltx_video_decode                           4       0.903          0.536        0.007             6.390         0.401       6.798

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    5          2.238   0.448
Generation model loads [sum]                14         24.527   1.752
Generation model releases [sum]             14          3.932   0.281
Cleanup model releases [sum]                 5          1.493   0.299
File prefetch [worker sum]                   2         69.029  34.514
File prefetch join [wall]                    2          0.000   0.000
Reference-video waves [wall sum]             4         11.148   2.787
Video-decoder waves [wall sum]               2         14.241   7.121
Qwen cache reset/upload [wall sum]           1          0.363   0.363
Decoder CPU buffers [wall sum]               1          0.187   0.187
Decoder CPU blending [wall sum]              4          0.346   0.087
Decoder CPU uint8 conversion [wall sum]      1          1.165   1.165

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 5s 竖屏 T2VA · references_5s_portrait_t2va_mechanical_whale.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   358.827  358.827
  Request setup [wall]                            1     0.056    0.056
  Preload, including warmup [wall]                1    46.036   46.036
  Generation [wall]                               1   311.327  311.327
    Before H3 DiT                                 1    12.551   12.551
    H3 draft stage [wall]                         1   129.163  129.163
      H3 solver step [included]                   4   129.110   32.278
    Bridge (video + audio)                        1     7.584    7.584
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    11.818   11.818
    LTX refinement stage [wall]                   1   128.463  128.463
      LTX solver step [included]                  3   127.538   42.513
    Switch to decoder                             1     2.390    2.390
    Video decode + host blending                  1    16.225   16.225
    MP4 encoding/mux                              1     2.501    2.501
    Release decoder                               1     0.600    0.600
    Other host/scheduling [derived]               1     0.031    0.031
  Request cleanup [wall]                          1     1.408    1.408
Process-exit cleanup [wall, outside request]      1     0.110    0.110

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       2.048          0.224        0.001             5.337         0.011       5.349
h3_denoiser_base          4       6.608          0.365        0.154            32.102         0.009      32.265
h3_feature_00_50          3       3.084          0.462        0.090             0.248         0.003       0.342
h3_text_refiner_base      1       0.366          0.247        0.065             0.111         0.024       0.200
h3_to_ltx                 1       0.131          0.225        0.060             0.724         0.055       0.839
h3_upscale_t20            1       0.367          0.224        0.006             2.136         0.026       2.169
h3_upscale_t42            1       0.815          0.236        0.011             4.565         0.018       4.594
ltx_audio_encode          1       0.015          0.224        0.001             0.010         0.000       0.011
ltx_denoiser              3      11.453          0.461        1.244            41.240         0.013      42.498
ltx_video_decode          4       1.928          0.486        0.012             5.628         0.399       6.039

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    5          3.377   0.675
Generation model loads [sum]                 6         23.439   3.907
Generation model releases [sum]              6          2.021   0.337
Cleanup model releases [sum]                 5          1.133   0.227
File prefetch [worker sum]                   2         69.035  34.518
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               2         12.766   6.383
Qwen cache reset/upload [wall sum]           1          0.381   0.381
Decoder CPU buffers [wall sum]               1          0.306   0.306
Decoder CPU blending [wall sum]              4          0.378   0.095
Decoder CPU uint8 conversion [wall sum]      1          3.050   3.050

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 5s 竖屏 FL2VA · references_5s_portrait_fl2va_lake_thaw.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   358.750  358.750
  Request setup [wall]                            1     0.058    0.058
  Preload, including warmup [wall]                1    47.239   47.239
  Generation [wall]                               1   309.907  309.907
    Before H3 DiT                                 1    14.914   14.914
    H3 draft stage [wall]                         1   129.175  129.175
      H3 solver step [included]                   4   129.114   32.279
    Bridge (video + audio)                        1     7.578    7.578
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    10.302   10.302
    LTX refinement stage [wall]                   1   128.043  128.043
      LTX solver step [included]                  3   126.559   42.186
    Switch to decoder                             1     2.012    2.012
    Video decode + host blending                  1    14.554   14.554
    MP4 encoding/mux                              1     2.707    2.707
    Release decoder                               1     0.593    0.593
    Other host/scheduling [derived]               1     0.029    0.029
  Request cleanup [wall]                          1     1.546    1.546
Process-exit cleanup [wall, outside request]      1     0.105    0.105

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.998          0.195        0.001             5.336         0.009       5.347
h3_denoiser_base                           4       6.615          0.426        0.152            32.090         0.018      32.261
h3_feature_00_50                           4       3.122          0.446        0.079             0.250         0.003       0.332
h3_reference_encode_base_t1_h672_w384      2       0.034          0.225        0.017             0.184         0.001       0.203
h3_text_refiner_base                       1       0.401          0.229        0.113             0.111         0.038       0.262
h3_to_ltx                                  1       0.117          0.215        0.055             0.723         0.041       0.820
h3_upscale_t20                             1       0.378          0.192        0.009             2.136         0.019       2.165
h3_upscale_t42                             1       0.963          0.207        0.019             4.559         0.022       4.601
h3_visual_p1280                            2       0.233          0.228        0.014             0.164         0.016       0.194
ltx_audio_encode                           1       0.015          0.211        0.002             0.010         0.000       0.012
ltx_denoiser                               3       9.876          0.464        0.955            41.203         0.016      42.175
ltx_image_encode                           2       0.303          0.205        0.049             0.284         0.003       0.336
ltx_video_decode                           4       1.546          0.489        0.007             5.609         0.364       5.980

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    6          3.775   0.629
Generation model loads [sum]                 8         21.827   2.728
Generation model releases [sum]              8          2.507   0.313
Cleanup model releases [sum]                 6          1.225   0.204
File prefetch [worker sum]                   2         68.550  34.275
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               2         12.542   6.271
Qwen cache reset/upload [wall sum]           1          0.366   0.366
Decoder CPU buffers [wall sum]               1          0.326   0.326
Decoder CPU blending [wall sum]              4          0.293   0.073
Decoder CPU uint8 conversion [wall sum]      1          1.593   1.593

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 5s 竖屏 REF2VA · references_5s_portrait_ref2va_steampunk_balloon.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   646.896  646.896
  Request setup [wall]                            1     0.061    0.061
  Preload, including warmup [wall]                1    47.324   47.324
  Generation [wall]                               1   597.995  597.995
    Before H3 DiT                                 1    40.298   40.298
    H3 draft stage [wall]                         1   392.612  392.612
      H3 solver step [included]                   4   392.549   98.137
    Bridge (video + audio)                        1     7.561    7.561
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    10.292   10.292
    LTX refinement stage [wall]                   1   126.956  126.956
      LTX solver step [included]                  3   126.449   42.150
    Switch to decoder                             1     2.105    2.105
    Video decode + host blending                  1    14.967   14.967
    MP4 encoding/mux                              1     2.475    2.475
    Release decoder                               1     0.689    0.689
    Other host/scheduling [derived]               1     0.040    0.040
  Request cleanup [wall]                          1     1.515    1.515
Process-exit cleanup [wall, outside request]      1     0.129    0.129

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.951          0.216        0.001             5.335         0.003       5.339
h3_denoiser_ref                            4       7.851          0.461        0.172            97.927         0.014      98.114
h3_feature_00_50                           9       3.046          0.226        0.079             0.264         0.004       0.347
h3_reference_audio_encode                  2       0.131          0.222        0.007             0.376         0.000       0.384
h3_reference_encode_base_t1_h672_w384      1       0.033          0.248        0.016             0.184         0.002       0.202
h3_reference_encode_ref_t17_h672_w384      6       0.827          0.387        0.151             4.705         0.009       4.865
h3_reference_encode_ref_t1_h384_w672       0       0.034          0.248            -                 -             -           -
h3_reference_encode_ref_t1_h448_w672       0       0.034          0.224            -                 -             -           -
h3_reference_encode_ref_t1_h512_w512       1       0.031          0.233        0.013             0.156         0.001       0.171
h3_reference_encode_ref_t1_h672_w448       0       0.036          0.222            -                 -             -           -
h3_text_refiner_ref                        1       0.438          0.225        0.184             0.269         0.072       0.525
h3_to_ltx                                  1       0.120          0.245        0.055             0.724         0.041       0.819
h3_upscale_t20                             1       0.356          0.221        0.010             2.132         0.019       2.161
h3_upscale_t42                             1       0.859          0.246        0.019             4.564         0.030       4.613
h3_visual_p1280                            7       0.213          0.222        0.018             0.164         0.013       0.195
ltx_audio_encode                           1       0.015          0.247        0.002             0.010         0.001       0.013
ltx_denoiser                               3       9.830          0.506        0.893            41.232         0.012      42.137
ltx_video_decode                           4       1.598          0.574        0.008             5.660         0.401       6.069

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    5          3.302   0.660
Generation model loads [sum]                15         24.102   1.607
Generation model releases [sum]             15          4.000   0.267
Cleanup model releases [sum]                 5          1.175   0.235
File prefetch [worker sum]                   2         69.237  34.618
File prefetch join [wall]                    2          0.000   0.000
Reference-video waves [wall sum]             3         15.014   5.005
Video-decoder waves [wall sum]               2         12.889   6.445
Qwen cache reset/upload [wall sum]           1          0.336   0.336
Decoder CPU buffers [wall sum]               1          0.246   0.246
Decoder CPU blending [wall sum]              4          0.501   0.125
Decoder CPU uint8 conversion [wall sum]      1          1.734   1.734

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 15s 横屏 T2VA · references_15s_landscape_t2va_underwater_temple.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1451.113  1451.113
  Request setup [wall]                            1     0.058     0.058
  Preload, including warmup [wall]                1    41.980    41.980
  Generation [wall]                               1  1408.888  1408.888
    Before H3 DiT                                 1    14.058    14.058
    H3 draft stage [wall]                         1   606.557   606.557
      H3 solver step [included]                   4   606.502   151.625
    Bridge (video + audio)                        1    24.866    24.866
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    14.236    14.236
    LTX refinement stage [wall]                   1   628.419   628.419
      LTX solver step [included]                  3   626.520   208.840
    Switch to decoder                             1     0.486     0.486
    Video decode + host blending                  1   111.338   111.338
    MP4 encoding/mux                              1     8.624     8.624
    Release decoder                               1     0.277     0.277
    Other host/scheduling [derived]               1     0.027     0.027
  Request cleanup [wall]                          1     0.187     0.187
Process-exit cleanup [wall, outside request]      1     0.149     0.149

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       2.116          0.379        0.002            17.461         0.019      17.482
h3_denoiser_base          4       9.132          0.441        0.171           151.414         0.022     151.607
h3_feature_00_50          1       3.158          0.421        0.037             0.244         0.003       0.284
h3_text_refiner_base      1       0.391          0.229        0.059             0.110         0.026       0.196
h3_to_ltx                 1       0.139          0.232        0.098             1.969         0.110       2.177
h3_upscale_t26            1       0.394          0.223        0.005             2.734         0.010       2.749
h3_upscale_t42            1       0.701          0.229        0.009             4.084         0.026       4.119
h3_upscale_t52            2       0.749          0.228        0.024             5.607         0.029       5.660
ltx_audio_encode          1       0.016          0.225        0.002             0.024         0.001       0.027
ltx_denoiser              3      12.719          0.486        2.363           206.433         0.025     208.821
ltx_video_decode_t16      4       0.718          0.323        0.008             6.344         0.415       6.767
ltx_video_decode_t17      8       0.856          0.384        0.006             7.325         0.432       7.763
ltx_video_decode_t8       4       0.258          0.416        0.005             2.592         0.117       2.714

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Generation model loads [sum]           13         31.346   2.411
Generation model releases [sum]        13          4.217   0.324
File prefetch [worker sum]              2         72.635  36.318
File prefetch join [wall]               3          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.169   0.169

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 15s 横屏 FL2VA · references_15s_landscape_fl2va_cybercity.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1451.972  1451.972
  Request setup [wall]                            1     0.058     0.058
  Preload, including warmup [wall]                1    43.546    43.546
  Generation [wall]                               1  1408.146  1408.146
    Before H3 DiT                                 1    15.276    15.276
    H3 draft stage [wall]                         1   606.696   606.696
      H3 solver step [included]                   4   606.576   151.644
    Bridge (video + audio)                        1    25.118    25.118
    Wait for B/C buffers                          1     0.000     0.000
    LTX keyframe encoding                         1     1.005     1.005
    Switch to LTX                                 1    12.704    12.704
    LTX refinement stage [wall]                   1   628.514   628.514
      LTX solver step [included]                  3   627.272   209.091
    Switch to decoder                             1     0.531     0.531
    Video decode + host blending                  1   109.133   109.133
    MP4 encoding/mux                              1     8.856     8.856
    Release decoder                               1     0.290     0.290
    Other host/scheduling [derived]               1     0.024     0.024
  Request cleanup [wall]                          1     0.221     0.221
Process-exit cleanup [wall, outside request]      1     0.143     0.143

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       2.016          0.441        0.002            17.459         0.018      17.479
h3_denoiser_base                           4       6.936          0.481        0.184           151.410         0.026     151.619
h3_feature_00_50                           4       3.199          0.386        0.079             0.249         0.006       0.334
h3_reference_encode_base_t1_h384_w672      2       0.034          0.252        0.016             0.184         0.002       0.202
h3_text_refiner_base                       1       0.344          0.248        0.111             0.111         0.014       0.237
h3_to_ltx                                  1       0.132          0.248        0.109             1.969         0.108       2.187
h3_upscale_t26                             1       0.411          0.245        0.009             2.734         0.009       2.752
h3_upscale_t42                             1       0.643          0.229        0.016             4.083         0.013       4.112
h3_upscale_t52                             2       0.833          0.223        0.026             5.609         0.029       5.665
h3_visual_p1280                            2       0.249          0.250        0.014             0.159         0.014       0.187
ltx_audio_encode                           1       0.013          0.247        0.003             0.024         0.003       0.030
ltx_denoiser                               3      10.831          0.530        2.450           206.601         0.020     209.072
ltx_image_encode                           2       0.271          0.238        0.044             0.285         0.002       0.331
ltx_video_decode_t16                       4       0.772          0.346        0.009             6.340         0.405       6.754
ltx_video_decode_t17                       8       0.765          0.310        0.008             7.324         0.433       7.765
ltx_video_decode_t8                        4       0.296          0.413        0.006             2.594         0.122       2.722

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Generation model loads [sum]           16         27.744   1.734
Generation model releases [sum]        16          5.089   0.318
File prefetch [worker sum]              2         74.385  37.192
File prefetch join [wall]               3          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.336   0.336

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 15s 横屏 REF2VA · references_15s_landscape_ref2va_ancient_lady.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1943.046  1943.046
  Request setup [wall]                            1     0.061     0.061
  Preload, including warmup [wall]                1    42.847    42.847
  Generation [wall]                               1  1899.932  1899.932
    Before H3 DiT                                 1    41.976    41.976
    H3 draft stage [wall]                         1  1078.160  1078.160
      H3 solver step [included]                   4  1078.046   269.512
    Bridge (video + audio)                        1    24.451    24.451
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    13.247    13.247
    LTX refinement stage [wall]                   1   627.645   627.645
      LTX solver step [included]                  3   626.417   208.806
    Switch to decoder                             1     0.424     0.424
    Video decode + host blending                  1   107.456   107.456
    MP4 encoding/mux                              1     6.271     6.271
    Release decoder                               1     0.253     0.253
    Other host/scheduling [derived]               1     0.050     0.050
  Request cleanup [wall]                          1     0.206     0.206
Process-exit cleanup [wall, outside request]      1     0.112     0.112

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.659          0.508        0.001            17.469         0.017      17.488
h3_denoiser_ref                            4       7.383          0.492        0.243           269.224         0.016     269.483
h3_feature_00_50                          12       3.983          0.241        0.095             0.271         0.003       0.369
h3_reference_audio_encode                  2       0.164          0.246        0.009             0.376         0.001       0.386
h3_reference_encode_base_t1_h384_w672      1       0.033          0.237        0.014             0.188         0.003       0.205
h3_reference_encode_ref_t17_h384_w672      6       1.013          0.425        0.142             4.513         0.005       4.660
h3_reference_encode_ref_t1_h448_w672       0       0.035          0.248            -                 -             -           -
h3_reference_encode_ref_t1_h512_w512       1       0.034          0.238        0.019             0.154         0.002       0.175
h3_reference_encode_ref_t1_h672_w448       1       0.035          0.235        0.026             0.218         0.002       0.246
h3_text_refiner_ref                        1       0.416          0.243        0.187             0.237         0.078       0.502
h3_to_ltx                                  1       0.152          0.334        0.121             1.971         0.103       2.196
h3_upscale_t26                             1       0.531          0.312        0.011             2.733         0.020       2.764
h3_upscale_t42                             1       0.603          0.337        0.019             4.080         0.029       4.129
h3_upscale_t52                             2       0.643          0.331        0.023             5.607         0.015       5.646
h3_visual_p1280                            8       0.213          0.247        0.017             0.159         0.014       0.191
ltx_audio_encode                           1       0.017          0.251        0.004             0.024         0.002       0.029
ltx_denoiser                               3      11.174          0.424        2.251           206.523         0.009     208.784
ltx_video_decode_t16                       4       0.667          0.236        0.009             6.325         0.405       6.738
ltx_video_decode_t17                       8       0.843          0.235        0.007             7.322         0.418       7.746
ltx_video_decode_t8                        4       0.305          0.276        0.006             2.594         0.130       2.730

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Generation model loads [sum]           21         29.906   1.424
Generation model releases [sum]        21          6.097   0.290
File prefetch [worker sum]              2         73.622  36.811
File prefetch join [wall]               3          0.000   0.000
Reference-video waves [wall sum]        3         14.362   4.787
Qwen cache reset/upload [wall sum]      1          0.345   0.345

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 15s 竖屏 T2VA · references_15s_portrait_t2va_ink_crane.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1434.369  1434.369
  Request setup [wall]                            1     0.056     0.056
  Preload, including warmup [wall]                1    41.793    41.793
  Generation [wall]                               1  1392.378  1392.378
    Before H3 DiT                                 1    10.772    10.772
    H3 draft stage [wall]                         1   606.242   606.242
      H3 solver step [included]                   4   606.193   151.548
    Bridge (video + audio)                        1    25.683    25.683
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    11.875    11.875
    LTX refinement stage [wall]                   1   628.931   628.931
      LTX solver step [included]                  3   627.007   209.002
    Switch to decoder                             1     0.398     0.398
    Video decode + host blending                  1   100.763   100.763
    MP4 encoding/mux                              1     7.443     7.443
    Release decoder                               1     0.242     0.242
    Other host/scheduling [derived]               1     0.029     0.029
  Request cleanup [wall]                          1     0.143     0.143
Process-exit cleanup [wall, outside request]      1     0.091     0.091

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       3.597          0.273        0.002            16.066         0.005      16.072
h3_denoiser_base          4       6.164          0.388        0.153           151.369         0.010     151.532
h3_feature_00_50          1       2.878          0.322        0.076             0.243         0.003       0.322
h3_text_refiner_base      1       0.332          0.181        0.062             0.101         0.017       0.180
h3_to_ltx                 1       1.175          0.178        0.107             1.973         0.094       2.175
h3_upscale_t26            1       0.278          0.178        0.006             3.020         0.009       3.034
h3_upscale_t42            1       0.397          0.191        0.009             4.571         0.015       4.596
h3_upscale_t52            2       0.656          0.178        0.025             5.602         0.018       5.645
ltx_audio_encode          1       0.016          0.178        0.002             0.029         0.001       0.033
ltx_denoiser              3      10.698          0.398        2.452           206.515         0.016     208.983
ltx_video_decode_t16      4       1.050          0.242        0.007             5.364         0.397       5.769
ltx_video_decode_t17      8       1.115          0.227        0.007             6.992         0.409       7.407
ltx_video_decode_t8       4       0.371          0.260        0.005             2.111         0.094       2.210

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Generation model loads [sum]           13         28.726   2.210
Generation model releases [sum]        13          3.195   0.246
File prefetch [worker sum]              2         72.442  36.221
File prefetch join [wall]               3          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.318   0.318

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 15s 竖屏 FL2VA · references_15s_portrait_fl2va_tree_spring.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1441.167  1441.167
  Request setup [wall]                            1     0.054     0.054
  Preload, including warmup [wall]                1    41.642    41.642
  Generation [wall]                               1  1399.268  1399.268
    Before H3 DiT                                 1    15.969    15.969
    H3 draft stage [wall]                         1   606.253   606.253
      H3 solver step [included]                   4   606.187   151.547
    Bridge (video + audio)                        1    26.419    26.419
    Wait for B/C buffers                          1     0.000     0.000
    LTX keyframe encoding                         1     0.981     0.981
    Switch to LTX                                 1    11.976    11.976
    LTX refinement stage [wall]                   1   628.066   628.066
      LTX solver step [included]                  3   626.157   208.719
    Switch to decoder                             1     0.440     0.440
    Video decode + host blending                  1   101.928   101.928
    MP4 encoding/mux                              1     6.970     6.970
    Release decoder                               1     0.222     0.222
    Other host/scheduling [derived]               1     0.043     0.043
  Request cleanup [wall]                          1     0.204     0.204
Process-exit cleanup [wall, outside request]      1     0.119     0.119

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       3.671          0.395        0.002            16.070         0.005      16.077
h3_denoiser_base                           4       6.160          0.401        0.155           151.372         0.007     151.534
h3_feature_00_50                           4       5.106          0.358        0.077             0.247         0.003       0.326
h3_reference_encode_base_t1_h672_w384      2       0.033          0.196        0.013             0.184         0.001       0.198
h3_text_refiner_base                       1       0.338          0.197        0.102             0.102         0.030       0.234
h3_to_ltx                                  1       1.251          0.196        0.114             1.974         0.105       2.194
h3_upscale_t26                             1       0.288          0.196        0.011             3.024         0.010       3.045
h3_upscale_t42                             1       0.530          0.197        0.017             4.568         0.015       4.600
h3_upscale_t52                             2       0.812          0.196        0.025             5.599         0.022       5.647
h3_visual_p1280                            2       0.207          0.196        0.014             0.148         0.011       0.173
ltx_audio_encode                           1       0.014          0.196        0.004             0.029         0.001       0.035
ltx_denoiser                               3      10.403          0.440        2.242           206.454         0.009     208.705
ltx_image_encode                           2       0.223          0.196        0.043             0.285         0.002       0.330
ltx_video_decode_t16                       4       0.789          0.242        0.007             5.366         0.385       5.759
ltx_video_decode_t17                       8       0.850          0.236        0.006             6.994         0.411       7.411
ltx_video_decode_t8                        4       0.293          0.269        0.005             2.112         0.104       2.222

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Generation model loads [sum]           16         30.972   1.936
Generation model releases [sum]        16          4.109   0.257
File prefetch [worker sum]              2         73.139  36.570
File prefetch join [wall]               3          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.320   0.320

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>双芯 · 15s 竖屏 REF2VA · references_15s_portrait_ref2va_aroma.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1937.689  1937.689
  Request setup [wall]                            1     0.054     0.054
  Preload, including warmup [wall]                1    42.461    42.461
  Generation [wall]                               1  1894.978  1894.978
    Before H3 DiT                                 1    40.344    40.344
    H3 draft stage [wall]                         1  1078.286  1078.286
      H3 solver step [included]                   4  1078.170   269.542
    Bridge (video + audio)                        1    24.973    24.973
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    12.112    12.112
    LTX refinement stage [wall]                   1   632.631   632.631
      LTX solver step [included]                  3   628.257   209.419
    Switch to decoder                             1     0.415     0.415
    Video decode + host blending                  1    99.340    99.340
    MP4 encoding/mux                              1     6.608     6.608
    Release decoder                               1     0.234     0.234
    Other host/scheduling [derived]               1     0.034     0.034
  Request cleanup [wall]                          1     0.196     0.196
Process-exit cleanup [wall, outside request]      1     0.098     0.098

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       2.995          0.349        0.002            16.066         0.003      16.071
h3_denoiser_ref                            4       6.954          0.409        0.199           269.305         0.010     269.515
h3_feature_00_50                          13       2.929          0.187        0.079             0.273         0.002       0.354
h3_reference_audio_encode                  2       0.104          0.185        0.009             0.376         0.001       0.385
h3_reference_encode_base_t1_h672_w384      0       0.033          0.184            -                 -             -           -
h3_reference_encode_ref_t17_h672_w384      6       0.751          0.357        0.141             4.716         0.002       4.858
h3_reference_encode_ref_t1_h384_w672       0       0.030          0.185            -                 -             -           -
h3_reference_encode_ref_t1_h448_w672       0       0.033          0.184            -                 -             -           -
h3_reference_encode_ref_t1_h512_w512       0       0.030          0.184            -                 -             -           -
h3_reference_encode_ref_t1_h672_w448       3       0.034          0.185        0.016             0.217         0.001       0.235
h3_text_refiner_ref                        1       0.363          0.187        0.195             0.237         0.068       0.500
h3_to_ltx                                  1       0.965          0.185        0.112             1.972         0.095       2.179
h3_upscale_t26                             1       0.267          0.185        0.010             3.020         0.011       3.040
h3_upscale_t42                             1       0.396          0.186        0.016             4.558         0.016       4.590
h3_upscale_t52                             2       0.725          0.185        0.024             5.604         0.022       5.651
h3_visual_p1280                            8       0.195          0.184        0.017             0.148         0.015       0.180
ltx_audio_encode                           1       0.013          0.185        0.004             0.029         0.001       0.035
ltx_denoiser                               3      10.838          0.415        3.006           206.380         0.011     209.397
ltx_video_decode_t16                       4       0.922          0.244        0.008             5.365         0.392       5.765
ltx_video_decode_t17                       8       0.977          0.315        0.007             6.995         0.407       7.409
ltx_video_decode_t8                        4       0.379          0.277        0.005             2.111         0.091       2.207

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Generation model loads [sum]           22         29.935   1.361
Generation model releases [sum]        22          4.956   0.225
File prefetch [worker sum]              2         72.925  36.462
File prefetch join [wall]               3          0.000   0.000
Reference-video waves [wall sum]        3         14.976   4.992
Qwen cache reset/upload [wall sum]      1          0.324   0.324

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>
<!-- sol-h3-two-chip-perf-details:end -->


<!-- sol-h3-four-chip-perf-details:start -->
##### 四芯各场景的 PerfTracker 完整性能表

<details>
<summary>5s 横屏 T2VA · references_5s_landscape_t2va_cyberpunk_shrine.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   332.172  332.172
  Request setup [wall]                            1     0.055    0.055
  Preload, including warmup [wall]                1    56.924   56.924
  Generation [wall]                               1   273.918  273.918
    Before H3 DiT                                 1    16.672   16.672
    H3 draft stage [wall]                         1   115.518  115.518
      H3 solver step [included]                   4   115.471   28.868
    Bridge (video + audio)                        1     5.461    5.461
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    14.670   14.670
    LTX refinement stage [wall]                   1   108.032  108.032
      LTX solver step [included]                  3   107.395   35.798
    Switch to decoder                             1     1.376    1.376
    Video decode + host blending                  1     8.919    8.919
    MP4 encoding/mux                              1     2.563    2.563
    Release decoder                               1     0.677    0.677
    Other host/scheduling [derived]               1     0.029    0.029
  Request cleanup [wall]                          1     1.274    1.274
Process-exit cleanup [wall, outside request]      1     0.087    0.087

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       0.665          0.173        0.001             5.392         0.002       5.394
h3_denoiser_base          4      12.519          0.211        0.140            28.715         0.004      28.859
h3_feature_00_50          2       3.104          0.387        0.060             0.221         0.004       0.284
h3_text_refiner_base      1       0.342          0.173        0.058             0.111         0.015       0.184
h3_to_ltx                 1       0.107          0.173        0.047             0.692         0.040       0.780
h3_upscale_t20            1       0.335          0.173        0.009             2.041         0.007       2.058
h3_upscale_t42            1       0.749          0.180        0.019             4.079         0.016       4.114
ltx_audio_encode          1       0.014          0.173        0.002             0.010         0.001       0.012
ltx_denoiser              3      14.072          0.403        0.613            35.163         0.011      35.788
ltx_video_decode          4       0.971          0.588        0.013             6.649         0.296       6.958

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    6          2.211   0.369
Generation model loads [sum]                 7         30.666   4.381
Generation model releases [sum]              7          1.590   0.227
Cleanup model releases [sum]                 6          1.047   0.174
File prefetch [worker sum]                   2        105.474  52.737
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               1          7.576   7.576
Qwen cache reset/upload [wall sum]           1          0.181   0.181
Decoder CPU buffers [wall sum]               1          0.155   0.155
Decoder CPU blending [wall sum]              4          0.236   0.059
Decoder CPU uint8 conversion [wall sum]      1          1.131   1.131

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>5s 横屏 FL2VA · references_5s_landscape_fl2va_desert.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   340.320  340.320
  Request setup [wall]                            1     0.060    0.060
  Preload, including warmup [wall]                1    59.598   59.598
  Generation [wall]                               1   278.592  278.592
    Before H3 DiT                                 1    16.926   16.926
    H3 draft stage [wall]                         1   115.436  115.436
      H3 solver step [included]                   4   115.373   28.843
    Bridge (video + audio)                        1     5.473    5.473
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    16.792   16.792
    LTX refinement stage [wall]                   1   109.135  109.135
      LTX solver step [included]                  3   107.729   35.910
    Switch to decoder                             1     1.719    1.719
    Video decode + host blending                  1     9.460    9.460
    MP4 encoding/mux                              1     2.796    2.796
    Release decoder                               1     0.824    0.824
    Other host/scheduling [derived]               1     0.030    0.030
  Request cleanup [wall]                          1     2.070    2.070
Process-exit cleanup [wall, outside request]      1     0.097    0.097

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       0.666          0.196        0.001             5.393         0.009       5.403
h3_denoiser_base                           4      10.434          0.265        0.118            28.703         0.011      28.832
h3_feature_00_50                           4       3.384          0.402        0.079             0.227         0.003       0.309
h3_reference_encode_base_t1_h384_w672      2       0.036          0.193        0.016             0.188         0.002       0.206
h3_text_refiner_base                       1       0.351          0.192        0.117             0.111         0.016       0.244
h3_to_ltx                                  1       0.115          0.195        0.045             0.693         0.040       0.778
h3_upscale_t20                             1       0.365          0.196        0.009             2.042         0.008       2.059
h3_upscale_t42                             1       0.792          0.208        0.020             4.082         0.030       4.132
h3_visual_p1280                            2       0.413          0.196        0.014             0.152         0.016       0.182
ltx_audio_encode                           1       0.016          0.194        0.001             0.010         0.001       0.012
ltx_denoiser                               3      16.124          0.483        0.690            35.193         0.016      35.899
ltx_image_encode                           2       0.298          0.196        0.043             0.288         0.002       0.333
ltx_video_decode                           4       1.234          0.721        0.009             6.847         0.343       7.198

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    9          3.051   0.339
Generation model loads [sum]                 7         31.176   4.454
Generation model releases [sum]              7          1.871   0.267
Cleanup model releases [sum]                 9          1.765   0.196
File prefetch [worker sum]                   2        106.957  53.479
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               1          7.929   7.929
Qwen cache reset/upload [wall sum]           1          0.389   0.389
Decoder CPU buffers [wall sum]               1          0.191   0.191
Decoder CPU blending [wall sum]              4          0.376   0.094
Decoder CPU uint8 conversion [wall sum]      1          1.280   1.280

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>5s 横屏 REF2VA · references_5s_landscape_ref2va_fairyland.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   542.765  542.765
  Request setup [wall]                            1     0.057    0.057
  Preload, including warmup [wall]                1    60.274   60.274
  Generation [wall]                               1   479.859  479.859
    Before H3 DiT                                 1    36.695   36.695
    H3 draft stage [wall]                         1   293.431  293.431
      H3 solver step [included]                   4   293.264   73.316
    Bridge (video + audio)                        1     5.472    5.472
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    21.085   21.085
    LTX refinement stage [wall]                   1   108.379  108.379
      LTX solver step [included]                  3   107.777   35.926
    Switch to decoder                             1     1.623    1.623
    Video decode + host blending                  1     9.643    9.643
    MP4 encoding/mux                              1     2.714    2.714
    Release decoder                               1     0.777    0.777
    Other host/scheduling [derived]               1     0.040    0.040
  Request cleanup [wall]                          1     2.574    2.574
Process-exit cleanup [wall, outside request]      1     0.096    0.096

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       0.761          0.188        0.001             5.393         0.002       5.396
h3_denoiser_ref                            4      10.883          0.449        0.191            73.097         0.010      73.299
h3_feature_00_50                          11       3.358          0.229        0.080             0.246         0.003       0.329
h3_reference_audio_encode                  2       0.125          0.186        0.008             0.308         0.001       0.317
h3_reference_encode_base_t1_h384_w672      0       0.009          0.187            -                 -             -           -
h3_reference_encode_ref_t17_h384_w672      7       3.245          0.682        0.122             2.494         0.006       2.622
h3_reference_encode_ref_t1_h448_w672       1       0.035          0.185        0.018             0.222         0.001       0.242
h3_reference_encode_ref_t1_h512_w512       1       0.033          0.185        0.013             0.154         0.001       0.168
h3_reference_encode_ref_t1_h672_w448       1       0.038          0.189        0.018             0.212         0.001       0.232
h3_text_refiner_ref                        1       0.498          0.187        0.181             0.269         0.030       0.479
h3_to_ltx                                  1       0.117          0.185        0.053             0.695         0.041       0.790
h3_upscale_t20                             1       0.367          0.189        0.011             2.038         0.007       2.056
h3_upscale_t42                             1       0.820          0.205        0.022             4.082         0.015       4.120
h3_visual_p1280                            8       0.399          0.186        0.016             0.152         0.014       0.182
ltx_audio_encode                           1       0.015          0.194        0.002             0.010         0.000       0.012
ltx_denoiser                               3      20.635          0.435        0.728            35.166         0.015      35.910
ltx_video_decode                           4       1.187          0.676        0.015             6.879         0.378       7.273

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                   12          3.217   0.268
Generation model loads [sum]                11         39.307   3.573
Generation model releases [sum]             11          2.471   0.225
Cleanup model releases [sum]                12          2.267   0.189
File prefetch [worker sum]                   2        108.032  54.016
File prefetch join [wall]                    2          0.000   0.000
Reference-video waves [wall sum]             2          5.864   2.932
Video-decoder waves [wall sum]               1          8.095   8.095
Qwen cache reset/upload [wall sum]           1          0.331   0.331
Decoder CPU buffers [wall sum]               1          0.183   0.183
Decoder CPU blending [wall sum]              4          0.394   0.099
Decoder CPU uint8 conversion [wall sum]      1          1.288   1.288

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>5s 竖屏 T2VA · references_5s_portrait_t2va_mechanical_whale.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   333.827  333.827
  Request setup [wall]                            1     0.059    0.059
  Preload, including warmup [wall]                1    59.134   59.134
  Generation [wall]                               1   273.091  273.091
    Before H3 DiT                                 1    18.615   18.615
    H3 draft stage [wall]                         1   104.166  104.166
      H3 solver step [included]                   4   104.119   26.030
    Bridge (video + audio)                        1     5.457    5.457
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    21.872   21.872
    LTX refinement stage [wall]                   1   108.424  108.424
      LTX solver step [included]                  3   107.706   35.902
    Switch to decoder                             1     2.421    2.421
    Video decode + host blending                  1     9.059    9.059
    MP4 encoding/mux                              1     2.226    2.226
    Release decoder                               1     0.818    0.818
    Other host/scheduling [derived]               1     0.033    0.033
  Request cleanup [wall]                          1     1.543    1.543
Process-exit cleanup [wall, outside request]      1     0.105    0.105

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       1.376          0.212        0.000             5.352         0.003       5.356
h3_denoiser_base          4      13.140          0.243        0.154            25.856         0.006      26.017
h3_feature_00_50          3       3.888          0.426        0.074             0.245         0.006       0.325
h3_text_refiner_base      1       0.370          0.211        0.051             0.112         0.018       0.181
h3_to_ltx                 1       0.134          0.209        0.052             0.765         0.018       0.835
h3_upscale_t20            1       0.360          0.207        0.005             2.150         0.016       2.171
h3_upscale_t42            1       0.807          0.220        0.010             4.555         0.027       4.592
ltx_audio_encode          1       0.018          0.209        0.001             0.010         0.000       0.011
ltx_denoiser              3      21.203          0.431        0.650            35.231         0.012      35.893
ltx_video_decode          4       1.988          0.713        0.014             6.094         0.335       6.443

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    6          3.065   0.511
Generation model loads [sum]                 7         40.218   5.745
Generation model releases [sum]              7          1.813   0.259
Cleanup model releases [sum]                 6          1.269   0.212
File prefetch [worker sum]                   2        107.360  53.680
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               1          7.163   7.163
Qwen cache reset/upload [wall sum]           1          0.186   0.186
Decoder CPU buffers [wall sum]               1          0.280   0.280
Decoder CPU blending [wall sum]              4          0.406   0.101
Decoder CPU uint8 conversion [wall sum]      1          1.554   1.554

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>5s 竖屏 FL2VA · references_5s_portrait_fl2va_lake_thaw.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   329.104  329.104
  Request setup [wall]                            1     0.058    0.058
  Preload, including warmup [wall]                1    60.336   60.336
  Generation [wall]                               1   266.455  266.455
    Before H3 DiT                                 1    16.223   16.223
    H3 draft stage [wall]                         1   104.410  104.410
      H3 solver step [included]                   4   104.315   26.079
    Bridge (video + audio)                        1     5.459    5.459
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    16.171   16.171
    LTX refinement stage [wall]                   1   109.141  109.141
      LTX solver step [included]                  3   107.691   35.897
    Switch to decoder                             1     2.363    2.363
    Video decode + host blending                  1     8.349    8.349
    MP4 encoding/mux                              1     3.101    3.101
    Release decoder                               1     1.206    1.206
    Other host/scheduling [derived]               1     0.032    0.032
  Request cleanup [wall]                          1     2.255    2.255
Process-exit cleanup [wall, outside request]      1     0.105    0.105

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.213          0.210        0.001             5.348         0.002       5.351
h3_denoiser_base                           4       9.924          0.245        0.159            25.876         0.012      26.048
h3_feature_00_50                           4       2.932          0.403        0.081             0.247         0.006       0.335
h3_reference_encode_base_t1_h672_w384      2       0.032          0.211        0.016             0.182         0.005       0.203
h3_text_refiner_base                       1       0.288          0.210        0.119             0.112         0.014       0.245
h3_to_ltx                                  1       0.108          0.207        0.054             0.726         0.034       0.814
h3_upscale_t20                             1       0.346          0.209        0.010             2.151         0.016       2.176
h3_upscale_t42                             1       0.829          0.228        0.021             4.562         0.027       4.610
h3_visual_p1280                            2       0.208          0.233        0.012             0.163         0.013       0.189
ltx_audio_encode                           1       0.018          0.213        0.002             0.010         0.000       0.012
ltx_denoiser                               3      15.522          0.461        0.699            35.167         0.016      35.884
ltx_image_encode                           2       0.285          0.207        0.044             0.286         0.002       0.333
ltx_video_decode                           4       1.900          1.090        0.008             6.010         0.332       6.350

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                    9          3.327   0.370
Generation model loads [sum]                 7         30.277   4.325
Generation model releases [sum]              7          2.200   0.314
Cleanup model releases [sum]                 9          1.929   0.214
File prefetch [worker sum]                   2        106.373  53.187
File prefetch join [wall]                    2          0.000   0.000
Video-decoder waves [wall sum]               1          7.005   7.005
Qwen cache reset/upload [wall sum]           1          0.380   0.380
Decoder CPU buffers [wall sum]               1          0.159   0.159
Decoder CPU blending [wall sum]              4          0.266   0.066
Decoder CPU uint8 conversion [wall sum]      1          1.120   1.120

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>5s 竖屏 REF2VA · references_5s_portrait_ref2va_steampunk_balloon.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)   Avg(s)
--------------------------------------------  -----  --------  -------
Runtime request [wall]                            1   542.333  542.333
  Request setup [wall]                            1     0.055    0.055
  Preload, including warmup [wall]                1    60.488   60.488
  Generation [wall]                               1   478.797  478.797
    Before H3 DiT                                 1    36.659   36.659
    H3 draft stage [wall]                         1   293.323  293.323
      H3 solver step [included]                   4   293.209   73.302
    Bridge (video + audio)                        1     5.449    5.449
    Wait for B/C buffers                          1     0.000    0.000
    Switch to LTX                                 1    18.487   18.487
    LTX refinement stage [wall]                   1   108.483  108.483
      LTX solver step [included]                  3   107.908   35.969
    Switch to decoder                             1     2.687    2.687
    Video decode + host blending                  1    10.308   10.308
    MP4 encoding/mux                              1     2.477    2.477
    Release decoder                               1     0.869    0.869
    Other host/scheduling [derived]               1     0.056    0.056
  Request cleanup [wall]                          1     2.993    2.993
Process-exit cleanup [wall, outside request]      1     0.103    0.103

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.466          0.194        0.001             5.349         0.006       5.356
h3_denoiser_ref                            4      10.637          0.349        0.180            73.083         0.013      73.277
h3_feature_00_50                           9       3.165          0.242        0.081             0.262         0.003       0.346
h3_reference_audio_encode                  2       0.100          0.194        0.007             0.376         0.001       0.385
h3_reference_encode_base_t1_h672_w384      1       0.008          0.215        0.014             0.182         0.001       0.197
h3_reference_encode_ref_t17_h672_w384      6       1.519          0.694        0.160             4.710         0.005       4.875
h3_reference_encode_ref_t1_h384_w672       0       0.008          0.214            -                 -             -           -
h3_reference_encode_ref_t1_h448_w672       0       0.035          0.213            -                 -             -           -
h3_reference_encode_ref_t1_h512_w512       1       0.032          0.206        0.014             0.155         0.001       0.170
h3_reference_encode_ref_t1_h672_w448       0       0.039          0.213            -                 -             -           -
h3_text_refiner_ref                        1       0.378          0.197        0.178             0.270         0.039       0.488
h3_to_ltx                                  1       0.131          0.197        0.053             0.730         0.016       0.799
h3_upscale_t20                             1       0.358          0.194        0.012             2.156         0.020       2.189
h3_upscale_t42                             1       0.801          0.212        0.026             4.562         0.034       4.621
h3_visual_p1280                            7       0.279          0.210        0.016             0.163         0.014       0.193
ltx_audio_encode                           1       0.014          0.213        0.001             0.010         0.000       0.011
ltx_denoiser                               3      18.138          0.505        0.768            35.177         0.012      35.958
ltx_video_decode                           4       2.180          0.767        0.014             5.995         0.341       6.351

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                                Count  ElapsedSum(s)  Avg(s)
---------------------------------------  -----  -------------  ------
Preload model loads [sum]                   13          3.650   0.281
Generation model loads [sum]                11         35.638   3.240
Generation model releases [sum]             11          2.556   0.232
Cleanup model releases [sum]                13          2.672   0.206
File prefetch [worker sum]                   2        107.495  53.748
File prefetch join [wall]                    2          0.000   0.000
Reference-video waves [wall sum]             2         10.345   5.172
Video-decoder waves [wall sum]               1          7.079   7.079
Qwen cache reset/upload [wall sum]           1          0.345   0.345
Decoder CPU buffers [wall sum]               1          0.254   0.254
Decoder CPU blending [wall sum]              4          0.358   0.090
Decoder CPU uint8 conversion [wall sum]      1          2.893   2.893

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>15s 横屏 T2VA · references_15s_landscape_t2va_underwater_temple.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1332.873  1332.873
  Request setup [wall]                            1     0.060     0.060
  Preload, including warmup [wall]                1    60.793    60.793
  Generation [wall]                               1  1271.830  1271.830
    Before H3 DiT                                 1    20.307    20.307
    H3 draft stage [wall]                         1   526.780   526.780
      H3 solver step [included]                   4   526.726   131.681
    Bridge (video + audio)                        1    17.614    17.614
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    25.410    25.410
    LTX refinement stage [wall]                   1   562.515   562.515
      LTX solver step [included]                  3   560.424   186.808
    Switch to decoder                             1     0.485     0.485
    Video decode + host blending                  1   109.384   109.384
    MP4 encoding/mux                              1     9.008     9.008
    Release decoder                               1     0.276     0.276
    Other host/scheduling [derived]               1     0.052     0.052
  Request cleanup [wall]                          1     0.190     0.190
Process-exit cleanup [wall, outside request]      1     0.136     0.136

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       1.925          0.215        0.001            17.508         0.003      17.512
h3_denoiser_base          4      16.305          0.239        0.153           131.494         0.018     131.665
h3_feature_00_50          1       2.996          0.393        0.077             0.246         0.008       0.332
h3_text_refiner_base      1       0.397          0.224        0.063             0.111         0.024       0.198
h3_to_ltx                 1       0.159          0.207        0.104             1.968         0.100       2.172
h3_upscale_t26            1       0.257          0.216        0.015             2.783         0.018       2.816
h3_upscale_t42            1       0.546          0.214        0.020             4.078         0.035       4.133
h3_upscale_t52            2       0.908          0.226        0.022             5.611         0.023       5.656
ltx_audio_encode          1       0.018          0.226        0.002             0.024         0.001       0.028
ltx_denoiser              3      23.250          0.484        4.061           182.679         0.034     186.775
ltx_video_decode_t16      4       0.622          0.309        0.009             6.338         0.224       6.571
ltx_video_decode_t17      8       0.594          0.299        0.007             7.330         0.262       7.599
ltx_video_decode_t8       4       0.340          0.365        0.006             2.597         0.117       2.721

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Preload model loads [sum]               7          4.210   0.601
Generation model loads [sum]            6         44.108   7.351
Generation model releases [sum]        13          3.618   0.278
File prefetch [worker sum]              2        109.149  54.574
File prefetch join [wall]               2          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.371   0.371

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>15s 横屏 FL2VA · references_15s_landscape_fl2va_cybercity.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1319.799  1319.799
  Request setup [wall]                            1     0.054     0.054
  Preload, including warmup [wall]                1    59.665    59.665
  Generation [wall]                               1  1258.379  1258.379
    Before H3 DiT                                 1    17.950    17.950
    H3 draft stage [wall]                         1   527.577   527.577
      H3 solver step [included]                   4   527.469   131.867
    Bridge (video + audio)                        1    17.612    17.612
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    21.134    21.134
    LTX refinement stage [wall]                   1   557.693   557.693
      LTX solver step [included]                  3   554.889   184.963
    Switch to decoder                             1     0.763     0.763
    Video decode + host blending                  1   106.320   106.320
    MP4 encoding/mux                              1     8.960     8.960
    Release decoder                               1     0.341     0.341
    Other host/scheduling [derived]               1     0.030     0.030
  Request cleanup [wall]                          1     1.701     1.701
Process-exit cleanup [wall, outside request]      1     0.218     0.218

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.657          0.191        0.001            17.508         0.004      17.513
h3_denoiser_base                           4      11.916          0.213        0.158           131.685         0.008     131.852
h3_feature_00_50                           4       2.648          0.199        0.080             0.247         0.003       0.329
h3_reference_encode_base_t1_h384_w672      2       0.035          0.191        0.014             0.188         0.001       0.203
h3_text_refiner_base                       1       0.361          0.190        0.110             0.111         0.016       0.237
h3_to_ltx                                  1       0.145          0.192        0.099             1.971         0.101       2.170
h3_upscale_t26                             1       0.240          0.192        0.013             2.781         0.008       2.801
h3_upscale_t42                             1       0.495          0.191        0.014             4.080         0.013       4.107
h3_upscale_t52                             2       0.769          0.191        0.021             5.609         0.014       5.644
h3_visual_p1280                            2       0.219          0.321        0.013             0.158         0.012       0.183
ltx_audio_encode                           1       0.016          0.191        0.002             0.025         0.001       0.027
ltx_denoiser                               3      18.589          0.502        2.419           182.498         0.021     184.938
ltx_image_encode                           2       0.281          0.261        0.038             0.286         0.002       0.326
ltx_video_decode_t16                       4       0.501          0.484        0.007             6.332         0.191       6.530
ltx_video_decode_t17                       8       0.656          0.355        0.008             7.320         0.245       7.574
ltx_video_decode_t8                        4       0.379          0.403        0.006             2.601         0.106       2.713

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Preload model loads [sum]               9          3.939   0.438
Generation model loads [sum]            7         34.971   4.996
Generation model releases [sum]        16          4.268   0.267
File prefetch [worker sum]              2        107.419  53.709
File prefetch join [wall]               2          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.361   0.361

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>15s 横屏 REF2VA · references_15s_landscape_ref2va_ancient_lady.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1599.015  1599.015
  Request setup [wall]                            1     0.057     0.057
  Preload, including warmup [wall]                1    62.320    62.320
  Generation [wall]                               1  1536.399  1536.399
    Before H3 DiT                                 1    39.137    39.137
    H3 draft stage [wall]                         1   775.615   775.615
      H3 solver step [included]                   4   775.499   193.875
    Bridge (video + audio)                        1    17.620    17.620
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    20.089    20.089
    LTX refinement stage [wall]                   1   556.033   556.033
      LTX solver step [included]                  3   554.389   184.796
    Switch to decoder                             1     0.517     0.517
    Video decode + host blending                  1   120.249   120.249
    MP4 encoding/mux                              1     6.782     6.782
    Release decoder                               1     0.294     0.294
    Other host/scheduling [derived]               1     0.063     0.063
  Request cleanup [wall]                          1     0.239     0.239
Process-exit cleanup [wall, outside request]      1     0.149     0.149

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       1.777          0.264        0.002            17.511         0.008      17.521
h3_denoiser_ref                            4      11.349          0.279        0.233           193.597         0.020     193.851
h3_feature_00_50                          12       3.253          0.266        0.084             0.269         0.002       0.356
h3_reference_audio_encode                  2       0.108          0.252        0.009             0.376         0.001       0.386
h3_reference_encode_base_t1_h384_w672      1       0.010          0.338        0.015             0.188         0.002       0.205
h3_reference_encode_ref_t17_h384_w672      6       2.018          0.706        0.151             4.527         0.004       4.681
h3_reference_encode_ref_t1_h448_w672       0       0.036          0.270            -                 -             -           -
h3_reference_encode_ref_t1_h512_w512       1       0.034          0.268        0.017             0.152         0.001       0.171
h3_reference_encode_ref_t1_h672_w448       1       0.040          0.259        0.030             0.215         0.002       0.246
h3_text_refiner_ref                        1       0.396          0.253        0.164             0.237         0.036       0.437
h3_to_ltx                                  1       0.154          0.262        0.118             1.970         0.121       2.209
h3_upscale_t26                             1       0.269          0.263        0.015             2.781         0.014       2.811
h3_upscale_t42                             1       0.528          0.261        0.017             4.081         0.014       4.113
h3_upscale_t52                             2       0.894          0.263        0.023             5.608         0.023       5.654
h3_visual_p1280                            8       0.240          0.515        0.018             0.158         0.016       0.192
ltx_audio_encode                           1       0.017          0.252        0.003             0.024         0.002       0.029
ltx_denoiser                               3      16.090          0.517        2.173           182.569         0.023     184.766
ltx_video_decode_t16                       4       0.536          0.306        0.011             6.327         0.262       6.600
ltx_video_decode_t17                       8       0.614          0.319        0.008             7.326         0.252       7.587
ltx_video_decode_t8                        4       0.323          0.353        0.007             2.597         0.124       2.728

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Preload model loads [sum]              13          4.502   0.346
Generation model loads [sum]           10         34.184   3.418
Generation model releases [sum]        23          6.465   0.281
File prefetch [worker sum]              2        111.059  55.529
File prefetch join [wall]               2          0.000   0.000
Reference-video waves [wall sum]        2          9.917   4.958
Qwen cache reset/upload [wall sum]      1          0.359   0.359

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>15s 竖屏 T2VA · references_15s_portrait_t2va_ink_crane.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1226.721  1226.721
  Request setup [wall]                            1     0.059     0.059
  Preload, including warmup [wall]                1    62.813    62.813
  Generation [wall]                               1  1163.683  1163.683
    Before H3 DiT                                 1    18.354    18.354
    H3 draft stage [wall]                         1   490.770   490.770
      H3 solver step [included]                   4   490.718   122.679
    Bridge (video + audio)                        1    16.649    16.649
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    29.916    29.916
    LTX refinement stage [wall]                   1   500.136   500.136
      LTX solver step [included]                  3   498.003   166.001
    Switch to decoder                             1     0.510     0.510
    Video decode + host blending                  1    98.838    98.838
    MP4 encoding/mux                              1     8.178     8.178
    Release decoder                               1     0.304     0.304
    Other host/scheduling [derived]               1     0.029     0.029
  Request cleanup [wall]                          1     0.166     0.166
Process-exit cleanup [wall, outside request]      1     0.114     0.114

Model calls: warmup excluded; replicas of the same component are combined.
Component             Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
--------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode           1       3.245          0.228        0.002            16.116         0.005      16.123
h3_denoiser_base          4      13.422          0.254        0.162           122.484         0.016     122.661
h3_feature_00_50          1       3.921          0.374        0.070             0.244         0.012       0.326
h3_text_refiner_base      1       0.359          0.232        0.057             0.101         0.020       0.178
h3_to_ltx                 1       0.771          0.235        0.122             1.974         0.098       2.195
h3_upscale_t26            1       0.225          0.234        0.012             3.066         0.017       3.095
h3_upscale_t42            1       0.496          0.235        0.017             4.559         0.029       4.604
h3_upscale_t52            2       0.721          0.237        0.022             5.606         0.021       5.649
ltx_audio_encode          1       0.020          0.225        0.002             0.030         0.001       0.034
ltx_denoiser              3      27.662          0.509        2.585           163.363         0.029     165.977
ltx_video_decode_t16      4       0.628          0.281        0.010             5.367         0.245       5.622
ltx_video_decode_t17      8       0.848          0.265        0.009             6.987         0.243       7.239
ltx_video_decode_t8       4       0.340          0.316        0.007             2.106         0.109       2.222

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Preload model loads [sum]               7          5.838   0.834
Generation model loads [sum]            6         46.820   7.803
Generation model releases [sum]        13          3.626   0.279
File prefetch [worker sum]              2        110.751  55.376
File prefetch join [wall]               2          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.402   0.402

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>15s 竖屏 FL2VA · references_15s_portrait_fl2va_tree_spring.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1221.877  1221.877
  Request setup [wall]                            1     0.059     0.059
  Preload, including warmup [wall]                1    64.280    64.280
  Generation [wall]                               1  1157.310  1157.310
    Before H3 DiT                                 1    17.243    17.243
    H3 draft stage [wall]                         1   490.812   490.812
      H3 solver step [included]                   4   490.694   122.673
    Bridge (video + audio)                        1    16.678    16.678
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    24.786    24.786
    LTX refinement stage [wall]                   1   499.658   499.658
      LTX solver step [included]                  3   497.292   165.764
    Switch to decoder                             1     0.805     0.805
    Video decode + host blending                  1    99.318    99.318
    MP4 encoding/mux                              1     7.732     7.732
    Release decoder                               1     0.239     0.239
    Other host/scheduling [derived]               1     0.037     0.037
  Request cleanup [wall]                          1     0.228     0.228
Process-exit cleanup [wall, outside request]      1     0.139     0.139

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       3.136          0.217        0.001            16.114         0.011      16.127
h3_denoiser_base                           4      10.819          0.237        0.167           122.478         0.011     122.656
h3_feature_00_50                           4       3.027          0.227        0.082             0.249         0.003       0.334
h3_reference_encode_base_t1_h672_w384      2       0.034          0.219        0.017             0.186         0.003       0.206
h3_text_refiner_base                       1       0.357          0.215        0.125             0.101         0.016       0.242
h3_to_ltx                                  1       1.100          0.219        0.111             1.977         0.107       2.195
h3_upscale_t26                             1       0.207          0.215        0.016             3.071         0.019       3.106
h3_upscale_t42                             1       0.595          0.214        0.019             4.566         0.019       4.605
h3_upscale_t52                             2       0.933          0.214        0.025             5.606         0.021       5.652
h3_visual_p1280                            2       0.216          0.369        0.014             0.146         0.014       0.174
ltx_audio_encode                           1       0.017          0.216        0.004             0.031         0.002       0.036
ltx_denoiser                               3      21.860          0.544        2.468           163.257         0.015     165.740
ltx_image_encode                           2       0.363          0.261        0.055             0.286         0.004       0.345
ltx_video_decode_t16                       4       0.775          0.308        0.009             5.367         0.303       5.680
ltx_video_decode_t17                       8       0.745          0.299        0.008             6.996         0.335       7.340
ltx_video_decode_t8                        4       0.276          0.346        0.005             2.113         0.117       2.235

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Preload model loads [sum]               9          6.595   0.733
Generation model loads [sum]            7         37.865   5.409
Generation model releases [sum]        16          4.321   0.270
File prefetch [worker sum]              2        110.795  55.398
File prefetch join [wall]               2          0.000   0.000
Qwen cache reset/upload [wall sum]      1          0.368   0.368

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>

<details>
<summary>15s 竖屏 REF2VA · references_15s_portrait_ref2va_aroma.json</summary>

```text
Performance Summary: sol_h3 (PerfTracker; seconds)

Overview: generation stages are sequential; solver-step rows are INCLUDED in their stage.
Phase                                         Count  Total(s)    Avg(s)
--------------------------------------------  -----  --------  --------
Runtime request [wall]                            1  1530.350  1530.350
  Request setup [wall]                            1     0.063     0.063
  Preload, including warmup [wall]                1    63.933    63.933
  Generation [wall]                               1  1466.137  1466.137
    Before H3 DiT                                 1    38.317    38.317
    H3 draft stage [wall]                         1   775.498   775.498
      H3 solver step [included]                   4   775.337   193.834
    Bridge (video + audio)                        1    16.666    16.666
    Wait for B/C buffers                          1     0.000     0.000
    Switch to LTX                                 1    25.819    25.819
    LTX refinement stage [wall]                   1   499.164   499.164
      LTX solver step [included]                  3   497.162   165.721
    Switch to decoder                             1     0.526     0.526
    Video decode + host blending                  1   102.606   102.606
    MP4 encoding/mux                              1     7.197     7.197
    Release decoder                               1     0.265     0.265
    Other host/scheduling [derived]               1     0.079     0.079
  Request cleanup [wall]                          1     0.218     0.218
Process-exit cleanup [wall, outside request]      1     0.104     0.104

Model calls: warmup excluded; replicas of the same component are combined.
Component                              Calls  LoadSum(s)  ReleaseSum(s)  InputAvg(s)  SubmitSyncAvg(s)  OutputAvg(s)  CallAvg(s)
-------------------------------------  -----  ----------  -------------  -----------  ----------------  ------------  ----------
h3_audio_decode                            1       4.016          0.234        0.001            16.108         0.019      16.129
h3_denoiser_ref                            4      10.744          0.259        0.189           193.602         0.017     193.808
h3_feature_00_50                          13       3.179          0.235        0.081             0.273         0.003       0.357
h3_reference_audio_encode                  2       0.132          0.236        0.009             0.376         0.001       0.386
h3_reference_encode_base_t1_h672_w384      0       0.008          0.250            -                 -             -           -
h3_reference_encode_ref_t17_h672_w384      6       1.548          0.617        0.121             4.717         0.004       4.843
h3_reference_encode_ref_t1_h384_w672       0       0.032          0.253            -                 -             -           -
h3_reference_encode_ref_t1_h448_w672       0       0.034          0.267            -                 -             -           -
h3_reference_encode_ref_t1_h512_w512       0       0.031          0.317            -                 -             -           -
h3_reference_encode_ref_t1_h672_w448       3       0.034          0.235        0.018             0.219         0.002       0.238
h3_text_refiner_ref                        1       0.386          0.238        0.201             0.236         0.034       0.472
h3_to_ltx                                  1       0.861          0.236        0.121             1.972         0.108       2.202
h3_upscale_t26                             1       0.206          0.234        0.014             3.065         0.011       3.090
h3_upscale_t42                             1       0.515          0.234        0.013             4.556         0.035       4.604
h3_upscale_t52                             2       0.728          0.237        0.018             5.602         0.038       5.658
h3_visual_p1280                            8       0.223          0.478        0.016             0.145         0.014       0.176
ltx_audio_encode                           1       0.017          0.237        0.002             0.030         0.001       0.034
ltx_denoiser                               3      21.873          0.526        2.498           163.162         0.036     165.697
ltx_video_decode_t16                       4       0.563          0.290        0.010             5.366         0.251       5.627
ltx_video_decode_t17                       8       0.806          0.312        0.009             6.993         0.251       7.254
ltx_video_decode_t8                        4       0.333          0.312        0.007             2.114         0.112       2.233

Breakdowns / parallel and background work: OVERLAP the overview; do not add.
Operation                           Count  ElapsedSum(s)  Avg(s)
----------------------------------  -----  -------------  ------
Preload model loads [sum]              14          7.224   0.516
Generation model loads [sum]           10         39.046   3.905
Generation model releases [sum]        24          6.237   0.260
File prefetch [worker sum]              2        110.964  55.482
File prefetch join [wall]               2          0.000   0.000
Reference-video waves [wall sum]        2         10.160   5.080
Qwen cache reset/upload [wall sum]      1          0.352   0.352

Runtime request excludes Python imports, CLI/HMM-header checks and process-exit cleanup.
Count = measured scope occurrences: one whole stage, four H3 steps and three LTX steps per completed request.
Solver-step Avg includes the DiT call and host solver update; stage setup/finalization is excluded.
CallAvg = input staging + submit-to-sync + output download/validation + call overhead.
SubmitSyncAvg includes deferred collection; concurrent calls overlap and are not kernel-only latency.
LoadSum/ReleaseSum are per-model operation sums, not additional request wall time.
```

</details>
<!-- sol-h3-four-chip-perf-details:end -->

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
