# MiniCPM-V 4.7

本示例展示如何把 MiniCPM-V 4.7 模型量化和编译，部署到后摩芯片的设备上。`demo.py` 按图像 token 数自动选择 dynamic ViT 档位；35B-A3B 另支持 DSpark 投机解码（`--dspark`）。

[TOC]

## 1 模型说明

本例使用的模型实现来源于 ModelScope 的预训练模型：

- 模型名称: OpenBMB/MiniCPM-V-4.7-1B
- 来源: [https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-1B](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-1B)
- 许可: Apache License 2.0 ([https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE](https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE))

- 模型名称: OpenBMB/MiniCPM-V-4.7-35B-A3B
- 来源: [https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B)
- 许可: Apache License 2.0 ([https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE](https://github.com/OpenBMB/MiniCPM-V/blob/main/LICENSE))

DSpark 只支持 35B-A3B。草稿权重来自 ModelScope，`--type raw --dspark` 下载，不随工程发布。`--model_size 1b --dspark` 会报错。

- [OpenBMB/MiniCPM-V-4.7-35B-A3B-DSpark](https://www.modelscope.cn/models/OpenBMB/MiniCPM-V-4.7-35B-A3B-DSpark)

预训练模型在运行时下载，工程发布**不包含**该模型。

本例只适用于xh2。

### 默认配置

当前目录使用 `config.yaml` 作为默认值单一真值来源。当前默认模型为：

- `model_name=minicpm-v-4.7`
- `model_size=35b-a3b`，可选 `1b`
- `context_length=256k`
- `prefill_length=256`
- `batch=1`，`ndevice=1`，`ncore=2`
- 1B 量化规格：W8A8
- 35B-A3B 量化规格：LLM W4A8，Visual W8A8

35B-A3B 的 DSpark 规格在 `config.yaml` 的 `dspark` 字段中定义，覆盖上述默认值：

- `model_size=35b-a3b-dspark`（仅用于下载包名）
- `context_length=128k`
- 每轮 3 个草稿 token，verify 长度 4，草稿 block 长度 15

### Dynamic ViT

MiniCPM-V 4.7 按图像切分后的 token 数选择 Visual 图，而不是只用一张固定分辨率的 Visual HMM。

- `4x` / `16x` 是视觉 token 压缩倍率，`demo.py` 默认 `16x`。同一模式的档位不能混用。
- 档位名中的 `mN` 是该图能容纳的下采样后图像 token 数。每个视觉单元选能装下当前 token 数的最小档位。
- `demo.py` 扫描 `minicpm-v-4.7-<size>_visual_<mode>_m*.hmm`，按单元换载对应档位。默认保持当前档位常驻；`--off_load` 在每个单元结束后卸载 Visual。
- 当前 35B-A3B 导出档位：
  - `4x`：`m96`、`m196`、`m384`、`m704`、`m1536`
  - `16x`：`m24`、`m49`、`m96`、`m176`、`m384`

超过最大档位会报错。`--max-slice-nums` 控制切片数量，`demo.py` 默认 36。

### DSpark 投机解码

DSpark 每轮由草稿模型提出 3 个 token，目标模型一次 verify 4 个 token（1 个 anchor + 3 个草稿），接受最长匹配前缀和 1 个修正 token。目标模型的 Prefill、Decode 额外输出 `target_hidden`，Decode 输出每一步的线性注意力状态快照，因此与普通模式的 HMM 不通用。

DSpark 包与普通包使用相同文件名，都解压到 `output/xh2`，同一时间只能存放其中一套。

### 资源要求

**后摩设备运行要求：**

- `1b`: 单卡12GB可运行
- `35b-a3b`: 单卡24GB可运行

**量化硬件要求：**

- `1b`: 暂无数据
- `35b-a3b`: 暂无数据

**编译时 host 内存要求：**

- `1b`: 暂无数据
- `35b-a3b`: 暂无数据

## 2 快速开始

目前 MiniCPM-V 4.7 模型仅提供 python 脚本编译方式。芯片模型只能在 linux 环境下量化和编译。

### 2.1 环境准备

安装示例运行所需的 python 依赖，建议使用 venv。在已安装后摩工具链的 Linux 环境中：

```bash
source env.sh
cd models/vlm/minicpm-v-4.7
export HOUMO_TARGET=xh2
python3 -m venv --system-site-packages minicpm_venv
source minicpm_venv/bin/activate
pip3 install -r requirements.txt
```

### 2.2 获取模型和数据

通过 `get_model.py` 下载模型，可通过参数选择下载原始模型或芯片模型。

如果需要自己量化，可选择下载原始模型：

```bash
# 默认规格：35B-A3B
python3 get_model.py --type raw

# 1B
python3 get_model.py --type raw --model_size 1b

# 目标模型和 DSpark 草稿权重一起下载
python3 get_model.py --type raw --source_type modelscope --dspark
```

如果仅查看演示结果，可选择下载芯片模型：

```bash
python3 get_model.py --type hmm
python3 get_model.py --type hmm --model_size 1b

# 35B-A3B DSpark 包（128k）
python3 get_model.py --type hmm --dspark
```

默认 HMM 解压到 `output/xh2`，配套 Hugging Face 资源保存到当前目录的 `MiniCPM-V-4.7-1B` 或 `MiniCPM-V-4.7-35B-A3B`。

预编译包中每种规格使用以下制品，`<size>` 为 `1b` 或 `35b-a3b`：

- `minicpm-v-4.7-<size>_prefill.hmm`
- `minicpm-v-4.7-<size>_decode.hmm`
- `minicpm-v-4.7-<size>_visual_4x.hmm`
- `minicpm-v-4.7-<size>_visual_16x.hmm`
- `hmquant/quant_embedding.pt`（也兼容制品根目录的 `quant_embedding.pt`）

DSpark 包额外包含三个草稿模型：

- `minicpm-v-4.7-35b-a3b_dflash_draft_context.hmm`
- `minicpm-v-4.7-35b-a3b_dflash_draft_context_decode.hmm`
- `minicpm-v-4.7-35b-a3b_dflash_draft_decode.hmm`

预编译 Visual 是固定分辨率，`demo.py` 不使用。图片推理需要按 2.4 编译的多档位 Visual HMM。

`--download_dir` 指定下载及配套资源目录，`--extract_dir` 指定 HMM 解压目录。自定义目录后，运行 Demo 时须同步指定 `--model-dir` 和 `--tokenizer-dir`。

### 2.3 量化

量化需要使用 GPU，并在宿主机安装与 CUDA12.8 兼容的 CUDA 和驱动。启动 docker 时将 GPU 映射到 docker 内，并指定可用的 GPU ID。参考命令：

```bash
docker run -it --gpus all --pid=host -w /hmdd -v $PWD:/hmdd --shm-size 64g harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
```

进入 docker 后 source 环境变量，并进入 `models/vlm/minicpm-v-4.7` 目录，执行 `ptq.py` 脚本：

```bash
source env.sh
cd models/vlm/minicpm-v-4.7
CUDA_VISIBLE_DEVICES=0 python3 ptq.py --work-dir work_dirs --output-dir output/xh2/hmquant
```

必须用 `CUDA_VISIBLE_DEVICES` 只暴露一张卡。W5 head 校准会扫描全部可见 GPU，权重留在 `cuda:0`、激活落到另一张卡，多卡可见时会报 device mismatch。换卡时改这个变量，例如 `CUDA_VISIBLE_DEVICES=1`。

`ptq.py` 默认读取 `config.yaml` 中的 35B-A3B AutoRound W4A8 配置，原始模型目录默认为 ModelScope 仓库名。量化检查点和原始导出写入 `--work-dir`（默认 `work_dirs`），再按发布命名规则重命名到 `--output-dir`（默认 `output/xh2/hmquant`），成功后删除 `--work-dir`。已有导出目录可用 `--rename-only` 只做重命名，完成后同样删除 `--work-dir`。可用 `--model-size 1b` 切换规格，`--token-capacity` 指定视觉 token 容量。动态 ViT 不写固定 `image_size`；需要时用 `--image-size` 指定。

通路验证用 `--skip-quant`：主干 `iters=0`，head `iters=1`，校准 2 条、长度 64，只检查流程，不代表精度。

```bash
CUDA_VISIBLE_DEVICES=0 python3 ptq.py --skip-quant
```

`--dspark` 只支持 35B-A3B，改用 DSpark workflow，草稿权重目录由 `--dspark-model-dir` 指定（仍接受 `--dflash-model-dir`），默认是 `MiniCPM-V-4.7-35B-A3B-DSpark`。导出字段与 `minicpm_v_4_7_workflow.py` 一致：`spec_decode_mode=dspark`、`dspark_config.hf_model`、`num_draft_tokens=3`。未改路径时工作目录是 `work_dirs_dspark`，发布目录同样是 `output/xh2/hmquant`，会覆盖已有的普通导出。

W5 head 配置包含完整的 AutoRound 量化参数；默认从头量化并导出。已有校准结果时，可用 `--quanted-model-dir` 指向该目录，跳过重复量化。

### 2.4 编译

将量化模型编译为在芯片上运行的模型。`build.py` 先编译全部 Visual 档位，再编译 Prefill、Decode。dynamic ViT 的每个 `visual_*` 目录各输出一个 HMM。

当前 35B-A3B 导出的 context_length 为 8192、prefill_length 为 256，需要显式传入。未传入时从 `config.yaml` 读取，本目录 context_length 为 256k。`--model_dir` 默认是 `output/xh2/hmquant`，不会自动搜索 `quant_model`。

```bash
MODEL_DIR="quant_model/minicpm35b_head_w5_fa8_20261015/minicpm_v_4_7_35b_a3b_w4a8_autoround_head_w5_fa8"
python3 build.py --model_dir "$MODEL_DIR" \
  --context_length 8192 --prefill_length 256 --j 24 --stage build
```

编译需要 x86_64 Linux 后摩工具链。`--flash_attention` 默认 `2 0`，分别对应 LLM 和 ViT，取值均为 `0/1/2`；context_length 小于 2048 时 LLM 自动改为 `0`。`--j` 默认 CPU 逻辑核数的 70%。默认跳过输出目录中已有的非空 HMM；添加 `--overwrite` 强制重新编译。多设备 LLM 按 `.hmms` 检查，单设备和视觉模型按 `.hmm` 检查。

默认输出到 `output/xh2`，可用 `--output_dir` 修改。默认输出名称分别为：

- `minicpm-v-4.7-35b-a3b_prefill.hmm`
- `minicpm-v-4.7-35b-a3b_decode.hmm`
- `minicpm-v-4.7-35b-a3b_visual_4x_m96.hmm`
- `minicpm-v-4.7-35b-a3b_visual_4x_m196.hmm`
- `minicpm-v-4.7-35b-a3b_visual_4x_m384.hmm`
- `minicpm-v-4.7-35b-a3b_visual_4x_m704.hmm`
- `minicpm-v-4.7-35b-a3b_visual_4x_m1536.hmm`
- `minicpm-v-4.7-35b-a3b_visual_16x_m24.hmm`
- `minicpm-v-4.7-35b-a3b_visual_16x_m49.hmm`
- `minicpm-v-4.7-35b-a3b_visual_16x_m96.hmm`
- `minicpm-v-4.7-35b-a3b_visual_16x_m176.hmm`
- `minicpm-v-4.7-35b-a3b_visual_16x_m384.hmm`

导出目录的 `export_meta_info.json` 中 `llm.spec_decode.mode` 为 `dflash` 时（DSpark 导出），会在 Prefill、Decode 之后额外编译三个草稿模型：

- `minicpm-v-4.7-35b-a3b_dflash_draft_context.hmm`
- `minicpm-v-4.7-35b-a3b_dflash_draft_context_decode.hmm`
- `minicpm-v-4.7-35b-a3b_dflash_draft_decode.hmm`

草稿导出时关闭了 FlashAttention，三个草稿图固定按 `flash_attn=0` 编译。`--draft_context_length` 指定两个草稿 context 图的 KV 长度，默认与 `--context_length` 相同；草稿 decode 图使用导出时固定的 KV 窗口，不受该参数影响。DSpark 的目标 Prefill、Decode 与普通模式同名，需编译到不同的 `--output_dir`。

```bash
MODEL_DIR="quant_dspark_model/minicpm_v_4_7_35b_a3b_w4a8_head_w5_dspark_unfused_draft"
python3 build.py --model_dir "$MODEL_DIR" --output_dir output_dspark \
  --context_length 8192 --prefill_length 256 --j 24 --stage build
```

`--stage test` 使用已有 HMM 执行 golden 对比，`--stage all` 先编译再对比。当前导出目录没有 golden `.npy` 时不能使用这两个测试流程。编译脚本不复制 embedding 和 HF 配置，配套资源保留在原导出目录。

### 2.5 演示

MiniCPM-V 4.7 使用 python API 进行演示。

1. `demo.py` 默认从 `config.yaml` 推导规格，并默认读取 `output/${HOUMO_TARGET}` 下的：

- `minicpm-v-4.7-<size>_prefill.hmm`
- `minicpm-v-4.7-<size>_decode.hmm`
- `minicpm-v-4.7-<size>_visual_<4x|16x>_m*.hmm`（仅传入 `--image-path` 时扫描）
- `minicpm-v-4.7-35b-a3b_dflash_draft_*.hmm`（仅 `--dspark`）
- `hmquant/quant_embedding.pt`，找不到时在 `quant_model/**/quant_embedding.pt` 中取最后一项
- tokenizer、processor：`MiniCPM-V-4.7-1B` 或 `MiniCPM-V-4.7-35B-A3B`

2. 纯文本推理不需要 Visual HMM。图片推理按每个视觉单元的 token 数选择最小可用档位，并打印 `visual gear mN`。当前仅支持 `--ndevice 1`。

```bash
# 默认 35B-A3B，纯文本推理
python3 demo.py --question "介绍下存算一体的技术优势。" --max-new-tokens 1024

# 默认 16x，自动选择 m24/m49/m96/m176/m384
python3 demo.py --image-path "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg" \
  --question "介绍下图片" --max-new-tokens 1024

# 4x 档位
python3 demo.py --downsample-mode 4x \
  --image-path "${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg" \
  --question "介绍下图片" --max-new-tokens 1024
```

3. DSpark 投机解码需先用 `get_model.py --dspark` 下载 DSpark 包，仅支持 35B-A3B。

```bash
python3 demo.py --dspark --question "介绍下存算一体的技术优势。" --max-new-tokens 1024
```

DSpark 模式启动时打印 `dspark verify=4 draft=3 block=15`；性能统计额外输出 `draft context`、`draft`、`verify` 耗时，以及轮数、草稿接受率和每轮输出 token 数。

可用 `--system-prompt` 指定系统提示词，`--perf false` 关闭性能统计，`--off_load` 在每个视觉单元后卸载 Visual，`--model-dir`、`--prefill-path`、`--decode-path`、`--embedding-path` 覆盖默认路径。

## 3 一键评估

以上步骤中的预编译 Demo 可以通过 `test.sh` 执行。默认执行 demo 步骤，会先下载预编译模型：

```bash
bash test.sh
bash test.sh --model_size 1b
bash test.sh --model_size 1b --skip_download
bash test.sh --system-prompt "请使用中文回答。"

# 35B-A3B DSpark
bash test.sh --dspark
```

`test.sh` 支持以下参数：

```bash
Usage: test.sh [options]
  -s, --step              Step to run: demo (default), quant, build, or all.
  -name, --model_name     Model name: minicpm-v-4.7.
  -size, --model_size     Model size: 1b or 35b-a3b (default).
  --ndevice               Device count: 1. Prebuilt packages are single-device.
  --system_prompt, --system-prompt
                          System prompt passed to demo.py.
  --dspark                Download the DSpark package (35b-a3b-dspark, 128k) and run demo.py --dspark.
  --skip_download         Run Demo using existing local model resources.
  -h, --help              Show this help message.
```

`demo` 只跑纯文本。`quant` 以 `CUDA_VISIBLE_DEVICES=0` 调 `ptq.py` 执行完整量化，`build` 用导出长度 8192 / 256 调 `build.py`。`--dspark` 仅支持 35B-A3B，量化时会一起下载 DSpark 草稿权重，并使用 `ptq.py` 默认的 `--dspark-model-dir`。普通包与 DSpark 包共用 `output/xh2`，切换模式时不要加 `--skip_download`。直接跑量化时同样只暴露一张卡：`CUDA_VISIBLE_DEVICES=0 python3 ptq.py`。

## 4 参考结果

### 4.1 演示结果

暂无结果，待后续实测补充。

### 4.2 性能结果

暂无可提供的参考性能数据，待后续实测补充。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
