# Qwen3.5 / Qwen3.6 / Qwen3.8

本示例展示如何把 Qwen3.5 、Qwen3.6 和Qwen3.8模型量化和编译，部署到后摩芯片的设备上。

[TOC]

## 1 模型说明

本例使用的模型实现来源于 ModelScope 的预训练模型：

- 模型名称: Qwen3.5-0.8B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.5-0.8B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.5-2B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.5-2B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.5-4B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.5-4B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.5-9B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.5-9B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.5-122B-A10B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.5-122B-A10B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.6-27B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.6-27B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.6-35B-A3B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.6-35B-A3B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

- 模型名称: Qwen3.8-27B
- 来源: https://www.modelscope.cn/models/Qwen/Qwen3.8-27B
- 许可: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)

预训练模型在运行时下载，工程发布**不包含**该模型。

本例只适用于xh2。

当前目录使用 `config.yaml` 管理 `get_model.py`、`ptq.py`、`build.py`、`python/demo.py` 和 `python/demo_mtp.py` 的模型默认值。每个 `model_name` / `model_size` 节点通过 `workflow_config` 指定 `configs_merak` 中的量化导出配置。当前默认模型为：

- `model_name=qwen3.6`
- `model_size=35b-a3b`
- `context_length=256k`
- `prefill_length=256`
- `ndevice=1`

支持的模型组合为：

- `qwen3.5`: `0.8b`、`2b`、`4b`、`9b`、`122b-a10b`
- `qwen3.6`: `27b`、`35b-a3b`
- `qwen3.8`: `27b`

标准流程编译产物命名统一为：

- `${model_name}-${model_size}_prefill.hmm`
- `${model_name}-${model_size}_decode.hmm`
- `${model_name}-${model_size}_visual_m1536.hmm`
- `${model_name}-${model_size}_visual_m704.hmm`
- `${model_name}-${model_size}_visual_m384.hmm`
- `${model_name}-${model_size}_visual_m196.hmm`
- `${model_name}-${model_size}_visual_m96.hmm`

MTP 流程额外产物命名为：

- `${model_name}-${model_size}_prefill_mtp.hmm`
- `${model_name}-${model_size}_decode_mtp.hmm`

LoRA 流程当前仅在 `qwen3.6-35b-a3b` 示例中提供，使用 `--lora` 作为能力开关，不在 `config.yaml` 中新增独立模型名。LoRA 只编译一份 prefill/decode HMM，并额外导出带 adapter 名的 LoRA input 目录：

- `${model_name}-${model_size}_prefill.hmm`
- `${model_name}-${model_size}_decode.hmm`
- `${model_name}-${model_size}_${adapter_name}_prefill_lora_input/`
- `${model_name}-${model_size}_${adapter_name}_decode_lora_input/`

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

目前 Qwen3.5 / Qwen3.6 /Qwen3.8 模型仅提供 python 脚本编译方式。芯片模型只能在 Linux 环境下量化和编译。

### 2.1 环境准备

安装示例运行所需的 python 依赖，建议使用 venv。

```bash
pip3 install -r requirements.txt
pip3 install -r ../../../hmodel/gptqmodel/requirements.txt
```

### 2.2 获取模型和数据

通过 `get_model.py` 下载模型，可通过参数选择下载原始模型或芯片模型。

现在***不再提供***qwen3.6-27b的量化模型下载，如果需要使用请自行下载原始权重并进行量化编译

```bash
# 下载原始模型用于量化
python3 get_model.py --type raw --model_name qwen3.5 --model_size 9b
python3 get_model.py --type raw --model_name qwen3.6 --model_size 35b-a3b

# 下载 Qwen3.6-35B-A3B LoRA 流程所需原始模型和 LoRA 数据
python3 get_model.py --type raw --model_name qwen3.6 --model_size 35b-a3b --lora

# 下载预编译模型用于演示
python3 get_model.py --type hmm --model_name qwen3.6 --model_size 35b-a3b
```

若需要 MTP 预编译模型，可增加 `--mtp`。

### 2.3 量化

量化需要使用 GPU，并在宿主机安装与 CUDA 12.8 兼容的 CUDA 和驱动。启动 docker 时需要将 GPU 映射到容器内，例如：

```bash
docker run -it --gpus all --pid=host -w /hmdd -v $PWD:/hmdd --shm-size 64g harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
```

注意：qwen3.5-122b-a10b 模型的量化需要单个 GPU 显存不少于 80 G

进入 docker 后，在仓库根目录执行 `source env.sh`，再进入当前目录运行 `ptq.py`。

```bash
source env.sh
cd models/llm/qwen3.5
```

推荐先通过 `get_model.py --type raw` 下载原始模型，再通过模型名称和尺寸执行量化：

```bash
python3 ptq.py \
  --model_name qwen3.6 \
  --model_size 35b-a3b
```

LoRA 量化导出当前用于 `qwen3.6-35b-a3b` 示例，可增加 `--lora` 自动选择对应的 `_lora.yaml` workflow：

```bash
python3 ptq.py \
  --model_name qwen3.6 \
  --model_size 35b-a3b \
  --lora
```

Qwen3.8-27B DFlash2 量化，可增加 `--dflash`：

```bash
python3 ptq.py \
  --model_name qwen3.8 \
  --model_size 27b \
  --dflash
```

常用可选参数：

```bash
# 显式指定原始模型目录
python3 ptq.py \
  --model_name qwen3.6 \
  --model_size 35b-a3b \
  --model_dir /path/to/Qwen3.6-35B-A3B

# 覆盖 workflow yaml 中的量化 bit
python3 ptq.py \
  --model_name qwen3.6 \
  --model_size 35b-a3b \
  --bits 8

# 自动选择对应的 MTP workflow
python3 ptq.py \
  --model_name qwen3.6 \
  --model_size 35b-a3b \
  --mtp

# 显式覆盖 workflow 配置，例如使用 DFlash workflow
python3 ptq.py \
  --model_name qwen3.6 \
  --model_size 35b-a3b \
  --quant_config_path /path/to/configs_merak/workflows/xh2a/llm_models/qwen3_5_moe/35b_a3b/qwen3_6_35b_a3b_full_dflash.yaml
```

主要入参如下：

- `--config_path`：模型索引配置，默认为当前目录的 `config.yaml`。
- `--model_name`、`--model_size`：选择 `config.yaml` 中的模型节点。
- `--model_dir`：原始模型目录；不传时根据 `modelscope_repo` 自动生成。
- `--quant_config_path`：显式 workflow yaml；不传时根据 `workflow_config` 自动生成。
- `--mtp`：使用自动生成的 `_mtp.yaml` workflow。
- `--lora`：使用自动生成的 `_lora.yaml` workflow，并导出 LoRA adapter 相关 hmonnx。
- `--dflash`：使用自动生成的 `_dflash.yaml` workflow（仅支持 `qwen3.8-27b`）。
- `--output_dir`：最终 hmquant 产物输出目录，默认 `./output/${HOUMO_TARGET}/hmquant`。
- `--work_dir`：quant/export 中间输出目录，默认 `./work_dirs`。
- `--device`：quant、export、golden 和 quick test 使用的设备，默认 `cuda`。
- `--overwrite`：export 前删除已有的 export 输出目录。
- `--export-from-quanted-model`：输入已经量化的 HF 模型时跳过量化阶段。
- `--bits`：覆盖 workflow 中的 `quant.bits`。
- `--dump-golden`：导出后生成 golden 数据。
- `--quick-test`：导出后运行快速 HMONNX 测试。

`config.yaml` 当前为全部支持的模型组合配置了标准 `workflow_config`。仓库中另外提供
以下 MTP workflow：

- `qwen3.5/9b`
- `qwen3.6/27b`
- `qwen3.6/35b-a3b`
- `qwen3.8/27b`（`qwen3_8_27b_full_mtp.yaml`）

MTP 默认关闭（`test.sh` 的 `MTP=false`）。本机 greedy 中文说明文上 verify 比标准 decode 更贵、accepted/round 偏低时，MTP 不一定更快。建议在目标 prompt 上先看 accepted/round（大约 ≥ 2.6）以及 `verify.run` 对比 `decode.run`，再决定是否 `--mtp`。不要把 MTP 当成量化开关。

对没有对应 `_mtp.yaml` 文件的模型使用 `--mtp` 时，`ptq.py` 会在最终工作流文件检查
阶段报 `Workflow config not found`。DFlash、GPTQ 或其他变体可通过
`--quant_config_path` 显式指定对应的 workflow yaml。

量化导出输出位于 `output/${HOUMO_TARGET}/hmquant`。

### 2.4 编译

标准编译：

```bash
python3 build.py --model_name qwen3.6 --model_size 35b-a3b
```

MTP 编译：

```bash
python3 build.py --model_name qwen3.6 --model_size 35b-a3b --mtp
```

Qwen3.8-27B DFlash2 编译：

```bash
python3 build.py --model_name qwen3.8 --model_size 27b --dflash
```

LoRA 编译：

```bash
python3 build.py --model_name qwen3.6 --model_size 35b-a3b --lora
```

LoRA 编译会在 `output/${HOUMO_TARGET}/hmquant/lora/` 下查找全部 adapter，但只编译排序后的第一个 adapter ONNX。不同 adapter 的图结构一致，因此 prefill/decode 各只保留一份 `.hmm`。编译结束后，`build.py` 对每个 adapter ONNX 调用 `tcim.build_lora_bundle_inputs`，生成互不覆盖的 LoRA input 目录。

新增 adapter 时不需要重新编译。保留编译产物里的 `constant_transform.json`，只对新的 hmonnx 重新生成 LoRA input。下面以 `qwen3.6-35b-a3b` 为例，`<adapter_name>` 和 `hmquant_***.onnx` 需换成实际 adapter 目录名和量化 ONNX 文件名：

```bash
python3 -m tcim.lora_bundle_input_builder \
  --config output/${HOUMO_TARGET}/tcim/qwen3.6-35b-a3b_prefill/qwen3.6-35b-a3b_prefill_lora/constant_transform.json \
  --onnx output/${HOUMO_TARGET}/hmquant/lora/<adapter_name>/prefill/hmquant_***.onnx \
  --output-dir output/${HOUMO_TARGET}/qwen3.6-35b-a3b_<adapter_name>_prefill_lora_input

python3 -m tcim.lora_bundle_input_builder \
  --config output/${HOUMO_TARGET}/tcim/qwen3.6-35b-a3b_decode/qwen3.6-35b-a3b_decode_lora/constant_transform.json \
  --onnx output/${HOUMO_TARGET}/hmquant/lora/<adapter_name>/decode/hmquant_***.onnx \
  --output-dir output/${HOUMO_TARGET}/qwen3.6-35b-a3b_<adapter_name>_decode_lora_input
```

`constant_transform.json` 由 `tcim.builder.api.build_from_hmonnx` 在 `--lora` 编译时写入 `output/${HOUMO_TARGET}/tcim/<hmm_name>/<hmm_name>_lora/`。prefill 和 decode 各有一份，记录 LoRA site 与 ConstantTransform 程序。如果后续还要接入新的 LoRA adapter，请保留该文件以及同目录下它引用的 `constant_transform.<sha256>.mlir`，这样只需重新生成 LoRA input，不必重新编译。没有新增 adapter 的需求时，可以不保留这两份编译中间文件。

编译器还会在 `output/${HOUMO_TARGET}/` 下写出不带 adapter 名的 `${model_name}-${model_size}_{prefill,decode}_lora_input/`。这是编译参考输入，不是某个 adapter 的最终输入，运行时使用带 adapter 名的目录。

标准输出名称为：

- `${model_name}-${model_size}_prefill.hmm`
- `${model_name}-${model_size}_decode.hmm`
- `${model_name}-${model_size}_visual_m${gear}.hmm`

动态视觉模型当前支持 `m96`、`m196`、`m384`、`m704` 和 `m1536` 五档 image token gear。Python demo 可以接收包含这些文件的目录，或通过重复 `--vision_path`、逗号分隔路径显式指定多个文件，并根据预处理后的 image token 数自动选择 gear。MTP 编译还会生成：

- `${model_name}-${model_size}_prefill_mtp.hmm`
- `${model_name}-${model_size}_decode_mtp.hmm`

DFlash2 编译还会生成：

- `${model_name}-${model_size}_dflash_draft_context.hmm`
- `${model_name}-${model_size}_dflash_draft_context_decode.hmm`
- `${model_name}-${model_size}_dflash_draft_decode.hmm`

LoRA 编译还会生成：

- `${model_name}-${model_size}_${adapter_name}_prefill_lora_input/`
- `${model_name}-${model_size}_${adapter_name}_decode_lora_input/`

### 2.5 演示

标准演示：

```bash
python3 python/demo.py --model_name qwen3.6 --model_size 35b-a3b
```

MTP 演示：

```bash
python3 python/demo_mtp.py --model_name qwen3.6 --model_size 35b-a3b
```

Qwen3.8-27B 同样走本目录 demo，只换 `--model_name` / `--model_size`：

```bash
python3 python/demo.py --model_name qwen3.8 --model_size 27b
python3 python/demo_mtp.py --model_name qwen3.8 --model_size 27b
```

Qwen3.8-27B DFlash2 演示（纯文本或图片输入均可）：

```bash
python3 python/demo_dflash.py --model_name qwen3.8 --model_size 27b
python3 python/demo_dflash.py --model_name qwen3.8 --model_size 27b --image_path /path/to/image.jpg
```

独立 token-argmax（方案 B）默认关闭，不改量化主图。需要时先按 `argmax/token_argmax.py --action export` 和 `argmax/token_argmax.py --action validate --compile` 编单 token 小图（`[1,1,V]`）和序列小图（`[1,S,V]`），再把路径传给 demo。HMM 必须和当前模型的 `vocab_size` 一致；Qwen3.6-35B-A3B 为 248320，Qwen3.8-27B 接入前先核对 HF `config.json`，不要默认复用 248320 产物。纯 greedy（需 `--do-argmax --topk 1 --topp 1`）且提供 `--token-argmax-single` 时，标准 decode / MTP draft logits 走 D2D skip-copy 绑进独立 HMM；同时提供 `--token-argmax-sequence` 时 MTP verify 的 `[1,S,V]`（S 由 HMM 输入形状决定，无需写死）同样 skip-copy。host 只读回 `token_inv_block` / `token_inv_offset`；未开 flag 或非纯 greedy（temperature / top-p / penalty / top-k 不是默认）时方案 B 回退 host `GreedySampler`（不静默吞掉采样参数）。Prefill 本路径仍是 host logits。

方案 A（argmax 熔进 draft/verify 主图）同样默认关闭。Module 发现 fused HMM 带 `draft_token_inv_*` / `verify_token_inv_*` 后不再 `get_output(logits)`，host 只读 inv 与 hidden。不要同时开 `--token-argmax-single/--token-argmax-sequence`。可用产物是 composed ONNX（`output/xh2/composed_{draft,verify}_argmax_nokeep.onnx`）和 `argmax/reports/a_nokeep_logits/` 的编译记录；打包成 19G/1.2G 的 fused HMM 已删，LQ50 24G 载不进，**不要再编同一套去跑 demo**。

```bash
python3 python/demo.py --model_name qwen3.6 --model_size 35b-a3b \
  --do-argmax --topk 1 --topp 1 \
  --token-argmax-single argmax/reports/b_standalone_s1/token_argmax_s1.hmm

python3 python/demo_mtp.py --model_name qwen3.6 --model_size 35b-a3b \
  --token-argmax-single argmax/reports/b_standalone_s1/token_argmax_s1.hmm \
  --token-argmax-sequence argmax/reports/b_standalone_s5/token_argmax_s5.hmm
```

LoRA 演示：

```bash
python3 python/demo.py --model_name qwen3.6 --model_size 35b-a3b --lora
```

开启 `--lora` 后，demo 会在 `output/${HOUMO_TARGET}` 下自动查找 `${model_name}-${model_size}_${adapter_name}_prefill_lora_input/`。若存在多个 adapter，默认选择排序后的第一个目录，并在日志中打印选中的 LoRA input 目录。

交互模式下可输入 `switch lora` 动态切换 LoRA：

```bash
python3 python/demo.py --model_name qwen3.6 --model_size 35b-a3b --lora --it
```

输入 `switch lora` 后：

- 输入有效 LoRA input 目录：切换到该 LoRA adapter。
- 输入 `base`：切换到 base 模式，LoRA input 使用 zero 填充。
- 输入不存在的目录：提示重新输入。

交互模式每轮还会询问图片路径。只有输入图片路径并回车才进入 VLM；直接回车会忽略 `--image_path` 和默认图片，按无图的纯文本请求处理。非交互模式在未传 `--image_path` 时仍使用默认图片，供 CI 直接测试 VLM。

多设备场景下，demo 脚本会自动把 `prefill` / `decode` 默认模型后缀从 `.hmm` 切换为 `.hmms`，`visual` 仍保持 `.hmm`。

图文 / 视频问答时，本示例默认按官方 ModelScope / Hugging Face 模型卡构造 user content：**图片或视频在前，文本在后**。官方 `chat_template.jinja` 按 `content` 列表顺序展开，不自动重排；官方 README 的 VL 示例也是图像/视频项在前、文本项在后。因此默认 prompt 会展开为 `<|vision_start|><|image_pad|><|vision_end|>` 后再接用户问题。Qwen3.5、Qwen3.6、Qwen3.8 共用该约定。

## 3 一键评估

以上步骤可以通过 `test.sh` 脚本执行。脚本默认使用：

- `MODEL_NAME=qwen3.6`
- `MODEL_SIZE=35b-a3b`
- `NDEVICE=1`
- `MTP=false`

默认执行 `demo` 步骤：

```bash
# 默认执行 demo，会先下载预编译模型
bash test.sh

# 完整流程：下载原始模型 + workflow 量化导出 + 编译 + 演示
bash test.sh -s all
```

运行前请确保 `HOUMO_EXAMPLES_PATH` 指向当前仓库根目录。

`test.sh` 支持以下常用参数：

```bash
Usage: test.sh [options]
  -s, --step              Step to run. Default: demo. Choices: demo, build, quant, all.
                          Supports comma-separated values or repeated flags, e.g. -s quant,build or -s quant -s build.
  -name, --model_name     Model name. Choices: qwen3.5, qwen3.6, qwen3.8.
  -size, --model_size     Model size supported by the selected model name.
  --mtp                   Enable MTP mode; defaults to qwen3.8-27b when model is omitted.
  --dflash                Enable DFlash2 mode (qwen3.8-27b); demo uses python/demo_dflash.py.
  --lora                  Enable LoRA mode; only supports qwen3.6-35b-a3b.
  --ndevice               Number of devices. Default: 1.
  --context_length        Context length, such as 128k, 256k, or an integer token count.
                          Default: MTP 128k; DFlash2 128k (256k when ndevice>1); otherwise config.yaml for the selected model.
  --quant_type            Quantization type passed to model download.
  --skip_download         Skip model download.
  --system_prompt         System prompt passed to the Python demo.
  --do-argmax             Use Argmax in standard and prefix-caching demos;
                          MTP postprocessing always uses Argmax.
  -h, --help              Show this help message.
```

示例：

```bash
# 指定模型为 Qwen3.5-9B
bash test.sh --model_name qwen3.5 --model_size 9b

# 仅运行 quant，会先下载原始模型，再调用 ptq.py 量化导出
bash test.sh -s quant --model_name qwen3.6 --model_size 35b-a3b

# 仅运行 build，要求当前目录下已经有量化输出
bash test.sh -s build --model_name qwen3.6 --model_size 35b-a3b

# 仅运行 demo，会先下载预编译模型
bash test.sh -s demo --model_name qwen3.6 --model_size 35b-a3b

# 完整流程
bash test.sh -s all --model_name qwen3.6 --model_size 35b-a3b

# 验证 Qwen3.5-0.8B 完整流程
bash test.sh -s all --model_name qwen3.5 --model_size 0.8b

# MTP 完整流程
bash test.sh -s all --mtp --model_name qwen3.6 --model_size 35b-a3b --context_length 128k

# Qwen3.8-27B DFlash2 完整流程
bash test.sh -s all --dflash --model_name qwen3.8 --model_size 27b

# LoRA 完整流程
bash test.sh -s all --lora --model_name qwen3.6 --model_size 35b-a3b

# 跳过下载，直接使用当前目录已有模型
bash test.sh -s demo --skip_download --model_name qwen3.6 --model_size 35b-a3b

# 使用已有 LoRA 编译产物直接运行 demo
bash test.sh -s demo --skip_download --lora --model_name qwen3.6 --model_size 35b-a3b
```

当前脚本行为说明：

- 当前 MTP 支持范围：Qwen3.6 MTP 使用 `128k` context；Qwen3.8 MTP 使用 `128k` context、单芯片。未指定 `--context_length` 时，MTP 默认 `128k`，非 MTP 使用 `config.yaml` 中该模型的 `context_length`（例如 Qwen3.8-27B 为 `128k`，Qwen3.6-35B-A3B 为 `256k`）。显式传入时会以 `128k`/`256k` 形式传给模型下载，并在编译阶段转换为对应的 `131072`/`262144` token 数。
- `quant`：下载原始模型并调用 `ptq.py` 执行量化导出；启用 `--mtp` 时会把 `--mtp` 同步传给 `ptq.py`，由 `ptq.py` 自动选择 `_mtp.yaml` workflow；启用 `--lora` 时会把 `--lora` 同步传给 `ptq.py`，由 `ptq.py` 自动选择 `_lora.yaml` workflow；启用 `--dflash` 时会把 `--dflash` 同步传给 `ptq.py`。
- `build`：默认调用 `build.py`；当 `--mtp` 启用时调用 `build.py` 并配置参数 `--mtp`；当 `--lora` 启用时调用 `build.py --lora`，只编译排序后的第一个 LoRA adapter，其余 adapter 只生成 LoRA input；当 `--dflash` 启用时调用 `build.py --dflash`。
- `demo`：下载预编译模型后执行 `python/demo.py`；普通模式下仅 `qwen3.6-35b-a3b` 随后执行 `python/demo_video.py`（默认视频为 `data/video/beach.mp4`）；当 `--mtp` 启用时执行 `python/demo_mtp.py`；当 `--lora` 启用时执行 `python/demo.py --lora`；当 `--dflash` 启用时执行 `python/demo_dflash.py`。
- 非 MTP `demo`：先执行 Python demo，再生成 C++ demo 使用的 embedding 文件并编译 C++ demo；单设备时执行 C++ demo，环境中存在 `postmo_perf` 时继续执行性能测试。
- LoRA `demo`：跳过 prefix caching、C++ demo 和 `postmo_perf llm`。
- Python 和 C++ demo 会扫描输出目录中的 `${model_name}-${model_size}_visual_m${gear}.hmm` 并加载可用的 dynamic vision gears；`postmo_perf llm` 使用当前已发布的最大 gear，并保留 `visual.hmm` 兼容回退。没有可用视觉模型时脚本会报错退出。

## 4 参考结果

### 4.1 演示结果

#### Qwen3.6-35B-A3B 演示结果

```bash
prefill model loaded
decode model loaded
vision model loaded
question: 描述这些图片
images: ['/home/workspace/imodelzoo/tests/apis_tests/../../data/pic/beach.jpeg']
processor image_grid_thw: tensor([[ 1, 56, 56]])
processor image token count: 784
Running vision model...
image_embeds shape: torch.Size([784, 2048])
response:
这张图片展现了一幅温馨、宁静又充满活力的海滩场景，主要人物是一位年轻女性和一只金毛犬。
以下是详细描述：
🌅 **环境与氛围**：
- 时间似乎是日落或日出时分，阳光从画面右侧斜射过来，在沙滩和海面上洒下温暖的金色光芒。
- 背景是平静的海洋，海浪轻轻拍打着岸边，远处海天相接，视野开阔。
- 整体色调柔和温暖，带有梦幻般的逆光效果，营造出一种治愈、放松、人与自然和谐共处的氛围。

🐶 **狗狗**：
- 一只体型健壮的金毛寻回犬（或类似品种），毛色呈浅金色，在阳光下显得柔软发亮。
- 它戴着一条彩色图案的胸背带（可能是牵引绳的一部分），正坐着，前爪抬起，与女子击掌（“high five”），表情专注而友好。
- 尾巴自然垂在沙地上，姿态放松但配合度高，显示出良好的训练和亲密关系。

👩 **女子**：
- 年轻女性，长发披肩，面带灿烂笑容，侧脸对着镜头，眼神温柔地注视着狗狗。
- 她穿着格子衬衫（蓝白或灰白相间）和深色裤子，赤脚坐在沙滩上，姿态随意自然。
- 她伸出右手与狗狗击掌，动作轻盈，充满互动乐趣。

🏖️ **细节**：
- 沙滩上有清晰的脚印和凹陷，说明有人活动过。
- 狗狗旁边放着一个红色的小玩具（可能是绳结玩具），暗示他们刚刚玩耍过。
- 光线在人物和动物身上形成柔和的轮廓光，增强了画面的艺术感和情感温度。

✅ **总结**：
这是一张充满生活气息和情感温度的照片，捕捉了人与宠物之间纯真快乐的瞬间。它不仅展现了美丽的自然风光，更传递了陪伴、信任与幸福的主题，适合用于表达“治愈”、“陪伴”、“自由”或“简单快乐”的概念。

——  

====================================================================================================
                     Model Inference Performance Summary Report
====================================================================================================
Configuration Details:
  Batch Size:      1
  Input Length per Sample:    809 tokens
  Output Length per Sample:    433 tokens
  Number of Images:      1 images
  Prefill Model Load Time: 7380.25ms
  Decode Model Load Time:  206.93ms
  Vision Model Load Time: 1118.98ms
Vision Stage Performance:
  Total Time: 1278.11ms | Speed:    0.78 images/s
  Preprocessing Time: 81.88ms | Speed:   12.21 images/s
  API SetInput Time:  11.24ms
  API Inference Time: 1171.61ms | Speed:    0.85 images/s
  API GetOutput Time:  2.23ms
Prefill Stage Performance:
  Total Time: 2588.12ms | Speed:  312.58 tokens/s
  Tokenization Time:   15.26ms
  Embedding Time:   12.26ms
  API SetInput Time:  23.54ms
  API Inference Time: 1245.24ms | Prefill Speed:  649.67 tokens/s
  API GetOutput Time:  0.78ms
Decode Stage Performance:
  Total Time: 20242.60ms | Speed:   21.34 tokens/s
  Tokenization Time: 4578.06ms
  Embedding Time:   78.09ms
  API SetInput Time:   1.83ms
  API Inference Time: 33.72ms | Decode Speed:   29.66 tokens/s
  API GetOutput Time:  0.66ms
Overall Performance Metrics:
  TTFT (Time To First Token): 3866.24 ms
  TPOT (Time Per Output Token): 46.86 ms/token
  E2E Latency (End-to-End):     22.98 seconds
  E2E TPS (Throughput):         18.84 tokens/s
====================================================================================================
```

#### Qwen3.5-9B MTP 演示结果

```bash
prefill and prefill_mtp models loaded
decode_verify and decode_mtp models loaded
question:
请介绍一下存算一体技术的优势
response:
**存算一体**（Processing-in-Memory, PIM）是一种突破性的计算机架构技术，旨在解决传统冯·诺依曼架构中存在的核心瓶颈。

在传统的冯·诺依曼架构中，处理器（CPU/GPU）负责计算，而内存（DRAM/SSD）负责存储数据。两者通过总线进行通信。这种分离导致了著名的"**存储墙**"（Memory Wall）问题。存算一体技术通过将计算单元直接嵌入到存储单元中，让数据在存储位置直接进行计算，从而彻底改变了这一局面。

以下是存算一体技术的主要优势：

### 1. 突破“存储墙”，大幅提升能效比
这是存算一体最核心的优势。
*   **消除数据搬运能耗**：在传统架构中，移动数据（从内存到 CPU 再写回内存）所消耗的电能往往占据了总能耗的 60%~80%。存算一体让数据“原地计算”，几乎消除了长距离的数据传输能耗。
*   **降低功耗**：由于大幅减少了数据移动，存算一体芯片的功耗显著低于传统芯片，特别是在处理大量数据读取和写入的场景下。这使得它在**边缘计算**、**物联网**（IoT）和**移动设备**等对电池寿命敏感的场景中具有巨大潜力。

### 2. 显著降低延迟，提高计算速度
*   **减少通信延迟**：数据无需经过复杂的片外总线或片上缓存层级，直接在存储阵列内部完成运算，极大地缩短了数据访问和处理的等待时间。
*   **缓解带宽瓶颈**：传统架构中，内存带宽往往是限制系统整体速度的瓶颈。存算一体通过并行处理多个存储单元的数据，有效利用了存储带宽，使得系统整体吞吐量大幅提升。

### 3. 天然适合人工智能（AI）和大数据负载
现代 AI 应用（如深度学习、大语言模型）具有“数据密集”和“计算密集”的特点，且往往涉及大量的矩阵乘法运算。
*   **匹配 AI 负载特征**：AI 训练和推理过程中，数据在内存和处理器之间频繁往返。存算一体架构完美契合这种模式，能够高效处理大规模矩阵运算。
*   **支持稀疏计算**：许多存算一体架构（特别是基于 SRAM 或 ReRAM 的）能够利用存储单元的非线性特性，直接进行稀疏矩阵运算，这对于优化后的神经网络模型非常高效。

### 4. 简化系统架构，降低设计复杂度
*   **减少互联复杂度**：传统高性能计算需要极其复杂的片上网络（NoC）和片外互联来连接成千上万个核心和内存模块。存算一体将计算和存储集成在一起，简化了芯片内部的布线设计。
*   **降低封装成本**：由于减少了对外部高速内存接口（如 HBM 或 GDDR）的依赖，芯片封装和系统集成的成本有望降低。

### 5. 克服摩尔定律放缓带来的挑战
随着晶体管尺寸逼近物理极限，单纯依靠缩小晶体管来提升 CPU 频率和性能（摩尔定律）已难以为继，且功耗急剧上升。存算一体提供了一种**架构层面的创新路径**，在不依赖晶体管微缩的情况下，通过改变数据流动方式来继续提升性能并控制功耗。

---

### 总结与展望

| 特性 | 传统冯·诺依曼架构 | 存算一体架构 (PIM) |
| :--- | :--- | :--- |
| **数据流向** | 内存 $\leftrightarrow$ 处理器 (长距离) | 存储单元内部直接计算 (零距离) |
| **主要瓶颈** | 内存带宽与延迟 | 计算单元密度与互连 |
| **能耗分布** | 大部分能耗用于数据搬运 | 大部分能耗用于计算本身 |
| **适用场景** | 通用计算、逻辑控制 | AI 推理、大数据分析、边缘计算 |

**潜在挑战**：
尽管优势明显，存算一体目前也面临一些挑战，例如：
*   **编程模型复杂**：传统的软件（如 C/C++）难以直接利用 PIM 特性，需要新的编程模型和编译器支持。
*   **数据一致性**：在多线程或多核环境下，保证数据的一致性（Cache Coherence）比传统架构更复杂。
*   **制造良率**：新型存储材料（如 ReRAM, MRAM）与逻辑电路的集成工艺尚需成熟。

总体而言，存算一体被视为后摩尔时代解决算力与能耗矛盾的关键技术之一，特别是在人工智能和大数据爆发的当下，其应用前景非常广阔。

[SpecDecode] mode=mtp rounds=399 total_tokens=970 draft_tokens=1596 accepted=572 avg_accepted_per_round=1.43 acceptance_rate=35.84% mtp_prefill_tokens=29 drafts_per_round=4 elapsed_s=53.7641

====================================================================================================
                     Model Inference Performance Summary Report
====================================================================================================
Configuration Details:
  Batch Size:      1
  Input Length per Sample:     30 tokens
  Output Length per Sample:    970 tokens
  Prefill Model Load Time: 9817.03ms
  Decode Model Load Time:  435.12ms
Prefill Stage Performance:
  Total Time:  326.92ms | Speed:   91.77 tokens/s
  Tokenization Time:   18.20ms
  Embedding Time:    2.60ms
  API SetInput Time:   9.26ms
  API Inference Time: 192.97ms | Prefill Speed:  155.47 tokens/s
  API GetOutput Time: 76.16ms
Decode Stage Performance:
  Total Time: 53761.95ms | Speed:   18.02 tokens/s
  Tokenization Time:  981.17ms
  Embedding Time:  257.02ms
  API SetInput Time:   2.79ms
  API Inference Time: 40.65ms | Decode Speed:   24.60 tokens/s
  API GetOutput Time:  7.11ms
Overall Performance Metrics:
  TTFT (Time To First Token):  326.92 ms
  TPOT (Time Per Output Token): 55.48 ms/token
  E2E Latency (End-to-End):     54.13 seconds
  E2E TPS (Throughput):         17.92 tokens/s
====================================================================================================
```

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。

DFlash2 CI 使用独立的 2 卡/256k 用例，其他 Qwen3.5/Qwen3.6 单卡测试配置保持不变。下载并运行已发布的 2 卡包：

```bash
bash test.sh -s demo --dflash --model_name qwen3.8 --model_size 27b --ndevice 2 --context_length 256k
```

对应发布包为 `hmm_xh2_qwen3.8-27b-dflash2_w4a8_256_256k_b1_2chips_2cores_v1.6.0.zip`。
