# Xing4.0

本示例提供 Xing4.0-29B-A4B 的量化、HMONNX 导出、HMM/HMMS 编译与文本推理流程。

[TOC]

## 1 模型说明

- 模型名称：Xing4.0-29B-A4B。
- 来源：[ModelScope](https://www.modelscope.cn/models/XingChen-AGI/Xing4.0-29B-A4B)、[官方仓库](https://github.com/XingChen-AGI/Xing4.0-29B-A4B)。
- 许可：[Apache License 2.0](https://github.com/XingChen-AGI/Xing4.0-29B-A4B/blob/main/LICENSE)。

预训练权重由用户在运行时下载或自行准备，不随本工程源码分发。本例只适用于xh2。

### 默认配置

`config.yaml` 是模型默认值的配置来源，显式命令行参数优先：

| 参数 | 默认值 |
|---|---|
| model_name / model_size | xing4.0 / 29b-a4b |
| quant_type | w4a8（Attention、Dense MLP、Shared Expert 使用 W8 权重，Routed Expert 使用 W4） |
| context_length | 128k，即 131072 token |
| prefill_length | 256 |
| ndevice / ncore | 1 / 2 |
| HMONNX / HMM 输出目录 | output/xh2/hmquant / output/xh2 |

### 资源要求

- 后摩设备运行要求：29b-a4b 按单设备双核配置；实际显存需求取决于上下文长度、编译布局和权重共享。128K、256K 等容量需在目标设备上验证，不能仅根据配置值判断是否可运行。
- 量化硬件要求：需要 CUDA GPU 和足够的主机内存；29b-a4b 最低 GPU 显存暂无实测定值。
- 编译时 host 内存要求：29b-a4b 暂无最低内存实测数据，应预留模型加载及并行编译空间。

### 用于校准的数据集

校准数据由 workflow YAML 指定，默认使用外部量化仓库中的 `NeelNanda-pile-10k.jsonl`；该文件不可用时使用 WikiText-2。相关数据不随本工程源码分发，使用时须遵守其来源和许可：

- [NeelNanda/pile-10k 数据集说明](https://huggingface.co/datasets/NeelNanda/pile-10k)：组成数据的来源和使用条件见数据集说明。
- [WikiText-2](https://www.modelscope.cn/datasets/modelscope/wikitext)：CC BY-NC 4.0，仅用于研究和评估，须遵守非商业使用限制。

## 2 快速开始

### 2.1 环境准备

在开发容器内从仓库根目录加载环境，再进入模型目录：

```bash
source env.sh
cd models/llm/xing4.0
python -m pip install -r requirements.txt
```

量化及 HMONNX 推理需要 CUDA GPU，量化环境还需安装匹配的 `xhmodel_merak`、`xhquant` 和 GPTQModel。HMM 编译和推理需要匹配的 XH2 工具链及运行时。`test.sh` 沿用公共 `models/test_common.sh` 的虚拟环境及依赖检查规则。

### 2.2 获取模型和数据

`get_model.py` 使用 `utils.common.get_model_configs` 读取配置，通过 `utils.download.hmatc_get_file` 统一下载原始模型与芯片模型。原始模型默认从 `XingChen-AGI/Xing4.0-29B-A4B` 下载，保存到 `./Xing4.0-29B-A4B`；已有本地模型可通过软链接放到该目录或向 PTQ 显式传入路径。

```bash
python get_model.py --type raw
# 按已发布包的实际规格填写；下载成功后解压到 output/xh2
python get_model.py --type hmm --version v1.6.0 --context_length 128k --ndevice 1
```

HMM 下载依赖仓库中实际存在对应版本、精度、上下文长度和设备数的发布包，脚本不会生成不存在的模型。`--download_dir` 控制下载目录（默认当前目录），`--extract_dir` 控制 HMM 解压位置；`--version` 指定发布版本，未指定时读取当前 Houmo 环境版本。原始模型只在 `--type raw` 时下载，HMM 下载不会额外获取 HF 文件。

### 2.3 量化与 HMONNX 导出

量化需要 GPU 环境的开发容器，宿主机需安装兼容 CUDA 12.8 的 NVIDIA 驱动。以下示例从宿主机仓库根目录启动带 GPU 的容器，镜像版本应与已安装工具链一致：

```bash
docker run -it --gpus all --pid=host \
  -v "$PWD:/hmdd" -w /hmdd --shm-size 64g \
  harbor.houmo.ai/toolchain/release:Dadao-xh2-1.6.0-ubuntu24.04-x86.64 \
  /bin/bash
```

进入容器后，在仓库根目录加载环境并切换到模型目录：

```bash
source env.sh
cd models/llm/xing4.0
```

`ptq.py` 的 workflow 调用顺序为：`quant()` → `export()` → 可选 `dump_golden()`。默认读取本目录 `config.yaml` 及其中的 `workflow_config`。量化使用 GPTQModel 的 Xing recipe；导出和 Golden 使用 Xing 模型适配及 HMONNXInferenceV2，Prefill/Decode 通过共享加载器加载权重。

以下命令在模型目录执行，原始模型位于 `./Xing4.0-29B-A4B`；也可通过 `--model_dir` 指定其他路径：

```bash
python ptq.py --context_length 8k --dump-golden --device cuda:0
```

默认量化目录是 `work_dirs/xing4_0_quant`，导出工作目录是 `work_dirs/xing4_0_export`；全部指定阶段成功后，将唯一 `hmquant_*` 目录的内容移入 `output/xh2/hmquant`，直接包含 `prefill/`、`decode/`、`hf_config/`、`quant_embedding.pt` 和 metadata。导出 context 采用 `config.yaml` 的 `context_length`，Prefill chunk 默认为 256；校准样本长度由 workflow 的 `quant.calibration.seqlen` 配置，与导出 cache 容量分别配置。

分阶段运行：

```bash
python ptq.py --quant-only --device cuda:0
python ptq.py \
  --model_dir work_dirs/xing4_0_quant \
  --export-from-quanted-model \
  --context_length 8k --dump-golden --device cuda:0
```

量化 checkpoint 保存在 `work_dirs/xing4_0_quant` 的模型子目录中；导出入口接受 checkpoint 本身或包含唯一 checkpoint 的父目录（以子目录中的 `config.json` 识别）。兼容 `--export-only --quant_dir <已量化目录>`。已有 HMONNX 时仅生成 Golden：

```bash
python ptq.py \
  --golden-only --export_dir output/xh2/hmquant \
  --device cuda:0
```

Golden 示例显式指向包含 `golden_meta_info.json` 的 HMONNX 导出目录。脚本核对 metadata 后适配 workflow 所需的容器路径；有多个候选导出包时会报错，不会静默选择。数据保存在导出包的 `prefill/step_0/`、`decode/step_0/` 下，具体版本可能将 `.npy` 放在与 ONNX 同名的子目录中。`--golden-prompt` 指定文本；Golden 至少生成两个 token，保证执行 Decode。

`--output_dir` 可指定最终发布目录；量化和导出的工作目录仍位于当前目录的 `work_dirs`。`--overwrite` 替换已有普通导出/输出目录。若原来的 `output/xh2/hmquant` 是软链接，请先选择新的 `--output_dir output/xh2/hmquant_8k`，编译时对应传入 `--model_dir output/xh2/hmquant_8k`；脚本不会删除软链接指向的旧模型。

### 2.4 编译与 Golden 校验

编译输入目录应包含 Merak 导出的 `golden_meta_info.json` 和 prefill/decode HMONNX 文件，也可以传入包含唯一一个 `hmquant_*` 导出子目录的父目录。加载 XH2 编译环境后执行：

`build.py` 默认读取本目录的 `config.yaml`，当前默认模型为 Xing4.0-29B-A4B、单设备双核、256 Prefill chunk，上下文长度读取配置。输入目录默认是本示例的 `output/xh2/hmquant`，由 PTQ 默认输出，已有导出也可通过软链接接入；输出目录为本示例的 `output/xh2`。配置中的相对输出路径以配置文件所在目录为基准，命令行传入的相对路径以当前工作目录为基准；命令行参数优先于配置。

```bash
mkdir -p output/xh2
python build.py
```

可以通过 `--config /path/to/config.yaml` 指定其他配置，或直接覆盖模型路径：

```bash
export HOUMO_TARGET=xh2
python build.py \
  --model_dir /path/to/xing4_0/export \
  --output_dir output/xh2
```

`--context_length` 和 `--prefill_length` 默认采用配置值；配置未指定时采用导出的 cache 长度和 Prefill chunk 长度。可以在导出 metadata 的 `max_pe_length` 位置编码上限内指定其他编译长度。`--ncore`、`--ndevice`、`--j` 和 `--flash_attention` 分别控制核数、设备数、并行编译任务数和 FlashAttention 优化模式。输出前缀默认是 `xing4.0-29b-a4b`，可通过 `--model_name` 和 `--model_size` 指定。

例如，使用当前已导出的模型编译单设备 128K 上下文模型：

```bash
python build.py \
  --output_dir output/xh2 \
  --context_length 131072 --prefill_length 256 \
  --ncore 2 --ndevice 1 --j 16
```

脚本依次编译 `xing4.0-29b-a4b_prefill` 和 `xing4.0-29b-a4b_decode`，通过 HMATC 的 `Xh2Exec.build_from_hmonnx` 调用编译器。`--enable_common_subgraph` 和 `--enable_xh2_stable_output` 可分别开启公共子图优化和稳定输出。编译需要安装 `hmatc` 和 TCIM 编译器；128K 模型的设备内存需求需在目标硬件上验证。

已有与编译模型输入形状匹配的 Golden `.npy` 时，可以只运行校验，或使用 `--stage all` 在编译后校验：

```bash
python build.py --stage test --golden_dir /path/to/golden
```

Golden 目录需分别包含 `prefill/`、`decode/` 子目录。校验会在设备上各运行一次 HMM，并将输出与 Golden 比较，余弦相似度阈值为 0.98。通过 `ptq.py --dump-golden` 生成配套 Golden 后可直接运行 `--stage test`；也可通过 `--golden_dir` 指定其他同形状数据。未指定时脚本从 `--model_dir` 对应的导出目录查找；默认 `--stage build` 只编译。

编译完成后，单设备产物为：

```text
output/xh2/
├── xing4.0-29b-a4b_prefill.hmm
├── xing4.0-29b-a4b_decode.hmm
└── hmquant/
    ├── hf_config/
    └── quant_embedding.pt
```

`--ndevice 2` 时模型后缀为 `.hmms`。编译脚本会从输入导出包复制 `hf_config/` 和 `quant_embedding.pt`，独立输出目录可以直接用于推理；缺少必要资源时会报错。

### 2.5 演示

进入与 XHQuantTool 兼容的推理环境。Demo 从 `config.yaml` 读取默认模型名称、规格、设备数和输出目录；HMM 推理从该输出目录查找 Prefill、Decode，并在 `hmquant` 导出目录查找 tokenizer、embedding：

```bash
python demo.py \
  --backend hmm \
  --ndevice 1 --question "请介绍一下 Xing4.0。" --max-new-tokens 128
```

HMONNX 推理传入导出目录，程序直接按 `prefill/`、`decode/`、`hf_config/` 和 `quant_embedding.pt` 的目录结构加载；上下文长度从模型输入形状获取，无需 metadata 文件：

```bash
python demo.py \
  --backend hmonnx \
  --model_dir output/xh2/hmquant \
  --ndevice 1 --question "请介绍一下 Xing4.0。" --max-new-tokens 128
```

`--config` 可切换配置文件，`--model_name`、`--model_size`、`--ndevice` 可覆盖默认值；`--prefill_path`、`--decode_path`、`--embedding_path` 和 `--tokenizer_dir` 可单独指定资产。`--it true` 开启交互模式，`--history true` 在交互模式保留上下文。`--max-new-tokens` 默认 `None`，未指定时生成到 EOS 或模型上下文容量上限。HMM 与 HMONNX 推理都通过目录内的 PostMo Engine 执行。

前后处理与 xh2modelzoo Xing HMONNX Demo 对齐：默认启用思考模式并使用 argmax，
保留 tokenizer 默认 BOS；重复惩罚读取产物 `hf_config/generation_config.json`
（当前产物为 1.05），作用于提示词及已生成 token。`--enable-thinking false`、
`--do-argmax false`、`--repetition-penalty` 等显式参数仍可覆盖默认值。
输出解码关闭空格清理并去除首尾空白。比较两入口时，应使用完全相同的提示词、
产物、生成上限，并在 xh2modelzoo 命令前设置 `ENABLE_HMINFERENCE_V2=1`。

Prefill 与 Decode 共享 KV cache 输入缓冲区，使用图中 KVCache 算子的原地更新语义。当前推理入口读取 `logits` 输出，不要求显式 cache 输出。

## 3 一键评估

`test.sh -s demo` 默认下载当前规格的发布 HMM；使用 `--skip_download` 则直接使用已有模型。仅执行本地 Demo 时，需预先放好 `output/xh2` 的 Prefill/Decode HMM 和 `hmquant` 配套资源。

```bash
# 下载发布 HMM 并推理（发布包必须存在）
bash test.sh -s demo --context_length 128k

# 使用已有 HMM，不下载
bash test.sh -s demo --skip_download

# 量化与导出；输出目录需不存在或为空
bash test.sh -s quant

# 编译已有 HMONNX
bash test.sh -s build

# 一次完成量化、导出、编译、推理，显式使用 8K
bash test.sh -s all --context_length 8k

# 分阶段组合
bash test.sh -s quant,build --context_length 8k
```

`--context_length` 和 `--prefill_length` 会同时传递到 PTQ 导出和编译。省略时读取 `config.yaml`。context 必须不小于 Prefill chunk；例如 `128k` 表示 131072 token，而 `128` 只表示 128 token。容量应按实际编译布局和显存峰值选择。`--model_dir` 指定 Demo 模型目录；`--skip_download` 禁止 Demo 下载。默认不生成 Golden；需要时使用前述 `ptq.py --dump-golden` 或 `--golden-only` 命令。

脚本的 Demo 使用 argmax，最多生成 256 个 token。已有导出或输出不会被 `test.sh` 自动覆盖；需要重新导出时，先备份已有产物，再按前述 PTQ 参数显式处理。

## 4 参考结果

### 4.1 演示结果

暂无结果，待后续实测补充。

### 4.2 性能结果

暂无可提供的参考性能数据，待后续实测补充。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
