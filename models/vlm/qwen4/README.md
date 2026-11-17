# Qwen3.8-Flash-Next

本示例使用 XH2 HMM Runtime 对 Qwen3.8-Flash-Next 进行图像和文本推理，并在 Host 侧读取 PLE 表。默认输入图片与描述提示词，`--mode text` 使用纯文本推理。

[TOC]

## 1 模型说明

- 模型名称：Qwen3.8-Flash-Next
- 支持版本：1.6.0
- 来源：[ModelScope 官方模型仓库](https://www.modelscope.cn/models/Qwen/Qwen3.8-Flash-Next)、[Qwen 官方项目页](https://github.com/QwenLM/Qwen3.8-Flash-Next)
- 许可：Qwen Community License 1.0（[模型权重随附的 LICENSE](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE)）

预训练模型权重由第三方提供，模型权重不随本工程发布。本例下载 XH2 HMM 发布包进行推理，不包含模型量化或编译流程。

本例只适用于 xh2。

### 默认配置

本目录使用 `config.yaml` 作为默认配置来源：

- `model_name=qwen3.8`
- `model_size=flash-next`
- `ndevice=4`，`ncore=2`
- `context_length=256k`，`prefill_length=256`
- `batch=1`，`quant_type=w4a8`
- HMM 产物目录：`output/xh2`

### 资源要求

**后摩设备运行要求：**

- Qwen3.8-Flash-Next 默认配置需要 4 个 XH2 设备（chips），每个设备使用 2 个核心。默认 `python demo.py` 会按此配置启动；单设备环境不满足默认配置。可以通过 `--ndevice` 和 `--device_ids` 显式指定设备，但需确保与 HMM 产物的编译规格兼容。

**量化硬件要求：**

- 本目录不提供量化流程，暂无数据。

**编译时 host 内存要求：**

- 本目录不提供编译流程，暂无数据。

## 2 快速开始

在仓库根目录配置运行环境后，进入 `models/vlm/qwen4`，运行 `test.sh` 获取 HMM 发布包并启动 Demo：

```bash
source env.sh
cd models/vlm/qwen4
bash test.sh
```

`test.sh` 默认先下载 HMM 发布包，再以确定性 argmax 运行 Demo。默认从 `output/xh2` 查找 Prefill/Decode HMMS，并使用以下资源：

- tokenizer 配置：`output/xh2/hmquant/hf_config`
- 量化 embedding：`output/xh2/hmquant/quant_embedding.pt`
- PLE packed 表：`output/xh2/qwen3.8-flash-next_text.ple1.packed.bin`
- PLE exponent 表：`output/xh2/qwen3.8-flash-next_text.ple1.exponent.bin`

默认运行需要 4 个 XH2 设备、每设备 2 个核心。可显式指定设备，例如：

```bash
python demo.py \
  --ndevice 4 \
  --device_ids 0,1,2,3 \
  --question "请描述这张图片。" \
  --max-new-tokens 32
```

已准备好发布包时，可以直接执行 `python demo.py`；默认图片为 `${HOUMO_EXAMPLES_PATH}/data/pic/beach.jpeg`（未设置该变量时使用本仓库根目录），默认提示词为“请描述这张图片。”。默认采用采样，`--do-argmax true` 可启用确定性生成。未指定 `--max-new-tokens` 时，生成持续到 EOS 或模型 context 容量上限。

```bash
# 自定义图片与描述提示词；可传入多张图片
python demo.py --mode image --image-path /path/to/image.jpg --question "描述这张图片。"

# 仅文本：不加载 Vision HMM，也不读取默认图片
python demo.py --mode text --question "请介绍一下存算一体技术的优势。"
```

当前发布包的语言模型文件为：

```text
output/xh2/qwen3.8-flash-next_prefill.hmms
output/xh2/qwen3.8-flash-next_decode.hmms
```

可通过 `--prefill_path` 和 `--decode_path` 显式指定其他位置的对应文件。

### Image 预处理与 Vision gear

图像路径参考 qwen3.5 的动态 Vision 流程：RGB 图像按宽高比 resize、归一化，再按 `patch_size=16`、`temporal_patch_size=2`、`merge_size=2` 展平为 temporal patches。每张图片的像素预算受已加载的最大 Vision gear 限制。原生 chat template 中的 image placeholder 按实际视觉 token 数展开，Vision 输出仅替换这些位置的 embedding；原始 token IDs 仍交给 Host PLE 计算 ngram。

默认在模型目录加载实际存在的 `qwen3.8-flash-next_visual_m<gear>.hmm`，gear 候选为 `96, 196, 384, 704, 1536`；也可通过 `--vision-path` 显式传入多个 HMM。每张图片选择最小可容纳 gear，patch 补零后构造插值位置、视觉 RoPE 和 attention mask，输出按有效 token 数裁剪。多个 gear 在同一设备上使用同一个 `WeightManager`，由 Runtime 复用相同权重的显存，不为每个 gear 创建独立权重管理器；静态输入输出 buffer 仍按各图的 shape 管理。

语言模型使用图像三轴 MRoPE，QSA pooled position 保留未完成 C4 分组的起始位置，并贯通 Prefill 分块与 Decode；Decode 根据图像位置偏移继续编号。`--mode text` 保留文本 tokenization 和 embedding 路径。

### 当前 HMMS 输入输出契约

当前发布包 Prefill 每块处理 256 个 token，Decode 每步处理 1 个 token。两阶段均有 162 个输入，包含 146 个状态输入；Prefill 有 76 个输出，Decode 有 111 个输出。

- 位置输入使用 `time_position_ids`、`height_position_ids`、`width_position_ids`，以及对应的 `pool_*_position_ids`。
- QSA 输入包含池化控制量、query 有效位和 attention mask；状态包含索引 cache 和 key/value tail。
- Host PLE 输入 `ple_embeddings_1` 的 shape 为 Prefill `[1,256,16,160]`、Decode `[1,1,16,160]`；两阶段共享一份 Host PLE 表。
- context 容量以实际 HMM 签名为准。当前 `past_key_cache_*` 的序列维为 `262144`，即 256k；配置文件的 `context_length` 不会扩大已编译 HMM 的 cache。

Prefill/Decode 必须使用同一版本、相同状态契约的配套产物。加载时会校验输入输出签名，不能将新版 Prefill 与旧版 Decode 混用。

### 指定 PLE 路径

`--ple_path` 接收 PLE 文件名前缀，不包含 `.packed.bin` 或 `.exponent.bin`。默认值为：

```text
output/xh2/qwen3.8-flash-next_text.ple1
```

程序会在该前缀后拼接后缀，并检查文件是否存在：

```text
output/xh2/qwen3.8-flash-next_text.ple1.packed.bin
output/xh2/qwen3.8-flash-next_text.ple1.exponent.bin
```

如果 PLE 文件位于其他目录，传入该目录下的文件名前缀即可：

```bash
python demo.py \
  --mode text \
  --ple_path /path/to/ple/qwen3.8-flash-next_text.ple1 \
  --question "你好，请介绍一下自己。" \
  --max-new-tokens 32
```

PLE 哈希参数从 tokenizer 资源中的 `config.json` 按模型配置生成；PLE 表数据由 packed/exponent 文件提供。

## 3 一键评估

`test.sh` 只提供模型获取和 HMM Demo 推理，不包含量化或编译步骤。支持以下用法：

```bash
# 只下载 HMM 发布包
bash test.sh --step get_model

# 下载发布包并运行 Demo（默认行为）
bash test.sh --step demo

# 使用已下载的模型运行 Demo
bash test.sh --step demo --skip_download

# 仅运行文本推理
bash test.sh --step demo --skip_download --mode text --question "你好，请介绍一下自己。"

# 完整执行获取和推理
bash test.sh --step all
```

可通过 `--model_dir` 指定下载和推理目录，通过 `--device_ids` 指定 4 个 XH2 设备 ID。当前发布包需要 4 个设备、每设备 2 个核心。仓库 CI 也包含该 Demo 的模型测试接入。

## 4 Cache 管理

`qwen4.py` 按状态类型分别管理 cache。Prefill/Decode 的状态输入名称、shape 和 dtype 必须一致；共享绑定还必须满足 Runtime 的设备布局要求。

| Cache | Prefill/Decode 共享方式 | 执行后的更新方式 |
| --- | --- | --- |
| `delta_conv_state_*`、`delta_recurrent_state_*`、`qsa_indexer_key_cache_*` | 共用一套 buffer 和 active 索引 | 任一阶段有 `present_*` 或 `verify_*` 输出时分配 ping/pong，执行成功后选择有效状态并切换；没有显式输出时共用一个 buffer，由图内原地更新 |
| `past_key_cache_*`、`past_value_cache_*` | 共用一个 inplace buffer | 不分配 pong、不切换、不做阶段间 copy；若存在 `present_*` 端口，也绑定到同一个 buffer |
| `ple_conv_state_*` | 各阶段保留固定输入 buffer，不重新绑定 | 将 `present_*` 输出 copy 回本阶段输入；阶段切换时 copy 到目标阶段 |
| `ple_ngram_history_*` | 各阶段保留固定输入 buffer，不重新绑定 | Host PLE 在执行成功后按有效 token 更新历史窗口；阶段切换时 copy 到目标阶段 |
| `qsa_indexer_key_tail_*`、`qsa_key_tail_*`、`qsa_value_tail_*` 等其他状态 | 各阶段保留固定输入 buffer | 有显式输出时 copy 写回，无输出时原地更新；阶段切换时 copy 到目标阶段 |

共享 cache 由 Prefill 提供初始输入 buffer，需要 pong 时仅在初始化时 clone 一次。Decode 的对应输入以 dummy tensor 加载，随后绑定共享 buffer，避免独立分配一套 cache。正常 ping-pong 过程为：

```text
Prefill：输入 A → 输出 B → active=B
Decode 第 1 步：输入 B → 输出 A → active=A
Decode 第 2 步：输入 A → 输出 B → active=B
```

每次状态提交后都会同步更新两阶段的绑定，因此阶段切换无需 copy 共享 cache。K/V inplace cache 始终使用同一份内存，不参与上述交替。部分长度的静态块若提供 `verify_*` 状态栈，则选取第 `valid_length - 1` 个状态，避免提交 padding 尾部状态；当前实现通过 Host 读取和写回完成此选择。

当前 HMMS 的两类 PLE 状态和 QSA tail 为 HOST tensor，不走设备共享绑定，以免触发 Runtime 的 COMPND 要求。绑定失败时，异常会包含阶段、cache 名、输入/输出方向、实际端口和 buffer 索引，并保留底层异常。新请求会清零 cache、将共享 active 索引恢复为 0，并按 PLE 配置初始化 ngram history。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
