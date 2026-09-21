# Ornith 1.0-35B-A3B

本示例通过 HMATC 调用 xh2modelzoo 统一接口，完成 Ornith 1.0-35B-A3B 的量化导出、XH2 编译和图文推理。

## 模型与配置

- xh2modelzoo `model_id`：`ornith-1.0-35b-a3b`
- 原始模型：[deepreinforce-ai/Ornith-1.0-35B](https://www.modelscope.cn/models/deepreinforce-ai/Ornith-1.0-35B)
- 量化方法：`auto`，当前注册表会选择 AutoRound
- 默认精度：W4A8；attention 和 shared expert 使用 W8A8
- 默认组件：五档 `visual_m*`、`prefill`、`decode`
- 本示例默认 prefill 长度：256，与当前 xh2modelzoo 注册缺省值一致
- 本示例默认 context length：262144（256K），是显式发布规格；省略该字段时
  xh2modelzoo 当前注册缺省值为 2048

配置分为两个相互独立的边界：

- `configs/ornith-1.0-35b-a3b.yml`：仅供 HMATC 量化和编译使用；文件内的 `model.model_id` 是 xh2modelzoo 身份。
- `model_specs.yml`：描述模型规格、ModelScope 下载源和内部制品发布参数，并通过 `config_path` 显式关联 HMATC 配置，供内外部展示及发版管理使用；HMATC 和 xh2modelzoo 均不读取该文件。

`model_specs.yml` 延续旧示例 `model_configs -> model_name -> model_size` 的组织方式。`model_name/model_size` 是发布身份，和 xh2modelzoo 的 `model_id` 分别维护，不再由工具配置相互推导。这里的 `quant_type: w4a8` 是发布展示字段，表示 LLM/模型主体的量化精度，不表示 visual、prefill、decode 等 HMONNX 组件的部署精度；实际执行参数以 `config_path` 指向的 HMATC 配置为准。

## 环境准备

```bash
source env.sh
cd models/vlm/ornith1.0
export HOUMO_TARGET=xh2
pip3 install -r requirements.txt
```

量化和编译还需要当前 XH2 工具链以及 xh2modelzoo 所声明的 AutoRound/GPTQModel 依赖。

## 下载原始模型

```bash
python3 get_model.py --model_specs model_specs.yml --type raw
```

脚本读取 `model_specs.yml` 中的 `modelscope_repo`，默认将模型下载到 `models/Ornith-1.0-35B`。该目录与 HMATC 配置中的 `model.model_dir` 保持一致。

只运行 Demo 时，可以从内部制品库下载预编译产物：

```bash
python3 get_model.py --model_specs model_specs.yml --type hmm
```

## 量化与编译

```bash
hmatc quant -c configs/ornith-1.0-35b-a3b.yml
hmatc build -c configs/ornith-1.0-35b-a3b.yml
```

量化产物写入 `output/xh2/hmquant`。xh2modelzoo 负责生成结构化的 `export_meta_info.json`，HMATC 据此选择可编译组件。编译产物默认写入：

```text
output/xh2/ornith-1.0-35b-a3b_prefill.hmm
output/xh2/ornith-1.0-35b-a3b_decode.hmm
output/xh2/ornith-1.0-35b-a3b_visual_m96.hmm
output/xh2/ornith-1.0-35b-a3b_visual_m196.hmm
output/xh2/ornith-1.0-35b-a3b_visual_m384.hmm
output/xh2/ornith-1.0-35b-a3b_visual_m704.hmm
output/xh2/ornith-1.0-35b-a3b_visual_m1536.hmm
output/xh2/effective_build.yaml
```

`quant.method: auto` 不表示任意算法；HMATC 会联合 `describe_model` 校验，当前 Ornith 注册项仅允许 AutoRound。`quant.low_memory: auto` 遵循所选 workflow 的默认导出模式。`quant.precision` 显式锁定模型主体为 W4A8；当前注册的 MoE 精度策略中，attention/shared expert 使用 W8A8，routed expert 使用 W4A8。该字段不同于 HMONNX 组件的部署精度，组件部署精度未覆写时继续采用 xh2modelzoo workflow 的默认值。

`quant.prefill_chunk_length: 256` 与当前注册缺省值一致；`quant.context_length: 262144` 则是本示例主动选择的 256K 发布规格。两项都显式保存在配置中，因此上游注册缺省值变化不会静默改变本示例产物。`build` 中的同名字段保持一致，确保编译产物与导出图使用同一长度规格。

## Demo

```bash
python3 demo.py --model output/xh2
```

`--backend` 控制推理后端，支持 `hmm` 和 `hmonnx`，默认是正式发布路径 `hmm`。
HMONNX 调试推理复用 `hmatc.infer.runtime`，可将 `--model` 指向目标输出根目录或直接
指向 `hmquant` package：

```bash
python3 demo.py --backend hmonnx --model output/xh2 --device 0
# 等价：--model output/xh2/hmquant
```

默认图片为 `data/pic/beach.jpeg`，默认问题为“描述这张图片”。自定义输入示例：

```bash
python3 demo.py \
  --model output/xh2 \
  --device 0 \
  --question "请详细描述图片中的内容" \
  --image_path /path/to/image.jpg
```

HMM 后端按稳定的组件后缀查找 prefill、decode 和各档 visual HMM，并从其
`hmquant` 子目录加载 `quant_embedding.pt` 和 `hf_config`。HMONNX 后端读取
`hmquant/export_meta_info.json` 定位 prefill、decode、visual、embedding 和 tokenizer，
不会扫描或猜测 ONNX 组件。两种后端共用同一套前处理、KV Cache、采样和解码逻辑。
Demo 不读取 HMATC 配置或 `model_specs.yml`。

`--device/-d` 接收明确的运行设备 ID，默认值为 `0`，最多支持 4 个设备。单设备可传 `--device 0` 或 `--device 1`，多设备按顺序传入逗号分隔的 ID，例如 `--device 0,1` 或 `--device 0,1,2,3`。设备 ID 不允许为空、为负数或重复。单设备模式加载 `.hmm`，多设备模式加载 `.hmms`；这里表达的是运行位置，不再通过设备数量隐式生成 `0..N-1`。

### Visual 前处理与档位路由

xh2modelzoo 当前为 Ornith/Qwen3.5 定义的是动态 patch-token 协议，而不是固定宽高的 visual 图。标准前处理和路由规则如下：

1. `process_vision_info` 解析消息中的图片，`Qwen3_5ImageProcessor` 使用 `smart_resize` 保持原始宽高比缩放。
2. 缩放后的宽高都必须是 `patch_size × spatial_merge_size = 16 × 2 = 32` 的整数倍。
3. 默认最小像素数为 `65,536`；最大像素数由最大 visual 档位计算：`1536 × 2² × 16² = 1,572,864`。超过上限的图片会先等比例缩小，过小的图片会等比例放大；原始宽高比大于 `200` 时直接拒绝。
4. Processor 对图片执行归一化和 patch 化，得到 flattened `pixel_values` 以及对应的 `image_grid_thw = [t, h, w]`。当前图片路径要求 `t = 1`。
5. 实际 patch token 数为 `t × h × w`；经过 `2 × 2` spatial merge 后，image token 数为：

   ```text
   image_tokens = t × h × w / 4
   ```

6. Runtime 按 `smallest_fit` 选择第一个容量不小于 `image_tokens` 的 visual HMM：

   | image token 数 | visual HMM | patch token 容量 |
   | ---: | --- | ---: |
   | `1～96` | `*_visual_m96.hmm` | 384 |
   | `97～196` | `*_visual_m196.hmm` | 784 |
   | `197～384` | `*_visual_m384.hmm` | 1536 |
   | `385～704` | `*_visual_m704.hmm` | 2816 |
   | `705～1536` | `*_visual_m1536.hmm` | 6144 |

7. 原始 flattened patches 在右侧补零到所选档位的固定 patch 容量，同时生成 `position_ids`、`position_weights`、`rotary_position_ids` 和 additive `attention_mask`；mask 会屏蔽补零部分。
8. Visual HMM 输出固定为该档位容量，Runtime 只保留前 `image_tokens` 个有效 embedding，再交给 prefill。多图输入逐图选档；xh2modelzoo 会按档位分组执行，同时保持原始图片顺序。

正式量化包中的 `hmquant/visual_gears.json` 记录同一套路由契约，包括 `smallest_fit`、各档 image/patch token 容量和对应组件路径。

本示例按照上述协议执行自动缩放、HMM 路由、padding、位置输入和输出截断。为减少运行依赖，示例只支持本地图片路径，使用本地轻量加载逻辑代替 `qwen_vl_utils.process_vision_info`，后续的 `smart_resize` 与 patch-token 处理规则保持一致。`patch_size`、`spatial_merge_size` 和 `temporal_patch_size` 从模型目录内的 `hmquant/hf_config/config.json` 读取，不作为 Demo 参数暴露；最大像素数根据模型目录中发现的最大 visual gear 自动计算。

## 一键流程

`test.sh` 的量化和编译阶段同样调用 HMATC 统一入口：

```bash
# 下载原始模型、量化、编译并运行 Demo
bash test.sh --step all

# 使用已有原始模型量化
bash test.sh --step quant --skip_download

# 使用已有量化产物编译
bash test.sh --step build --skip_download

# 使用已有编译产物运行 Demo
bash test.sh --step demo --skip_download --model output/xh2

# 使用 HMONNX 后端定位乱码等数值问题
bash test.sh --step demo --skip_download --model output/xh2 --backend hmonnx
```

`--config` 只切换 HMATC 配置；`--model_specs` 只切换下载和发版规格。`--ndevice`、`--context_length` 和 `--prefill_length` 可覆盖制品下载参数，不会反向修改 HMATC 配置。`--model` 显式指定 Demo 的制品目录；不传时由 `demo.py` 使用固定默认值 `output/xh2`，`test.sh` 不从 HMATC 配置或环境变量推导该路径。`--backend` 只选择 Demo 的 `hmm`/`hmonnx` 后端。`--device/-d` 只指定 Demo 的运行设备；未显式指定时，`test.sh` 会在存在 `--ndevice N` 的情况下兼容地生成 `0..N-1`，否则使用 Demo 默认设备 `0`。
