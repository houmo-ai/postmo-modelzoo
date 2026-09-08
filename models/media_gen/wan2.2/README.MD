# Wan2.2

本示例展示如何将 Wan2.2 A14B 文生视频（T2V）和图生视频（I2V）模型量化、编译，并部署到后摩芯片设备上运行。

[TOC]

## 1 模型说明

本示例包含 Wan2.2 A14B 的两个任务模型。Wan2.2 使用双 DiT Expert MoE：高噪声阶段使用 high-noise expert，低噪声阶段使用 low-noise expert；每个采样 step 由 host 侧 scheduler/CFG 逻辑选择对应 expert。

### 预训练模型

#### Wan2.2 T2V-A14B

- 模型名称: Wan2.2-T2V-A14B
- 来源: [https://www.modelscope.cn/models/Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://www.modelscope.cn/models/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)
- 许可: Apache License 2.0（Comfy-Org 仓库元数据声明；上游许可见 [Wan2.2 LICENSE.txt](https://github.com/Wan-Video/Wan2.2/blob/main/LICENSE.txt)）

#### Wan2.2 I2V-A14B

- 模型名称: Wan2.2-I2V-A14B
- 来源: [https://www.modelscope.cn/models/Comfy-Org/Wan_2.2_ComfyUI_Repackaged](https://www.modelscope.cn/models/Comfy-Org/Wan_2.2_ComfyUI_Repackaged)
- 许可: Apache License 2.0（Comfy-Org 仓库元数据声明；上游许可见 [Wan2.2 LICENSE.txt](https://github.com/Wan-Video/Wan2.2/blob/main/LICENSE.txt)）

模型实现和推理源码来自 [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2)。

预训练模型在运行时下载，工程发布**不包含**模型权重。

当前量化流程主要使用 `Comfy-Org/Wan_2.2_ComfyUI_Repackaged` 中的重打包权重；该仓库 README 元数据声明其许可为 Apache License 2.0。`config.yaml` 中对应的 Wan-AI T2V/I2V 仓库作为任务相关补充资源，用于下载 tokenizer 等文件，并不改变主要权重来源说明。

`Comfy-Org/Wan_2.2_ComfyUI_Repackaged` 是多个上游模型、LoRA 和辅助文件的重打包集合。虽然仓库元数据声明为 Apache License 2.0，但其中不同文件仍可能受各自上游项目许可证和使用条款约束；使用或再分发相关文件时，应分别核对对应上游仓库的许可要求。

本例只适用于xh2。

### 默认配置

当前目录使用 `config.yaml` 作为默认值单一真值来源。当前默认模型为：

- `model_name=wan2.2`
- `model_size=i2v-a14b`
- `ncore=2`
- `ndevice=1`
- `video_width=480`
- `video_height=832`
- `quant_type=w8a8`

当前示例包含以下子模型：

- `t5`: T5 文本编码器 HMM；
- `vae_encode`: I2V 图像/视频条件编码器 HMM，仅 I2V 使用；
- `vae_decode`: 将最终 latent 解码为视频；
- `low_noise_model`: 低噪声阶段 DiT Expert；
- `high_noise_model`: 高噪声阶段 DiT Expert。

### 资源要求

**后摩设备运行要求：**

- `wan2.2-i2v-a14b`: 默认使用单张 48GB 设备分段驻留运行；
- `wan2.2-t2v-a14b`: 默认使用单张 48GB 设备分段驻留运行；
- 仍可通过 `--no-single-device` 使用原来的多设备、全部 HMM 常驻模式。

**量化硬件要求：**

- `wan2.2-i2v-a14b`: 需要 GPU，显存最小 48GB；
- `wan2.2-t2v-a14b`: 需要 GPU，显存最小 48GB。

**编译时 host 内存要求：**

- `wan2.2-i2v-a14b`: 需要空闲 host 内存最小 170GB；
- `wan2.2-t2v-a14b`: 需要空闲 host 内存最小 170GB。

## 2 快速开始

Wan2.2 当前提供 Python 脚本量化、编译和推理流程。芯片模型只能在 Linux 环境下量化和编译。

### 2.1 环境准备

设置目标平台：

```bash
export HOUMO_TARGET=xh2
```

安装示例所需依赖，建议使用虚拟环境：

```bash
pip3 install -r requirements.txt
```

PTQ 和 `demo.py` 使用当前目录 `wan2_2_src/` 中内置的精简 Wan2.2 A14B T2V/I2V 实现，不依赖完整的 `Wan2.2-main/` 源码包。

### 2.2 获取模型和数据

`get_model.py` 根据 `config.yaml` 中的 `model_name` 和 `model_size` 读取 ModelScope 仓库配置。

下载原始 I2V 模型，用于后续 LoRA 合并和量化：

```bash
python3 get_model.py --type raw --model_name wan2.2 --model_size i2v-a14b
```

下载 T2V 原始模型：

```bash
python3 get_model.py --type raw --model_name wan2.2 --model_size t2v-a14b
```

如果只需要运行已有的芯片模型，可下载预编译 HMM：

```bash
python3 get_model.py --type hmm --model_name wan2.2 --model_size i2v-a14b
```

`get_model.py` 的 raw 下载会将第二个 ModelScope 仓库中的 `google` tokenizer 目录复制到第一个仓库目录，以便后续 PTQ 和 demo 共用完整的模型目录结构。

### 2.3 量化

量化需要 GPU，并要求宿主机安装与 CUDA 12.8 兼容的 CUDA 和驱动。启动 docker 时将 GPU 映射到容器内，参考命令：

```bash
docker run -it --gpus all --pid=host -w /hmdd -v $PWD:/hmdd --shm-size 64g harbor.houmo.ai/toolchain/release:Dadao-xh2-x.y.z-ubuntu24.04-x86.64 /bin/bash
```

进入 docker 后设置环境变量，进入当前模型目录并执行 PTQ：

```bash
source env.sh
cd models/media_gen/wan2.2
python3 ptq.py --model_name wan2.2 --model_size i2v-a14b
```

T2V 量化命令为：

```bash
python3 ptq.py --model_name wan2.2 --model_size t2v-a14b
```

`ptq.py` 默认从配置对应的第一个 `modelscope_repo` 推导输入模型目录，默认输出到：

```text
output/${HOUMO_TARGET}/hmquant_i2v-a14b/
output/${HOUMO_TARGET}/hmquant_t2v-a14b/
```

量化导出完成后，脚本还会将：

```text
<model_dir>/google/umt5-xxl
```

复制为：

```text
<output_dir>/hf_config
```

该目录供 `demo.py` 使用。LoRA 合并权重保存在原始模型目录的 `merged/` 下；I2V 和 T2V 通过 adapter 文件名中的 task 信息区分。

### 2.4 编译

`build.py` 默认从与 `model_size` 对应的量化目录读取 HMONNX，并将 HMM 输出到 `output/${HOUMO_TARGET}`：

```bash
python3 build.py --model_name wan2.2 --model_size i2v-a14b
```

T2V 编译命令为：

```bash
python3 build.py --model_name wan2.2 --model_size t2v-a14b
```

不传 `--model_dir` 时，默认读取：

```text
output/${HOUMO_TARGET}/hmquant_i2v-a14b
output/${HOUMO_TARGET}/hmquant_t2v-a14b
```

默认输出文件名分别为：

- `wan2.2-i2v-a14b_t5.hmm`
- `wan2.2-i2v-a14b_vae_encode.hmm`
- `wan2.2-i2v-a14b_vae_decode.hmm`
- `wan2.2-i2v-a14b_low_noise.hmm`
- `wan2.2-i2v-a14b_high_noise.hmm`

T2V 不需要 `vae_encode`，因此正常 T2V 流程只会使用：

- `wan2.2-t2v-a14b_t5.hmm`
- `wan2.2-t2v-a14b_vae_decode.hmm`
- `wan2.2-t2v-a14b_low_noise.hmm`
- `wan2.2-t2v-a14b_high_noise.hmm`

### 2.5 演示

`demo.py` 通过 `config.yaml`、`model_name` 和 `model_size` 推导默认路径，不再需要用户传入 `--task`。默认启用单设备分段驻留并使用 0 号设备。例如：

执行 demo 前需要配置环境变量设置 HMM 推理时间：

```bash
export HDPL_API_TIMEOUT=300000000
```

```bash
python3 demo.py --model_name wan2.2 --model_size i2v-a14b
```

T2V 演示：

```bash
python3 demo.py --model_name wan2.2 --model_size t2v-a14b
```

如需在其他设备上运行，可以显式传入设备 ID：

```bash
python3 demo.py \
  --model_name wan2.2 \
  --model_size i2v-a14b \
  --single-device 1
```

`--single-device` 不带值时使用 0 号设备；不传该参数时同样默认使用 0 号设备。该参数会覆盖 `--t5-device`、`--vae-encode-device`、`--vae-decode-device`、`--high-noise-device` 和 `--low-noise-device`，使全部 HMM 使用同一个 `DevManager`。

如果设备资源允许，希望恢复原来的多设备、全部模型常驻方式，可以使用：

```bash
python3 demo.py \
  --model_name wan2.2 \
  --model_size i2v-a14b \
  --no-single-device
```

此时各组件分别使用对应的 `--*-device` 参数，默认映射为 T5/High Noise 使用设备 0，VAE Encoder/VAE Decoder/Low Noise 使用设备 1。

I2V 可显式指定输入图片和 prompt：

```bash
python3 demo.py \
  --model_name wan2.2 \
  --model_size i2v-a14b \
  --image <自定义图片路径> \
  --prompt "自定义prompt"
```

默认输出文件名由 `model_size` 生成：

```text
wan2.2-i2v-a14b_demo.mp4
wan2.2-t2v-a14b_demo.mp4
```

`--output` 可覆盖默认文件名。`demo.py` 默认从以下位置读取 HMM 和 demo 依赖：

```text
output/${HOUMO_TARGET}/wan2.2-<model_size>_*.hmm
output/${HOUMO_TARGET}/hmquant_<model_size>/quant_embedding.pt
output/${HOUMO_TARGET}/hmquant_<model_size>/low_noise_timestep_embedding.pt
output/${HOUMO_TARGET}/hmquant_<model_size>/high_noise_timestep_embedding.pt
output/${HOUMO_TARGET}/hmquant_<model_size>/hf_config/
```

I2V 默认输入图片为：

```text
${HOUMO_EXAMPLES_PATH}/data/pic/wan2.2_i2v_input_harvest.jpg
```

未设置 `HOUMO_EXAMPLES_PATH` 时，demo 会按当前仓库目录结构回退推导示例仓库根目录；也可以通过 `--image` 显式指定图片。

默认单设备模式采用以下分段驻留流程：

1. 启动时加载 `t5`、`high_noise_model`，I2V 还会加载 `vae_encode`；此时不会加载 `vae_decode` 和 `low_noise_model`。
2. T5 生成正向和负向文本条件；I2V 同时使用 VAE Encoder 生成图像条件。这些 HMM 输出均已传回 host 侧供后续采样使用。
3. 第一个 High Noise step 开始时，通过后台线程依次释放 `t5` 和 `vae_encode`（仅 I2V），然后加载 `vae_decode`。主线程不会等待该任务，而是继续执行 High Noise 的 conditional/unconditional forward，因此条件模型释放和 Decoder 加载会与 High Noise 推理重叠。
4. 首次切换到 Low Noise 时，主线程等待 Decoder 后台加载完成，释放 `high_noise_model`，再加载 `low_noise_model`。
5. Low Noise 采样完成后运行 `vae_decode`，保存视频；最后释放仍驻留的 HMM。

T2V 不会加载或执行 `vae_encode`。后台线程内部的 T5 释放、VAE Encoder 释放和 VAE Decoder 加载彼此串行，但这整个后台任务与主线程的 High Noise 推理并发执行；实际重叠程度还取决于 `tcim_lite` 和底层 runtime 的并发能力。

模型加载和释放均会打印组件名及设备 ID。Loguru 日志统一通过 `tqdm.write()` 输出，避免后台加载/释放日志破坏采样进度条。`demo.py` 执行结束后始终打印 `PerfTracker` 性能摘要，包括模型加载、释放、T5、VAE、DiT、采样 step 和视频保存等 scope。

## 3 一键评估

以上流程可以通过当前目录的 `test.sh` 执行。默认执行 demo 步骤：

```bash
# 默认执行 demo，会下载预编译模型
bash test.sh

# 完整流程：下载原始模型、量化、编译、演示
bash test.sh -s all
```

`test.sh` 当前实际支持并消费的参数包括：

```text
Usage: test.sh [options]
  -s, --step              Step to run. Default: demo. Choices: demo, build, quant, all.
  -size, --model_size     Model size.
  -name, --model_name     Model name.
  --skip_download         Skip model download steps.
  -h, --help              Show this help message.
```

Wan2.2 当前使用的 `model_size` 为：

```text
i2v-a14b
t2v-a14b
```

示例：

```bash
# 仅量化 I2V
bash test.sh -s quant -name wan2.2 -size i2v-a14b

# 仅编译 T2V，要求已有对应量化产物
bash test.sh -s build -name wan2.2 -size t2v-a14b

# 仅演示 I2V，跳过下载
bash test.sh -s demo -name wan2.2 -size i2v-a14b --skip_download

# 完整执行 T2V 流程
bash test.sh -s all -name wan2.2 -size t2v-a14b
```

## 4 参考结果

本章分别记录默认单设备分段驻留模式和多设备全部 HMM 常驻模式的结果。

### 4.1 单设备分段驻留模式

以下内容为单设备、HMM 分段驻留模式（`--single-device`）的原始日志和实测数据。

#### 4.1.1 i2v 演示结果

I2V demo 使用 4 个采样 steps。

```bash
[HMM] Component device mapping:
  t5: device 0
  vae_decode: device 0
  low_noise_model: device 0
  high_noise_model: device 0
  vae_encode: device 0
[HMM] Single-device staged loading enabled on device 0
[HMM] Loaded component=t5 device=0 model=./output/xh2/wan2.2-i2v-a14b_t5.hmm
[HMM] Loaded component=vae_encode device=0 model=./output/xh2/wan2.2-i2v-a14b_vae_encode.hmm
[HMM] Loaded component=high_noise_model device=0 model=./output/xh2/wan2.2-i2v-a14b_high_noise.hmm
[HMM] task=i2v-A14B size=(480, 832) frame_num=81 preprocess_device=cpu
Sampling solver=euler, timesteps=[1000, 937, 833, 625], expert_boundary=885.000
[HMM] Prefetching vae_decode while high-noise inference runs
[HMM] Releasing conditioning models before loading vae_decode
[HMM] Released component=t5 device=0
[HMM] Released component=vae_encode device=0
[HMM] Loaded component=vae_decode device=0 model=./output/xh2/wan2.2-i2v-a14b_vae_decode.hmm
[DiT] Step 2/4: timestep=937.000, expert=high_noise_model, guide_scale=1.000000
[HMM] Releasing high_noise_model before loading low_noise_model
[HMM] Released component=high_noise_model device=0
[HMM] Loaded component=low_noise_model device=0 model=./output/xh2/wan2.2-i2v-a14b_low_noise.hmm
[DiT] Switched expert: high_noise_model -> low_noise_model
[DiT] Step 3/4: timestep=833.000, expert=low_noise_model, guide_scale=1.000000
[DiT] Step 4/4: timestep=625.000, expert=low_noise_model, guide_scale=1.000000
Wan2.2 HMM sampling: 100%|███████████████████████████████████████████████████████| 4/4 [30:07<00:00, 451.88s/it]
Saved video: ./wan2.2-i2v-a14b_demo.mp4 shape=(3, 81, 832, 480)
[HMM] Released component=vae_decode device=0
[HMM] Released component=low_noise_model device=0
Performance Summary: wan2_2

Timing
Scope             Count    Total(ms)      Avg(ms)      Min(ms)      Max(ms)  Speed
----------------  -----  -----------  -----------  -----------  -----------  -----
wan2_2                1  1872203.040  1872203.040  1872203.040  1872203.040      -
high_noise_model      3   906882.862   302294.287     6312.874   451204.593      -
  set_input           4    13147.416     3286.854     3274.819     3309.689      -
  infer               4   816047.831   204011.958   203528.448   204324.197      -
  get_output          4     2907.670      726.917      724.863      730.477      -
  load                1     6312.861     6312.861     6312.861     6312.861      -
  postprocess         2        5.284        2.642        2.582        2.702      -
  preprocess          4    68316.496    17079.124    15586.560    18293.135      -
  release             1       77.869       77.869       77.869       77.869      -
low_noise_model       3   912175.642   304058.547     5632.338   455197.072      -
  set_input           4    12817.320     3204.330     2958.598     3293.140      -
  infer               4   822777.526   205694.382   205319.760   206186.044      -
  get_output          4     2908.033      727.008      725.284      729.778      -
  load                1     5632.326     5632.326     5632.326     5632.326      -
  postprocess         2        5.456        2.728        2.681        2.775      -
  preprocess          4    67889.860    16972.465    15370.853    18216.397      -
  release             1       77.570       77.570       77.570       77.570      -
t5                    3     2171.612      723.871      185.847     1793.445      -
  set_input           2       10.992        5.496        1.710        9.283      -
  infer               2      356.527      178.263      178.140      178.387      -
  get_output          2        5.689        2.845        2.816        2.874      -
  load                1     1793.420     1793.420     1793.420     1793.420      -
  preprocess          2        4.280        2.140        1.683        2.597      -
  release             1       78.118       78.118       78.118       78.118      -
vae_decode            2    35983.884    17991.942     2039.425    33944.460      -
  set_input           1      748.467      748.467      748.467      748.467      -
  infer               1    33068.303    33068.303    33068.303    33068.303      -
  get_output          1       89.255       89.255       89.255       89.255      -
  load                1     2039.409     2039.409     2039.409     2039.409      -
  postprocess         1       38.076       38.076       38.076       38.076      -
  preprocess          1        0.200        0.200        0.200        0.200      -
  release             1       98.447       98.447       98.447       98.447      -
vae_encode            2    25739.492    12869.746     2513.353    23226.139      -
  set_input           1       99.534       99.534       99.534       99.534      -
  infer               1    22380.357    22380.357    22380.357    22380.357      -
  get_output          1      734.459      734.459      734.459      734.459      -
  load                1     2513.340     2513.340     2513.340     2513.340      -
  postprocess         1        0.018        0.018        0.018        0.018      -
  preprocess          1       11.601       11.601       11.601       11.601      -
  release             1       75.332       75.332       75.332       75.332      -
video_save            1      995.062      995.062      995.062      995.062      -
```

#### 4.1.2 t2v 演示结果

T2V demo 使用 4 个采样 steps。

```bash
[HMM] Component device mapping:
  t5: device 0
  vae_decode: device 0
  low_noise_model: device 0
  high_noise_model: device 0
[HMM] Single-device staged loading enabled on device 0
[HMM] Loaded component=t5 device=0 model=./output/xh2/wan2.2-t2v-a14b_t5.hmm
[HMM] Loaded component=high_noise_model device=0 model=./output/xh2/wan2.2-t2v-a14b_high_noise.hmm
[HMM] task=t2v-A14B size=(480, 832) frame_num=81 preprocess_device=cpu
Sampling solver=euler, timesteps=[1000, 937, 833, 625], expert_boundary=885.000
[HMM] Prefetching vae_decode while high-noise inference runs
[HMM] Releasing conditioning models before loading vae_decode
[DiT] Activating expert: high_noise_model
[DiT] Step 1/4: timestep=1000.000, expert=high_noise_model, guide_scale=1.000000
[HMM] Released component=t5 device=0
[HMM] Loaded component=vae_decode device=0 model=./output/xh2/wan2.2-t2v-a14b_vae_decode.hmm
[DiT] Step 2/4: timestep=937.000, expert=high_noise_model, guide_scale=1.000000
[HMM] Releasing high_noise_model before loading low_noise_model
[HMM] Released component=high_noise_model device=0
[HMM] Loaded component=low_noise_model device=0 model=./output/xh2/wan2.2-t2v-a14b_low_noise.hmm
[DiT] Switched expert: high_noise_model -> low_noise_model
[DiT] Step 3/4: timestep=833.000, expert=low_noise_model, guide_scale=1.000000
[DiT] Step 4/4: timestep=625.000, expert=low_noise_model, guide_scale=1.000000
Wan2.2 HMM sampling: 100%|███████████████████████████████████████████████████████| 4/4 [30:07<00:00, 451.88s/it]
Saved video: ./wan2.2-t2v-a14b_demo.mp4 shape=(3, 81, 832, 480)
[HMM] Released component=vae_decode device=0
[HMM] Released component=low_noise_model device=0
Performance Summary: wan2_2

Timing
Scope             Count    Total(ms)      Avg(ms)      Min(ms)      Max(ms)  Speed
----------------  -----  -----------  -----------  -----------  -----------  -----
wan2_2                1  1842673.798  1842673.798  1842673.798  1842673.798      -
high_noise_model      3   911471.351   303823.784     6186.452   453390.548      -
  set_input           4     9435.050     2358.763     2357.093     2361.572      -
  infer               4   823865.936   205966.484   205366.900   206470.211      -
  get_output          4     2906.918      726.729      726.043      727.887      -
  load                1     6186.440     6186.440     6186.440     6186.440      -
  postprocess         2        5.528        2.764        2.752        2.776      -
  preprocess          4    68926.484    17231.621    15277.283    19470.444      -
  release             1       77.048       77.048       77.048       77.048      -
low_noise_model       3   901390.379   300463.460     5599.185   449115.003      -
  set_input           4     9379.279     2344.820     2330.167     2363.781      -
  infer               4   814770.627   203692.657   203458.010   203856.108      -
  get_output          4     2927.659      731.915      727.057      740.117      -
  load                1     5599.174     5599.174     5599.174     5599.174      -
  postprocess         2        5.311        2.655        2.654        2.657      -
  preprocess          4    68563.045    17140.761    16199.301    17872.920      -
  release             1       78.418       78.418       78.418       78.418      -
t5                    3     2126.835      708.945      184.975     1755.768      -
  set_input           2        3.468        1.734        1.531        1.937      -
  infer               2      356.749      178.374      178.185      178.563      -
  get_output          2        6.109        3.055        2.703        3.407      -
  load                1     1755.743     1755.743     1755.743     1755.743      -
  preprocess          2        4.023        2.011        1.412        2.611      -
  release             1       78.703       78.703       78.703       78.703      -
vae_decode            2    36089.784    18044.892     2360.423    33729.361      -
  set_input           1      747.497      747.497      747.497      747.497      -
  infer               1    32855.895    32855.895    32855.895    32855.895      -
  get_output          1       89.124       89.124       89.124       89.124      -
  load                1     2360.410     2360.410     2360.410     2360.410      -
  postprocess         1       36.462       36.462       36.462       36.462      -
  preprocess          1        0.227        0.227        0.227        0.227      -
  release             1       96.002       96.002       96.002       96.002      -
video_save            1     1033.793     1033.793     1033.793     1033.793      -
```

### 4.2 全部 HMM 常驻模式

以下内容为多设备、全部 HMM 持续驻留模式（`--no-single-device`）的原始日志和实测数据。

#### 4.2.1 i2v 演示结果

i2v demo 使用 4 个采样 steps。

```bash
[HMM] Component device mapping:
  t5: device 0
  vae_decode: device 1
  low_noise_model: device 1
  high_noise_model: device 0
  vae_encode: device 1
[HMM] Loaded component=t5 device=0 model=./output/xh2/wan2.2-i2v-a14b_t5.hmm
[HMM] Loaded component=vae_decode device=1 model=./output/xh2/wan2.2-i2v-a14b_vae_decode.hmm
[HMM] Loaded component=low_noise_model device=1 model=./output/xh2/wan2.2-i2v-a14b_low_noise.hmm
[HMM] Loaded component=high_noise_model device=0 model=./output/xh2/wan2.2-i2v-a14b_high_noise.hmm
[HMM] Loaded component=vae_encode device=1 model=./output/xh2/wan2.2-i2v-a14b_vae_encode.hmm
[HMM] task=i2v-A14B size=(480, 832) frame_num=81 preprocess_device=cpu
Sampling solver=euler, timesteps=[1000, 937, 833, 625], expert_boundary=885.000
[DiT] Activating expert: high_noise_model
[DiT] Step 1/4: timestep=1000.000, expert=high_noise_model, guide_scale=1.000000
[DiT] Step 2/4: timestep=937.000, expert=high_noise_model, guide_scale=1.000000
[DiT] Switching expert: high_noise_model -> low_noise_model; both HMMs remain resident
[DiT] Step 3/4: timestep=833.000, expert=low_noise_model, guide_scale=1.000000
[DiT] Step 4/4: timestep=625.000, expert=low_noise_model, guide_scale=1.000000
Wan2.2 HMM sampling: 100%|█████████████████████████████████████████████████████████| 4/4 [30:05<00:00, 451.41s/it]
Saved video: ./wan2.2-i2v-a14b_demo.mp4 shape=(3, 81, 832, 480)
Performance Summary: wan2_2

Timing
Scope             Count    Total(ms)      Avg(ms)      Min(ms)      Max(ms)  Speed
----------------  -----  -----------  -----------  -----------  -----------  -----
wan2_2                1  1863979.508  1863979.508  1863979.508  1863979.508      -
high_noise_model      3   908976.693   302992.231     6332.850   451439.782      -
  set_input           4    13524.519     3381.130     3331.793     3424.789      -
  infer               4   822081.506   205520.377   205248.556   205804.083      -
  get_output          4     2992.274      748.068      745.752      749.278      -
  load                1     6332.838     6332.838     6332.838     6332.838      -
  postprocess         2        5.783        2.891        2.760        3.023      -
  preprocess          4    63872.335    15968.084    14970.991    16981.065      -
low_noise_model       3   909046.013   303015.338     6068.999   452624.182      -
  set_input           4    13372.293     3343.073     3330.208     3349.343      -
  infer               4   819389.976   204847.494   204302.908   205265.079      -
  get_output          4     2910.864      727.716      723.570      732.097      -
  load                1     6068.985     6068.985     6068.985     6068.985      -
  postprocess         2        5.166        2.583        2.571        2.595      -
  preprocess          4    67114.805    16778.701    14814.125    18823.891      -
t5                    3     2347.334      782.445      187.626     1761.764      -
  set_input           2      215.798      107.899        1.582      214.216      -
  infer               2      356.860      178.430      178.051      178.809      -
  get_output          2        5.913        2.957        2.833        3.080      -
  load                1     1761.735     1761.735     1761.735     1761.735      -
  preprocess          2        6.262        3.131        1.688        4.574      -
vae_decode            2    36490.222    18245.111     2360.987    34129.235      -
  set_input           1      744.521      744.521      744.521      744.521      -
  infer               1    33251.537    33251.537    33251.537    33251.537      -
  get_output          1       93.094       93.094       93.094       93.094      -
  load                1     2360.975     2360.975     2360.975     2360.975      -
  postprocess         1       39.669       39.669       39.669       39.669      -
  preprocess          1        0.228        0.228        0.228        0.228      -
vae_encode            2    25643.400    12821.700     2768.195    22875.205      -
  set_input           1      100.681      100.681      100.681      100.681      -
  infer               1    22037.469    22037.469    22037.469    22037.469      -
  get_output          1      724.559      724.559      724.559      724.559      -
  load                1     2768.183     2768.183     2768.183     2768.183      -
  postprocess         1        0.018        0.018        0.018        0.018      -
  preprocess          1       12.307       12.307       12.307       12.307      -
video_save            1      689.138      689.138      689.138      689.138      -
```

#### 4.2.2 t2v 演示结果

t2v demo 使用 4 个采样 steps。

```bash
[HMM] Component device mapping:
  t5: device 0
  vae_decode: device 1
  low_noise_model: device 1
  high_noise_model: device 0
[HMM] Loaded component=t5 device=0 model=./output/xh2/wan2.2-t2v-a14b_t5.hmm
[HMM] Loaded component=vae_decode device=1 model=./output/xh2/wan2.2-t2v-a14b_vae_decode.hmm
[HMM] Loaded component=low_noise_model device=1 model=./output/xh2/wan2.2-t2v-a14b_low_noise.hmm
[HMM] Loaded component=high_noise_model device=0 model=./output/xh2/wan2.2-t2v-a14b_high_noise.hmm
[HMM] task=t2v-A14B size=(480, 832) frame_num=81 preprocess_device=cpu
Sampling solver=euler, timesteps=[1000, 937, 833, 625], expert_boundary=885.000
[DiT] Activating expert: high_noise_model
[DiT] Step 1/4: timestep=1000.000, expert=high_noise_model, guide_scale=1.000000
[DiT] Step 2/4: timestep=937.000, expert=high_noise_model, guide_scale=1.000000
[DiT] Switching expert: high_noise_model -> low_noise_model; both HMMs remain resident
[DiT] Step 3/4: timestep=833.000, expert=low_noise_model, guide_scale=1.000000
[DiT] Step 4/4: timestep=625.000, expert=low_noise_model, guide_scale=1.000000
Wan2.2 HMM sampling: 100%|████████████████████████████████████████| 4/4 [30:04<00:00, 451.18s/it]
Saved video: ./wan2.2-t2v-a14b_demo.mp4 shape=(3, 81, 832, 480)
Performance Summary: wan2_2

Timing
Scope             Count    Total(ms)      Avg(ms)      Min(ms)      Max(ms)  Speed
----------------  -----  -----------  -----------  -----------  -----------  -----
wan2_2                1  1840507.613  1840507.613  1840507.613  1840507.613      -
high_noise_model      3   905897.822   301965.941     6379.768   451739.480      -
  set_input           4     9409.721     2352.430     2331.076     2371.557      -
  infer               4   823702.496   205925.624   205241.982   206481.213      -
  get_output          4     2910.148      727.537      726.225      729.694      -
  load                1     6379.755     6379.755     6379.755     6379.755      -
  postprocess         2       16.000        8.000        2.835       13.165      -
  preprocess          4    63336.437    15834.109    14643.793    17654.248      -
low_noise_model       3   911472.432   303824.144     6289.314   453309.004      -
  set_input           4     9537.383     2384.346     2378.793     2391.687      -
  infer               4   822182.620   205545.655   205287.477   205908.675      -
  get_output          4     2904.357      726.089      724.110      729.050      -
  load                1     6289.301     6289.301     6289.301     6289.301      -
  postprocess         2        5.354        2.677        2.665        2.689      -
  preprocess          4    70408.082    17602.020    16706.676    19110.811      -
t5                    3     2108.949      702.983      188.608     1729.821      -
  set_input           2        5.642        2.821        1.771        3.871      -
  infer               2      356.256      178.128      178.088      178.169      -
  get_output          2        8.214        4.107        3.270        4.944      -
  load                1     1729.795     1729.795     1729.795     1729.795      -
  preprocess          2        7.856        3.928        2.975        4.881      -
vae_decode            2    36929.111    18464.555     2323.030    34606.080      -
  set_input           1      746.635      746.635      746.635      746.635      -
  infer               1    33730.187    33730.187    33730.187    33730.187      -
  get_output          1       89.527       89.527       89.527       89.527      -
  load                1     2323.019     2323.019     2323.019     2323.019      -
  postprocess         1       39.342       39.342       39.342       39.342      -
  preprocess          1        0.223        0.223        0.223        0.223      -
video_save            1      807.319      807.319      807.319      807.319      -
```

### 4.3 性能指标说明

当前 `demo.py` 使用 `PerfTracker` 记录性能，统计树的根节点为 `wan2_2`。根 scope 在 Pipeline 初始化完成后进入、视频保存完成后退出，因此不包含参数解析、启动阶段首批 HMM 的加载和根 scope 退出后的最终释放；单设备模式在采样期间发生的后台换入换出包含在根 scope 的 wall time 内。各组件的 `load` 和 `release` scope 会独立记录并显示在最终报告中。

当前 scope 口径如下：

- `wan2_2.<component>.load`: 对应 HMM 加载时间；
- `wan2_2.<component>.release`: 对应 HMM、Option、WeightManager 的引用清理和 `gc.collect()` 时间；
- `wan2_2.<component>.preprocess`: 对应组件输入的 shape、dtype、device、contiguous 和 host-side frontend 处理；
- `wan2_2.<component>.set_input`: 将输入绑定到 HMM 的时间；
- `wan2_2.<component>.infer`: HMM `run()` 和 `sync()` 时间；
- `wan2_2.<component>.get_output`: 从设备读取输出并转为 host Tensor 的时间；
- `wan2_2.<component>.postprocess`: 组件输出转换、CFG 合并和 scheduler latent 更新等后处理；
- `wan2_2`: 根 scope，覆盖推理和视频保存期间未归属到具体模型的 host-side 时间；
- `wan2_2.video_save`: 视频编码和保存时间。

High/low Noise DiT 每个采样 step 会执行 conditional 和 unconditional 两次 forward，因此其 `preprocess`、`set_input`、`infer`、`get_output` 的 `Count` 是采样步数的两倍；CFG 和 scheduler 每个 step 只执行一次，计入当前 expert 的 `postprocess`。这样可以分别观察 high-noise 和 low-noise Expert 的真实计算开销。

在单设备分段驻留模式中，T5/VAE Encoder 的 `release` 和 VAE Decoder 的 `load` 由后台线程执行，并与 High Noise 推理重叠；切换到 Low Noise 前才等待后台任务完成。由于并发 scope 的时间区间会重叠，不能通过累加全部子项计算端到端耗时，应以根 scope `wan2_2` 的 wall time 为准。

当前未单独展示的内容包括 scheduler 初始化、expert 路由判断、timestep reshape、进度条输出以及少量 Python 控制逻辑；这些操作耗时很小，会直接包含在根节点 `wan2_2` 中。

当前已有 `全部HMM常驻模式` 实测结果（480×832、81 帧、4 steps）中的核心指标如下:

I2V：

- 端到端 `wan2_2`(含模型加载时间): 约 `1863.980 s`；
- high-noise Expert infer: 约 `822.082 s`；
- low-noise Expert infer: 约 `819.390 s`；
- VAE Encode infer: 约 `22.037 s`；
- VAE Decode infer: 约 `33.252 s`；
- 视频保存: 约 `0.689 s`。

T2V：

- 端到端 `wan2_2`(含模型加载时间): 约 `1840.508 s`；
- high-noise Expert infer: 约 `823.702 s`；
- low-noise Expert infer: 约 `822.183 s`；
- VAE Decode infer: 约 `33.730 s`；
- 视频保存: 约 `0.807 s`。

性能统计中每个阶段的具体耗时会受 HMM 版本、设备分配、Tensor 统计/保存开关和系统负载影响，不应作为所有环境的固定基线。

## 5 免责声明

您明确了解并同意，以下链接中的软件、数据或者模型由第三方提供并负责维护。在以下链接中出现的任何第三方的名称、商标、标识、产品或服务并不构成明示或暗示与该第三方或其软件、数据或模型的相关背书、担保或推荐行为。您进一步了解并同意，使用任何第三方软件、数据或者模型，包括您提供的任何信息或个人数据（不论是有意或无意地），应受相关使用条款、许可协议、隐私政策或其他此类协议的约束。因此，使用链接中的软件、数据或者模型可能导致的所有风险将由您自行承担。
