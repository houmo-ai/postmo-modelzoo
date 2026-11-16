# DepthSplat

本示例展示如何把 DepthSplat（前馈 3D 高斯泼溅场景重建模型）量化编译，部署到后摩芯片的设备上。

[TOC]

## 1.模型说明

DepthSplat 来源 CVPR 2025 开源项目 [https://github.com/cvg/depthsplat](https://github.com/cvg/depthsplat)
（MIT License），checkpoint 使用官方 Model Zoo 的
[depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth](https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth)
（RealEstate10K 256x256 双目上下文，117M 参数），Model Zoo 页面：
[https://github.com/cvg/depthsplat/blob/main/MODEL_ZOO.md](https://github.com/cvg/depthsplat/blob/main/MODEL_ZOO.md)。

模型以 2 个上下文视角图像（256x256）+ 归一化内参 + OpenCV 相机到世界外参为输入，
输出 131072 个 3D 高斯（means/covariances/harmonics/opacities），可用于 3DGS 渲染
新视角图像。属于 3D 场景重建 / 前馈高斯重建类任务。

ONNX 图约定：

| 输入 | 形状 | 说明 |
| --- | --- | --- |
| image | [2, 3, 256, 256] | float32 RGB [0,1]，两个上下文视角（2 个视角折叠在 batch 维） |
| intrinsics | [2, 3, 3] | float32，归一化内参（第 0 行 /W，第 1 行 /H） |
| extrinsics | [2, 4, 4] | float32，OpenCV 相机到世界（c2w） |

| 输出 | 形状 | 说明 |
| --- | --- | --- |
| means | [1, 2\*H\*W, 3] | 高斯均值（世界坐标） |
| covariances | [1, 2\*H\*W, 3, 3] | 高斯协方差 |
| harmonics | [1, 2\*H\*W, 3, 9] | 球谐系数（sh_degree=2） |
| opac_out | [1, 2\*H\*W] | 不透明度 |

near=0.5 / far=100.0（re10k 配置）已固化为图内常量；高斯泼溅渲染在图外进行。

## 2.快速开始

在后摩工具链环境中安装 demo 依赖：

```bash
python3 -m pip install -r requirements.txt
```

默认图片 demo 不需要 CUDA 光栅化扩展或 ffmpeg。可选视频和渲染评测还需要
NVIDIA GPU、与本机 CUDA 工具链兼容的 PyTorch、CUDA 编译工具和光栅化扩展。
先安装兼容的 PyTorch，再编译扩展：

```bash
python3 -m pip install --no-build-isolation -r requirements_render.txt
```

HMATC 和 `tcim_lite` 分别由后摩量化工具链和运行时环境提供；自行导出 ONNX
还需要第 5、6 节的上游源码及其依赖。

`python3 get_model.py --type raw` 从 JFrog 下载 2 视角浮点 ONNX，
`--variant 6v` 下载 6 视角浮点 ONNX。两个 ONNX 都在
`models/raw/onnx/`。`python3 get_model.py --type hmm` 下载对应视角的编译包，
2 视角解压到 `output_2v/xh2/`，6 视角解压到 `output_6v/xh2/`，包在
`models/xh2-v1.6.0/depthsplat/`。
下载数据集时可通过 `get_model.py --data-dir <目录>` 指定解压位置；运行 demo 时
用 `demo.py --data-dir <目录>/data` 指定其中的 `data` 目录。

可以通过hmatc工具执行性能测试和精度测试，详细介绍请参考houmo-examples根目录下README.md文件的快速上手章节。

`test.sh` 默认运行 2 视角图片 demo，可用 `--variant` 选择视角，并用 `-s` 选择阶段：

```bash
bash test.sh                              # 2v demo，下载预编译 HMM 和数据
bash test.sh -s demo --variant 6v          # 6v demo
bash test.sh -s quant --variant 2v         # 下载浮点模型和数据并量化
bash test.sh -s build --variant 2v         # 使用已有量化产物编译
bash test.sh -s quant -s build --variant 6v
bash test.sh -s all --variant 2v           # 依次量化、编译、运行 demo
bash test.sh -s demo --skip_download       # 使用已下载的模型和数据
```

脚本创建 `output_venv` 并安装 `requirements.txt`。单独执行 build 时需事先准备浮点
ONNX 和量化产物；组合执行时 demo 使用本地编译产物。图片 demo 无需安装可选 CUDA
光栅化扩展。
6 视角 HMM 已编译，性能测试和全数据集设备精度评测见第 4 节。

### 2.1 量化

```bash
hmatc quant -c config_2v.yml -t xh2       # 芯片
```

### 2.2 编译

```bash
hmatc build -c config_2v.yml -t xh2       # 芯片
```

### 2.3 精度对比

```bash
hmatc compare -c config_2v.yml --data_path calib/2v/b1c81faa.npz
```

### 2.4 性能测试

```bash
hmatc perf -c config_2v.yml -t xh2 -wn 10 -sn 100 -tn 1
```

### 2.5 可视化 demo

```bash
python3 demo.py
```

```bash
python3 demo.py                         # 2 视角 HMM，默认 1 个场景
python3 demo.py --variant 6v            # 6 视角 HMM
python3 demo.py --backend onnx          # 浮点 ONNX
python3 demo.py --backend hmonnx -d 1   # 量化 HMONNX，跑在 GPU 1
python3 demo.py --backend hmm -d 1      # 编译产物，跑在 M50 1
python3 demo.py --hmm output_2v/xh2/depthsplat_2v_xh2_b2_2core_O2.hmm  # 指定模型
python3 demo.py --backend hmonnx --hmonnx output_2v/xh2/hmquant/hmquant_depthsplat_2v_with_act.onnx
python3 demo.py --num-scenes 4
python3 demo.py --video                 # 额外渲染目标视角视频
```

默认输出 `vis_onnx/gaussians_<variant>_<idx>.png`，每个输入视角一行，显示输入
图像、世界坐标下高斯均值的模（深度代理，并非相机深度）、不透明度和球谐 DC
颜色。这是高斯属性可视化，不是目标视角渲染图。`--video` 额外通过 CUDA
rasterizer 输出 `vis_onnx/render_<variant>_<idx>.mp4`（30 fps，yuv420p），
需要光栅化扩展和 ffmpeg。HMONNX 和 HMM 分别需要量化和编译产物。

### 2.6 渲染评测

```bash
python3 eval_render.py                       # 2 视角浮点 ONNX 对 GT 的渲染 PSNR
python3 eval_render.py --backend hmonnx -d 0 # 2 视角量化 HMONNX
python3 eval_render.py --backend hmm -d 0    # 编译产物，-d 选 M50
python3 eval_render.py --variant 6v           # 6 视角浮点 ONNX
python3 eval_render.py --variant 6v --backend hmonnx -d 1
python3 eval_render.py --limit 4             # 只跑前 4 个场景
python3 eval_render.py --output eval_new.json # 使用新的结果文件
```

读 `data/re10k_torch_test/` 和对应的评测索引（2 视角用
`evaluation_index_re10k.json`，6 视角用 `re10k_ctx_6v_video.json`），
高斯用 CUDA rasterizer 在索引指定的目标相机位姿下渲染，并与对应真实图像（GT）
比较。输入和目标图像缩放后中心裁剪到对应分辨率；渲染图裁剪到 [0,1]，与 GT
分别乘 255 并转换为 uint8。指标在全部目标图像的 RGB 通道上累计：

```text
MSE = sum((渲染图 - GT)^2) / RGB 像素总数
PSNR = 10 * log10(255^2 / MSE)  dB
```

因此这是全数据集累计 MSE 对应的 PSNR，不是逐场景或逐视角 PSNR 的算术平均。
数值越高表示渲染图越接近 GT。结果默认写到 `eval_<variant>_<backend>.json`。
重跑会从已完成的场景继续，`--output` 可以指定其他结果文件。更换模型、数据或
索引后，应使用新的结果文件：现有续跑记录不会检查这些输入是否发生变化。
`-d` 选择 HMONNX 的 GPU 或 HMM 的 M50；渲染使用默认 CUDA GPU。
6v 使用逐元素协方差图，HMONNX 评测无需设置 Triton 环境变量。
评测需要 PyTorch（读取数据集及驱动 CUDA 渲染）和
`diff_gaussian_rasterization` 的 CUDA 扩展，需安装支持预计算协方差和球谐输入的
版本，例如 `dcharatan/diff-gaussian-rasterization-modified`。评测只运行
ONNX、HMONNX 或 HMM，不加载 PyTorch 模型，也不依赖 DepthSplat 源码。

## 3.数据处理

校准数据和评测数据分开打包，两种视角共用，`get_model.py` 会自动下载并解压
到本目录：

- `models/dataset/depthsplat_calib.tar.xz` 解压得到 `calib/`。
- `models/dataset/depthsplat_test.tar.xz` 解压得到 `data/`。

包内目录：

- `calib/2v/*.npz`：2 视角校准样本，键为 image (2,3,256,256) / intrinsics (2,3,3) /
  extrinsics (2,4,4)。`config_2v.yml` 使用，`calib_num: 1`。
- `calib/6v/*.npz`：6 视角校准样本，键为 image (6,3,512,960) / intrinsics (6,3,3) /
  extrinsics (6,4,4)。`config_6v.yml` 使用，`calib_num: 1`。图像来自 bdd100k，
  缩放到覆盖 512x960 后中心裁剪，相机位姿是合成的。
- `data/re10k_torch_test/`：RealEstate10K test 集的 10 个 `.torch` chunk，
  146 个场景，demo 和渲染 PSNR 评测都读这里。
- `data/evaluation_index_re10k.json`：2 视角评测索引，给出每个场景的上下文与
  目标视角。130 个场景、390 个目标视角与本地数据重叠。
- `data/re10k_ctx_6v_video.json`：6 视角评测索引。26 个场景、6651 个目标视角
  与本地数据重叠。

## 4.结果

### 4.1 RealEstate10K 渲染 PSNR

以下为本地数据集评测结果，量化配置为 `w8a16h1_sefp`、`calib_num: 1`。
2v 评测 130 个场景、390 个目标视角；6v 评测 26 个场景、6651 个目标视角。
浮点 ONNX 使用 ONNX Runtime CPU，HMONNX 使用 GPU 模拟；两者以相同的目标视角
和上述累计 MSE 口径与 GT 对比。6v 三列都是当前逐元素协方差图的结果。

| 视角 | 分辨率 | 浮点 ONNX / GT | HMONNX / GT | HMM / GT |
| --- | --- | ---: | ---: | ---: |
| 2v | 256×256 | 24.8872 dB | 24.8190 dB | 24.8085 dB |
| 6v | 512×960 | 22.9169 dB | 22.8478 dB | 22.8483 dB |

2v HMM 在 130 个场景、390 个目标视角上评测，结果见 `eval_2v_hmm.json`。
相比浮点 ONNX，其累计 PSNR 降低约 0.0786 dB；HMONNX 和 HMM 分别在 GPU
模拟环境和 xh2 设备上运行。

6v 在 26 个场景、6651 个目标视角上评测，结果见 `eval_6v_onnx.json`、
`eval_6v_hmonnx.json` 和 `eval_6v_hmm.json`。相比浮点 ONNX，HMONNX 和 HMM
的累计 PSNR 分别降低约 0.0691 dB 和 0.0686 dB。

导出验证时另用上游 Torch 模型（禁用 TF32）作为参考：2v 和 6v 对 GT 分别为
24.8872 dB、22.9169 dB；ONNX 与 Torch 渲染图之间分别为 84.7342 dB、
80.5016 dB，HMONNX 与 Torch 渲染图之间分别为 42.2039 dB、39.4413 dB。
这些后端间 PSNR 使用相同的累计像素误差口径。当前 `eval_render.py` 不运行
Torch 模型，也不直接计算后端间 PSNR；上述参考数值来自单独的导出验证。

### 4.2 设备性能

以下为 xh2、2 core、O2、`w8a16h1_sefp` HMM 的测试结果，batch 为 1，
线程数为 1。延迟是 `hmatc perf` 测得的平均值；端到端包含输入和输出传输，
不包含数据预处理或高斯渲染。

| 视角 | 输入 | 预热 / 测试次数 | 推理延迟 | 输入 / 输出传输延迟 | 端到端延迟 | QPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2v | 2×3×256×256 | 10 / 100 | 643.764 ms | 0.339 / 4.757 ms | 648.861 ms | 1.541 |
| 6v | 6×3×512×960 | 1 / 3 | 8333.966 ms | 5.052 / 78.951 ms | 8417.968 ms | 0.119 |

2v 结果来自 `logs/perf_2v_20261101.log`；6v 结果来自
`logs/perf_6v_20261102.log`。6v 仅测试 3 次，统计稳定性有限；
两组的输入规模和测试次数不同。输入为均匀分布随机数，与真实场景的耗时
可能不同。

### 4.3 历史单样本输出与性能

浮点 ONNX（onnxruntime CPU）与 torch（禁用 TF32）对齐：
means maxdiff 1.2e-3，其余输出 ≤ 2.3e-5，cosine 1.0。

xh2 历史 w8a8（2 core O2）真实样本对比（cosine）；当前配置使用
`w8a16h1_sefp`，下表不代表当前配置的精度：

| 输出 | onnx vs hmquant | onnx vs xh2 |
| --- | --- | --- |
| means | 0.9814 | 0.9084 |
| opac_out | 0.9960 | 0.9987 |
| covariances | 0.9903 | 0.6993 |
| harmonics | 0.9992 | 0.9996 |

历史 w8a8 性能：端到端平均 542.9 ms（推理 539.3 ms），qps 1.84
（wn 10, sn 100, tn 1），不代表当前 w8a16 配置。
covariances 精度偏低，后续可用混合量化提升。

## 5.二视角版本（256x256，可选导出）

本示例的量化、编译和 demo 用的就是这个版本，浮点 ONNX 默认从 jfrog 下载
（`depthsplat_2v_256x256.onnx`，见第 2 节），不需要自己导出。下面只给需要
核对或复现浮点图的人。

依赖：conda xh2 环境（torch、onnx、onnxruntime）。导出脚本在 `export/`。脚本会把 `export/depthsplat` 插入 `sys.path`，
不需要设置 PYTHONPATH，但必须先按 5.1 把源码 clone 到 `export/depthsplat`。
depthsplat 源码保持与上游逐字节一致，所有改动都是导出时的运行时替换或
导出后的 ONNX 改写，不往源码打 patch。

### 5.1 clone 源码并下载权重

```bash
cd export
git clone https://github.com/cvg/depthsplat.git
mkdir -p depthsplat/pretrained
wget -P depthsplat/pretrained \
    https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10k-256x256-view2-ca7b6795.pth
```

### 5.2 导出时的图修改

`export_onnx_2v.py` 在 trace 前做这些替换，然后把 ONNX 里的 double 改成 float32：

| 替换 | 原因 |
| --- | --- |
| 关闭 gradient checkpointing | checkpoint 在 trace 里不可导 |
| 实数 Wigner D（0/1/2 阶闭式） | 上游 e3nn 走复数 matrix_exp，导出器接不住；单位阵不使用 EyeLike / ScatterND |
| broadcast-free rotate_sh | 把 SH einsum 换成 mul+sum，并产出 Wigner D 需要的 (sin, cos)，两者必须一起留 |
| 实数求逆 + diag_embed 替换 | 导出器没有 aten::inverse；2×2/3×3 用闭式，4×4 用刚体 [R\|t] 逆 |
| 安全 atan2 | 导出器把 atan2 改写成 atan(y/x)，x=y=0 时出 NaN |
| 协方差 MatMul 按像素分组 | 量化后的 gemm 把 batch 放到 grid.y，上限 65535；按 64 像素一组切开 |

导出后还有一步，作用在已保存的 ONNX 上：把
`/encoder/depth_predictor/MatMul` 及 `_1` 到 `_9` 共 10 个重投影 MatMul
（K 为 3 或 4）改写成 Slice + Mul + Add。fp32 下与原 MatMul 逐值一致。

这一步是为了量化。HMFP/SEFP 按归约维每 64 个元素共享一个指数，K 只有 3 或 4 时
组内取最大指数，其余元素的尾数被右移出 W8 能保住的位，小项在内积里变成 0。
这个误差后面被 GridSample 放大，渲染 PSNR 掉下去，tensor 的 rel L1 看不出来。
展开后每个元素单独量化，不再有跨 K 的共享指数。

### 5.3 执行导出

在 DepthSplat 示例目录运行：

```bash
python export/export_onnx_2v.py  # 输出 depthsplat_2v_256x256.onnx
```

产物在本目录的 `depthsplat_2v_256x256.onnx`，量化与编译用 `config_2v.yml`
（整图 w8a16h1_sefp，2 core，O2）。RealEstate10K 130 场景 /
390 视角上，浮点 ONNX 与 torch 的渲染 PSNR 差在 1e-2 dB 以内。

对比时关闭 TF32，否则 GPU 上 means 会有约 0.33 的偏差，与导出无关：

```python
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
```

## 6.六视角版本（512x960）

上面的示例是 2 视角 256x256。官方还有一个 2 到 6 视角的权重
[depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth](https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth)，
文件名里的 448x768 是训练分辨率（先在 256x448 上训练，再在 448x768 上微调，
见 [MODEL_ZOO.md](https://github.com/cvg/depthsplat/blob/main/MODEL_ZOO.md)），
不是推理分辨率。官方 README 的推理脚本用 `dataset.image_shape=[512,960]`，
原始图 540x960，缩放加中心裁剪到 512x960。网络是全卷积加 ViT，输入分辨率不绑死
在权重上，本节按官方推理口径导出 512x960。快速开始和 demo 默认使用
2 视角；6 视角量化和编译使用 `config_6v.yml`，测试脚本使用 `--variant 6v`。

配置与 2 视角的差别：6 视角，输入 512x960，near/far 0.5/200，
gaussian_scale_max 0.1（2 视角是 3.0），num_scales 2，upsample_factor 4，
lowest_feature_resolution 8，local_mv_match 2。高斯数 6×512×960 = 2949120。

### 6.1 导出

在 DepthSplat 示例目录运行：

```bash
wget -P export/pretrained \
    https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth
python export/export_onnx_6v.py  # 输出 depthsplat_6v_512x960.onnx
```

6 视角保留 5.2 的导出处理，但协方差不再按像素分组 MatMul：每个 3×3 矩阵乘法
展开为三项逐元素乘加，避免量化后展开的 batch 超过 Triton 的 grid.y 上限。
另外还有以下两处 6 视角处理，都在 `export_onnx_6v.py` 里一次做完。

视角数大于 3 时上游用 `torch.cdist` + `argsort` 选邻居，trace 出来的 TopK 其 K
是运行时的 Shape，ORT 拒绝（`K input must be a one-dimensional tensor of size 1`）。
脚本在 trace 前把这段换成
`torch.topk(dist, k=local_mv_match + 1, largest=False)`，K 变成常量 3，
排序与 `cdist(p=2)` 一致。源码不改。

导出后图里有 60 个 axis=1 的 GatherElements，index 由 Expand 产生。量化前端
`FuseGatherElementsToSlice` 只处理 index 尾部为 (1,1) 的情况，这些不满足，融合
不触发，后面的 QReshape 用写死的 2 视角形状报
`shape '[1, 2, 4, 4]' is invalid for input of size 8`。脚本把这 60 个换成
Reshape 成一维再 Gather(axis=1)，Expand 删掉，改写不改变数值，几何 MatMul
展开保留。

26 个场景、6651 个目标视角上，Gather 改写前的浮点 ONNX 与 torch 的渲染 PSNR
为 81.57 dB，两者对 GT 都是 22.92 dB。22.92 是 512x960 这套权重的水平，不能和
2 视角的 24.89 横比。Gather 改写与原图逐值一致（rel L2 = 0）。

量化用 `config_6v.yml`。重新导出的逐元素协方差图已在不设置 Triton 环境变量的
情况下完成量化和 golden 推理：

```bash
hmatc quant -c config_6v.yml -t xh2 --cuda
hmatc build -c config_6v.yml -t xh2
```

新图和旧图在一个校准样本上的浮点协方差最大绝对差为 1.87e-9；量化后在
3 个场景、9 个目标视角上分别得到 25.4782 dB 和 25.4848 dB（对 GT，累计 PSNR）。
全数据集精度和 HMM 设备精度见第 4.1 节，设备性能见第 4.2 节。
