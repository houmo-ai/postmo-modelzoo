# PI0.5 LIBERO

本示例通过 xh2modelzoo 统一接口导出、编译并验证 PI0.5 LIBERO。当前注册的
`model_id` 是 `pi0.5-libero`，任务类型是 action prediction。

## 支持范围

目前明确支持并测试过以下两个 ModelScope checkpoint：

- [`lerobot/pi05-libero`](https://modelscope.cn/models/lerobot/pi05-libero)
- [`lerobot/pi05_libero_finetuned`](https://modelscope.cn/models/lerobot/pi05_libero_finetuned)

其他 PI0.5 checkpoint 或自行微调的变体尚未测试，不保证能够直接完成量化导出、编译和
LIBERO 仿真推理。接入其他模型时，需要自行确认输入特征、归一化统计、action 维度、
action horizon、tokenizer 和运行时资源与本示例的接口契约一致。

## 配置边界

- `configs/pi0.5-libero.yml` 只描述 HMATC/xh2modelzoo 所需的模型路径、资源、量化导出和编译参数。
- `model_specs.yml` 描述下载和发版身份。`model_name=pi0.5`、`model_size=libero` 与 xh2modelzoo 的 `model_id` 相互独立，不能彼此推导。
- `get_model.py` 负责准备完整的原始模型和 tokenizer，或下载已发布 HMM；不参与量化、编译或推理。

默认配置需要两个 ModelScope 仓库：

| 用途 | repo_id | 本地目录 |
| --- | --- | --- |
| LIBERO policy | `lerobot/pi05_libero_finetuned` | `models/pi05-libero` |
| PaliGemma tokenizer | `AI-ModelScope/paligemma-3b-pt-224` | `models/paligemma-3b-pt-224` |

`model_specs.yml` 默认下载 `lerobot/pi05_libero_finetuned`。如需使用
`lerobot/pi05-libero`，应在模型规格中将 LIBERO policy 的 `repo_id` 切换为对应仓库；
tokenizer 仓库保持不变。

`get_model.py` 会检查 policy 的预处理/后处理配置、归一化参数、权重以及 tokenizer
文件是否完整。下载 tokenizer 时跳过 `*.safetensors`，只保留 tokenizer 文件。
仿真 demo 所需的 LIBERO assets 使用 `model_specs.yml` 中的
`libero_assets_path` 从内部 JFrog 下载，不在运行时连接 Hugging Face。

## 环境

```bash
source ../../../env.sh
pip install -r requirements.txt
```

xh2modelzoo 注册项还要求 `xhquant`。本示例使用 `lerobot==0.6.0` 和
`transformers==5.16.1`。量化导出需要 CUDA 环境，编译需要 HMATC 编译环境，
HMM demo 需要可用的 XH2 设备和 `tcim_lite`。

基础推理与 CI 只需上述 `requirements.txt`。仿真 demo 额外安装：

```bash
pip install -r requirements-sim.txt
```

该文件显式固定 LIBERO、SciPy 和视频编码依赖，避免使用 `lerobot[libero]` 间接改变
Transformers 版本。

### MuJoCo 离屏渲染依赖

`demo_sim.py` 默认使用 `--mujoco-gl osmesa`，因此运行仿真的宿主机或
容器必须安装 OSMesa 系统动态库。它不属于 Python 依赖，不能仅通过
`pip install -r requirements.txt` 获得。在 Debian/Ubuntu 环境中安装：

```bash
sudo apt-get update
sudo apt-get install -y libosmesa6
```

容器镜像以 root 用户构建时去掉 `sudo`。需要执行仿真的专用 CI 应将该依赖预装到基础
镜像中，不建议在每次用例运行时临时安装。可在运行仿真 demo 前检查动态库和 MuJoCo
Python 导入：

```bash
ldconfig -p | grep -i osmesa
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python -c "import mujoco"
```

若机器已经配置好可用的 EGL 驱动，也可以使用 `--mujoco-gl egl`，此时不要求 OSMesa，
但仍需确保容器能够访问对应的 EGL/显卡驱动。无显示服务的 CI 环境不要使用默认依赖
窗口系统的 `glfw`。

## 下载

```bash
python get_model.py
```

也可以把两个 snapshot 下载到另一个根目录，目录名称仍由 `model_specs.yml` 中的
`local_dir` basename 决定：

```bash
python get_model.py --download_dir /path/to/cache
```

若目标目录已经通过完整性校验，`get_model.py` 会直接复用，不访问 ModelScope。需要主动
刷新 snapshot 时使用 `python get_model.py --force_download`。`test.sh --step quant`
也遵循这一规则；`--skip_download` 则会完全跳过下载和完整性检查。

只运行基础推理 demo 时，`test.sh` 默认按 `model_specs.yml` 的 `hmm_path` 从 JFrog
下载并解压已发布 HMM。也可手动准备到本地默认目录 `output/xh2`：

```bash
python get_model.py --type hmm
```

基础推理不需要 LIBERO assets。准备仿真环境时显式增加
`--with-libero-assets`：

```bash
python get_model.py \
    --type hmm \
    --with-libero-assets
```

需要使用其他本地目录时，可通过 `--extract_dir /path/to/runtime` 指定，并将同一目录传给
demo 的 `--model`。

带仿真资源的目标目录结构如下：

```text
output/xh2/
├── pi0.5-libero_*.hmm
├── hmquant/
└── libero_assets/
    ├── articulated_objects/
    ├── stable_hope_objects/
    ├── stable_scanned_objects/
    ├── turbosquid_objects/
    └── scenes/
```

## 量化导出

```bash
hmatc quant -c configs/pi0.5-libero.yml
```

`quant.method: auto` 让 HMATC 根据注册 workflow 选择导出方式。配置只写主体精度
`quant.precision` 为 W16/A16，与 `model_specs.yml` 的 `quant_type: w16a16` 一致。
组件部署精度不写，由注册值 `w8a8h1_sefp` 决定，不属于 `quant_type` 的含义。

正式 HMONNX package 位于 `output/xh2/hmquant/`。其结构化产物描述包含：

- `visual`
- `gemma_prefill`、`gemma_decode`
- `expert_prefill`、`expert_decode`
- `action_in_proj`、`action_out_proj`、`time_mlp`
- `tokenizer`、`quant_embedding` 等运行时资源

不要通过扫描所有 `.onnx` 文件猜测可编译组件；HMATC 应读取导出产物描述，只编译
声明为 HMONNX/prefill/decode 的条目。

## 编译

```bash
hmatc build -c configs/pi0.5-libero.yml
```

编译产物直接写入 `output/xh2/`，单芯配置对应以下不透明命名：

```text
pi0.5-libero_visual.hmm
pi0.5-libero_gemma_prefill.hmm
pi0.5-libero_expert_decode.hmm
pi0.5-libero_action_in_proj.hmm
pi0.5-libero_action_out_proj.hmm
pi0.5-libero_time_mlp.hmm
```

PI0.5 policy 只使用主体 Gemma 的 prefill 图建立共享 KV Cache，并在动作去噪循环中
调用 Expert decode 图。因此配置通过 `enable_build: false` 跳过 `gemma_decode` 和
`expert_prefill`；它们仍保留在完整 HMONNX package 中，但不生成 HMM。

`pi05_runtime.py` 封装上述 6 个 HMM 的公共运行时，`pi05_common.py` 统一解析编译产物
目录，`libero_utils.py` 提供 LIBERO observation、环境和视频适配。`demo.py` 是不依赖
仿真器的基础 policy 推理入口。各 demo 只依赖这些公共模块，不互相 import。
主体 Gemma prefill 与 Expert decode 共享同名 KV Cache 设备内存，其余组件当前通过 CPU
中转输出，后续可继续绑定组件间设备内存以减少搬运。

## 基础推理 Demo

`demo.py` 只执行一次完整 HMM policy 推理，不导入 LIBERO、MuJoCo 或 OpenGL。它是发布
产物和通用 CI 的功能 smoke test，只用于说明从输入预处理到 action 输出的推理链路已经
走通，不代表 policy 任务质量、LIBERO 成功率或正式性能基准：

```bash
python demo.py \
    --model output/xh2 \
    --device 0
```

未提供输入时，demo 使用两幅确定性的合成 RGB 图像、8 维零状态和默认语言任务，输出
`[50, 7]` action chunk、前缀信息与各阶段耗时。合成输入只用于验证完整推理链路，不代表
任务效果评测。单次运行的耗时用于诊断，不应直接作为稳定的性能结论。也可以传入真实输入：

```bash
python demo.py \
    --model output/xh2 \
    --image /path/to/agentview.png \
    --image2 /path/to/wrist.png \
    --state 0.0 -0.4 0.3 0.0 0.0 0.0 0.04 0.04 \
    --task "put the black bowl on the plate" \
    --output output/actions.json
```

也可以通过 HMATC 配置定位编译产物：

```bash
python demo.py -c ./configs/pi0.5-libero.yml --device 0
```

`--model` 和 `-c/--config` 是互斥的两种产物定位方式。配置模式按照 HMATC 的规则使用
`HMATC_SAVE_DIR`、配置中的 `save_dir` 和 `target` 定位 `<save_dir>/<target>`；相对
`save_dir` 从当前工作目录解析。不指定二者时仍默认使用 `output/xh2`。

性能输出分为两层：

- policy 层：模型加载、预处理、双图视觉编码、Gemma prefill、动作去噪总计与单步平均、
  后处理和完整 `PI05Runtime.predict()` 耗时；
- HMM 层：逐组件打印 `visual`、`gemma_prefill`、`action_in_proj`、`time_mlp`、
  `expert_decode` 和 `action_out_proj` 的调用次数，以及 input、inference、output、total
  的总计、平均值、中位数、P95、最小值和最大值。

其中 HMM input 包含 runtime 输入设置，output 包含输出读取及拷贝；标记 `output*` 的
组件表示该次调用按设计不回读输出。使用 `--output` 时，JSON 中的
`hmm_performance_ms` 会保留完整统计数据。

图像预处理不需要额外编译本地动态库。Pillow 负责 RGB 图片解码、保持宽高比的双线性
缩放和黑色补边，Torch 再完成 HWC→NCHW、FP16 转换和 `[-1, 1]` 归一化。

## LIBERO 闭环仿真 Demo

`demo_sim.py` 在 LIBERO 环境中运行 full-flow 或 warm-start HMM 闭环推理，并把
rollout 保存为 MP4。默认使用标准 full-flow；运行前先使用
`get_model.py --type hmm --with-libero-assets` 准备资源：

```bash
python demo_sim.py \
    --model output/xh2 \
    --device 0 \
    --suite libero_object \
    --task-id 0 \
    --episode-index 0
```

默认从 `<model>/libero_assets` 读取离线仿真资源，也可用
`--libero-assets /path/to/libero_assets` 显式指定。目录缺失或不完整时仿真 demo 会直接
报错，不会回退到 Hugging Face 下载。

默认视频路径为
`output/simulations/libero_object_task0_episode0.mp4`。`demo_sim.py` 默认使用无窗口 OSMesa
渲染，从环境读取 `agentview_image`、`robot0_eye_in_hand_image` 和机器人状态，按 LeRobot 的
LIBERO 约定执行相机 180 度翻转，并将末端位置、四元数转换后的 axis-angle 与夹爪位置
拼成 8 维 state。HMM 每次预测 50 步动作，默认执行 checkpoint 配置的前 10 步后重新
观察和规划；可通过 `--action-steps` 修改。常用参数如下：

```bash
python demo_sim.py --help
python demo_sim.py --suite libero_spatial --task-id 3 --max-steps 280
python demo_sim.py --video /path/to/rollout.mp4 --video-fps 20
```

增加 `--warm-start` 后，首次规划仍从高斯噪声开始执行 checkpoint 配置的完整去噪；
后续规划将上一轮 normalized action chunk 按实际执行步数左移，用尾部动作补齐，再与
新噪声混合并执行少量 Euler refinement。缓存保存模型内部归一化后的 `[1, 50, 32]`
动作，而不是发送给环境的 7 维物理动作：

```bash
python demo_sim.py \
    --model output/xh2 \
    --device 0 \
    --suite libero_goal \
    --task-id 0 \
    --action-steps 10 \
    --warm-start \
    --warm-start-alpha 0.5 \
    --warm-start-refine-steps 1
```

其中 `alpha` 是历史 action 的混合权重，对应后续 refinement 的
`t_start = 1 - alpha`。默认 `alpha=0.5`、后续去噪 1 步。公平比较 full-flow 和
warm-start 时，应保持 suite、task、episode index、seed、`action-steps` 和
`max-steps` 一致。warm-start 默认视频名带 `warm_start_` 前缀，避免覆盖 full-flow
视频。

### 单芯异步 RTC Demo

`demo_sim_rtc.py` 是编译 HMM 的单芯异步 RTC 入口。第一次推理时没有可执行动作，因此冷
启动会等待；第一条 chunk 到达后，控制循环持续消费旧动作，后台线程使用同一颗 XH2
生成下一条 chunk。结果返回时按请求期间实际执行的步数跳过新 chunk 的过期前缀：

```bash
python demo_sim_rtc.py \
    --model output/xh2 \
    --device 0 \
    --suite libero_object \
    --task-id 0 \
    --execution-horizon 10 \
    --inference-delay 4
```

`--execution-horizon` 是相邻两次推理启动之间的控制步数，`--inference-delay` 只作为
首次稳态推理的延迟估计。之后使用最近 10 次实际延迟的最大值做保守估计。需要满足
`inference_delay <= execution_horizon <= action_horizon - inference_delay`；本模型的
`action_horizon` 是 50。若推理慢于旧 chunk 可覆盖的时间，脚本会报告 stall 或 stale，
不会重复执行已经过期的动作。

当前 HMM 图只有前向接口，不能计算原始 RTC 在每次 Flow Matching 迭代中需要的 VJP。
因此 `PI05Runtime.predict_rtc()` 的 prefix guidance 使用 identity-VJP 近似，并返回
可执行的 7 维动作和用于下一轮约束的完整 normalized action chunk。`demo_sim_rtc.py`
只负责异步调度、观测时刻、动作游标和过期前缀处理。这些调度行为是真实的，但
guidance 数值不等价于论文 RTC。

`demo_sim_rtc.py`、`demo_sim.py` 和 `eval_libero.py` 都通过 `libero_utils.py` 复用仿真
适配，不依赖其他 demo 入口。RTC 仿真需要额外的 LIBERO、MuJoCo 和视频环境，因此
暂不接入 `test.sh` 的基础 HMM smoke test。

仿真使用 `lerobot==0.6.0` 和 `hf-libero==0.1.4`，LIBERO benchmark、SciPy 和
视频编码库作为直接依赖列在 `requirements-sim.txt` 中。BDDL 与初始状态由 `hf-libero`
包提供，场景和物体 assets
由上述 JFrog 离线包提供。运行前还需要本机具备可用的 MuJoCo 离屏渲染环境、XH2
设备和 6 个已编译 HMM。
如机器提供可用的 EGL，可通过 `--mujoco-gl egl` 显式启用硬件离屏渲染。
视频记录主相机逐步画面，并在左上角标注 simulation step 和成功状态。

## LIBERO 全集对比评测

`eval_libero.py` 使用 `--mode` 选择 `full`、`warm`、`rtc` 中的一种或多种模式，默认
运行全部三种。选择多种模式时，对相同的 suite、task、初始状态和 seed 配对运行，并
轮换模式的先后顺序，减少设备温度和执行顺序带来的偏差。评测不
编码视频，避免视频处理污染性能数据。终端进度条显示当前 case、完成比例、累计耗时和
预计剩余时间；断点续跑时完成比例从已有记录继续。

先用一个 task、一个 episode 做 smoke test：

```bash
python eval_libero.py \
    --model output/xh2 \
    --device 0 \
    --suites libero_object \
    --task-ids 0 \
    --episodes-per-task 1 \
    --mode full \
    --action-steps 10 \
    --output-dir output/eval_smoke
```

只对比 full-flow 与 warm-start：

```bash
python eval_libero.py \
    --model output/xh2 \
    --device 0 \
    --suites libero_object \
    --task-ids 0 \
    --episodes-per-task 10 \
    --mode full warm \
    --action-steps 10 \
    --warm-start-alpha 0.5 \
    --warm-start-refine-steps 1 \
    --output-dir output/eval_full_warm
```

覆盖五个已注册 suite 的全部 task、每个 task 的 50 个初始状态：

```bash
python eval_libero.py \
    --model output/xh2 \
    --device 0 \
    --suites all \
    --episodes-per-task 50 \
    --mode full warm rtc \
    --action-steps 10 \
    --warm-start-alpha 0.5 \
    --warm-start-refine-steps 1 \
    --rtc-execution-horizon 10 \
    --rtc-inference-delay 4 \
    --rtc-max-guidance-weight 10 \
    --output-dir output/eval_all
```

这是 130 个 task、6500 个配对 case，共 19500 次 episode，耗时很长。每完成一种模式
就会向 `results.jsonl` 落盘；中断后使用完全相同的参数并追加 `--resume` 继续。若要
主动替换已有结果，显式使用 `--overwrite`。LIBERO 每个 task 提供 50 个标准初始状态，
因此 `--episode-start + --episodes-per-task` 不能超过 50。每个 case 的 seed 由固定 suite
序号、task ID 和实际 episode index 决定，调整 suite 选择或切分 episode 窗口不会改变
同一 case 的 seed。断点续跑时 `--mode` 的内容和顺序也必须与原评测一致；旧版评测目录
不包含模式配置，应使用新的 `--output-dir`。

输出目录包含：

- `config.json`：模型、suite、episode、warm-start、RTC 和仿真配置；
- `results.jsonl`：逐 suite/task/episode/mode 原始数据和逐 policy call 性能；
- `summary.json`：总体、分 suite、配对差值和逐 HMM 组件汇总；
- `episodes.csv`：逐模式 episode 数据；
- `paired.csv`：相同 case 的 full/warm/RTC 横向对比；
- `report.md`：可直接阅读的 Markdown 报告。

性能统计同时包含 policy 端到端、rollout 端到端、host 预处理/后处理、HMM input、
`run + sync`、output、IO 合计和逐组件耗时。步数同时区分 LIBERO 实际消费的
simulation steps、policy calls 和模型累计 denoise steps。成功步数还会单独统计，并
报告 warm-start 和 RTC 相对 full-flow 的成功率差、步数差和 policy 端到端比值。其中
`RTC success-rate drop (full - RTC)` 直接表示 RTC 成功率掉点，单位是百分点；同时报告
full-only、RTC-only 成功数量，避免只看聚合成功率掩盖逐 case 的结果翻转。RTC 部分还
统计实际 delay、估计误差、超出 execution horizon 的次数、stale chunk 和等待时间。
评测遇到实际 delay 超出 execution horizon 时会继续 rollout 并计入 overrun，而不是中止
整个批量任务，因此这部分调度退化会反映在最终成功率中。delay 的单位始终是动作步，
不是毫秒。当前评测与 RTC demo 一样使用 identity-VJP 近似。

## 一键流程

```bash
bash test.sh --step quant
bash test.sh --step build --skip_download
bash test.sh --step demo --device 0
# 已经存在 output/xh2 时可跳过 HMM 下载
bash test.sh --step demo --skip_download --device 0
bash test.sh --step all
```

`--step all` 会依次执行下载、量化导出、编译和 HMM demo，耗时且依赖 GPU/编译器。
这里的标准 HMM demo 是不启动 LIBERO/MuJoCo 的基础 policy 推理，因此 CI 不需要
OSMesa；闭环仿真脚本需要在具备 OSMesa 或 EGL 的环境中单独执行。
`test.sh` 会通过公共 helper 创建或复用 `pi05_venv`，安装 `requirements.txt`，并在
流程退出时自动退出虚拟环境；环境目录会保留供后续执行复用。脚本通过该虚拟环境的
Python 调用 HMATC，避免外部 `hmatc` console script 的绝对 shebang 绕过虚拟环境。
