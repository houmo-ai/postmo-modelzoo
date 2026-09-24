# Qwen3.8-27B ArgMax 优化对比运行命令全记录

本文件记录 Qwen3.8-27B 在**普通 decode** 和 **MTP** 两种场景下，用**方案 A**（argmax 熔进主图）和**方案 B**（独立小图 + D2D skip-copy）对 argmax 算子优化后的完整运行命令。

## 0. 环境与关键参数

- 工作目录：`models/llm/qwen3.5`
- 模型：`qwen3.8 / 27b`（`config.yaml` 已配置，w4a8、ndevice=1、prefill_length=256）
- 量化 zip（已重新下载）：
  - 标准：`hmquant_xh2_qwen3_8_27b_w4a8_256_2k_mpe256k_448x448_20260815.zip`
  - MTP：`hmquant_xh2_qwen3_8_27b_mtp_w4a8_256_2k_mpe256k_448x448_20260815.zip`
- **vocab_size = 248320**（从 decode ONNX logits 形状 `[1,1,248320]` / `[1,5,248320]` 核实，**不要**用 tokenizer 的 248044）
- block_size = 512
- 需要 Dadao 环境：`source /path/to/imodelzoo/env.sh`（含 `hmatc`、`xhquant`、`tcim_lite`、`hmcc` 等）
- 部署形态：LQ50 DUO 单 die 24GB，`ndevice=1`

---

## 1. 解压量化模型

```bash
cd /data/qianqian.zhao/imodelzoo/models/llm/qwen3.5

# 标准模型（含 seq=1 decode，用于普通 decode）
unzip -o hmquant_xh2_qwen3_8_27b_w4a8_256_2k_mpe256k_448x448_20260815.zip -d output/xh2/hmquant

# MTP 模型（含 seq=5 decode=verify、draft）
unzip -o hmquant_xh2_qwen3_8_27b_mtp_w4a8_256_2k_mpe256k_448x448_20260815.zip -d output/xh2/hmquant_mtp
```

解压后 `output/xh2/hmquant/` 下为：`prefill/`、`decode/`（seq=1）、`visual_448x448x2/`、`quant_embedding.pt`。
MTP 模型 `output/xh2/hmquant_mtp/` 额外有：`mtp_draft_prefill/`、`mtp_draft_decode/`（draft）、`decode/`（seq=5 verify）。

---

## 2. 编译基础 HMM（标准 + MTP）

```bash
cd models/llm/qwen3.5
# 标准：prefill / decode(seq=1) / visual（128k context）
python3 build.py --model_name qwen3.8 --model_size 27b \
  --model_dir output/xh2/hmquant --output_dir output/xh2 \
  --context_length 65536

# MTP：prefill_mtp / decode_mtp + 复用标准 prefill/decode/visual（128k）
python3 build.py --model_name qwen3.8 --model_size 27b --mtp \
  --model_dir output/xh2/hmquant_mtp --output_dir output/xh2 \
  --context_length 65536
```

> **⚠️ context 长度**：必须加 `--context_length 65536`（128k）。256k(131072) 下单 die 装不下方案 A 的 fused verify（OOM）；128k 足够且无需再降 32k。所有图（prefill/decode/prefill_mtp/decode_mtp + fused draft/verify）的 context 必须一致为 65536。

产物（`output/xh2/`）：
- `qwen3.8-27b_prefill.hmm`
- `qwen3.8-27b_decode.hmm`（seq=1，普通模式用）
- `qwen3.8-27b_visual_448x448x2.hmm`
- `qwen3.8-27b_prefill_mtp.hmm`
- `qwen3.8-27b_decode_mtp.hmm`（draft）
- `qwen3.8-27b_decode.hmm`（MTP 模式下为 seq=5 verify）

> 注：MTP 编译会覆盖 `decode.hmm`，普通与 MTP 若共用目录需注意先后；建议分别输出到不同 `--output_dir` 或先备份。

> **⚠️ 复现修正（2026-09-21）**：顶层 `output/xh2/qwen3.8-27b_decode.hmm` 现已被 MTP 编译覆盖成 **seq=5 verify**，**不是**普通 decode 用的 seq=1 图。普通 decode（host/方案B/方案A）必须用 `output/xh2/std_backup/` 下的：
> - prefill：`output/xh2/std_backup/qwen3.8-27b_prefill.hmm`
> - decode（seq=1）：`output/xh2/std_backup/qwen3.8-27b_decode.hmm`
> 同理，`fused/qwen3.8-27b_decode_fused*.hmm` 现均为 **seq=5 MTP fused verify**；普通 decode 方案A 需要的 fused seq=1 decode 已被同名覆盖丢失，需从 `composed_decode_argmax.onnx` 重编到独立目录（详见 `qwen38_27b_argmax_repro_verified.md` §3.3）。

> **🆕 build.py 编译辅助图（2026-09-21）**：build 支持通过 `--argmax`（编译+校验独立 argmax 小图，方案 B）和 `--fused`（编译 fused 方案 A 图）编译**辅助目标图**。**build 只负责编译，不负责导出/合成 ONNX**；argmax 小图 ONNX 先用 `--action export` 导出（见 §3.1）、fused ONNX 先用 `--action compose` 合成（见 §4.1/§5.1），build 才能找到对应 `.onnx`。产物均在 `output/xh2/` 下。
>
> **两种模式**：
> - **编主图 + 顺带编辅助图**（默认）：`--argmax`（或 `--fused`）配合正常 `--model_dir`，编完主图再编小辅助图。
> - **只编辅助图**（`--argmax-only`）：跳过主图（prefill/decode/visual/MTP）编译，只编译请求的 `--argmax` 和/或 `--fused`。**主图是现成下载的 HMM 时用它**，`--model_dir` 甚至可以指向不存在的目录。
>
> ```bash
> # 0) 先导出 argmax 小图 ONNX（导出与编译分离，build 不导出）
> python3 argmax/token_argmax.py --action export \
>   --output-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.onnx \
>   --vocab-size 248320 --block-size 512 --seq-len 1
> python3 argmax/token_argmax.py --action export \
>   --output-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s5.onnx \
>   --vocab-size 248320 --block-size 512 --seq-len 5
>
> # 模式 A-1：编主图 + 顺带编/校验 argmax 小图（标准，非 MTP → s1）
> python3 build.py --model_name qwen3.8 --model_size 27b \
>   --model_dir output/xh2/hmquant --output_dir output/xh2 \
>   --argmax --argmax-vocab-size 248320 --argmax-block-size 512
>
> # 模式 A-2：编主图 + 顺带编/校验 argmax 小图（MTP → s1+s5）
> python3 build.py --model_name qwen3.8 --model_size 27b --mtp \
>   --model_dir output/xh2/hmquant_mtp --output_dir output/xh2 \
>   --argmax --argmax-vocab-size 248320 --argmax-block-size 512
>
> # 模式 B-1：只编 argmax 小图（主图已下载，不重编主图）
> python3 build.py --model_name qwen3.8 --model_size 27b \
>   --output_dir output/xh2 --argmax-only --argmax \
>   --argmax-vocab-size 248320 --argmax-block-size 512
>
> # 模式 B-2：只编 fused HMM（ONNX 已 compose 好，主图已下载）
> python3 build.py --model_name qwen3.8 --model_size 27b \
>   --output_dir output/xh2 --argmax-only \
>   --fused output/xh2/composed_decode_argmax.onnx=qwen3.8-27b_decode_fused \
>   --fused-llm-opt
> ```
> 产物：`output/xh2/token_argmax/qwen3.8-27b_token_argmax_s{1,5}.hmm`（均通过边界 case 校验，`passed=True` 才产出）、`output/xh2/fused/*.hmm`。若 ONNX 缺失，build 会直接报错提示先导出/合成。若想单独控制或细化（如指定 device_id / 只校验不重编），仍用 §3 的 `token_argmax.py --action validate`。

---

## 3. 方案 B：独立 argmax 小图（s1 + s5）

### 3.1 导出 ONNX（合并版单脚本）

> 导出/合成/编译校验已统一到**一个脚本** `argmax/token_argmax.py`，用 `--action export|compose|validate` 分发。

```bash
# s1（standalone decode + MTP draft，logits [1,1,248320]）
python3 argmax/token_argmax.py --action export \
  --output-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.onnx \
  --vocab-size 248320 --block-size 512 --seq-len 1

# s5（MTP verify，logits [1,5,248320]）
python3 argmax/token_argmax.py --action export \
  --output-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s5.onnx \
  --vocab-size 248320 --block-size 512 --seq-len 5
```

产物：`output/xh2/token_argmax/qwen3.8-27b_token_argmax_s{1,5}.onnx`

### 3.2 编译并校验（在设备上）

`--action validate` 支持两种模式：
- **编译+校验检测**（默认，不带 `--compile-only`）：编译成 `.hmm` 后**加载到设备实跑边界 case**（random / tie / 边界 token / dtype 溢出等），对比 `argmax` 期望，产出 `result.json` + `report.md`，`passed` 为 False 即失败。
- **只编译**：加 `--compile-only`。

```bash
# s1（编译 + 校验检测）
python3 argmax/token_argmax.py --action validate \
  --argmax-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.onnx \
  --argmax-hmm output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.hmm \
  --output-dir output/xh2/token_argmax --hmm-name qwen3.8-27b_token_argmax_s1 \
  --compile --seq-len 1 --vocab-size 248320 --block-size 512 --device-id 0

# s5（编译 + 校验检测）
python3 argmax/token_argmax.py --action validate \
  --argmax-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s5.onnx \
  --argmax-hmm output/xh2/token_argmax/qwen3.8-27b_token_argmax_s5.hmm \
  --output-dir output/xh2/token_argmax --hmm-name qwen3.8-27b_token_argmax_s5 \
  --compile --seq-len 5 --vocab-size 248320 --block-size 512 --device-id 0
```

> 说明：
> - 不带 `--compile` 且 `--argmax-hmm` 已存在时，只对现有 HMM 跑校验检测（不重编）。
> - `--compile-only` 仅编译不跑检测。
> - 校验产物：`<output-dir>/result.json`、`<output-dir>/report.md`；编译产物：`<output-dir>/<hmm-name>.hmm`

产物：`output/xh2/token_argmax/qwen3.8-27b_token_argmax_s{1,5}.hmm`

---

## 4. 普通 decode（方案 A / 方案 B / host 基线）

```bash
# host 基线（不传 token-argmax，拷整表 logits）
python3 python/demo.py --model_name qwen3.8 --model_size 27b \
  --question "请介绍一下存算一体技术的优势" --max-new-tokens 512

# 方案 B（skip-copy；single 角色；必须纯 greedy 才会进设备 argmax）
python3 python/demo.py --model_name qwen3.8 --model_size 27b \
  --question "请介绍一下存算一体技术的优势" --max-new-tokens 512 \
  --do-argmax --topk 1 --topp 1 \
  --token-argmax-single output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.hmm \
  --token-argmax-vocab-size 248320

# 方案 A（fused decode 主图；不要开 --token-argmax-single；fused 图只做纯 greedy）
python3 python/demo.py --model_name qwen3.8 --model_size 27b \
  --question "请介绍一下存算一体技术的优势" --max-new-tokens 512 \
  --do-argmax --topk 1 --topp 1 \
  --decode_path output/xh2/fused/qwen3.8-27b_decode_fused.hmm
```

### 4.1 方案 A 普通 decode 的 fused 图制作

```bash
# (a) 先把 argmax 熔进 seq=1 decode ONNX
python3 argmax/token_argmax.py --action compose \
  --base-onnx output/xh2/hmquant/decode/hmquant_xh2_qwen3_8_27b_*_decode_with_act.onnx \
  --argmax-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.onnx \
  --output-onnx output/xh2/composed_decode_argmax.onnx \
  --logits-output logits --argmax-input logits \
  --output-prefix decode_token \
  --external-data-mode hardlink

# (b) 编译成 fused decode HMM（fused 图带 token_inv_* 输出；也可用 build.py --fused）
python3 build.py --model_name qwen3.8 --model_size 27b \
  --output_dir output/xh2 --argmax-only \
  --context_length 65536 \
  --fused output/xh2/composed_decode_argmax.onnx=qwen3.8-27b_decode_fused \
  --fused-llm-opt
```

产物：`output/xh2/fused/qwen3.8-27b_decode_fused.hmm`

> 说明：方案 A fused decode 因重新编译，无法复用生产 prefill 的共享权重（hash 不互通），单 die 需自带全量 ~19.7GB 权重，可能 OOM。若受限，则普通模式只测方案 B；方案 A 聚焦 MTP。

### 4.2 用 hmmstrip 去共享权重（减小文件/加载占用）

`hmmstrip` 在 `/usr/local/houmo/bin/hmmstrip`（已在 PATH 中）。它把**最后一个输入**里与前面参考模型共享的权重删掉，输出到 `-o`。**路径必须写完整**（相对当前 `models/llm/qwen3.5/`，不带 `output/xh2/` 前缀会报 `Cannot detect model type`）。

```bash
cd models/llm/qwen3.5

# (1) 只读分析：看 fused decode 与 prefill 能共享多少权重（安全，先跑这个）
hmmstrip --list -i \
  output/xh2/qwen3.8-27b_prefill.hmm \
  output/xh2/fused/qwen3.8-27b_decode_fused.hmm

# (2) 剥离 fused decode 里与 prefill 共享的权重
hmmstrip --strip \
  -o output/xh2/fused/qwen3.8-27b_decode_fused_stripped.hmm \
  -i output/xh2/qwen3.8-27b_prefill.hmm \
     output/xh2/fused/qwen3.8-27b_decode_fused.hmm
```

> **⚠️ 注意**：
> - 剥离后的 `.hmm` **运行时依赖 prefill 已加载**（共享权重由 prefill 提供），demo 须同时加载 prefill + stripped fused decode。
> - **只减文件/权重，不减运行时图 buffer**：fused verify 图自身为内联 argmax 预留的静态 buffer（~1.5GB）strip 不掉，**解决不了 device0 的 OOM**（prefill 16GB 分配失败多半是设备被占用，应改用空闲 device / 与表格一致的 device1）。

---

## 5. MTP（方案 A / 方案 B / host 基线）

```bash
# host 基线
python3 python/demo_mtp.py --model_name qwen3.8 --model_size 27b \
  --question "请介绍一下存算一体技术的优势" --max-new-tokens 512

# 方案 B（独立 single/sequence 小图）
python3 python/demo_mtp.py --model_name qwen3.8 --model_size 27b \
  --question "请介绍一下存算一体技术的优势" --max-new-tokens 512 \
  --token-argmax-single output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.hmm \
  --token-argmax-sequence output/xh2/token_argmax/qwen3.8-27b_token_argmax_s5.hmm \
  --token-argmax-vocab-size 248320

# 方案 A（fused draft/verify 主图；不要开 --token-argmax-single/--token-argmax-sequence）
python3 python/demo_mtp.py --model_name qwen3.8 --model_size 27b \
  --prefill_path output/xh2/qwen3.8-27b_prefill.hmm \
  --prefill_mtp_path output/xh2/qwen3.8-27b_prefill_mtp.hmm \
  --decode_mtp_path output/xh2/fused/qwen3.8-27b_decode_mtp_fused.hmm \
  --decode_verify_path output/xh2/fused/qwen3.8-27b_decode_fused.hmm \
  --question "请介绍一下存算一体技术的优势" --max-new-tokens 512
```

### 5.1 方案 A MTP 的 fused draft/verify 图制作

```bash
# (a) draft = mtp_draft_decode（logits=[1,1,248320]）
python3 argmax/token_argmax.py --action compose \
  --base-onnx output/xh2/hmquant_mtp/mtp_draft_decode/*_mtp_draft_decode_with_act.onnx \
  --argmax-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s1.onnx \
  --output-onnx output/xh2/composed_draft_argmax.onnx \
  --logits-output logits --argmax-input logits \
  --output-prefix draft_token \
  --external-data-mode hardlink

# (b) verify = decode（seq=5，logits=[1,5,248320]）
python3 argmax/token_argmax.py --action compose \
  --base-onnx output/xh2/hmquant_mtp/decode/*_decode_with_act.onnx \
  --argmax-onnx output/xh2/token_argmax/qwen3.8-27b_token_argmax_s5.onnx \
  --output-onnx output/xh2/composed_verify_argmax.onnx \
  --logits-output logits --argmax-input logits \
  --output-prefix verify_token \
  --external-data-mode hardlink

# (c) 编译 fused draft / verify。
#     注意：build_fused 的 llm_opt 是全局参数，单个 --fused-llm-opt 会同时作用于所有 --fused 图，
#     无法在一次调用里让 draft=float16、verify=int8。必须**拆成两条**：
#       - draft 用 float16 cache（不加 --fused-llm-opt），匹配 prefill_mtp（float16）
#       - verify 用 int8 cache（加 --fused-llm-opt），匹配主 prefill（int8）
python3 build.py --model_name qwen3.8 --model_size 27b \
  --output_dir output/xh2 --argmax-only \
  --context_length 65536 \
  --fused output/xh2/composed_draft_argmax.onnx=qwen3.8-27b_decode_mtp_fused

python3 build.py --model_name qwen3.8 --model_size 27b \
  --output_dir output/xh2 --argmax-only \
  --context_length 65536 \
  --fused output/xh2/composed_verify_argmax.onnx=qwen3.8-27b_decode_fused \
  --fused-llm-opt
```

产物：
- `output/xh2/fused/qwen3.8-27b_decode_fused.hmm`（verify，seq=5）
- `output/xh2/fused/qwen3.8-27b_decode_mtp_fused.hmm`（draft）

> 方案 A MTP 需「同工具链重编 prefill + hmmstrip」才能在单 die 放下 fused verify（详见 qwen3.6 报告 §6.6）。若不行，则方案 A 与方案 B 都用非 fused 图 + 独立小图（即都回到方案 B 口径）。

### 5.2 用 hmmstrip 去 MTP fused draft/verify 的共享权重

MTP 有多个图共享权重，用 `hmmstrip` 去掉 fused draft/verify 里与参考模型（prefill / prefill_mtp）共享的部分，显著减小文件。**最后一个输入是被剥离的图**，前面的都是参考。

```bash
cd models/llm/qwen3.5

# (1) 只读分析：分别看 fused verify、fused draft 与 prefill 的可共享权重
hmmstrip --list -i \
  output/xh2/qwen3.8-27b_prefill.hmm \
  output/xh2/fused/qwen3.8-27b_decode_fused.hmm

hmmstrip --list -i \
  output/xh2/qwen3.8-27b_prefill_mtp.hmm \
  output/xh2/fused/qwen3.8-27b_decode_mtp_fused.hmm

# (2) 剥离 fused verify 里与 prefill 共享的权重
hmmstrip --strip \
  -o output/xh2/fused/qwen3.8-27b_decode_fused_stripped.hmm \
  -i output/xh2/qwen3.8-27b_prefill.hmm \
     output/xh2/fused/qwen3.8-27b_decode_fused.hmm

# (3) 剥离 fused draft 里与 prefill_mtp 共享的权重
hmmstrip --strip \
  -o output/xh2/fused/qwen3.8-27b_decode_mtp_fused_stripped.hmm \
  -i output/xh2/qwen3.8-27b_prefill_mtp.hmm \
     output/xh2/fused/qwen3.8-27b_decode_mtp_fused.hmm
```

> **⚠️ 注意**：
> - 剥离后的 `.hmm` **运行时依赖对应参考模型已加载**（verify 依赖 prefill，draft 依赖 prefill_mtp），demo 须同时加载这些参考图。
> - **只减文件/权重，不减运行时图 buffer**：fused verify 图为内联 argmax 预留的静态 buffer（~1.5GB）strip 不掉，**解决不了单 die OOM**。要放得下 fused verify，需同工具链重编 **128k context** 的 prefill + verify（减小 KV 固定分配，见 §7.3）。

---

## 6. 公平对照要点

- 同一 prompt、`--max-new-tokens 512`、纯 greedy（默认参数）
- 只看第一轮性能输出（第二轮起 PerfTracker 累加，E2E/TPOT 作废）
- 方案 A/B 都只在纯 greedy 下生效；非 greedy 回退 host GreedySampler
- 方案 A 与方案 B 不要同时开（fused 图带 `token_inv_*` 时不要再加 `--token-argmax-single/--token-argmax-sequence`）

---

## 7. 实测运行结果（LQ50 DUO 单 die，24GB）

> 运行环境：`export HOUMO_EXAMPLES_PATH=/data/qianqian.zhao/imodelzoo`。本例 device0 空闲时可直接运行（若被占用需在引擎/模块侧加 `device_id` 切换）。以下 **普通 decode（§7.1）与 MTP（§7.2）数据均为 128k context、512 tokens** 实测，命令见 §4/§5。

### 7.1 普通 decode（512 tokens，同一 prompt，128k context 复测）

> **128k context 复测（2026-09-24）**：用 `output/xh2_std/` 下**同工具链重编的 128k（65536）context** 三件套复测普通 decode 512 tokens。prefill/decode(seq=1) 为 `output/xh2_std/`，方案 A 用 `hmmstrip` 与 prefill 共享权重的 stripped fused decode（16.08GB→1.52GB）。Decode TPS（decode 端到端吞吐）直接取 perf 报告的 `Decode Throughput`。

| 方案 | decode.get_output | decode.run(511x) | decode 总 | E2E Latency | E2E TPS | **Decode TPS** | TPOT | 文本 |
|---|---|---|---|---|---|---|---|---|
| host 基线 | 511x / 120.96ms | 81460ms | 84732ms | 85.85s | 5.96 tok/s | **6.03 tok/s** | 165.8ms | ✅ |
| 方案 B（s1 小图） | **0（跳过）** | 81574ms | 84708ms | 85.85s | 5.96 tok/s | **6.03 tok/s** | 165.8ms | ✅一致 |
| 方案 A（fused decode） | 1022x / **68.0ms** | 81680ms | 82145ms | 83.28s | **6.15 tok/s (+3.2%)** | **6.22 tok/s (+3.2%)** | 160.8ms | ✅一致 |

- 方案 B：skip-copy 生效，`get_output` 完全消失（decode 不拷整表 logits），decode 总耗时与 host 基本持平。
- 方案 A：读反索引小量（`token_inv_*`），`get_output` 1022 次但仅 68ms（远小于 host 120.96ms）；decode 总耗时 82.1s 略低于 host/方案 B 的 84.7s。
- **结论（128k context 复测）**：普通 decode 的 decode 延迟被 transformer 主图主导，方案 A 因内联 argmax 省掉整表 logits 的 host 拷贝，**Decode TPS +3.2%（6.03→6.22 tok/s）**；方案 B 的 skip-copy 在此场景收益有限（主图 run 占绝对主导）。

> **⚠️ 历史数据（64 tokens，2026-09-21，旧版）**：早期 64 tokens 实测 host=11.63s/5.50、方案 B=11.55s/5.54(+0.7%)、方案 A=11.94s/5.36(-2.5%)。其中方案 A 行 11.94s/5.36 为**未 strip 的 fused 全量图**离群值；用「`std_backup/prefill` + 重编的 stripped fused seq=1 decode」复测为 11.52s/5.55 tok/s，与 host/方案 B 同水平。本次 512 tokens/128k 复测进一步确认方案 A 不再劣化，且内联 argmax 带来稳定小幅提升。

### 7.2 MTP（512 tokens，同一 prompt，128k context 公平对比）

> 方案 A 在 256k(131072) context 单 die OOM，改编译 **128k（65536）** context 的 prefill + verify 后三方案均可跑通。KV cache 为**全量固定分配**（与生成 token 数无关），减小 context 直接按比例缩小 KV（256k 时 prefill/verify 各 4.29GB → 128k 各 ~2.15GB）。三方案产物均在 `output/xh2/`，命令见 §5。

**① Draft 侧**（rounds: host=210 / 方案B/A=203，avg/token）

| 方案 | 总耗时 | 平均 | 优化 |
|---|---|---|---|
| host 基线 | 10587.9ms | 50.4ms | 基线 |
| 方案 B | 9705.4ms | 47.8ms | **-5.16%** |
| 方案 A | 9441.3ms | 46.5ms | **-7.74%** |

**② Target Verify 侧**（avg/token）

| 方案 | 总耗时 | 平均 | 优化 |
|------|--------|------|------|
| host 基线 | 40860.7ms | 194.6ms | 基线 |
| 方案 B | 38400.0ms | 189.2ms | **-2.78%** |
| 方案 A | 38505.4ms | 189.7ms | **-2.52%** |

**③ 端到端**（512 tokens）

| 方案 | E2E Latency | E2E TPS | **Decode TPS（decode E2E）** | TPOT |
|------|-------------|---------|------------------------------|------|
| host 基线 | 56.11s | 9.12 tok/s | **9.22 tok/s** | 108.5ms |
| 方案 B | 52.79s | **9.70 tok/s (+6.4%)** | **9.80 tok/s (+6.3%)** | 102.0ms |
| 方案 A | 52.64s | 9.73 tok/s (+6.7%) | 9.83 tok/s (+6.6%) | 101.7ms |

- 文本三方案逐字一致 ✅。
- Decode TPS（decode 端到端吞吐）按 decode 阶段耗时（E2E − TTFT）与 decode token 数计算：`decode_tokens * 1000 / (e2e_ms - ttft_ms)`，即仅统计首个 token 之后的解码吞吐，去掉了 prefill/TTFT 的干扰。
- 方案 B：draft/verify 均 skip-copy，`get_output` 消失，比 host 快。
- 方案 A：fused draft/verify 均内联 argmax，decode TPS 最高。
- **性能结论**：方案 A ≈ 方案 B < host（E2E 52.64 < 52.79 < 56.11s）。
- **优化百分比汇总**（相对 host，MTP）：
  - Draft 侧：方案 B 减 **5.16%**、方案 A 减 **7.74%**（draft 是轻量小图，skip-copy/fuse 收益明显）。
  - Target Verify 侧：方案 B 减 **2.78%**、方案 A 减 **2.52%**（verify 是大图，延迟被 transformer 主图主导，argmax 开销占比小）。
  - **端到端 E2E TPS**：方案 B **+6.4%**、方案 A **+6.7%**。
  - **decode 端到端 TPS**：方案 B **+6.3%**、方案 A **+6.6%**。

### 7.3 方案 A MTP 单 die 内存与解决（重要）

- **为何 256k 放不下**：共享的是**权重**（`hmmstrip`/WeightManager 可去 96.89%，文件 16.1GB→1.57GB，加载占用不变），但 **OOM 是 fused verify 图自身为内联 argmax 预留的静态运行时 buffer**（~1.5GB，非权重、与共享无关，strip 不掉）。host MTP 峰值 22553MB 只余 ~1.9GB，方案 A 多占 ~1.5GB → 峰值 24078MB 超 24GB。
- **解决**：KV cache 是定长大头（256k 131072 → prefill/verify 各 4.29GB），改编译 **128k（65536）** context 的 prefill+verify（KV→各 ~2.15GB），方案 A 峰值降到可容纳，稳定跑 512 token。无需再降 32k。

### 7.4 关键经验 / 代码改动

- 运行需空闲 Houmo 设备（本例 device0 空闲时可直接跑；若被占用需在引擎/模块侧加 `device_id` 后切换）。
- **KV cache dtype**：`llm_opt=True` → int8 cache；`llm_opt=False` → float16 cache。MTP 里 draft 必须用 float16（匹配 mtp_prefill），verify 必须用 int8（匹配主 prefill），否则 `past_key_cache tensor mismatch`。
  - fused draft：`llm_opt=False`；fused verify：`llm_opt=True`
  - 主 `prefill`/`decode` 在 `run_build` 里硬编码 `llm_opt=True`（int8，省显存）；`prefill_mtp`/`decode_mtp` 未设 `llm_opt` 走默认 `False`（float16）。这是 build.py 现有逻辑决定的，非 md 规定。
- `hmmstrip --strip -o OUT -i REF.hmm fused.hmm` 去共享权重（verify 16.1GB→1.57GB，draft 1.16GB→699MB），但只减文件/权重，不减运行时图 buffer，故解决不了 OOM。
- 方案 A MTP verify 需减小 context 才能在单 die 跑：**128k（65536）已足够**，无需再降 32k。

---

## 9. 附录：方案定义速查

| | 方案 A：argmax 熔进主图 | 方案 B：独立小图 + D2D |
|---|---|---|
| 普通 decode | fused `decode.hmm`（`--decode_path`） | 生产 decode + `--token-argmax-single` |
| MTP | fused draft/verify（`--decode_mtp_path`/`--decode_verify_path`） | 生产 draft/verify + `--token-argmax-single`/`--token-argmax-sequence` |
| 需要 | 重编主图（自带全量权重，可能 OOM） | 独立 single/sequence 小图（1.8MB/7.5MB） |
| 正确性 | 合成图需在 demo 实测 | single/sequence 独立校验通过 |