# postmo_benchmark

PostMo Engine 性能基准工具。`llm local` 测 in-process 引擎，
`llm serve` 提供本项目内建 OpenAI chat HTTP 服务，`llm bench` 测本机或
远端 HTTP 端点。度量口径、控制台表格与结果 schema 与 `vllm bench serve`
对齐；数据集精度评测已并入 `llm bench`。

## 环境要求

| 依赖 | 说明 |
|---|---|
| Python ≥3.10 | 已在 houmo 容器环境验证 |
| `requirements.txt` | transformers / datasets / pandas / aiohttp / tqdm / numpy / pyyaml |
| NPU 运行栈 | `houmo_tcim_runtime_xh2` + SDK 工具链（`local`/`serve`/`bench --start-local-server` 需要） |
| 模型制品 | artifactory 上的 `hmm_xh2_*_v1.6.0.zip` 包，见「制品管理」 |
| 评测数据集 | 用户自行获取（见「数据集支持度」），`--dataset-path` 指向本地副本 |

`llm bench` 直连远端 HTTP 端点时只需要 Python 依赖，可在无 NPU 的机器
上运行；本地引擎路径（`local`/`serve`/一体化 bench）需要 NPU 设备与
模型制品。

## 用法

```bash
# 本地 PostMo 引擎（batch=1，in-process）
python -m postmo_bench llm local \
    --mode dense \
    --model-dir artifacts/<extracted-model> \
    --dataset random --input-len 1024 --output-len 128 \
    --num-samples 10 --num-warmups 1 --ignore-eos \
    --save-result --result-dir results

# GSM8K（具名数据集；hf 参数与 datasets/openai___gsm8k 路径自动解析）
python -m postmo_bench llm local \
    --mode mtp \
    --model-dir artifacts/<extracted-mtp-model> \
    --dataset gsm8k --num-samples 10 --save-result --result-dir results

# 终端 A：本机服务（允许远端访问需显式 --host 0.0.0.0）
python -m postmo_bench llm serve --mode dense \
    --model-dir artifacts/<extracted-model>

# 终端 B：HTTP 客户端（远端服务则替换 --base-url）
python -m postmo_bench llm bench --base-url http://127.0.0.1:8000 \
    --tokenizer artifacts/<extracted-model>/hmquant/hf_config \
    --dataset random --num-samples 10 --save-result --result-dir results

# 或单命令启动临时 loopback 服务并经真实 HTTP 压测
python -m postmo_bench llm bench --start-local-server --mode dense \
    --model-dir artifacts/<extracted-model> \
    --dataset random --num-samples 10 --save-result --result-dir results

# 精度评测已并入 bench：具名数据集发 scorer 同构 prompt，跑完自动判分
python -m postmo_bench llm bench --dataset gsm8k \
    --base-url http://127.0.0.1:8000 --num-samples 50 --save-result \
    --result-dir results
# 或单命令模式（临时 loopback 服务）
python -m postmo_bench llm bench --start-local-server --mode dense \
    --model-dir artifacts/<extracted-model> \
    --dataset gsm8k --num-samples 50 --save-result --result-dir results
```

`--mode` 为 `dense`、`mtp`、`dflash`。当前 `--devices` 仅
支持单一非负设备 ID，多卡 ID 列表会报错。`--model-name/--model-size`
默认从图文件前缀推断；无法唯一推断时须显式传入。HTTP v1 仅支持文本
单轮 chat（可带一条 system 消息）；不支持 `/v1/completions`、tools、
VLM 图片或任意采样参数，未知字段返回 4xx。跨机器使用时须在可信内网
配置访问控制；内建服务未提供鉴权/TLS。

精度评测已并入 `llm bench`（原 `llm eval` 已移除）：`--dataset` 具名
数据集发送与判分器完全同构的 prompt——gsm8k 发送 vendored scorer 的
few-shot user message（`--num-shots`，默认 5），`--num-samples` 必须为正，
超过数据集题数会报错而非静默截断；accuracy/invalid_rate 与逐样本
label/extracted/output_tokens/response/expected_response 写入结果 YAML 的
`postmo.eval`。`response` 是模型原始回复，`expected_response` 是数据集
`answer` 原文；`random` 及暂无判分器的数据集只做性能压测。
结果还在 `postmo.dataset` 记录数据集名、路径、请求数和生效生成预算
（`output_len: 0` 表示直到 EOS）。IFEval/HumanEval+ 发送原始 prompt，
由本地引擎或 HTTP 服务套一次 chat template；
`--extra-body` 不得覆盖自动判分请求的题目、模型及生成预算。

生成预算：具名数据集（gsm8k/mmlu-pro/mrcr/ifeval/humanevalplus）**缺省直到 EOS**
（`--output-len` 省略时发 `max_completion_tokens: 0`，服务端/引擎生成
至 EOS 或上下文上限），只有显式 `--output-len N` 才截断；`random` 是
定长负载，缺省仍为 128。`--ignore-eos` 与 EOS 预算组合时引擎会生成至
上下文上限，用于吞吐压测。
保存后的 YAML 示例（`samples` 数量等于实际压测条数）：

```yaml
postmo:
  dataset:
    name: gsm8k
    requested_samples: 10
  eval:
    accuracy: 0.8
    invalid_rate: 0.0
    samples:
    - index: 0
      label: 18
      extracted: 18
      response: "模型生成的完整回复"
      expected_response: "数据集 answer 字段的完整参考解答"
      output_tokens: 82
```
评测请求只含 `messages` + `max_completion_tokens`（服务端固定 argmax）。
mmlu-pro 发送官方 `evaluate_from_local.py` 同构的 CoT few-shot prompt
（validation split 同 category 范例，`--num-shots`，默认 5），三段正则
抽字母判分（无随机猜测兜底），逐样本含 category/question 明细。
mrcr 发送与 vendored scorer 同构的长上下文请求：多轮 NIAH 记录折叠为
单条 user message（qwen role 标记保留话轮边界），按 `--needles`（默认
2 4 8）桶均衡取样，每条经 token 数预检（bench 调服务端 `/tokenize`，
local 用本地 tokenizer 同口径计数）；`--max-prompt-tokens` 省略时按
`max(512, 上下文上限 - 生成预算 - 256)` 推导——bench 取 `/v1/models`
的 `max_model_len`，local 取引擎 `context_max_length`，都拿不到则要求
显式传值。判分是前缀闸控的 SequenceMatcher 比率：`postmo.eval` 含
match_ratio/prefix_hit_rate/逐 needle 桶明细。`--dataset-path` 指向
openai/mrcr 仓库克隆根（含 `2needle/`、`4needle/`、`8needle/` parquet
shard 目录）。
其余数据集 scorer-parity 化进行中：ifeval / humaneval+ / bfcl_v4
判分器待接。

### 数据集支持度

v1 精度评测只覆盖 HTML 报告对应的 6 个数据集（其余本地数据已删除，
不再适配）：

| 目录 | 报告对应行 | 精度判分 | `local/bench` 数据源 |
|---|---|---|---|
| `openai___gsm8k` | GSM8K（数学） | ✅ bench 自动判分（`postmo.eval`） | ✅ `--dataset gsm8k`（scorer 同构 few-shot prompt） |
| `openai___mrcr` | NIAH（长上下文检索） | ✅ bench 自动判分（`postmo.eval` match_ratio） | ✅ `--dataset mrcr`（needle 桶均衡 + `/tokenize` 预检） |
| `TIGER-Lab___mmlu-pro` | MMLU-Pro | ✅ bench 自动判分（`postmo.eval`） | ✅ `--dataset mmlu-pro`（官方 CoT few-shot prompt） |
| `google___ifeval` | IFEval | ❌ 判分器待接 | ✅ `--dataset ifeval`（jsonl 路径自动） |
| `evalplus___humanevalplus` | HumanEval+ | ❌ 判分器待接 | ✅ `--dataset humanevalplus`（jsonl 路径自动） |
| `gorilla-llm___bfcl_v4` | BFCL v4 | ❌ 判分器待接 | ❌ 请求需 `tools` 字段，服务端按协议拒绝 |

注：`--dataset` 只收 7 个具名数据集（`random` + 上表 6 个），接线集中在
`postmo_bench/datasets.py` 的 `DatasetSpec` 注册表（loader、约定缓存路径、
hf 参数、scorer 可用性）；不支持的具名数据集在 CLI 解析后给出明确错误而非
静默忽略。**具名数据集走各自的标准 prompt 构造**（`random` 才走合成分布）：
`gsm8k` 发送与 eval scorer 完全相同的 few-shot user message（`--num-shots`
可调，默认 5），bench 测多少条就判多少条，accuracy/invalid_rate 与逐样本
label/extracted 写入结果 `postmo.eval`；其余数据集的 scorer-parity 化标为
TODO（mrcr 已接通，见上段）。`ifeval`/`humanevalplus` 走 custom jsonl 原始 prompt（`--dataset-path`
缺省按 `datasets/<dir>` 约定解析）。本仓库下载、验证与文档范围仅限
上表 6 个数据集。

## 参数面约定

三个子命令各自只暴露有效参数；未暴露的 flag 传入即
`unrecognized arguments`，完整面以各子命令 `--help` 为准：

- `llm local`：engine（`--mode --model-dir --model-name --model-size
  --ndevice --devices --prefill-path --decode-path --prefill-mtp-path
  --decode-mtp-path --decode-verify-path --embedding-path --tokenizer-dir
  --num-draft-tokens --verify-length`）+ 数据集 + 采样 + 输出 flag。
  `--mode` 与 `--model-dir` 必填。
- `llm serve`：engine flag + `--host/--port`；只启动 HTTP 服务，
  不产生基准结果。
- `llm bench`：HTTP 客户端——server（`--base-url --endpoint --header
  --model --tokenizer --ready-check-timeout-sec` 等）、dataset、
  traffic（`--request-rate --burstiness --max-concurrency --num-warmups`
  等）、request（`--ignore-eos` + 采样参数 + `--extra-body`）、
  output（`--save-result --save-detailed --result-dir --append-result
  --goodput` 等），以及一体化的 `--start-local-server` + engine flag。

自动生效的语义：

- local 并发强制为 1（batch=1 单 session 引擎，`--max-concurrency`
  不暴露）
- `--dataset random`（定长负载）自动 ignore_eos——请求期间屏蔽引擎
  stop-token 集合并于 finally 恢复
- `--model` 默认 `postmo-<variant>`，`--tokenizer` 默认
  `<model-dir>/hmquant/hf_config`
- 采样参数仅对 dense（standard）variant 生效；mtp/dflash 为引擎内
  argmax，传入采样参数会告警

本地引擎无等价物的上游 flag 一律不暴露：`--use-beam-search`
`--logprobs` `--lora-modules` `--min-p` `--frequency-penalty`
`--profile` `--plot-*` `--self-timed` 等；`_setup_postmo` 对编程路径
保留显式拒绝检查。

## 引擎 variant 与制品命名

| `--mode` | 引擎 variant | 图文件角色 | 适用模型 |
|---|---|---|---|
| `dense` | standard | prefill/decode/embedding | dense + MoE（如 9b、35b-a3b） |
| `mtp` | mtp | prefill(+mtp)/decode_mtp/decode_verify | `*-mtp` 包 |
| `dflash` | dflash | prefill/decode/draft_context/draft_decode/verify | `*-dflash2` 包 |

命名规则：zip 名里的 `-mtp`/`-dflash2`/`_1chip`/`_2chips` 是制品家族
后缀；**包内图文件前缀**决定 `--model-name/--model-size` 的默认值。
例如 `hmm_xh2_qwen3.8-27b-mtp_..._2chips_v1.6.0.zip` 内部图前缀为
`qwen3.8-27b`，默认推断 `--model-name qwen3.8 --model-size 27b`。

单/双芯片由图扩展名决定：`.hmm` = 1 chip，`.hmms` = 2 chips；
`--ndevice` 必须与包内图匹配。`--devices` v1 只接受单个设备 ID。

视觉输入（VLM）：包内 `*_visual_m{gear}.hmm` gear 图（m96–m1536）会被
自动探测，在首个图像请求到达时按需加载——大包全量预载会超出单卡显存。
dense/dflash 引擎侧已真机验证；mtp variant 不支持图片输入，视频未实现。
v1 的 `llm` CLI 与 HTTP 服务均不接受图像字段，VLM 暂无对外入口。

## 制品管理（postmo-download）

`llm` 子命令不做网络 I/O；模型 zip 统一经 **`postmo-download`**（postmo-modelzoo
内置工具，`utils/python/postmo_download`，本环境已安装；否则
`pip install /hmdd/postmo-modelzoo/utils/python/postmo_download`）从 JFrog 拉取。

```bash
# 查询候选（--version 省略=最新；all=全部版本；--format json 可机器读）
postmo-download query --name qwen3.8 --size 27b-dflash2 --version 1.6.0
# 下载+校验+解压；--non-interactive 要求唯一候选，规格请给全
postmo-download pull --name qwen3.8 --size 27b-dflash2 \
    --target xh2 --version 1.6.0 --quant-type w4a8 --prefill-len 256 \
    --context-len 128k --batch 1 --device 1 --core 2 --non-interactive \
    --extract-dir artifacts/qwen3.8-27b-dflash2-1chip
# 校验下载记录（.postmo-download-artifact.json）
postmo-download verify --path artifacts/qwen3.8-27b-dflash2-1chip
```

筛选维度与 HMM 规格一一对应：`--name/--size/--target/--version/--quant-type/
--prefill-len/--context-len/--batch/--device/--core`。zip 缓存默认在
`.postmo-download/`（`--download-dir` 可改）；清理 = `rm -rf artifacts/<dir>`。

已验证的拉取规格（≤35b，xh2-v1.6.0；多芯包待 v1 多卡支持）：

| 用途 | pull 筛选条件 | 备注 |
|---|---|---|
| dense 冒烟 | `--name qwen3.5 --size 0.8b --quant-type w8a16 --context-len 256k` | 1.5G，最小 |
| dense 9b | `--name qwen3.5 --size 9b --quant-type w4a8 --context-len 256k` | |
| MoE | `--name qwen3.6 --size 35b-a3b --quant-type w4a8 --context-len 256k` | |
| MTP 单芯 | `--name qwen3.8 --size 27b-mtp --quant-type w4a8 --context-len 128k --device 1` | |
| DFlash2 单芯 | `--name qwen3.8 --size 27b-dflash2 --quant-type w4a8 --context-len 128k --device 1` | |
| MTP / DFlash2 双芯 | 同上 `--context-len 256k --device 2` | v1 `--devices` 仅单卡 ID，暂不可跑 |

以上条件均补 `--target xh2 --version 1.6.0 --prefill-len 256 --batch 1 --core 2`
即唯一候选。

矩阵批量跑：根目录 `test.sh` 执行 dense/mtp/dflash ×
gsm8k/mmlu-pro/mrcr 共 9 个 cell，每个 cell 走
`llm bench --start-local-server`，含制品 pull（已存在则复用）、
`hm_smi` 显存预检、失败重试一次与汇总：

```bash
export HOUMO_EXAMPLES_PATH=<数据根>   # 数据集位于 $HOUMO_EXAMPLES_PATH/data/datasets
./test.sh
```

可用环境变量：`DEVICE_ID` `MODES` `DATASETS` `GSM8K_SAMPLES`
`MMLU_PRO_SAMPLES` `MRCR_SAMPLES` `MRCR_NEEDLES` `NUM_SHOTS` `SKIP_PULL`
`KEEP_PKG_CACHE` `DRY_RUN`；缺失的数据集记 SKIP 不中断，结果汇总写
`results/test-summary.txt`。

模型文件永不入库（.gitignore）；新基准结果保存在 `results/` 的 YAML。

## 输出指标说明

结果 YAML 顶层键与 `vllm bench serve` 完全一致：`date`/`backend`/
`model_id`/`num_prompts`/`request_rate`/`duration`/`completed`/`failed`/
`total_input_tokens`/`total_output_tokens`/`request_throughput`/
`output_throughput`/`total_token_throughput`/
`mean|median|std|pXX_{ttft,tpot,itl,e2el}_ms`/`input_lens`/`output_lens`/
`ttfts`/`itls`/`generated_texts`/`errors` 等。扩展只进 `postmo`
子对象（HTTP 后端不产出 `postmo` 键）：

| 键 | 内容 |
|---|---|
| `postmo.prompt_lens` | 逐请求引擎实际 prefill token 数（chat template 分歧记录） |
| `postmo.stage_times_ms` | 逐请求引擎内部 scope 耗时（`llm.prefill/decode/ttft` 等），server `/metrics` 的本地等价物 |
| `postmo.dataset` / `postmo.eval` | 具名数据集配置与判分结果 |
| `spec_decode_*` | MTP/DFlash acceptance 指标（`num_drafts`/`draft_tokens`/`accepted_tokens`/`acceptance_rate`/`acceptance_length`/`per_position_acceptance_rates`，取 PerfTracker before/after 差分；per-position 恒为空） |

`--save-detailed` 保留逐请求数组；不开启时按上游剔除长字段。

stdout 汇总表由 vendored `vllm bench serve` 代码打印
（`postmo_bench/vendor/vllm/serve.py`），字段与上游完全一致：

| 指标 | 含义 |
|---|---|
| Successful / Failed requests | 成功与失败请求数 |
| Benchmark duration | 压测起止的墙钟时长（含排队与并发） |
| Total input / generated tokens | 全部请求的 prompt / completion token 总量；HTTP 路径取自响应 usage，为引擎实际 prefill 数 |
| Request throughput | `completed / duration`，每秒完成请求数 |
| Output token throughput | `generated / duration`，平均生成吞吐 |
| Peak output token throughput | 观测窗口内的瞬时最高生成吞吐 |
| Peak concurrent requests | 客户端同时处于请求态的最大并发数；HTTP 并发接入 ≠ 引擎并行推理，服务端仍是 batch=1 串行 |
| Total token throughput | `(input + generated) / duration`，含 prefill，非纯 decode 速度 |
| TTFT | 发请求到收首个 token；对串行服务端，排队等待全部计入 TTFT |
| TPOT | 相邻输出 token 平均间隔（排除首 token）；单请求时最接近 decode 速度 |
| ITL | 相邻 token 到达间隔的分布；spec 解码下为突发分布 |
| E2EL | 端到端时延 = 排队 + prefill + decode |

串行服务端下的读法（以 10 并发 random 压测为例）：

- `Peak concurrent requests = 10` 表示客户端同时发出了 10 个请求，
  但引擎逐条串行执行，后到的请求一直排队。
- `Mean TTFT ≈ 200s`、`P99 TTFT ≈ 394s` 主要是队列等待，不代表
  prefill 耗时；排队越长 TTFT 越靠后。
- `TPOT mean/median/P99 ≈ 165ms`（≈ 6 tok/s）波动很小，这才是最接近
  本次 NPU decode 速度的客户端观测值；`ITL` median ≈ TPOT，
  P99 偏高多为队列唤醒或突发。
- 若要测纯 decode 速度：用 `llm local` 单请求跑，或 HTTP 路径下
  串行逐发请求，再看 `postmo.stage_times_ms` 与 TPOT。
- MTP / DFlash2 是成块吐 token，`ITL` median 常接近 0、P99 高；
  这种模式下应看 `Speculative Decoding` acceptance 与
  输出 token 数 / decode 时长，而不是逐 token 间隔。

## v1 真机验证记录（LQ50 DUO-48GB，2×24GB）

| 模型包 | variant | ndevice | 结果 |
|---|---|---|---|
| qwen3.5-0.8b w8a16 1chip | standard | 1 | 通过；TTFT ~800ms |
| qwen3.5-9b w4a8 1chip | standard | 1 | 通过；custom+gsm8k 均跑通 |
| qwen3.6-35b-a3b w4a8 1chip | standard (MoE) | 1 | 通过；TPOT ~38.6ms |
| qwen3.8-27b-mtp w4a8 128k 1chip | mtp | 1 | 通过；acceptance ~51.8% |
| qwen3.8-27b-mtp w4a8 256k 2chips | mtp | 2 | 通过；acceptance ~57.7%，TPOT 优于 1chip |
| qwen3.8-27b-dflash2 w4a8 128k 1chip | dflash | 1 | 通过；gsm8k acceptance ~68.7% |
| qwen3.8-27b-dflash2 w4a8 256k 2chips | dflash | 2 | 通过；acceptance ~27.5% |

新结果 YAML 存于 `results/`，包含 vllm 全量指标键与 `postmo` 扩展对象。
`python -m postmo_bench report results/<file>.yaml --postmo` 可重现指标表；
`--html <path>` 生成自包含 HTML 报告（多个结果文件可并列传入聚合）；
历史 JSON 文件仍可供 `report` 读取，但新运行不会生成结果 JSON。

2026-10-24 全量矩阵复测（矩阵脚本，random 1024/128 × 10 +
gsm8k ≤10，--save-detailed）：6/6 PASS（`results/matrix-summary.txt`）。
random 集 TPOT：9b 56.4ms / 35b-a3b 40.3ms / mtp-1chip 82.3ms /
mtp-2chips 51.5ms / dflash2-1chip 101.5ms / dflash2-2chips 78.6ms；
spec acceptance：mtp ~50-51%，dflash2 ~22-27%（gsm8k 集 mtp-2chips 达
77.5%、acc_length 4.10）。`postmo.stage_times_ms` 在各 variant 均产出
真实引擎 scope 分解（dense: llm.prefill/decode/ttft/e2e；mtp/dflash:
llm_{mtp,dflash}.* 含 backend 子 scope）。

## 验证命令

```bash
PYTHONDONTWRITEBYTECODE=1 python -m compileall postmo_bench
python -m postmo_bench llm local --help   # 不得加载 torch/tcim_lite/NPU
python -m postmo_bench llm serve --help
python -m postmo_bench llm bench --help
./test.sh                                  # 真机矩阵（需 NPU + 数据集）
```
