# Reranker Perf

独立子命令 `postmo_perf reranker`，测量 Qwen3-Reranker 和 Qwen3-VL-Reranker 的模拟 Prefill 请求性能。不会执行 Decode。其他 perf 实现保持不变。

## 构建

在仓库根目录加载环境后执行（Linux，XH2）：

```bash
source env.sh
bash tools/postmo_perf/build_linux.sh
```

输出为 `tools/bin/postmo_perf`。子目录通过顶层 CMake 加入统一可执行文件，没有独立子进程。

## 使用

将模型的 FP16 embedding 表转换为原始二进制（已有 `.bin` 时跳过）：

```bash
python tools/postmo_perf/convert_embed.py --path models/reranker/qwen3-vl-reranker/output/xh2-orgin/hmquant/quant_embedding.pt
```

Qwen3-VL-Reranker，仅 Prefill：

```bash
tools/bin/postmo_perf reranker \
  --model_name qwen3-vl-reranker-2b \
  --prefill models/reranker/qwen3-vl-reranker/output/xh2-orgin/qwen3-vl-reranker-2b_prefill.hmm \
  --embedding models/reranker/qwen3-vl-reranker/output/xh2-orgin/hmquant/quant_embedding.bin \
  --input 1,255,256,257,513,1024 \
  --devices 0 --loop 3 --dump_file reranker_result.yaml
```

带视觉图时，在上述命令中添加：

```bash
--visual models/reranker/qwen3-vl-reranker/output/xh2-orgin/qwen3-vl-reranker-2b_visual_m1536.hmm
```

Qwen3-Reranker：

```bash
tools/bin/postmo_perf reranker \
  --model_name qwen3-reranker-8b \
  --prefill models/reranker/qwen3-reranker/output/xh2/qwen3-reranker-8b_prefill.hmm \
  --embedding models/reranker/qwen3-reranker/output/xh2/hmquant/quant_embedding.bin \
  --input 255,256,257,513 --devices 0 --loop 3
```

也可修改 `configs/template.yaml` 的路径后使用 `--config`。`--help` 列出其余选项。

## 输入和计时口径

- 支持单设备、batch=1、静态 `.hmm`，Prefill embedding 输入为 FP16 `[1,chunk,hidden]`；KV cache 容量由图读取。embedding 要求原始 FP16 表且小于 4 GiB。
- 任意正整数有效输入长度，无需 chunk 对齐；padding 后的总长度不得超过 KV 容量。`--input` 逗号分隔多个长度，各长度独立预热和正式测试。
- token 使用固定 seed 42，每轮相同。Host 查表，末块补零，三轴 position 递增，DeepStack 输入置零。每请求清空 cache；长度输入分别为之前已处理数和当前有效数。
- 输出选取 `score_logits`，其次 `logits`，否则首输出，要求 FP16/FP32 `[1,1,C]`。只在末块取回分数输出，不做 sigmoid、tokenizer 或真实相关性评估。
- 可选 Vision 使用固定合成像素、零 position/rotary、等权插值和零 additive mask，完整运行指定档位一次并取回输出；不将输出融合进 Prefill。它用于分阶段压力测试，不代表真实图文端到端推理。
- 正式计时包含查表、输入准备/复制、SetInput、Run+Sync、末块 GetOutput。加载和 token 生成不计入；warmup 不计入平均值。
- 分别输出 reset、Prefill、Vision、execution/request 延迟和 requests/s，Prefill 吞吐按有效 token 数计算。YAML 的 `e2e_latency` 为 execution 秒数（不含 reset）。无 Decode TPS/TPOT。
- 共用监控和 YAML 写出接口，日志写入公共 `logs/perf_dumper_*`，没有新增公共 perf API。

## CI

参考 `qwen3.5_tool_test`，专用 `qwen3_vl_reranker_tool_test` 配置通过统一 models_tests 框架运行模型 `test.sh --tool-ci`。普通 `bash test.sh -s demo` 不执行 perf。`postmo_perf` 目录变更触发该工具测试；模型 test.sh 和工具 JSON 变更也触发对应检查。

工具 CI 测试 1/255/256/257/513 token 的纯 Prefill 和 257 token 的 visual_m96，各预热一次、正式运行两轮。缺少工具或执行失败会使 CI 失败；未设置性能回退阈值。设备遵循工具的 HOUMO_VISIBLE_DEVICES/default 规则。

```bash
pytest -s -v tests/models_tests -m qwen3_vl_reranker_tool_test
# 已有本地模型时手动验证同一分支：
# 在模型目录执行
bash test.sh -s demo --skip_download --tool-ci
```
