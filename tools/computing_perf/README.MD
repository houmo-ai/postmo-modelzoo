# Computing Perf

本工具用于测试后摩芯片进行模型推理的实际算力。由于模型推理很难发挥芯片的全部理论算力，因此测试数据将低于芯片的理论算力。

[TOC]

## 1.测试说明

本测试支持`Linux x86_64`平台：
- `Linux x86_64`平台：本测试将生成一个单层 12x12 卷积的`onnx`模型，编译该模型并在芯片上推理，统计模型运行时间，最终计算得到芯片运行该模型的算力。测试方案采用单层大 kernel 卷积、`batch=2`、`ncore=2`、`cpp-v2` 后端，比多层小 kernel 同权重方案更贴近实际算力场景。

> 注意:
> - 测试程序中会自动识别Linux平台类型，无需手动指定。
> - **`INT8`算力测试需要使用`V2`芯片**

## 2.测试方法

进入`tools/computing_perf`目录，执行：

```bash
# bFP16
python3 computing_perf.py
# INT8
python3 computing_perf.py --compute-mode int8
```

如需测试不包含 load/store 开销的时间，可以添加 `--no-load-store` 参数。该参数在模型编译时仅生成使用了 te 部件的算子，用于构建不包含 load/store 的测试模型；脚本会在输出文件名和临时目录中追加 `no_load_store` 后缀。

```bash
# bFP16，不包含 load/store 开销
python3 computing_perf.py --no-load-store
# INT8，不包含 load/store 开销
python3 computing_perf.py --compute-mode int8 --no-load-store
```

## 3. XH2 测试结果

> 以下为单层 12x12 conv 方案（`ncore=2`、`cpp-v2`、`--sharding-prefer-constant=-1`）在本机的实测数据。

模型参数（bFP16 / INT8 共用同一形状）：

```
Number of Conv2d Layers   |               1
Batch Size                |               2
Input Channels            |             256
Output Channels           |             256
Input Feature Size        |      [4107, 27]
Output Feature Size       |       [4096, 16]
Kernel Shape              |         [12, 12]
Computing amount          |      2.4739 TFLOPs/sample
```

- `bFP16`（`1.3G` M50，`ncore=2`，2 线程吞吐）：约 84.4 TFLOPS，单次约 29ms。
- `INT8`（弹性算力 / sparse feature，`1.3G` M50，`ncore=2`，2 线程吞吐）：约 98.3 TOPS，单次约 25ms。

> `--no-load-store` 路径在新方案下的实测数据待补充。