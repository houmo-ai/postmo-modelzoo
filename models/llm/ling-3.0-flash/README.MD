# Ling 3.0 Flash统一接口示例

本目录通过HMATC统一入口完成Ling 3.0 Flash的模型下载、量化导出、编译和
HMM/HMMS推理。xh2modelzoo注册ID为`ling-3.0-flash`；iModelzoo发版身份为
`ling-3.0-flash / 124b-a5.1b`，二者由各自系统独立维护。

当前示例仅支持XH2，正式配置为4芯、每芯2核、batch 1、prefill 256 token和
256K上下文。注册workflow使用AutoRound固定混合精度：attention、dense MLP和
shared expert使用W8A8，routed expert使用W4A8。该精度不是HMATC用户可覆盖项。

## 文件说明

- `configs/ling-3.0-flash.yml`：HMATC量化和编译配置。
- `model_specs.yml`：ModelScope下载与发版身份配置，HMATC不读取。
- `get_model.py`：下载或复用原始模型，也可下载已发布HMM包。
- `demo.py`：使用`tcim_lite`运行HMM/HMMS编译产物。
- `test.sh`：使用模型子虚拟环境串联各阶段。

## 模型准备

原始模型只从ModelScope下载。若`models/Ling-3.0-flash`中已经包含完整权重索引、
全部权重分片、Tokenizer和自定义Transformers源码，下载阶段会直接复用：

```bash
export HOUMO_TARGET=xh2
python get_model.py --type raw \
  --config configs/ling-3.0-flash.yml
```

如需忽略本地完整性检查并重新下载，可增加`--force-download`。

## 量化与编译

`test.sh`通过`models/test_common.sh`创建子虚拟环境，并在该子环境内以
`python -m hmatc`运行统一接口，避免调用父环境shebang绑定的`hmatc`命令。

```bash
./test.sh -s quant -c configs/ling-3.0-flash.yml
./test.sh -s build -c configs/ling-3.0-flash.yml
```

也可以一次执行两个阶段：

```bash
./test.sh -s quant,build -c configs/ling-3.0-flash.yml
```

已有完整原始模型时可通过`--skip_download`跳过下载入口：

```bash
./test.sh -s quant --skip_download \
  -c configs/ling-3.0-flash.yml
```

正式产物位于：

```text
output/xh2/
├── hmquant/
│   ├── prefill/                         # prefill HMONNX及external data
│   ├── decode/                          # decode HMONNX及external data
│   ├── hf_config/                       # Tokenizer和模型运行配置
│   └── quant_embedding.pt               # 外置Embedding
├── ling-3.0-flash_prefill.hmms          # 4芯prefill编译产物
└── ling-3.0-flash_decode.hmms           # 4芯decode编译产物
```

`quantized_model/`是量化中间checkpoint；`hmquant/`是编译输入。`tcim/`等目录属于
编译工作区，不是正式发布产物。

## 推理

`demo.py`默认通过`tcim_lite`加载4芯HMMS，并从`hmquant/hf_config`和
`hmquant/quant_embedding.pt`加载运行资产：

默认从 `configs/ling-3.0-flash.yml` 的 `save_dir` 和 `target` 定位产物；
也可通过 `-c/--config` 指定配置，或通过 `--model` 直接指定产物目录，两者互斥。
相对 `save_dir` 以运行命令时的当前目录为基准；`HMATC_SAVE_DIR` 可覆盖它。

```bash
./test.sh -s demo --skip_download \
  --model output/xh2 \
  -d 0,1,2,3
```

也可直接运行：

```bash
python demo.py --model output/xh2 -d 0,1,2,3 \
  --question "请简要介绍一下你自己。"
```

`--device/-d`接收显式设备ID，支持`0`、`0,1`或`0,1,2,3`，最多4芯；设备数为1
时选择`.hmm`，设备数大于1时选择`.hmms`。当前正式配置只生成4芯HMMS。

demo生成时流式打印回答，并在结束后输出性能统计。为正确解码中文和多字节字符，
文本可能按可解码的片段输出，而不是每个token都立即显示。
demo默认使用确定性的greedy decoding。增加`--do-sample`可启用采样；采样默认使用
固定随机种子、`temperature=0.6`、`top_k=20`和`top_p=0.95`。
推理结束后会打印统一的`Performance Summary`，其中包含初始化、prefill和decode
各阶段耗时及速度，以及TTFT、TPOT和E2E TPS。TTFT统计到首个token生成，不包含
流式解码缓冲等待字符显示的时间。增加`--enable-thinking`可启用模型
chat template的thinking模式。

### 真机测试记录

2026-10-29在XH2四芯设备（`0,1,2,3`）上使用4芯HMMS、batch 1、
prefill 256和256K上下文测试`demo.py`，生成上限为1024 token。测试使用默认问题和greedy decoding；该记录来自启用流式打印前的
版本，不能直接视为当前流式输出的性能数据。

```shell
Performance Summary: llm

Timing
Scope          Count  Total(ms)    Avg(ms)    Min(ms)    Max(ms)           Speed
-------------  -----  ---------  ---------  ---------  ---------  --------------
init               1  92657.537  92657.537  92657.537  92657.537               -
prefill            1   6739.470   6739.470   6739.470   6739.470   4.60 tokens/s
  set_input        1      7.007      7.007      7.007      7.007               -
  infer            1   1427.195   1427.195   1427.195   1427.195  21.72 tokens/s
  get_output       1      0.095      0.095      0.095      0.095               -
  postprocess      2     42.178     21.089     13.061     29.117               -
  preprocess       1   5262.919   5262.919   5262.919   5262.919               -
decode             1  47360.641  47360.641  47360.641  47360.641  15.35 tokens/s
  set_input      727    154.592      0.213      0.184      0.407               -
  infer          727  30363.220     41.765     40.361     46.611  23.94 tokens/s
  get_output     727     63.266      0.087      0.072      0.174               -
  postprocess    727  16722.333     23.002     21.942     33.142               -
  preprocess     727     31.939      0.044      0.029      0.088               -

Overall Performance Metrics
Input Tokens: 31
Output Tokens: 727
TTFT (Time To First Token): 6739.48 ms
E2E Latency (End-to-End): 54100.17 ms
E2E TPS (Throughput): 13.44 tokens/s
TPOT (Time Per Output Token): 65.15 ms/token
```

## 限制

- 量化和编译需要对应GPU/XH2硬件及基础镜像中预装的工具链。
- 运行设备数量必须和编译产物拓扑一致；4芯HMMS需传入4个设备ID。
