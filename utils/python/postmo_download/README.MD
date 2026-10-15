# postmo-download 用户指南

`postmo-download` 是 houmo-examples 的统一模型资源工具，用于查询和下载 HMM、下载
ModelScope 原始模型及辅助文件、校验下载结果，以及打包和发布 HMM。

## 1. 命令总览

| 命令 | 用途 | 常用示例 |
| --- | --- | --- |
| `query` | 查询远端 HMM 候选 | `postmo-download query --name qwen3.5` |
| `pull` | 下载 HMM、ModelScope 模型或指定文件 | `postmo-download pull --name qwen3.5` |
| `verify` | 根据 receipt 校验本地模型 | `postmo-download verify --path ./output/xh2` |
| `publish` | 打包并发布 HMM 到 JFrog | `postmo-download publish --hmm-dir ./output/xh2` |

最常用的工作流：

```bash
# 查询 HMM
postmo-download query --name qwen3.5 --size 27b

# 交互选择并下载 HMM
postmo-download pull --name qwen3.5 --size 27b

# 从 ModelScope 下载原始模型
postmo-download pull --source modelscope \
  --repo-id Qwen/Qwen3.5-27B \
  --download-dir /data/models/Qwen3.5-27B

# 打包并发布 HMM
postmo-download publish --hmm-dir ./output/xh2
```

查看完整参数：

```bash
postmo-download --help
postmo-download query --help
postmo-download pull --help
postmo-download verify --help
postmo-download publish --help
```

## 2. 安装

在工具目录执行：

```bash
cd /path/to/houmo-examples/utils/python/postmo_download

# 普通安装
python3 -m pip install .

# 开发时使用可编辑安装
python3 -m pip install -e .
```

需要 ModelScope 功能时安装可选依赖：

```bash
python3 -m pip install '.[modelscope]'
```

安装后不依赖 houmo-examples 的 `env.sh`、`tools/bin` 或 `PYTHONPATH`：

```bash
hash -r
command -v postmo-download
postmo-download --help
```

也可以通过 Python 模块启动：

```bash
python3 -m postmo_download --help
```

## 3. 查询 HMM：`query`

### 3.1 基本查询

只按模型名称查询：

```bash
postmo-download query --name qwen3.5
```

增加模型规格：

```bash
postmo-download query --name qwen3.5 --size 27b
```

使用完整编译属性筛选：

```bash
postmo-download query \
  --name qwen3.5 \
  --size 27b \
  --target xh2 \
  --version 1.6.0 \
  --quant-type w8a16 \
  --prefill-len 256 \
  --context-len 256k \
  --batch 1 \
  --device 2 \
  --core 2
```

输出 JSON：

```bash
postmo-download query --name qwen3.5 --format json
```

查询表格中的 `ID` 是当前查询结果的数字索引。远端资源或查询条件变化后，ID 可能重新
分配，不应将它作为长期稳定的模型标识。

### 3.2 版本选择

版本选择优先级：

```text
--version > HOUMO_VERSION > 自动选择最新版本
```

查看所有版本：

```bash
postmo-download query --name qwen3.5 --version all
```

### 3.3 选择 JFrog 或 OSS

默认使用 `--source auto`：优先探测内网 JFrog，无法访问时使用 OSS。命令会打印实际
使用的仓库，例如：

```text
Repository source: jfrog (http://artifactory.houmo.ai/artifactory/Dadao)
```

显式选择：

```bash
postmo-download query --source jfrog --name qwen3.5
postmo-download query --source oss --name qwen3.5
```

覆盖仓库地址：

```bash
postmo-download query \
  --modelzoo-url http://artifactory.example/artifactory/Dadao \
  --name qwen3.5
```

自定义仓库地址不会被 `--source jfrog/oss` 覆盖。`--source` 用于声明自定义地址的仓库
类型；如果 URL 可明确识别为另一种类型，工具会直接报错。地址优先级为：

```text
--modelzoo-url > POSTMO_MODEL_REPOSITORY_URL >
POSTMO_MODEL_REGISTRY_URL > 按 --source 选择或自动探测
```

`HOUMO_MODELZOO_URL` 不是显式仓库覆盖项，只作为 JFrog 候选地址：`--source
jfrog` 使用该地址，`--source auto` 探测该地址并在不可达时回退 OSS，`--source
oss` 则忽略该变量并直接使用 OSS。

## 4. 下载：`pull`

`pull` 支持三类资源：HMM、ModelScope 原始模型和 JFrog/OSS 指定文件。

### 4.1 交互式下载 HMM

`pull` 默认进入交互模式。即使只有一个候选，也会显示列表并要求选择 ID：

```bash
postmo-download pull --name qwen3.5 --size 27b
```

### 4.2 query 后按 ID 下载

`pull --id` 必须使用和 `query` 完全相同的查询条件：

```bash
postmo-download query \
  --name qwen3.5 --size 27b --target xh2 --version 1.6.0

postmo-download pull \
  --name qwen3.5 --size 27b --target xh2 --version 1.6.0 \
  --id 0
```

工具不支持 `last-query`，也不支持只传数字 ID 来引用任意历史查询。

### 4.3 非交互下载 HMM

CI 和 `test.sh` 应保留完整筛选条件：

```bash
postmo-download pull \
  --name qwen3.5 \
  --size 27b \
  --target xh2 \
  --version 1.6.0 \
  --quant-type w8a16 \
  --prefill-len 256 \
  --context-len 256k \
  --batch 1 \
  --device 2 \
  --core 2 \
  --non-interactive
```

非交互模式只下载唯一候选；存在多个候选时会报错，不会静默选择第一项。

### 4.4 使用模型示例配置

通过 `--model-dir` 读取模型目录中的已有规格：

```bash
postmo-download pull \
  --model-dir /path/to/houmo-examples/models/vlm/gemma4
```

配置文件自动发现顺序：

1. `config.yaml`
2. `config.yml`
3. `model_specs.yaml`
4. `model_specs.yml`

长度字段同时兼容 `prefill_length/context_length` 和
`prefill_len/context_len`。`modelscope_repo` 中配置的相对 `local_dir` 以配置文件所在
目录为基准解析；没有配置 `local_dir` 时，才使用 ModelScope 仓库名的最后一段作为目录。

`quant_type` 可以是字符串，也可以是复合字典或单键字典列表。复合配置优先使用 `llm`
量化类型；没有 `llm` 时使用归一化后唯一出现次数最多的量化类型。若最高次数并列，工具
会停止并提示通过 `--quant-type` 显式指定。

执行 `publish` 时，如果配置声明了多个模型规格，工具会根据 HMM 文件名校验目录内容。
无法唯一确定规格时必须同时指定 `--name` 和 `--size`；目录中检测到多个规格或与显式
规格冲突时会拒绝打包，避免使用默认规格生成错误的压缩包名称。

也可以显式选择模型和规格：

```bash
postmo-download pull \
  --model-dir /path/to/houmo-examples/models/vlm/gemma4 \
  --config model_specs.yml \
  --name gemma4 \
  --size e4b
```

### 4.5 下载目录和解压目录

HMM 默认路径：

```text
下载目录：<当前工作目录或 --model-dir>/.postmo-download
解压目录：<当前工作目录或 --model-dir>/output/<target>
```

显式指定：

```bash
postmo-download pull \
  --name qwen3.5 --size 27b \
  --download-dir /data/model-packages \
  --extract-dir /data/models/qwen3.5
```

开始传输前会打印下载和解压的绝对路径。

### 4.6 从 ModelScope 下载原始模型

ModelScope 下载只需要仓库 ID，不与 HMM 的模型名称和规格绑定：

```bash
postmo-download pull \
  --source modelscope \
  --repo-id Qwen/Qwen3.5-27B \
  --download-dir /data/models/Qwen3.5-27B
```

指定 revision 和排除规则：

```bash
postmo-download pull \
  --source modelscope \
  --repo-id Qwen/Qwen3.5-27B \
  --revision master \
  --ignore-patterns '*.bin' \
  --ignore-patterns '*.msgpack' \
  --download-dir /data/models/Qwen3.5-27B
```

`--ignore-patterns` 可以重复指定。

### 4.7 下载指定文件或辅助资源

使用 JFrog/OSS 相对路径或完整 URL：

```bash
postmo-download pull \
  --source jfrog \
  --path datasets/wikitext/wikitext-2-raw-v1.zip \
  --download-dir /data/packages \
  --extract-dir /data/datasets/wikitext
```

## 5. 校验：`verify`

下载或解压完成后，结果目录中会生成：

```text
.postmo-download-artifact.json
```

校验 receipt 记录的文件大小和 SHA-256：

```bash
postmo-download verify --path /data/models/qwen3.5
```

也可以直接指定 receipt：

```bash
postmo-download verify \
  --path /data/models/qwen3.5/.postmo-download-artifact.json
```

## 6. 打包和发布：`publish`

### 6.1 默认：打包并上传

设置 JFrog 凭据：

```bash
export JFROG_USER='<username>'
export JFROG_PASSWORD='<password>'
```

执行打包和上传：

```bash
postmo-download publish --hmm-dir ./output/xh2
```

工具从 `hmm-dir` 向父目录查找模型配置，生成规范 ZIP 名称，并上传到：

```text
<repository>/<target>-v<version>/<model_name>/<archive_name>
```

默认发布根地址：

```text
http://artifactory.houmo.ai/artifactory/Dadao/models
```

如需跳过标准的 `<target>-v<version>/<model目录>` 路径拼接，使用
`--upload-url` 指定 JFrog 目标目录。工具只在该目录后追加自动生成的 ZIP 文件名：

```bash
postmo-download publish \
  --hmm-dir ./output/xh2 \
  --upload-url \
  http://10.10.1.53:8082/artifactory/toolchain/support/models
```

上例最终上传到：

```text
http://10.10.1.53:8082/artifactory/toolchain/support/models/<自动生成的HMM压缩包名>.zip
```

`--upload-url` 也可以包含完整的 ZIP 文件名；此时地址将原样使用。它不会追加
target、version 或模型目录，并且不能与 `--repository-url` 同时使用。

同时显式提供 `--hmm-dir`、`--archive-name` 和 `--upload-url` 时，工具进入自定义
打包上传模式，不读取模型配置，也不要求 name、size、target、version、device 或 core：

```bash
postmo-download publish \
  --hmm-dir /data/quant_models/hmquant-output \
  --archive-name hmquant-output.zip \
  --upload-url http://10.10.1.53:8082/artifactory/toolchain/release/models_outdated/qwen3.5
```

### 6.2 仅打包

```bash
postmo-download publish --hmm-dir ./output/xh2 --pack-only
```

打包规则：

- ZIP 默认生成在 `hmm-dir` 的父目录。
- 递归包含所有普通文件、子目录和空目录。
- ZIP 内路径相对于 `hmm-dir`，不包含最外层目录。
- 使用 Deflate 快速压缩级别（`compresslevel=1`），优先缩短大模型打包时间。
- 自动忽略 `.postmo-download-artifact.json`。
- 拒绝打包符号链接。
- 打包开始前打印文件数和目录数。

### 6.3 仅上传已有 ZIP

打包成功但上传失败时，使用相同参数加 `--upload-only`：

```bash
postmo-download publish --hmm-dir ./output/xh2 --upload-only
```

如果打包时指定了其他位置或名称，重新上传时也要保留：

```bash
postmo-download publish \
  --hmm-dir ./output/xh2 \
  --output-dir /data/packages \
  --archive-name hmm_xh2_gemma4-e4b_w4a8_320_128k_b1_1chip_2cores_v1.6.0.zip \
  --upload-only
```

上传阶段会显示：远端查询、必要的内容比较、上传进度和上传后校验。新文件或直接覆盖
时，SHA-256 与 MD5 会在上传数据流中同步计算，避免上传前额外完整读取一次 ZIP；仅当
远端已有同尺寸文件、需要判断能否跳过上传时，才会先读取本地 ZIP 比较校验和。

也可以用 `--archive-path` 直接上传任意已有 ZIP，不需要提供 `--hmm-dir`、模型配置
或命名参数。此模式自动按 upload-only 执行，并要求指定 `--upload-url`：

```bash
postmo-download publish \
  --archive-path /data/packages/my_model.zip \
  --upload-url http://10.10.1.53:8082/artifactory/toolchain/support/models
```

目标 URL 为目录时，工具会追加本地文件名 `my_model.zip`；目标 URL 已包含 `.zip`
文件名时，则按完整地址上传。

`--archive-path` 不能与 `--archive-name` 同时使用。需要修改远端文件名时，请直接在
完整的 `--upload-url` 中指定，例如：

```bash
postmo-download publish \
  --archive-path /data/packages/my_model.zip \
  --upload-url http://10.10.1.53:8082/artifactory/toolchain/support/models/remote_name.zip
```

### 6.4 显式指定 HMM 命名参数

无法从目录或配置判断模型时，可以完整指定：

```bash
postmo-download publish \
  --hmm-dir ./output/xh2 \
  --model-name gemma4 \
  --model-size e4b \
  --target xh2 \
  --version 1.6.0 \
  --quant-type w4a8 \
  --prefill-len 320 \
  --context-len 128k \
  --batch 1 \
  --device 1 \
  --core 2
```

`--name/--model-name` 和 `--size/--model-size` 是同义参数。命令行参数优先于配置。

经典 HMM ZIP 命名规则：

```text
hmm_{target}_{model_name}-{model_size}
[_quant_type][_prefill_len][_context_len][_b{batch}]
_{device}chip(s)_{core}core(s)[_{hmm_suffix}]_v{version}.zip
```

例如：

```text
hmm_xh2_gemma4-e4b_w4a8_320_128k_b1_1chip_2cores_v1.6.0.zip
```

长度字段遵循固定顺序：没有长度表示 Prefill/Context 均不存在；只有一个长度时表示
Context；两个长度时依次表示 Prefill 和 Context。Context 可以使用纯数字或 `k/m`
形式，例如 `512`、`0.5k` 和 `2k`。

本地模型示例文件夹名、逻辑 `model_name/model_size` 和远端模型目录互相独立。若模型
配置已有 `hmm_path`，查询和发布都会使用该路径声明的远端目录；没有 `hmm_path` 时才
回退兼容 `{model_name}`、`{model_name}-{model_size}` 和
`{model_name}_{model_size}`。

### 6.5 远端文件已存在

- 大小和校验和相同：跳过上传。
- 同名但内容不同：默认拒绝覆盖。
- 确认需要替换时：增加 `--overwrite`。

```bash
postmo-download publish --hmm-dir ./output/xh2 --overwrite
```

## 7. 常用筛选参数

| 参数 | 含义 |
| --- | --- |
| `--name` | 模型名称 |
| `--size` | 模型规格 |
| `--target` | 目标平台，例如 `xh2` |
| `--version` | HMM 版本；`all` 表示全部版本 |
| `--quant-type` | 量化类型 |
| `--prefill-len` | Prefill 长度 |
| `--context-len` | Context 长度，例如 `256k` |
| `--batch` | Batch 数量 |
| `--device` | 芯片数量 |
| `--core` | 核数量 |
| `--model-dir` | 模型示例目录 |
| `--config` | 显式配置文件 |

配置文件推导出的 `quant_type` 会兼容文件名中没有量化段的历史产物；用户显式传入
`--quant-type` 时执行严格匹配。`w8a8h1_sefp` 等编译量化名称会按 HMM 命名规则归一化
为 `w8a8`。

## 8. 环境变量

普通查询和下载不要求预先配置环境变量。工具可以自动选择 JFrog/OSS，模型属性也可以
通过命令行传入。

### 8.1 发布 HMM 时必须配置

仅执行 `publish` 上传时需要以下凭据；`query`、`pull`、`verify` 和 `--pack-only`
不需要它们。

| 环境变量 | 用途 |
| --- | --- |
| `JFROG_USER` | JFrog 发布用户名 |
| `JFROG_PASSWORD` | JFrog 发布密码 |

### 8.2 常用环境变量

| 环境变量 | 用途 | 未配置时 |
| --- | --- | --- |
| `HOUMO_TARGET` | 默认目标平台，例如 `xh2` | 通过 `--target` 指定，部分场景可从目录推断 |
| `HOUMO_VERSION` | 默认 HMM 版本，例如 `1.6.0` | 查询自动选择最新版本，发布可通过 `--version` 指定 |
| `HOUMO_MODELZOO_URL` | 自动探测或 `--source jfrog` 使用的内网 JFrog 候选地址 | 使用内置 JFrog 地址；自动模式不可达时回退 OSS |

### 8.3 高级可选环境变量

以下变量通常不需要配置，只用于自定义仓库、鉴权、配置文件或缓存位置：

| 环境变量 | 用途 |
| --- | --- |
| `MODEL_CONFIG` | 显式模型配置文件；也可使用 `--config` |
| `POSTMO_JFROG_RELEASE_URL` | 覆盖 JFrog 发布根地址 |
| `POSTMO_MODEL_REPOSITORY_URL` | 覆盖查询仓库地址 |
| `POSTMO_MODEL_REGISTRY_URL` | 配置自定义 registry 地址 |
| `POSTMO_REGISTRY_TOKEN` | 自定义 registry 的 Bearer Token |
| `POSTMO_CACHE_DIR` | 覆盖查询状态和 ID 映射缓存目录 |

## 9. 常见问题

### 9.1 查询或下载速度很慢

查看输出中的 `Repository source`。内网环境可以强制使用 JFrog：

```bash
postmo-download pull --source jfrog --name <model-name>
```

### 9.2 非交互模式存在多个候选

增加 `size/target/version/quant-type/context-len/prefill-len/batch/device/core` 等
筛选条件，直到结果唯一。CI 不应依赖临时数字 ID。

### 9.3 发布时无法生成文件名

使用 `--model-name`、`--model-size`、`--target`、`--version`、`--device` 和
`--core` 补充必需字段，其余编译属性按实际模型填写。

### 9.4 上传提示缺少认证信息

```bash
export JFROG_USER='<username>'
export JFROG_PASSWORD='<password>'
```

凭据不会写入 ZIP、receipt 或命令输出。

### 9.5 安装成功但命令仍指向旧路径

Bash 可能缓存了旧命令路径：

```bash
hash -r
type -a postmo-download
postmo-download --help
```

仍找不到时，确认 pip 和当前 Shell 使用同一个 Python 环境：

```bash
python3 -m pip show postmo-download
python3 -c 'import sys; print(sys.executable)'
python3 -c 'import sysconfig; print(sysconfig.get_path("scripts"))'
```
