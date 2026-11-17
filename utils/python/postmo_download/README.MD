# postmo-download

统一查询、下载、校验和发布模型资源，支持 JFrog、OSS 和 ModelScope。

| 命令 | 用途 | 示例 |
| --- | --- | --- |
| `query` | 查询 HMM 候选 | `postmo-download query --name qwen3.6` |
| `pull` | 下载 HMM、原始模型或辅助文件 | `postmo-download pull --name qwen3.6` |
| `verify` | 校验下载记录中的文件 | `postmo-download verify --path ./output/xh2` |
| `publish` | 打包目录或上传 ZIP 到 JFrog | `postmo-download publish --hmm-dir ./output/xh2` |

完整参数见 `postmo-download <命令> --help`。

## 安装

在本目录执行，要求 Python 3.9 或以上：

```bash
python3 -m pip install .
# 开发安装
python3 -m pip install -e .
# 如需 ModelScope 下载
python3 -m pip install '.[modelscope]'
```

安装后无需配置 `PYTHONPATH` 或执行 `env.sh`，也可用
`python3 -m postmo_download` 启动。Shell 仍引用旧路径时，执行 `hash -r`，
再用 `type -a postmo-download` 检查。

## 查询和下载 HMM

```bash
postmo-download query --name qwen3.6 --size 27b
postmo-download pull --name qwen3.6 --size 27b
```

`pull` 默认显示候选列表并要求选择数字 ID，即使只有一个候选也需要确认。

| 筛选参数 | 含义 |
| --- | --- |
| `--name / --size` | 名称 / 规格；size 可省略 |
| `--target / --version` | 平台 / 版本，例如 `xh2 / 1.6.0` |
| `--quant-type` | 量化类型，例如 `w8a16` |
| `--prefill-len / --context-len` | 长度；Context 支持 `512`、`0.5k`、`256k` |
| `--batch / --device / --core` | Batch / 芯片数 / 核数 |
| `--model-dir / --config` | 从示例目录或指定配置读取规格 |

版本优先级为 `--version > HOUMO_VERSION > 最新版本`；
`--version all` 查询所有版本，`query --format json` 的 stdout 只输出 JSON，仓库提示写入 stderr。

先查询再按 ID 下载，两次必须使用相同条件；ID 只对应该次查询结果：

```bash
postmo-download query --name qwen3.6 --size 27b --version 1.6.0
postmo-download pull --name qwen3.6 --size 27b --version 1.6.0 --id 0
```

CI/`test.sh` 使用 `--non-interactive` 并保留完整筛选条件；仅有一个候选才下载，
多个候选时报错。

下载、解压路径可分别指定：

```bash
postmo-download pull --name qwen3.6 --size 27b \
  --download-dir /data/packages --extract-dir /data/models/qwen3.6
```

默认下载到 `<当前目录或 --model-dir>/.postmo-download`，HMM 解压到
`<当前目录或 --model-dir>/output/<target>`，传输前打印绝对路径。

读取示例配置：

```bash
postmo-download pull --model-dir /path/to/models/vlm/gemma4 --name gemma4 --size e4b
```

支持 `config.yaml/config.yml` 和 `model_specs.yaml/model_specs.yml`，前者优先。
`--config` 显式选择文件；命令行筛选参数覆盖配置默认值。

### 仓库来源

默认 `--source auto`：探测内网 JFrog，不可达时回退 OSS。
`Repository source` 显示实际来源，也可强制选择：

```bash
postmo-download pull --source jfrog --name qwen3.6
postmo-download query --source oss --name qwen3.6
```

查询地址优先级：
`--modelzoo-url > POSTMO_MODEL_REPOSITORY_URL > POSTMO_MODEL_REGISTRY_URL`。
显式地址不会被 `--source` 覆盖，来源类型冲突时报错。
`HOUMO_MODELZOO_URL` 仅作为 JFrog 候选，自动模式仍可回退 OSS，强制 OSS 时忽略它。

## 下载原始模型和辅助资源

ModelScope 只需 repo ID 和下载路径，无需 HMM 的 name/size：

```bash
postmo-download pull --source modelscope \
  --repo-id Qwen/Qwen3.5-0.8B --download-dir /data/models/Qwen3.5-0.8B \
  --ignore-patterns '*.bin' --ignore-patterns '*.msgpack'
```

`--ignore-patterns` 可重复指定，`--revision` 指定仓库 revision，适用于 `--repo-id` 和 `--model-dir`。
也支持 `--source modelscope --model-dir <示例目录>` 读取 `modelscope_repo`；
配置中的相对 `local_dir` 以配置文件所在目录为基准。

辅助文件用 `--path` 指定 JFrog/OSS 相对路径或完整 URL：

```bash
postmo-download pull --source jfrog \
  --path 3rdparty/wikitext-2-raw-v1.zip \
  --download-dir /data/packages --extract-dir /data/datasets/wikitext
```

## 校验下载结果

```bash
postmo-download verify --path ./output/xh2
```

读取目录中的 `.postmo-download-artifact.json`，校验记录的文件大小和 SHA-256/MD5；
也可直接传入该 JSON 路径。HMM 下载记录校验的是缓存压缩包，不代表解压后的文件
或模型运行结果均已验证。

## 打包和上传

上传需要凭据，仅打包不需要：

```bash
export JFROG_USER='<username>'
export JFROG_PASSWORD='<password>'
```

### 标准 HMM 发布

```bash
postmo-download publish --hmm-dir ./output/xh2
postmo-download publish --hmm-dir ./output/xh2 --pack-only
postmo-download publish --hmm-dir ./output/xh2 --upload-only
```

默认打包并上传。工具向父目录查找模型配置，推断规格并生成 ZIP 名；
无法唯一推断时，通过 `--name/--size` 选择。命名参数包括
`--target --version --quant-type --prefill-len --context-len --batch --device --core --hmm-suffix`。
`--model-name/--model-size` 是 `--name/--size` 的别名。

默认目标：

```text
http://artifactory.houmo.ai/artifactory/Dadao/models/<target>-v<version>/<模型目录>/<ZIP名>
```

`--repository-url` 替换发布根地址，仍追加上述目录结构。
配置有 `hmm_path` 时使用其远端模型目录。命名中单长度表示 Context，
双长度依次表示 Prefill、Context；仅有 Prefill 时拒绝生成名称。

### 自定义目录和 ZIP 名

同时指定 `--archive-name` 和 `--upload-url`，即可打包任意目录，无需模型配置或命名参数：

```bash
postmo-download publish --hmm-dir /data/quant_models/hmquant-output \
  --archive-name hmquant-output.zip \
  --upload-url http://10.10.1.53:8082/artifactory/toolchain/support/models
```

| 参数 | 行为 |
| --- | --- |
| `--output-dir` | 本地 ZIP 输出目录，默认是 `hmm-dir` 的父目录 |
| `--archive-name` | 自定义本地 ZIP 文件名 |
| `--upload-url <目录>` | 仅追加 ZIP 名，不追加平台、版本或模型目录 |
| `--upload-url <完整.zip URL>` | 使用指定远端文件名 |
| `--overwrite` | 允许替换本地 ZIP 和不同内容的远端对象 |

`--upload-url` 与 `--repository-url` 互斥。
仅指定 `--upload-url`、省略 `--archive-name` 时，仍按标准 HMM 规则命名。

### 直接上传已有 ZIP

```bash
postmo-download publish --archive-path /data/packages/my_model.zip \
  --upload-url http://10.10.1.53:8082/artifactory/toolchain/support/models
```

自动采用 upload-only 模式，无需模型配置；目录 URL 追加本地 ZIP 名。
远端重命名用完整的 `--upload-url .../remote_name.zip`。
`--archive-path` 不能与 `--hmm-dir`、`--archive-name` 或 `--pack-only` 同用。

打包递归包含普通文件和空目录，ZIP 内不带最外层目录，忽略
`.postmo-download-artifact.json` 并拒绝符号链接。采用 ZIP Store（仅打包、不压缩），
每 4MB 更新打包进度。交互终端使用最多 72 列的进度条；重定向时在 stderr
输出起始进度、约每 15 秒的处理进度和最后一次进度。上传时同步计算 SHA-256/MD5，上传后比较 JFrog metadata；
远端已有同尺寸文件时先读取本地 ZIP 比较校验和，一致则跳过，不同则需 `--overwrite`。

上传响应超时默认为 12 小时（43200 秒），可用 `--upload-timeout <秒数>` 调整。PUT 成功或数据流已完整读取但
等待响应超时时，工具会最多查询 12 次远端 metadata（间隔 10 秒），确认大小和校验和
一致后报告成功；无法确认则报错，不会自动重传。可用 `--archive-path` 或
`--upload-only` 复用已有 ZIP 重试，无需重新打包。

## 环境变量

普通查询和下载无需预先配置环境变量。

| 变量 | 用途 |
| --- | --- |
| `JFROG_USER / JFROG_PASSWORD` | 上传凭据，仅上传时必需 |
| `HOUMO_TARGET / HOUMO_VERSION` | 默认平台 / 版本 |
| `HOUMO_MODELZOO_URL` | 内网 JFrog 候选地址 |

高级可选项：`MODEL_CONFIG` 指定配置，`POSTMO_JFROG_RELEASE_URL` 覆盖发布根地址，
`POSTMO_MODEL_REPOSITORY_URL / POSTMO_MODEL_REGISTRY_URL` 覆盖查询地址，
`POSTMO_REGISTRY_TOKEN` 配置查询 Bearer Token，`POSTMO_CACHE_DIR` 指定查询缓存目录。
