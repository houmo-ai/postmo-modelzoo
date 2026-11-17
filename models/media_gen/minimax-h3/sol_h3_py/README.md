# Sol-H3 HMM 代码组织

主入口 `../demo_sol_h3.py` 保留 CLI、JSON/interactive 输入和完整推理业务流程。
打开主文件即可看到模型初始化、预加载、H3、bridge、LTX、decoder 和 MP4 输出，
包括各阶段的模型轮换、并行调用、buffer pipeline 和交互请求处理。

底层模块按职责组织：

| 文件 | 职责 |
|---|---|
| `config.py` | 编译模型文件名/芯数、部署表、内存快照、sigma 常量 |
| `host.py` | 媒体预处理、Qwen/VAE 适配、角色布局、H3/LTX 数值求解、融合与视频写入 |
| `deployment.py` | bundle/HMM ABI 校验、部署选择、加载排序、设备内存与轮换计划 |
| `backend.py` | mmap 模型源、SDK Session、异步 I/O、PerfTracker 模型打点、输出所有权、midguide |
| `performance.py` | 使用 PerfTracker 样本生成阶段总览、逐模型平均时延和重叠时间细分表 |
| `launch.py` | 根据 HMATC 配置定位编译模型目录；host resources 固定在其 `hmquant/` 下 |

## 阅读顺序

1. 主文件 `parse_args()` / `main()`：请求和部署如何确定。
2. `SolH3Runtime.generate()`：完整业务阶段如何串联。
3. 同一类的 `condition()` / `draft()` / `parallel_bridge_stages()` / `refine()` / `video_decode()`：阶段的具体模型调用。
4. 同一类的 `preload()`、buffer pipeline 和阶段切换方法：模型加载、释放与重叠。
5. 底层模块：配置、输入输出、统计及实现细节。

## 运行与同步

例如 `python3 demo_sol_h3.py --help`，无需安装新包。
使用 `--hmm-dir` 指定模型目录，host resources 固定从其 `hmquant/` 子目录读取。
向远端同步时需一起复制 `demo_sol_h3.py` 和同级 `sol_h3_py/`。
`prompt_configs/`、模型目录、素材路径和配置优先级保持不变。
性能统计复用仓库 `utils/python/postmo_engine/perf`，运行前通过 `source env.sh`
设置 Python 路径。各阶段、模型 I/O 与加载/释放统一进入同一个 PerfTracker；
并行副本使用独立 span，预热与正式调用分别统计。完整计时范围见主 README。

部署表在 `config.py` 维护。主入口显式导入业务流程使用的底层函数和类；
其他底层能力应从所属模块直接导入。
测试主业务依赖（如默认 JSON 路径、VAE 构建、buffer 预取）直接 mock 主入口；
底层依赖在实际使用它的模块上 mock，例如修改整张部署表应 mock
`sol_h3_py.config.MODEL_DEPLOYMENT_15S_PORTRAIT`。

结构调整保留数值操作顺序、mmap 生命周期、模型轮换和并行回退。
耗时统一交给 PerfTracker，不维护手工时钟、耗时列表和旧的 JSON 统计字段。
