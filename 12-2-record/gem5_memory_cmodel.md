# gem5 学习笔记：GPU 内存、MMU 与 GPGPU

2026 年 12 月 2 日上午 · 持续更新

## 1. 学习目标

已有基础是熟悉 Mali G925 的内存管理、系统级 Cache、GPU 内部访存和 MMU。接下来要建立的是 **GPU / SoC 内存子系统的性能建模与架构分析能力**。

具体目标是能从一个性能现象出发，写出可证伪的瓶颈假设，设计实验区分请求生成不足、Cache 或 TLB 压力、互连背压和内存控制器瓶颈，再用结果说明设计改动的收益与适用条件。

## 2. gem5 里选哪个模型

这里把 C-model 理解为 **用 C++ 实现的功能或时序模型**。gem5 可以用作可执行的参考实现，也可以用来修改某个机制、做参数扫描和验证性能假设。

| 研究问题 | 工具 | 用法 |
|---|---|---|
| GPU kernel 为什么跑不满显存带宽？ | AMD GPUFS | 跑小型 HIP kernel，观察从 GPU 请求生成到缓存、翻译和显存的时序。 |
| Cache 层级、一致性或互连怎样影响请求？ | Ruby / GPU_VIPER | Ruby 提供详细内存子系统建模。GPUFS 使用 GPU_VIPER 协议。 |
| 给定请求流时，HBM / DDR 控制器的带宽和延迟是多少？ | TrafficGen + 内存控制器 | 控制请求速率、读写比例和地址模式，单独测控制器。 |
| GPU 地址翻译、DMA 和驱动路径如何影响应用？ | AMD GPUFS | 使用 Linux 和 ROCm 软件栈。解释 CPU–GPU 端到端时延时，需考虑默认 CPU 模型的简化。 |

阅读入口 · [AMD GPUFS 官方文档](https://www.gem5.org/documentation/general_docs/gpu_models/gpufs) · [gem5 GPU 源码导览](https://www.gem5.org/assets/files/isca2024-tutorial/05-gpu.pdf#page=30) · [Ruby 官方文档](https://www.gem5.org/documentation/general_docs/ruby/) · [gem5 内存组件](https://www.gem5.org/documentation/learning_gem5/part1/cache_config/) · [DramGen 接口](https://doxygen.gem5.org/release/current/classgem5_1_1DramGen.html)

## 3. GPU MMU 和 TLB miss 能仿真到什么程度

**gem5 带 MMU，AMD GPUFS 有自己的 GPU 地址翻译模型。** 它建模了多级 TLB、翻译请求合并、页表遍历器（PTW）和页表遍历缓存（PWC）。

- **上一级 TLB miss** 会向下一级查询。下一级命中后返回翻译结果。
- **末级 TLB miss** 会触发页表遍历。启用 PWC 时，命中的页表项可直接返回。PWC miss 时，walker 会发出带时序的内存读请求，实际遍历时间因此受访问路径和内存竞争影响。
- **时序精度取决于版本、配置和校准。** 例如下面链接里的 walker 对 PWC 命中采用立即返回。做实验时要记录 gem5 版本或 commit、实际页大小、TLB 与 PWC 参数，以及所用统计项的口径。
- **AMD GPUFS 可以用来研究机制和相对变化。** 要定量回答 Mali G925 上一次 miss 需要多少周期，需要 G925 微基准和可获得的硬件计数器进行校准。

分析时至少区分 **各级 TLB miss、实际发起的 walk、页表读流量、kernel 耗时**。多个翻译请求可能合并，一次 walk 也可能和其他工作重叠。用 miss 次数乘平均 walk 延迟，无法直接得到 GPU 的实际停顿时间。使用 local / global TLB 统计前，先核对它们对合并请求的计数方式。

阅读入口 · [GPU TLB 实现说明](https://doxygen.gem5.org/release/current/classgem5_1_1VegaISA_1_1GpuTLB.html) · [GPU TLB 统计定义](https://doxygen.gem5.org/develop/amdgpu_2vega_2tlb_8hh_source.html) · [GPU 页表遍历器源码](https://github.com/gem5/gem5/blob/stable/src/arch/amdgpu/vega/pagetable_walker.cc#L357) · [GPU 模型校准研究：页大小、请求合并和 PWC](https://pages.cs.wisc.edu/~sinclair/papers/yxia-gem5workshop25-gap.pdf#page=1)

## 4. GPGPU 项目：TLB miss 什么时候拖慢 kernel

用 **HIP 微基准 + GPUFS**，把已有的 MMU 知识接到 wavefront 发射、指令依赖和访存并发上。

| 实验 | 控制变量 | 看什么 |
|---|---|---|
| **测依赖访问延迟** | 用单条依赖式 pointer chase。尽量保持访问的 cache line 数和访问次数一致，改变这些 line 覆盖的虚拟页数。核对实际映射页大小，并检查数据 Cache miss 是否也发生变化。 | 扫过 TLB 的有效覆盖范围时，末级 miss、walk 次数和单次依赖访问耗时怎样变化。 |
| **测并发吞吐** | 保持页访问模式，增加独立访问链或活跃 wavefront。每轮记录实际发出的访存量。 | 并发能隐藏多少翻译延迟，以及吞吐饱和时压力积累在哪一级。 |

两组实验都记录 kernel 时间、末级 miss、实际 walk 和页表访存流量。若对应版本没有所需计数器，先用 walker trace 核对事件，再决定是否加计数。可以检验的假设是 **即使 walk 数量同样增加，低并发时 kernel 也可能明显变慢，而高并发时吞吐变化较小**。

如果后续要给自己的 GPGPU 做 C++ 时序模型，可以用同一组微基准验收访存请求生成、TLB/PTW、Cache/内存响应和依赖解除这条路径。分别检查低并发延迟和高并发吞吐，并保留一组未参与校准的负载做验证。

## 5. 内存控制器项目：并发与地址映射如何限制带宽

1. 先用 TrafficGen 固定请求大小和读写比例，分别扫请求速率与地址分布。先改一个变量，再测试两者的交互。
2. 计算理论带宽上限。记录完成带宽、平均与尾部延迟、各通道流量和行命中率，定位带宽饱和及延迟上升的区间。
3. 再用 GPUFS 跑 streaming copy、stride 或随机访问 kernel，检查相同机制在 GPU 生成的请求流里是否成立。
4. 选一个机制做 C++ 改动，例如地址映射或调度。用解析上限、微基准及可取得的真机数据验证收益，并写清结论的适用范围。

## 6. 下午续记

6. 下午记录 · 2026 年 12 月 2 日

### 6.1 Apple Silicon 上怎么部署 gem5

- macOS 原生编译可以尝试。gem5 官方定期测试的是 Ubuntu，现有 Ubuntu 虚拟机更适合做起步环境。在 Ubuntu 里用 `uname -m` 确认宿主环境。显示 `aarch64` 就是 ARM64。
- **TrafficGen + HBM / DDR** 可在 Ubuntu ARM64 里运行，无需启动模拟的客户机 Linux，也无需 KVM。
- **AMD GPUFS + HIP** 使用 `VEGA_X86` 构建目标。`VEGA_X86` 对应模拟的 AMD GPU 与 x86 CPU，gem5 本身可以在 ARM64 Linux 上构建。模拟的客户机仍是 x86 Linux + ROCm。按 GPUFS 文档，在示例配置里将 `X86KvmCPU` 改为 `AtomicSimpleCPU`，先跑官方 `square` 示例。
- 首次启动后可以保存 checkpoint。官方示例用 `--checkpoint-dir` 保存，用 `--restore-dir` 恢复。较多的 GPUFS 实验可考虑有可用 KVM 的 x86_64 Linux。官方提示不用 KVM 时，仿真的 CPU 部分可能慢到约原来的 100 倍，实际总耗时取决于负载。

阅读入口

- [gem5 构建文档 · 支持的 Ubuntu 环境、编译依赖和 Docker 镜像](https://www.gem5.org/documentation/general_docs/building)
- [gem5 入门文档 · 源码构建和 macOS 测试范围](https://www.gem5.org/getting_started/)
- [AMD GPUFS 使用指南 · VEGA_X86 构建、Linux 镜像与 ROCm 应用](https://www.gem5.org/documentation/general_docs/gpu_models/gpufs)
- [GPUFS · 无 KVM 时使用 AtomicSimpleCPU](https://www.gem5.org/documentation/general_docs/gpu_models/gpufs#running-without-kvm)
- [GPUFS · 保存和恢复 checkpoint 的完整命令](https://www.gem5.org/documentation/general_docs/gpu_models/gpufs#checkpoints)
- [GPUFS · MI300 配置源码 mi300.py](https://github.com/gem5/gem5/blob/stable/configs/example/gpufs/mi300.py)

### 6.2 KVM 和 KV cache 的区别

| 术语 | 含义 | 在实验里做什么 |
|---|---|---|
| **KVM** | Kernel-based Virtual Machine，基于 Linux 内核的虚拟化 | gem5 的 `KVMCPU` 用它加速模拟系统的 CPU 执行，例如快速启动客户机。`X86KvmCPU` 需要可用 KVM 的 x86_64 Linux 宿主机。 |
| **KV cache** | Key–Value cache，保存注意力层历史 token 的 Key 和 Value | LLM decode 时读出所需的历史 K/V，并追加新 token 的 K/V。存放于 GPU 显存时，访问可产生 HBM 流量。 |

在 Apple Silicon 的 ARM64 Ubuntu 中，可用 `AtomicSimpleCPU` 做 x86 GPUFS 的 KV cache 访存实验。KVM 影响仿真运行方式，KV cache 决定工作负载读取和写入哪些数据。

阅读入口

- [gem5 KVM 官方文档 · KVMCPU 与宿主和客户机架构要求](https://www.gem5.org/documentation/general_docs/using_kvm/)
- [PagedAttention 原始论文 · KV cache 布局、块分配与共享](https://arxiv.org/abs/2309.06180) · [论文 PDF](https://arxiv.org/pdf/2309.06180)

### 6.3 重点实验：LLM decode 的 KV cache 布局与 HBM 带宽

**研究问题**：固定有效读取字节数时，连续 KV 和块式 KV 的访问布局，会怎样改变 HBM 有效带宽及 GPU 停顿？KV cache 是推理保存的数据，HBM 是显存。PagedAttention 的 KV block 是软件分配单位，GPU MMU page 是硬件地址翻译单位。改变 KV block 大小后，应结合实际 GPU 页映射来解释 TLB 结果。

| 层次 | 第一轮实验 | 记录指标 |
|---|---|---|
| **HBM 控制器** | `TrafficGen + HBM2Stack`。固定有效读取字节数与请求大小，对比连续访问和块内连续、块间离散的访问，再扫请求速率。 | 完成带宽、请求排队延迟、各通道流量、行命中率。 |
| **GPU 到 HBM** | `AMD GPUFS + HIP`。从单层 attention、单个 decode step 开始，用同样的 K/V 数据比较连续布局和 block-table 布局，再扫上下文长度与 batch。 | 逻辑 KV 读取量、实际 HBM 读流量、L2 统计、末级 TLB miss、实际 page walk、kernel 时间。 |

**流量估算**：假设 32 层、8 个 KV heads、head dimension 为 128、BF16 每元素 2 字节。每个历史 token 的 K/V 占 `32 × 2（K/V）× 8 × 128 × 2 B = 128 KiB`。单序列 8,192 个历史 token 做一次全量 attention，如果每份历史 K/V 都从 HBM 读一次，那么仅历史 KV 就产生 `1 GiB` 读流量。实际仿真时分别记录逻辑读取量与 HBM 读字节数，用 L2、重复读取和事务粒度解释差异。这一估算只覆盖历史 K/V 读取。

阅读入口

- [gem5 HPCA 2023 教程第 53 页 · 运行 TrafficGen](https://www.gem5.org/assets/files/hpca2023-tutorial/gem5-tutorial-hpca-2023.pdf#page=53)
- [gem5 HPCA 2023 教程第 54 页 · HBM2Stack 和示例脚本 traffic-generator-hbm2stack.py](https://www.gem5.org/assets/files/hpca2023-tutorial/gem5-tutorial-hpca-2023.pdf#page=54)
- [gem5 HBM stack 源码 · HBM2Stack 及其通道、交织配置](https://github.com/gem5/gem5/blob/stable/src/python/gem5/components/memory/hbm.py)
- [gem5 HBMCtrl 源码 · 控制器参数与伪通道设置](https://github.com/gem5/gem5/blob/stable/src/mem/HBMCtrl.py)
- [gem5 内存系统 · 请求流量生成、trace 回放与 CommMonitor](https://old.gem5.org/General_Memory_System.html)
- [PagedAttention 论文 · vLLM 的 KV block 和注意力访问流程](https://arxiv.org/abs/2309.06180)
- [gem5 GPU 模型校准研究 · 大页、TLB 请求合并、PWC 与 GPU 内存带宽](https://pages.cs.wisc.edu/~sinclair/papers/yxia-gem5workshop25-gap.pdf#page=1)

### 6.4 下一次续记

- [ ] 用 TrafficGen + HBM2Stack 跑通基线，记录 Ubuntu 架构、gem5 版本和统计输出。
- [ ] 建立连续与分块访问的基线，画出完成带宽和排队延迟随请求速率变化的曲线。
- [ ] 跑通 GPUFS 的 square 示例并保存启动 checkpoint，再接入单步 decode 微基准。

### 6.5 两套实验环境对比：Apple Silicon 与 Windows 10 + Intel

| 项目 | Apple Silicon + Ubuntu ARM64 VM | Windows 10 + Intel + Ubuntu VM（宿主机 32 GB DDR） |
|---|---|---|
| TrafficGen + HBM2Stack | 可用，无需 KVM。 | 可用，无需 KVM。 |
| AMD GPUFS + AtomicSimpleCPU | 可用。gem5 在 ARM64 Linux 上运行，软件模拟 x86 客户机 CPU。 | 可用。Ubuntu VM 若为 x86_64，可以用同一 GPUFS 配置做软件模拟。 |
| AMD GPUFS + X86KvmCPU | 无法在 ARM64 宿主上用 KVM 虚拟化 x86 客户机。 | 有条件可用。Ubuntu VM 需要看到 Intel VT-x（CPU 标志 `vmx`），并能让 gem5 打开 `/dev/kvm`。需要核对外层虚拟机软件的嵌套虚拟化支持。 |
| 32 GB DDR 的影响 | 记录实际分给 VM 的内存、vCPU 和是否发生交换。 | 32 GB 是 Windows 主机的物理内存，影响构建和仿真进程的运行余量。记录实际分给 Ubuntu 的内存，并为 Windows 留出空间。模拟的 HBM 容量、带宽和时序由 gem5 配置决定。 |

在 Windows 上那台 Ubuntu 虚拟机里执行以下检查。`x86_64`、`vmx` 和当前用户可读写 `/dev/kvm` 是初步信号，最终用 GPUFS 的 `square` 示例验证。

```bash
uname -m
grep -m1 -wo vmx /proc/cpuinfo
ls -l /dev/kvm
test -r /dev/kvm && test -w /dev/kvm && echo 'KVM device accessible'
free -h
```

若外层使用 Hyper-V，关机后可按微软文档为该 VM 启用 `ExposeVirtualizationExtensions`。使用其他虚拟机软件时，按该产品的嵌套虚拟化文档检查。若 KVM 暂不可用，两台机器都可以继续走 `AtomicSimpleCPU` 路线。

**对比方法**

1. **两台机器都跑 TrafficGen + HBM2Stack**。固定 gem5 commit、配置、随机种子（若用随机请求）和统计区间。分别记录实际运行时间，以及模拟 HBM 带宽和延迟。前者衡量机器跑仿真的快慢，后者衡量模型内存表现。
2. **两台机器都用 AtomicSimpleCPU 跑同一个 square**。保持 GPU 配置、客户机内核、磁盘镜像及输入一致。分别记录首次启动和 kernel 仿真的实际耗时。测量重复运行时，分别用各自配置生成的启动 checkpoint。
3. **若 Intel VM 的 KVM 可用，在同一台 Intel 机器上再做 AtomicSimpleCPU 对比 X86KvmCPU**。单独看客户机启动耗时、GPU 仿真阶段耗时和模拟 kernel 时间，区分 CPU 加速与 GPU 模型内的结果。跑通后，再把同一套方法用到 KV cache 微基准。

阅读入口

- [gem5 KVM 官方文档 · 架构要求与启用流程](https://www.gem5.org/documentation/general_docs/using_kvm/)
- [微软 Hyper-V · Intel 嵌套虚拟化条件与配置方法](https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/enable-nested-virtualization)
- [GPUFS · AtomicSimpleCPU 与启动 checkpoint](https://www.gem5.org/documentation/general_docs/gpu_models/gpufs#running-without-kvm)
- [TrafficGen + HBM2Stack 官方教程示例](https://www.gem5.org/assets/files/hpca2023-tutorial/gem5-tutorial-hpca-2023.pdf#page=54)


## 7. KV cache 后续问答 · 2026 年 12 月 2 日

### 7.1 两台机器怎样对照 KV cache 实验？

在 Apple Silicon + Ubuntu ARM64 与 Windows 10 + Intel + Ubuntu 上，都可以用 TrafficGen + HBM2Stack 重放同一份 KV 访问流，也可以用 GPUFS + AtomicSimpleCPU 跑同一个 HIP decode 微基准。Intel 那台如果能透传 VT-x 并让 Ubuntu 使用 KVM，可以再做一次 X86KvmCPU 的启动耗时对照。

- **控制器实验**：固定有效读取量、请求大小和请求速率，对比连续布局与块内连续、块间离散的布局。记录模拟带宽、排队延迟和通道负载。
- **GPUFS 实验**：固定模型配置与输入，记录模拟 kernel 时间、L2 流量、末级 TLB miss、page walk 和实际 HBM 流量。
- **宿主机对照**：另外记录真实运行时间。宿主机的 RAM、SSD 和 KVM 影响仿真怎么运行，模拟 HBM 的容量和时序由 gem5 配置决定。

[gem5 GPUFS 与无 KVM 配置](https://www.gem5.org/documentation/general_docs/gpu_models/gpufs#running-without-kvm) · [TrafficGen + HBM2 教程](https://www.gem5.org/assets/files/hpca2023-tutorial/gem5-tutorial-hpca-2023.pdf#page=54)

### 7.2 Mac 自带 SSD 能不能保存 KV？延迟怎么看？

能。Mac 本机可用 MLX LM 将已计算的 prompt KV 保存成 `.safetensors`，再按需恢复到推理进程可用的内存。Ubuntu 虚拟机也可以用 Mac SSD 支撑的虚拟磁盘保存文件，前提是 Ubuntu 内的推理框架提供保存与恢复能力。活跃 decode 的 KV 通常留在推理进程可用的内存中，SSD 用于按需恢复的冷条目。

对同一个已加载模型、同一段可复用前缀和同一个新请求，分别测以下三种路径的首 token 延迟（TTFT）。

| 路径 | 首 token 前的额外工作 |
|---|---|
| 无缓存 | 计算完整 prompt 的 prefill。 |
| SSD 命中 | 读取、恢复前缀 KV，再计算剩余 prompt。 |
| 内存命中 | 直接复用已驻留的前缀 KV，再计算剩余 prompt。 |

当「SSD 读取与恢复」快于「重算同一前缀」时，磁盘缓存能降低首 token 延迟。重复读取同一缓存文件可能命中操作系统的文件缓存，记录结果时要注明文件缓存状态。gem5 的 HBM 延迟来自模拟时钟上的请求、排队和响应，Mac SSD 的恢复时间来自真机计时。两种数字回答不同问题。

[MLX LM 官方示例 · 保存和加载 prompt cache](https://github.com/ml-explore/mlx-lm#long-prompts-and-generations) · [MLX LM 序列化源码](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py) · [Apple 虚拟机存储文档](https://developer.apple.com/documentation/virtualization/vzstoragedeviceattachment)

### 7.3 条目怎样分配、更新、淘汰和恢复？

第一版可以每台 Mac 独立维护一个本地索引与 SSD 缓存目录，先把整段可复用的 system prompt 存为一个条目。索引的 key 可包含模型版本、适配器、KV 格式和前缀 token 哈希。索引的 value 指向内存块或缓存文件。文件里保存各注意力层的 K/V 张量。

- **容量**：以内存与 SSD 的字节预算分别限制用量，给模型权重、临时张量和活跃请求留出空间。容量核算区分共享前缀、活跃分支独占 KV、已结束但仍可复用的缓存。
- **生成与更新**：处理新 token 时追加 K/V。采用块式缓存时，完整的共享块可以发布为只读条目，分支继续写自己的块。
- **释放与淘汰**：请求使用块时持有引用，结束后释放。引用归零的块可留作前缀缓存，有压力时可按 LRU 淘汰。若没有可回收的块，调度器可等待空间或降低并发。
- **落盘与通知**：先写临时文件、提交文件，再把磁盘副本发布到索引，最后在引用允许时回收内存副本。后续请求直接查索引，依次尝试内存、SSD；两处都不可用时，从还能复用的位置重新 prefill。删除 SSD 条目时同步失效索引。多台机器分开缓存时，可让同一会话优先回到原节点。
- **框架边界**：MLX LM 提供 KV 序列化与反序列化。这里描述的 SSD 配额、索引与自动回退，是可在推理引擎外实现的一套管理方案。vLLM 的前缀缓存文档可用于对照内存块和引用计数。

[vLLM 自动前缀缓存 · 哈希、引用计数、释放与淘汰](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [MLX LM 的 save_prompt_cache 和 load_prompt_cache 实现](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py)

### 7.4 token 的输入输出是什么？分支什么时候产生 KV？

- **Prefill**：输入 prompt token IDs，例如 `[A, B]`。模型计算各层对应的 K/V，用最后位置的 logits 预测下一个 token。
- **选 token**：同一组 logits 在随机采样时可以选到 `C` 或 `D`。选出的 token 是输出序列的一部分。
- **Decode**：下一轮把选出的 token 和历史 KV 喂给模型。处理 `C` 时计算并追加 `C` 的 K/V，再得到下一个 token 的 logits。`D` 分支同理，两条分支共享 `[A, B]` 的前缀 KV。
- 同一个 token ID 出现在不同历史前缀下时，其上下文表示和 K/V 可以不同。只按单个 token ID 查缓存会混淆上下文。

[Transformers KV cache 原理与生成循环](https://huggingface.co/docs/transformers/v5.4.0/cache_explanation) · [本地中文译文](transformers-kv-cache-v5.4.0-zh.md)

### 7.5 vLLM 的逻辑块、物理块和前缀 key

vLLM 是开源的 LLM 推理与服务引擎。拿序列 `[A, B, C, D]` 举例，每块装 **2 个 token** 只是教学设定。位置从 0 开始，`token index = 2` 是第三个 token `C`。逻辑块号是 `2 // 2 = 1`，块内偏移是 `2 % 2 = 0`。块表将逻辑块号映射到推理引擎内存池的实际槽位。

前缀复用走另一条索引。第一个块的哈希来自 `[A, B]` 和必要的区分信息，第二个块的哈希还包含第一个块的哈希。因此 `[C, D]` 接在不同前缀后会得到不同的索引。块表回答「数据在哪」，前缀哈希回答「这块能不能复用」。vLLM 的自动前缀缓存把已填满的块加入共享索引。

[vLLM 官方概览](https://docs.vllm.ai/en/stable/index.html) · [自动前缀缓存的块哈希设计](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [PagedAttention 论文](https://arxiv.org/abs/2309.06180) · [vLLM 官方图解与动图](https://vllm.ai/blog/2023-06-20-vllm)

### 7.6 四种「8」怎样分支？什么时候终止？

| 方式 | 8 代表什么 | 前四步活跃路径数上限 |
|---|---|---|
| 单路采样，`top_k=8` | 每步筛最多 8 个候选，从中选 1 个。 | 1 → 1 → 1 → 1 |
| 并行采样，`n=8` | 同一 prompt 取 8 份输出，每条序列每步各选 1 个。 | 8 → 8 → 8 → 8 |
| Beam search，宽度 8 | 每轮统一排名，最多留 8 条继续。 | ≤8 → ≤8 → ≤8 → ≤8 |
| 穷举，每条都保留 8 个子分支 | 所有子分支都进入下一轮。 | 8 → 64 → 512 → 4,096 |

`top_k` 与并行输出数可以组合。候选 token 的 logits 已经可以参与排序，只有之后真正进入前向计算的 token 才会产生新的 K/V。单条序列会因 EOS、配置的停止 token 或字符串、或新增 token 上限而结束。Beam 还会剪掉低排名分支，整次搜索的停止时机受早停策略控制。分支结束后释放对 KV 块的引用，空闲块是否继续保留由缓存管理器决定。

[四种生成方式的本地 SVG 对照图](generation-branches-zh.svg) · [Transformers 生成参数](https://huggingface.co/docs/transformers/main/main_classes/text_generation) · [vLLM 采样与 Beam 参数](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/)

### 7.7 分支多了，KV 会占多大？

这里的生成深度是新增 token 的步数。Transformer 的 attention 层数则影响每个 token 的 KV 字节数。以 32 层、8 个 KV heads、head dimension 128、BF16 为例，每个已处理 token 的 KV 是 **128 KiB**。

- **8 路并行，每路 1,024 token**：如果 8,192 token 的 prompt 只存一份，分支后缀完全独立，则约为 **1 GiB 共享前缀 + 1 GiB 后缀 = 2 GiB**。这是张量数据量，实际分配还需考虑块对齐、运行时实现和 KV 格式。
- **每步 8 叉，穷举 6 步**：如果所有节点都已计算并保留，且公共祖先只存一份，新位置共有 `8 + 8² + … + 8⁶ = 299,592`，仅新增 KV 约 **36.6 GiB**。单路采样、固定路数输出和固定宽度 Beam 都有各自的活跃路径上限。

### 7.8 本地阅读入口

| 材料 | 位置 |
|---|---|
| Transformers v5.4.0 KV cache 正文中文译文 | [打开同目录 Markdown](transformers-kv-cache-v5.4.0-zh.md) |
| 四种生成方式对照图 | [打开同目录 SVG](generation-branches-zh.svg) |
| Transformers 生成策略与参数中文导读 | `D:\algorithms\gem\kvcache\transformer\transformers-text-generation-zh.md` |
| Transformer 原论文 | `D:\algorithms\gem\kvcache\transformer\01-Attention-Is-All-You-Need-1706.03762.pdf` |
| vLLM 中文阅读索引、块表 SVG、4 张官方动图及 PagedAttention / vAttention PDF | `D:\algorithms\gem\kvcache\cache-infrastructure\README-vLLM-kv-cache.md` |

在线原文 · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [vAttention](https://arxiv.org/abs/2405.04437) · [Transformers 生成策略与参数](https://huggingface.co/docs/transformers/main/main_classes/text_generation)


