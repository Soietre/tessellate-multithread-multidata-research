# GPU SIMT：Warp 是否就是 SIMD？------从硬件微架构角度理解

## 1. 核心结论

**Warp 在逻辑执行层面非常接近 SIMD，但 SIMT 不等于传统 SIMD。**

GPU 通常通过共享指令控制和并行执行数据通路，实现 SIMT 的线程语义：

-   DSP：一条 Vector Instruction 操作一个宽 Vector Register。
-   GPU：一条 Warp Instruction 由多个 Thread 共同执行，每个 Thread
    提供自己的 Operand。
-   两者都可以有多个并行算术 Lane。
-   GPU 还需要维护每个 Thread 的独立执行状态、控制流和调度状态。

因此，Warp 可以在数据通路层面近似看作一个 SIMD
执行组，但不能把它等同于一个架构可见的宽向量寄存器。

## 2. 一条 GPU 指令在硬件中是什么样的？

假设 CUDA 代码：

``` cuda
int a = A[threadIdx.x];
int b = B[threadIdx.x];
int c = a + b;
```

假设一个 Warp 有 32 个 Thread。编译器最终可能生成类似 PTX/SASS
语义的指令序列：

``` asm
LDG  R1, [R10]
LDG  R2, [R11]
IADD R3, R1, R2
```

以上仅为示意，真实指令编码、寄存器分配和指令序列取决于 GPU
架构及编译器优化。

对于 `IADD R3, R1, R2`，每个活跃 Thread 执行：

\[ R3_i = R1_i + R2_i,`\quad `{=tex}i=0,`\ldots`{=tex},31 \]

逻辑上是一条 Warp 指令对应多个 Thread-level 操作。

关键区别是：`R1_0` 和 `R1_1` 不是同一个传统 Vector Register
的两个元素，而是两个不同 Thread 的独立逻辑寄存器实例。

这就是 SIMT 与显式 SIMD 的第一层区别。

## 3. GPU 是否真的有 32 个 ALU？

不能简单地认为：

\[ 32 `\text{Threads}`{=tex} = 32 `\text{Physical ALUs}`{=tex} \]

Warp
宽度与物理执行单元数量不一定相等。执行宽度、发射宽度和执行管线组织都取决于具体微架构。

以 NVIDIA Volta GV100 为例，一个 SM 被划分为四个处理分区（Processing
Blocks）。每个分区包含一个 Warp Scheduler、一个 Dispatch Unit，以及 16
个 FP32 CUDA Cores 等执行资源。整个 SM 有 64 个 FP32 CUDA Cores。

因此，一个 32-thread Warp 的 FP32 指令可以由相应执行资源分批完成。不能把
Warp 宽度直接当成物理 ALU 数量。

建议区分三个概念：

-   **Warp width**：一个 Warp 中的逻辑 Thread/Lane 数量。
-   **Issue width**：调度器每周期可以发射多少条指令。
-   **Execution width**：对应执行管线每周期实际能处理多少个 Thread
    的操作。

一个初步的吞吐量模型可以写成：

\[ Throughput `\approx `{=tex}IssueRate `\times `{=tex}ExecutionWidth
`\times `{=tex}OpsPerLane \]

实际模型还需要加入管线延迟、指令依赖、执行单元竞争和活跃 Lane 比例。

## 4. Warp Scheduler、Dispatch Unit 和 ALU 的区别

  ------------------------------------------------------------------------
  模块                    主要职责                 DSP 中可类比的模块
  ----------------------- ------------------------ -----------------------
  Warp Scheduler          选择哪个 Ready Warp 执行 Instruction Scheduler

  Dispatch Unit           将指令送往相应执行管线   Issue / Dispatch

  Execution Unit          实际完成算术或访存操作   SIMD ALU / MAC /
                                                   Load-Store Pipe
  ------------------------------------------------------------------------

简化的数据流：

``` text
Resident Warp Pool
        |
        v
Warp Scheduler
  - 检查 Warp 是否 Ready
  - 检查依赖和资源状态
  - 选择可发射 Warp
        |
        v
Dispatch / Issue
        |
        +----------+----------+----------+
        |          |          |          |
       FP32       INT32      LD/ST     Other Pipes
        |          |          |          |
       ALU        ALU       Memory     Special Units
```

Warp Scheduler 并不是每个 Thread 一个 Scheduler。它管理多个
Warp，选择一个就绪 Warp，并把其指令发射到对应执行资源。

以 Hopper 为例，公开架构资料描述每个 SM 有四个 Warp
Scheduler。具体每周期发射能力、指令分派和执行资源映射应以目标 GPU
的架构资料为准。

因此：

\[ N\_{`\text{scheduler}`{=tex}} `\ne `{=tex}N\_{`\text{warp}`{=tex}} \]

\[ N\_{`\text{physical ALU}`{=tex}}
`\ne `{=tex}N\_{`\text{warp lanes}`{=tex}} \]

## 5. GPU Register File 和 Operand Collection

假设 Warp 执行：

``` asm
IADD R3, R1, R2
```

每个 Thread 都有自己的 `R1`、`R2` 和 `R3`。例如：

  Thread      R1    R2    R3
  -------- ----- ----- -----
  T0          10    20    30
  T1          11    21    32
  T2          12    22    34
  T3          13    23    36
  ...        ...   ...   ...
  T31         41    51    92

从数据通路角度，硬件需要：

1.  解码 Warp 指令中的源、目的寄存器编号。
2.  根据 Thread/Lane 取得各自的 Operand。
3.  将 Operand 送入对应执行单元。
4.  执行整数加法。
5.  将结果写回各 Thread 的目的寄存器。

但是，32 个 Thread 的 Operand 并不意味着 Register File 必须有 32 × 2
个完全独立的读端口，并在一个周期内无条件提供所有数据。

实际硬件可以采用分区 Register File、Banking、Operand
Collection、多执行管线等方式组织数据访问。

可能影响性能的因素包括：

-   Register Bank Conflict
-   Operand Collection Stall
-   Register File 端口与带宽限制
-   执行管线吞吐能力
-   指令依赖和结果回写冲突

这与你熟悉的 DSP 中 Vector Register File、Operand Routing 和 Execution
Pipeline 之间的带宽匹配问题非常相似。不同之处在于 GPU 要维护大量 Thread
的独立状态，因此 Register File 容量、分区和访问组织更复杂。

## 6. Branch Divergence：为什么 GPU 不等同于传统 SIMD？

DSP 的向量执行通常可以显式使用 Predicate Register，例如：

``` text
V0 = load(...)
P0 = compare(V0, threshold)
V1 = predicated_operation(P0, ...)
```

GPU 也有活跃线程掩码（Active Mask）和线程控制流机制。

假设 Warp 中 32 个 Thread 对某个条件的判断结果不同：

``` text
Thread:       T0 T1 T2 T3 ... T31
Condition:     1  0  1  0 ...  1
```

执行 IF 路径时，只有条件为真的 Thread 活跃；执行 ELSE 路径时，另一组
Thread 活跃。

如果两条分支各包含 10 条需要执行的指令，在简单的分支串行化情形下，Warp
可能需要执行两条路径，总计约 20
条路径指令，而不是所有线程都走同一路径时的 10 条。

实际开销取决于分支结构、编译器转换、掩码行为和具体 GPU 架构。

主要区别：

-   DSP Predicate 通常是显式向量谓词操作。
-   GPU Active Mask 与线程控制流由 SIMT 执行机制管理。
-   Warp 内分支路径不同，可能降低有效 Lane 利用率。

## 7. Volta 之后：Independent Thread Scheduling

传统 NVIDIA GPU（Volta 之前）的 Warp
执行通常被描述为共享一个主要的程序计数器（PC）和 Active Mask，并以较强的
Lockstep 方式推进。

从 Volta（Compute Capability 7.0）开始，NVIDIA 引入 Independent Thread
Scheduling：

-   每个 Thread 有自己的执行状态。
-   Thread 状态包括程序计数器等控制状态。
-   硬件可以在更细的 Thread 粒度管理执行和调度。
-   活跃 Thread 可以按执行需要重新组成 SIMT 执行组。

因此，现代 NVIDIA GPU 的 Warp 仍然是重要的调度和协作单位，但不能简单认为
32 个 Thread 永远共享一个 PC，并且严格同步执行。

如果要模拟 Volta 以前和 Volta 以后的架构，应分别考虑 Warp 级控制状态和
Thread 级执行状态。

## 8. DSP Vector 与 GPU SIMT 的统一比较

  ----------------------------------------------------------------------------------
  维度                    DSP Vector / SIMD             GPU SIMT
  ----------------------- ----------------------------- ----------------------------
  并行粒度                Vector Element                Thread / Lane

  数据组织                显式宽向量寄存器              每个 Thread 独立逻辑寄存器

  指令语义                一条向量指令操作多个元素      Warp 中多个 Thread
                                                        执行相同指令

  控制状态                Vector Context / Predicate    Thread Context / Active Mask

  调度                    Pipeline、VLIW、Instruction   Warp Scheduler
                          Issue                         

  执行资源                SIMD ALU、MAC、VFPU 等        FP32、INT32、LD/ST、Tensor
                                                        等 Pipe

  延迟隐藏                Pipeline、预取、并行发射等    多个 Resident Warps 之间切换

  控制流                  显式 Predicate / 向量控制     SIMT 分支与线程掩码
  ----------------------------------------------------------------------------------

需要注意，DSP 并非一定没有硬件多线程；不同 DSP 架构可能支持多个硬件
Thread 或多个 Vector Context。更准确的概括是：传统 DSP
编程常以单个执行上下文加显式向量化为主要模型，而 GPU 通常以大量独立
Thread 加硬件 Warp 调度为主要模型。

## 9. 建议采用两级 GPU 建模方法

### Level 1：Architecture Model

先描述架构可见或容易从公开资料获得的参数：

  参数                   含义
  ---------------------- -------------------------------------
  Warp Size              每个 Warp 的 Thread 数量
  Scheduler 数量         每个 SM 的 Warp Scheduler 数量
  Resident Warps         SM 可同时驻留的 Warp 数量
  Register Width         每个 Thread 的逻辑寄存器宽度
  Registers per Thread   每个 Thread 使用的寄存器数量
  Active Mask            当前执行组中的活跃 Thread
  Execution Pipes        FP32、INT32、FP64、LD/ST 等执行管线
  Issue Rate             每个 Scheduler 的指令发射能力

### Level 2：Microarchitecture Model

再深入建模：

-   Warp Scheduler 的数量和调度策略。
-   每周期能够发射多少条 Warp Instruction。
-   每条指令实际使用多少个执行 Lane。
-   Register File 的 Banking、分区和读写带宽。
-   Operand Collector 的行为。
-   ALU Pipeline Latency 和 Throughput。
-   Warp Stall 与 Latency Hiding。
-   分支发散与有效 Lane 利用率。

一个初步的 Warp Instruction 吞吐量公式：

\[ IPC\_{`\text{SM}`{=tex}} = N\_{`\text{scheduler}`{=tex}}
`\times `{=tex}IssueRate `\times `{=tex}U\_{`\text{issue}`{=tex}} \]

其中 IPC 表示 Warp Instructions Per Cycle，(U\_{`\text{issue}`{=tex}})
表示调度器实际发射利用率。

对于某类算术指令：

\[ Throughput = IPC\_{`\text{SM}`{=tex}}
`\times `{=tex}N\_{`\text{active lanes}`{=tex}}
`\times `{=tex}OpsPerInstruction \]

这只是初步模型。不同执行 Pipe
不能无条件相加；还必须考虑资源竞争、指令依赖、管线延迟、Bank 冲突和有效
Lane 数量。

## 10. 建议的后续研究顺序

建议以 NVIDIA Hopper H100 为具体案例，沿着一条真实的数据通路逐层研究：

1.  **Warp Scheduler**：多个 Scheduler 如何管理 Warp，Ready Warp
    如何被选择。
2.  **Register File**：Register File 如何分区和
    Banking，寄存器容量如何限制 Occupancy。
3.  **Operand Collector**：如何将不同 Thread 的寄存器 Operand
    送到执行单元。
4.  **Execution Pipe**：Warp 指令如何映射到 FP32、INT32 等执行资源。
5.  **Latency Hiding**：如何通过多个 Resident Warps 隐藏执行和访存延迟。

尤其值得优先研究 Register File 和 Operand Collector。这两个模块最能体现
DSP 硬件设计经验与 GPU 架构之间的联系：

``` text
DSP:
Vector Register File
        |
Operand Routing
        |
SIMD Execution Lanes

GPU:
Per-thread Register State
        |
Register File / Banking
        |
Operand Collection
        |
SIMT Execution Lanes
```

理解这条数据通路，就能进一步解释 GPU
为什么需要庞大的寄存器文件，以及它如何高效运行大量 Thread。

## 参考资料与核验提示

建议优先查阅以下 NVIDIA 官方资料，并针对目标 GPU 代际核对细节：

-   NVIDIA CUDA C++ Programming Guide：SIMT Architecture、Hardware
    Multithreading、Independent Thread Scheduling。
-   NVIDIA Hopper Tuning Guide：Hopper SM、Warp
    Scheduler、执行资源与架构参数。
-   NVIDIA Volta Architecture Whitepaper：Volta SM 组织与 Independent
    Thread Scheduling。
-   NVIDIA PTX ISA：指令语义、寄存器和谓词机制。

**建模时务必区分架构事实与抽象假设。** Warp
Size、寄存器逻辑宽度、Scheduler
数量、执行单元数量、发射宽度和每周期吞吐量是不同参数，必须针对具体 GPU
代际和指令类型核实，不能仅凭"32-thread Warp"推断物理硬件一定有 32 个对应
ALU。
