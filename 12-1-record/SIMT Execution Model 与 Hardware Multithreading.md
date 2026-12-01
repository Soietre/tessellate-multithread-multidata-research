# SIMT Execution Model 与 Hardware Multithreading

## 1. 概述

SIMT（Single Instruction, Multiple Threads）和 Hardware
Multithreading（硬件多线程）是现代 GPU 高吞吐执行架构中的两个核心概念。

两者解决的问题不同：

-   **SIMT**：定义多个逻辑 Thread 如何组织并执行指令。
-   **Hardware Multithreading**：让处理器同时保留多个
    Thread/线程组的执行状态，并在某些线程组等待时调度其他就绪线程组，以提高执行资源利用率。

它们结合起来，使 GPU 能够执行大量并行工作，并通过切换到其他就绪 Warp
来隐藏访存和执行延迟。

## 2. SIMT 是什么？

SIMT 是 Single Instruction, Multiple Threads 的缩写，即单指令、多线程。

基本思想：

1.  程序由大量逻辑 Thread 组成。
2.  多个 Thread 被组织成一个执行组。
3.  同一执行组中的 Thread 通常执行相同的指令流。
4.  每个 Thread 处理自己的数据，并拥有自己的逻辑执行状态和寄存器值。

例如，执行数组加法：

``` c
C[i] = A[i] + B[i];
```

多个 Thread 可以执行相同的加法操作，但每个 Thread 使用不同的索引和数据：

\[ C_i = A_i + B_i \]

这与 SIMD 的"同一指令作用于多个数据元素"相似，但 SIMT 对程序员暴露的是
Thread，而不是显式的宽向量寄存器操作。

## 3. SIMT 与 SIMD 的区别

  维度         SIMD                       SIMT
  ------------ -------------------------- --------------------------------
  编程抽象     向量操作                   逻辑 Thread
  数据组织     一个向量包含多个元素       每个 Thread 有自己的数据和状态
  指令语义     一条向量指令处理多个元素   多个 Thread 执行相同指令
  寄存器视角   显式 Vector Register       每 Thread 的逻辑寄存器
  控制流       向量谓词等机制             Thread 控制流与 Active Mask
  常见应用     CPU Vector Unit、DSP       GPU

**关键点：SIMT 并不意味着 GPU 底层没有 SIMD 数据通路。** GPU
可以用共享指令控制和多个并行执行 Lane 来实现多个 Thread 的运算。

SIMT 与 SIMD 的主要差别在于程序执行模型和状态组织方式，而不只是底层 ALU
的形状。

## 4. Warp：GPU 中的线程执行组

以 NVIDIA GPU 为例，多个 Thread 会组成一个 Warp。

-   NVIDIA 传统 CUDA Warp 通常包含 32 个 Thread。
-   Warp 是重要的调度和协作单位。
-   Warp 中的 Thread 通常执行相同的指令流。
-   每个 Thread 有自己的寄存器值。
-   Warp Scheduler 选择就绪 Warp 发射指令。

例如，一个 Warp 执行：

``` text
IADD R3, R1, R2
```

其逻辑效果是：

\[ R3_t = R1_t + R2_t \]

其中 (t) 表示 Warp 中的 Thread。每个 Thread 使用自己的
R1、R2，并写回自己的 R3。

### 4.1 Warp 不等于一个宽向量寄存器

假设一个 Warp 有 32 个 Thread，每个 Thread 的一个逻辑寄存器宽度为 32
bit：

\[ 32 `\times 32`{=tex}`\text{-bit}`{=tex} = 1024`\text{-bit}`{=tex} =
128`\text{ Bytes}`{=tex} \]

这个 128 Bytes 是 32 个 Thread 对应寄存器实例的数据总量，不代表 GPU
存在一个架构可见的 128-byte 向量寄存器。

如果每个 Thread 使用 64 个 32-bit 寄存器，则一个 Warp
的寄存器状态总量为：

\[ 32 `\times 64`{=tex} `\times 4`{=tex} = 8192`\text{ Bytes}`{=tex} \]

这同样是 Warp 中所有 Thread 的寄存器状态总量，而不是单个寄存器的宽度。

## 5. GPU 的基本组织层次

典型 NVIDIA GPU 的执行组织可以简化为：

``` text
GPU
 |
 +-- SM 0
 |    |
 |    +-- Warp Scheduler(s)
 |    +-- Register File
 |    +-- Execution Units
 |    +-- Shared Memory / L1
 |    +-- Resident Warps
 |
 +-- SM 1
      |
      +-- Warp Scheduler(s)
      +-- Register File
      +-- Execution Units
      +-- Shared Memory / L1
      +-- Resident Warps
```

SM（Streaming Multiprocessor）是 GPU 的主要执行资源组织单元。Thread
Block 会被分配到 SM 上，Block 中的 Thread 再组成 Warp 执行。

需要注意：不同 GPU 代际的 SM 组织、Scheduler
数量、执行单元数量、寄存器容量和发射能力并不相同。

## 6. Hardware Multithreading 是什么？

Hardware Multithreading
指处理器在硬件中保留多个线程的执行上下文，并在运行时选择可执行的线程或线程组。

GPU 采用硬件多线程的重要动机是隐藏延迟。

例如，一个 Warp 执行 Global Memory Load：

``` c
x = global_memory[index];
```

Global Memory 的访问延迟可能较高。等待数据返回期间，这个 Warp
可能暂时无法继续执行依赖该数据的指令。

如果 SM 中还有其他 Ready Warp，Warp Scheduler
可以选择它们继续执行，而不是让执行资源空闲。

简化过程：

``` text
Cycle 1: Warp 0 发出 Memory Load，随后等待
Cycle 2: Scheduler 选择 Warp 1 执行
Cycle 3: Scheduler 选择 Warp 2 执行
Cycle 4: Scheduler 选择 Warp 1 执行
...
数据返回后：Warp 0 重新变为 Ready
```

这叫做 **Latency Hiding（延迟隐藏）**。

硬件多线程并没有让 DRAM
本身的访问延迟消失，而是利用其他就绪工作覆盖部分等待时间。

## 7. 三种常见硬件多线程方式

### 7.1 Coarse-Grained Multithreading

粗粒度多线程：

-   通常在当前线程遇到较长延迟或特定阻塞事件时切换线程。
-   切换频率相对较低。
-   目标是隐藏较长的停顿。
-   具体切换成本取决于处理器如何保存和恢复线程状态。

### 7.2 Fine-Grained Multithreading

细粒度多线程：

-   在很细的时间粒度上交替执行不同线程。
-   常见概念模型是每个周期选择一个不同的就绪线程。
-   一个线程遇到短期停顿时，其他线程仍可推进。
-   有助于隐藏流水线延迟。

### 7.3 Simultaneous Multithreading（SMT）

同时多线程：

-   一个处理器核心可以在同一周期从多个硬件线程发射指令。
-   多个线程共享核心中的部分执行资源。
-   目标是提高执行资源利用率。
-   常见于 CPU，例如 Intel Hyper-Threading。

  类型                主要行为                   目标
  ------------------- -------------------------- ----------------
  Coarse-grained MT   遇到较长停顿时切换         隐藏长延迟
  Fine-grained MT     高频交替选择线程           隐藏流水线停顿
  SMT                 同周期从多个线程发射指令   提高资源利用率

GPU 的 Warp 调度通常用于解释细粒度硬件多线程和延迟隐藏。不能简单地把 GPU
Warp Scheduling 等同于 CPU SMT；具体发射规则依 GPU 代际而异。

## 8. SIMT 与 Hardware Multithreading 如何协同？

两者组合后的工作过程：

1.  程序创建大量逻辑 Thread。
2.  Thread 被组织成 Thread Block，再组成 Warp。
3.  Thread Block 被分配到 SM。
4.  SM 在资源允许的情况下同时驻留多个 Warp。
5.  Warp Scheduler 检查哪些 Warp 已经 Ready。
6.  Scheduler 选择一个 Ready Warp，将指令发射到相应执行管线。
7.  某个 Warp 因访存或依赖而停顿时，其他 Ready Warp 可以继续执行。
8.  等待条件解除后，原 Warp 再次参与调度。

可以概括为：

-   **SIMT** 提供 Thread 级并行执行模型。
-   **Warp** 是重要的执行与调度组织单位。
-   **Hardware Multithreading** 让多个 Warp 的状态同时驻留。
-   **Warp Scheduler** 选择 Ready Warp。
-   **Latency Hiding** 通过执行其他就绪 Warp 覆盖等待时间。

## 9. Register File、Occupancy 与硬件多线程

GPU 可以同时驻留多少 Warp，受到多种资源约束，其中包括寄存器。

假设某个 SM 有 65,536 个 32-bit Register（仅作示例），每个 Thread 使用
64 个寄存器，Warp 有 32 个 Thread。

每个 Warp 消耗：

\[ 64 `\times 32`{=tex} = 2048`\text{ Registers}`{=tex} \]

仅从寄存器容量看，理论上可容纳：

\[ 65536 / 2048 = 32`\text{ Warps}`{=tex} \]

如果每个 Thread 使用 128 个寄存器：

\[ 65536 / (128 `\times 32`{=tex}) = 16`\text{ Warps}`{=tex} \]

寄存器使用量增加，会降低寄存器资源允许驻留的 Warp 数量。实际 Occupancy
还受到最大 Warp 数、Thread 数、Block 数、Shared Memory 等限制。

### 9.1 Occupancy 不等于利用率

Occupancy 通常表示：

\[ Occupancy = `\frac{\text{Active Warps}}`{=tex}
{`\text{Maximum Supported Warps}`{=tex}} \]

高 Occupancy 不一定代表高性能；低 Occupancy
也不一定代表性能差。性能还取决于指令级并行、访存行为、依赖链、执行管线吞吐量和
Warp Stall 等因素。

### 9.2 为什么 Warp 切换很快？

多个 Warp 的寄存器状态通常同时保存在 SM 的片上 Register File 中。

当 Warp 0 等待内存时，Warp 1
的寄存器状态已经存在，不需要像传统软件上下文切换那样把整个寄存器状态写回
DRAM，再加载另一个 Warp 的状态。

Scheduler 选择另一个 Ready Warp 发射指令即可。

这是 GPU 硬件多线程高效隐藏延迟的重要基础。

## 10. Branch Divergence：SIMT 的控制流挑战

假设同一个 Warp 中：

``` c
if (thread_id % 2 == 0) {
    output[thread_id] = 1;
} else {
    output[thread_id] = 2;
}
```

一部分 Thread 进入 IF 分支，另一部分进入 ELSE 分支。

在传统 SIMT 分支处理的概念模型中，硬件可以通过 Active Mask
分别执行不同路径：

``` text
IF path:
T0 T1 T2 T3
 1  0  1  0

ELSE path:
T0 T1 T2 T3
 0  1  0  1
```

当某条路径执行时，不属于该路径的 Lane 被屏蔽，不执行该路径的有效工作。

如果 Warp 内 Thread 经常走不同路径，就可能降低有效 Lane
利用率，这种现象称为 Branch Divergence。

实际行为依赖 GPU 代际、编译器生成的控制流以及具体分支结构。

## 11. 建立 DSP 与 GPU 的统一理解框架

对于熟悉 Hexagon HVX 或 Cadence Vision DSP
的工程师，可以用以下方式建立概念映射：

  层次           DSP Vector/SIMD                           GPU SIMT
  -------------- ----------------------------------------- ----------------------------
  编程模型       显式 Vector 操作                          大量逻辑 Thread
  数据并行单位   Vector Element                            Thread / Lane
  寄存器状态     Vector Register                           每 Thread 的逻辑寄存器
  执行控制       向量指令、Predicate                       Warp 指令、Thread Mask
  调度           VLIW / Instruction Scheduler / Pipeline   Warp Scheduler
  执行资源       SIMD ALU / MAC / VFPU                     FP、INT、LD/ST 等执行 Pipe
  延迟隐藏       Pipeline、预取、并行发射等                多个 Ready Warp 之间调度

不要把 DSP 和 GPU 简化成"一个有多线程、一个没有多线程"。不同 DSP
也可能支持多个硬件 Thread 或 Vector
Context。更准确的比较方式是研究它们如何组织执行上下文、寄存器状态、执行
Lane 和调度资源。

## 12. 核心结论

1.  SIMT 是一种以多个逻辑 Thread 为核心的执行模型。
2.  Warp 是 GPU 中重要的线程组织与调度单位；NVIDIA CUDA Warp 通常为 32
    个 Thread。
3.  Warp 的寄存器数据总量不能理解为一个宽向量寄存器。
4.  GPU 底层可以采用 SIMD-like 的并行执行数据通路来执行 SIMT Thread。
5.  Hardware Multithreading 让多个 Thread/ Warp 的状态同时驻留在硬件中。
6.  Warp Scheduler 选择 Ready Warp，其他 Warp 可以在某个 Warp
    等待时继续执行。
7.  这种机制的主要价值是 Latency Hiding，而不是消除底层访存延迟。
8.  Register Pressure、Occupancy、Warp Stall 和执行资源吞吐量共同影响
    GPU 性能。

## 13. 推荐进一步阅读的官方资料

-   NVIDIA CUDA C++ Programming Guide：SIMT Architecture、Hardware
    Multithreading、Thread Hierarchy、Occupancy。
-   NVIDIA PTX ISA：线程指令、寄存器、谓词和控制流语义。
-   NVIDIA Volta Architecture Whitepaper：Independent Thread
    Scheduling。
-   NVIDIA Hopper Tuning Guide：Hopper SM 组织、Warp Scheduler
    和执行资源。

**注意：** Warp 大小、Scheduler 数量、Register File
容量、发射宽度和物理执行单元数量都属于具体架构参数。做微架构模型时，应针对目标
GPU 代际查证，避免把某一代 GPU 的实现推广到所有 GPU。
