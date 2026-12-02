# RTX 4090 SIMT C-Model 设计规格 v0.1

## NVIDIA 风格指令管理框架：可校准、可扩展的近似周期模型

-   日期：2026-12-02
-   目标 GPU：GeForce RTX 4090 / Ada Lovelace / AD102 / Compute
    Capability 8.9
-   C-Model 核心语言：C11
-   硬件实验语言：CUDA C++
-   当前重点：FP32 CUDA Core、Warp 指令管理、Scheduler、FMA Pipeline
-   后续扩展：Register File、Divergence、L1/L2、DRAM、DSP SIMD 对照

------------------------------------------------------------------------

# 1. 项目目标

建立一个 SIMT C-Model，近似模拟 GPU 指令从程序表示、Warp
管理、指令发射、依赖检查、执行管线到结果写回的过程。

模型借鉴 NVIDIA 公开的架构概念：

-   Grid / CTA（Thread Block）
-   Thread Context
-   Warp / Active Mask
-   Warp Scheduler / Dispatch
-   Scoreboard / Dependency Tracking
-   Register File
-   Execution Pipeline
-   Memory Coalescing
-   L1 / L2 / DRAM

目标不是复制 NVIDIA 未公开 RTL，也不是声称复现 RTX 4090
的精确内部实现，而是建立一个**架构语义正确、关键资源显式建模、参数可配置、能用真实硬件数据校准的近似周期模型**。

模型要回答：

1.  一条 Warp Instruction 对多少个 Thread 产生操作？
2.  哪些 Warp Ready，哪些因依赖、访存或 Barrier 而 Stall？
3.  Scheduler 每周期可以发射多少 Warp Instruction？
4.  FMA Latency 和 Initiation Interval 如何影响吞吐量？
5.  Register Pressure 如何限制 CTA / Warp 驻留？
6.  增加 Warp 是否能隐藏执行和访存延迟？
7.  Warp 的 Memory Access 如何合并为 Transactions？
8.  L1 / L2 / DRAM 的延迟、带宽和命中率如何影响执行时间？
9.  C-Model 与 RTX 4090 实测差异是多少？

## 1.1 Hardware Benchmark 与 C-Model 分离

``` text
              Common Workload / Instruction Trace
                           |
                 +---------+---------+
                 |                   |
                 v                   v
        RTX 4090 Hardware         SIMT C-Model
          Benchmark              Cycle Approximation
                 |                   |
                 v                   v
          CUDA Events / NCU       Simulated Cycles
          SASS / Registers        Scheduler / Pipeline
                 |                   |
                 +---------+---------+
                           |
                           v
                  Calibration / Analysis
```

Hardware Benchmark 负责测真实 GPU；C-Model 负责模拟。两者通过相同
Workload 对照，但不混为一谈。

## 1.2 模型精度分级

  Level   模型                  能力
  ------- --------------------- ------------------------------------------
  L0      Functional            指令语义正确，输出正确
  L1      Throughput            统计指令、Lane、理论吞吐
  L2      Cycle Approximation   Scheduler、Scoreboard、Pipeline、Latency
  L3      Memory-Aware          Coalescing、L1/L2、DRAM
  L4      Calibrated            使用 RTX 4090 实测数据校准

先完成 L0、L1，再进入 L2。不要一开始就试图模拟完整 RTL。

------------------------------------------------------------------------

# 2. RTX 4090 硬件规格基线

以下是公开规格参考值。实际测试时应通过 CUDA Runtime / NVML /
`nvidia-smi` 查询设备状态。

  参数                            RTX 4090 参考值
  ----------------------------- -----------------
  Architecture                       Ada Lovelace
  GPU Die                                   AD102
  Compute Capability                          8.9
  SM 数量                                     128
  CUDA Cores                               16,384
  CUDA Cores / SM                             128
  Tensor Cores                        512，第四代
  Physical Warp Size                   32 Threads
  Max Resident Warps / SM                      48
  Max Resident Threads / SM                 1,536
  Max Resident Blocks / SM                     24
  32-bit Registers / SM                    65,536
  Register File / SM                       256 KB
  Max Registers / Thread                      255
  L1 / Shared Memory Combined         128 KB / SM
  Max Shared Memory / SM                   100 KB
  Max Shared Memory / Block                 99 KB
  L2 Cache（RTX 4090 产品）                 72 MB
  GPU Memory                         24 GB GDDR6X
  Memory Interface                        384-bit
  Peak Memory Bandwidth                1,008 GB/s
  Reference Boost Clock                  2.52 GHz
  Theoretical FP32 Peak               82.6 TFLOPS

### 必须区分的规格

1.  RTX 4090（CC 8.9）最大驻留 Warp 是 **48 / SM**，不是 32。32 是 Warp
    Size。
2.  每 SM 有 65,536 个 32-bit Register，即 256 KiB Register File。
3.  Ada 的 L1 / Shared Memory 组合容量为 128 KB；Shared Memory
    最大可配置 100 KB / SM，单 Block 最大 99 KB。
4.  完整 AD102 芯片有 96 MB L2；RTX 4090 产品实际为 72 MB。
5.  `16 × 32-bit = 512-bit = 64 Bytes`，不是 512 Bytes。
6.  `32 × 32-bit = 1024-bit = 128 Bytes` 是 Warp
    中同编号寄存器实例的聚合数据量，不是一个架构可见的 128-byte Vector
    Register。

## 2.1 Ada SM 公开组织

NVIDIA Ada 白皮书描述一个 AD10x SM 被划分为四个 Processing Blocks /
Partitions。每个 Partition 包含：

-   一个 Warp Scheduler
-   一个 Dispatch Unit
-   16,384 个 32-bit Registers（64 KB）
-   一个 L0 Instruction Cache
-   16 个专用 FP32 CUDA Cores
-   16 个 FP32 / INT32 共享执行 CUDA Cores
-   一个第四代 Tensor Core
-   四个 Load / Store Units
-   一个 Special Function Unit

纯 FP32 工作负载下，每个 Partition 的公开资源描述对应 32 个 FP32 运算
Lane / Clock（16 个专用 FP32 + 16 个 FP32/INT32 共享单元）；四个
Partition 合计 128 个 FP32 运算资源 / SM。

**边界：** NVIDIA 没有公开完整内部仲裁、Operand Collector、Register Bank
端口、所有调度优先级和完整 Pipeline
RTL。此类参数应是模型假设并通过实测校准，不得标记为已知硬件事实。

## 2.2 初始设备配置

保存为 `configs/rtx4090_ad102.json`：

``` json
{
  "device_name": "NVIDIA GeForce RTX 4090",
  "architecture": "Ada Lovelace",
  "gpu_die": "AD102",
  "compute_capability": "8.9",
  "num_sms": 128,
  "warp_size": 32,
  "num_partitions_per_sm": 4,
  "num_warp_schedulers_per_sm": 4,
  "max_resident_warps_per_sm": 48,
  "max_resident_threads_per_sm": 1536,
  "max_resident_blocks_per_sm": 24,
  "registers_per_sm": 65536,
  "register_bits": 32,
  "max_registers_per_thread": 255,
  "register_file_bytes_per_sm": 262144,
  "l1_shared_combined_bytes_per_sm": 131072,
  "max_shared_memory_bytes_per_sm": 102400,
  "max_shared_memory_bytes_per_block": 101376,
  "l2_bytes": 75497472,
  "global_memory_bytes": 25769803776,
  "memory_bus_width_bits": 384,
  "peak_memory_bandwidth_bytes_per_sec": 1008000000000,
  "reference_boost_clock_hz": 2520000000,
  "fp32_cuda_cores_per_sm": 128,
  "logical_group_width": 16
}
```

配置文件是模型的参数来源；不要把参数散落在 C
源码中。运行时查询值优先于参考配置值。

------------------------------------------------------------------------

# 3. DSP SIMD 与 GPU SIMT 的统一 Workload

共同计算：

\[ dst\[i\] = fma(src1\[i\], src2\[i\], dst\[i\]) \]

DSP：

-   512-bit Vector
-   16 × FP32
-   64 Bytes / Vector

``` c
typedef struct {
    float lane[16];
} vec16;

void multi_add_512(
    vec16 *dst,
    const vec16 *src1,
    const vec16 *src2
);
```

GPU：

-   RTX 4090 Physical Warp = 32 Threads
-   每 Thread 对应一个 FP32 数据元素
-   一个物理 Warp 可处理 32 × FP32 = 1024-bit

## 3.1 16-lane 逻辑组映射

Mode A：16 Active Threads：

``` text
Physical Warp = 32 lanes
Lane  0..15 = Active
Lane 16..31 = Inactive

Useful data = 16 x FP32 = 512-bit = 64 Bytes
```

Mode B：32 Active Threads：

``` text
Physical Warp = 32 lanes
Lane  0..15 = Logical Group 0
Lane 16..31 = Logical Group 1

Useful data = 32 x FP32 = 1024-bit = 128 Bytes
```

不要把 NVIDIA Warp Size 改成 16。`logical_group_width=16`
是实验逻辑参数；`warp_size=32` 是 RTX 4090 的物理执行组织参数。

CUDA 标准索引是
`threadIdx.x`、`blockIdx.x`、`blockDim.x`、`gridDim.x`。`threadID.x1`、`threadID2.x`
不是 CUDA 标准内建变量，可在自定义 C-Model 中定义映射语义。

------------------------------------------------------------------------

# 4. SIMT C-Model 总体架构

``` text
Workload / Program
       |
       v
Instruction Program / IR
       |
       v
SIMT Frontend / Decoder
       |
       v
CTA / Block Manager
       |
       v
SM Resource Manager
       |
       +-----------------------------+
       |              |              |
       v              v              v
    Warp Pool     Register File   Shared Memory
       |
       v
Warp Scheduler x 4
       |
       v
Scoreboard / Dependency Check
       |
       v
Instruction Dispatch
       |
       +----------+----------+----------+
       |          |          |          |
       v          v          v          v
     FP32       INT32       LSU        SFU
       |          |          |
       +----------+----------+
                  |
                  v
            Writeback / Complete
                  |
                  v
           Thread / Warp State
                  |
                  v
             Statistics
```

Memory subsystem 后续接入：

``` text
Thread Memory Operations
          |
          v
   Warp Coalescer
          |
          v
       L1 Cache
          |
          v
       L2 Cache
          |
          v
        DRAM
```

## 4.1 模块职责

  --------------------------------------------------------------------------
  模块                    文件                     职责
  ----------------------- ------------------------ -------------------------
  Program / IR            `simt_ir.c`              程序和指令语义

  Decoder                 `simt_decode.c`          指令解码

  Thread Context          `thread_context.c`       每 Thread 寄存器与状态

  Warp Context            `warp_context.c`         PC、Mask、Warp State

  SIMT Control            `simt_control.c`         Divergence /
                                                   Reconvergence

  CTA Manager             `cta_manager.c`          Block 创建和分配

  SM Resource             `sm_resource.c`          Registers / Shared Memory
                                                   / Occupancy

  Warp Scheduler          `warp_scheduler.c`       Ready Warp 选择

  Scoreboard              `scoreboard.c`           寄存器依赖

  Pipeline                `execution_pipeline.c`   Latency / II / Throughput

  Coalescer               `memory_coalescer.c`     Warp Memory Access 合并

  Cache                   `cache_model.c`          L1 / L2

  DRAM                    `dram_model.c`           延迟、带宽、请求队列

  Simulator               `simulator.c`            周期推进

  Statistics              `simt_stats.c`           指令、周期、Stall、吞吐
  --------------------------------------------------------------------------

------------------------------------------------------------------------

# 5. 指令管理框架：SIMT Instruction IR

第一版不要直接实现完整 PTX Parser 或 SASS Decoder。先建立自定义
IR，确保指令语义和调度框架稳定。

``` c
typedef enum {
    SIMT_OP_NOP,
    SIMT_OP_MOV,
    SIMT_OP_IADD,
    SIMT_OP_FADD,
    SIMT_OP_FMUL,
    SIMT_OP_FFMA,
    SIMT_OP_LDG,
    SIMT_OP_STG,
    SIMT_OP_BRA,
    SIMT_OP_BAR,
    SIMT_OP_EXIT
} SimtOpcode;

typedef enum {
    SIMT_TYPE_U32,
    SIMT_TYPE_I32,
    SIMT_TYPE_F32,
    SIMT_TYPE_U64,
    SIMT_TYPE_F64
} SimtDataType;

typedef struct {
    uint32_t pc;
    SimtOpcode opcode;
    SimtDataType dtype;

    int16_t dst;
    int16_t src0;
    int16_t src1;
    int16_t src2;

    int8_t predicate_reg;
    uint8_t predicate_negate;

    int32_t immediate;
    uint32_t branch_target;

    uint16_t memory_bytes;
    uint8_t memory_space;
    uint8_t flags;
} SimtInst;
```

`pc` 第一版使用指令索引。后续如导入 PTX / SASS
Trace，再增加字节地址和原始指令地址字段。

第一版最小指令集：

  指令   语义                      Pipeline
  ------ ------------------------- ----------
  MOV    Register Move             通用
  IADD   Integer Add               INT32
  FADD   FP32 Add                  FP32
  FMUL   FP32 Multiply             FP32
  FFMA   FP32 Fused Multiply-Add   FP32
  LDG    Global Load               LD/ST
  STG    Global Store              LD/ST
  BRA    Branch                    Control
  BAR    Block Barrier             Control
  EXIT   Thread Exit               Control

未来扩展：Predicate、Shuffle、Vote、Warp Reduction、Atomic、Async
Copy、Matrix/Tensor 指令。

------------------------------------------------------------------------

# 6. Thread Context 与 Warp Context

## 6.1 Thread Context

每个 Thread 有独立的寄存器数据和控制状态：

``` c
#define SIMT_MAX_REGS 256
#define SIMT_MAX_PRED 8

typedef enum {
    THREAD_ACTIVE,
    THREAD_WAITING,
    THREAD_EXITED
} ThreadState;

typedef struct {
    uint32_t thread_id;

    /* 32-bit register slots; FP32 stored as bit patterns. */
    uint32_t gpr[SIMT_MAX_REGS];
    uint8_t pred[SIMT_MAX_PRED];

    /* Reserved for future Independent Thread Scheduling mode. */
    uint32_t pc;

    ThreadState state;
} ThreadContext;
```

注意：

-   `SIMT_MAX_REGS=256` 是模型数组上限，不代表实际每 Thread 分配 256
    个物理寄存器。
-   实际逻辑寄存器数来自 Kernel Metadata。
-   物理 Register File 容量由 SM Resource Manager 统一管理。
-   FP32 可将 bit pattern 存入 `uint32_t`，通过 `memcpy` 或 union
    转换，避免违反 C Strict Aliasing。
-   FP64 可占用两个 32-bit slots，后续增加明确的 64-bit Operand 类型。

## 6.2 Warp Context

``` c
#define SIMT_WARP_SIZE 32

typedef enum {
    WARP_READY,
    WARP_WAIT_DEPENDENCY,
    WARP_WAIT_MEMORY,
    WARP_WAIT_BARRIER,
    WARP_DIVERGED,
    WARP_COMPLETED
} WarpState;

typedef struct {
    uint32_t warp_id;
    uint32_t cta_id;
    uint32_t sm_id;

    uint32_t pc;

    uint32_t active_mask;
    uint32_t done_mask;

    ThreadContext threads[SIMT_WARP_SIZE];

    WarpState state;

    uint64_t issued_instructions;
    uint64_t executed_thread_instructions;
} WarpContext;
```

第一版采用 Warp-level PC + Active Mask 的 Lockstep SIMT 简化模式。

现代 NVIDIA GPU 支持 Independent Thread Scheduling，因此后续应增加
Thread-level PC 和执行子组模型。第一版 Warp-level PC 不代表完整描述 RTX
4090 的全部线程调度状态。

------------------------------------------------------------------------

# 7. Warp Scheduler

RTX 4090 Ada SM 有四个 Processing Partitions，每个 Partition 有一个 Warp
Scheduler 和一个 Dispatch Unit。

``` c
#define SIMT_SCHEDULERS_PER_SM 4

typedef struct {
    uint32_t scheduler_id;
    uint32_t partition_id;
    uint32_t last_issued_warp;
    uint64_t issue_count;
    uint32_t issue_width;
} WarpScheduler;
```

每个周期，每个 Scheduler：

1.  获取候选 Warp。
2.  检查 Warp 是否 Ready。
3.  检查 Scoreboard 依赖。
4.  检查目标 Pipeline 是否有 Issue Slot。
5.  选择一个 Ready Warp。
6.  发射一条 Warp Instruction。
7.  更新 Warp PC / State。

第一版使用 Round-Robin：

``` c
WarpContext *scheduler_select_ready_warp(
    WarpScheduler *scheduler,
    WarpContext *warps,
    uint32_t warp_count
);
```

可替换调度策略：

``` c
typedef enum {
    SCHED_RR,
    SCHED_GREEDY,
    SCHED_OLDEST_READY
} SchedulerPolicy;
```

第一版可以使用 `scheduler_id = warp_id % 4`
作为便于模拟的分区策略，但必须标记为模型假设，而不是 NVIDIA 内部 Warp
分配算法的事实。

初始配置：

  参数                                                        初始值
  ------------------------- ----------------------------------------
  Scheduler / SM                                                   4
  Warp Size                                                       32
  Max Resident Warps / SM                                         48
  Max Threads / SM                                              1536
  Max Blocks / SM                                                 24
  Issue Width / Scheduler     1 Warp Instruction / Cycle（模型假设）

------------------------------------------------------------------------

# 8. Scoreboard 与依赖管理

示例：

``` text
I0: FFMA R4, R1, R2, R3
I1: FFMA R5, R4, R2, R3
```

I1 依赖 I0 写回的 R4。如果 I0 的结果尚未 Ready，I1 必须等待。

第一版可使用每 Warp 的 Pending Register Bitmap：

``` c
#define SIMT_SCOREBOARD_WORDS 4

typedef struct {
    uint64_t pending_regs[SIMT_SCOREBOARD_WORDS];
} WarpScoreboard;

bool scoreboard_can_issue(
    const WarpScoreboard *sb,
    const SimtInst *inst
);

void scoreboard_mark_pending(
    WarpScoreboard *sb,
    const SimtInst *inst
);

void scoreboard_release(
    WarpScoreboard *sb,
    const SimtInst *inst
);
```

第一版需要正确处理 RAW；WAW 可以保守处理；WAR
在静态顺序发射模型中可先简化，但在扩展多发射或乱序行为时必须重新设计。

当实现 Independent Thread Scheduling 后，不同 Thread 可能处于不同
PC，Scoreboard 需要扩展到执行子组或 Thread 粒度，不能只保留一个
Warp-level Pending Bitmap。

------------------------------------------------------------------------

# 9. Execution Pipeline：Latency 与 Initiation Interval

必须区分：

-   **Latency**：指令发射到结果可供依赖指令使用的时间。
-   **Initiation
    Interval（II）**：同一执行资源连续接受新操作的最小间隔。

例如 `Latency=4 cycles, II=1 cycle`
表示依赖链需要等待结果，但执行管线可以每周期接受一个新的独立操作。

该例只用于解释参数含义，不是 RTX 4090 已确认的 FMA 延迟。

``` c
typedef enum {
    PIPE_FP32,
    PIPE_INT32,
    PIPE_LDST,
    PIPE_SFU
} PipelineType;

typedef struct {
    PipelineType type;
    uint32_t latency_cycles;
    uint32_t initiation_interval;
    uint32_t lanes_per_issue;
    uint32_t max_inflight;
} PipelineConfig;
```

初期只实现 FP32 Pipeline。

## 9.1 RTX 4090 FP32 理论吞吐关系

公开资源规格：

-   128 SM
-   128 FP32 运算资源 / SM
-   每个 FMA 按 2 FLOPs 统计

理论上：

\[ 128 FP32 Ops/Cycle/SM \]

\[ 128 FMA/Cycle/SM \]

全 GPU：

\[ 128 `\times 128`{=tex} = 16384 FMA/Cycle \]

参考 2.52 GHz：

\[ 16384 `\times 2`{=tex} `\times `{=tex}2.52GHz
`\approx 82.575`{=tex} TFLOPS \]

这是理论峰值校验，不代表所有 Kernel 都能达到峰值。

------------------------------------------------------------------------

# 10. Cycle Engine

采用离散周期模拟：

``` c
typedef struct {
    uint64_t cycle;
    uint32_t num_sms;
    uint64_t max_cycles;
    bool finished;
} SimtSimulator;
```

主循环：

``` c
while (!simulator.finished) {

    simulator_process_completions();
    simulator_process_memory_responses();
    simulator_update_warp_states();

    for (int sm = 0; sm < config.num_sms; ++sm) {
        for (int s = 0; s < config.schedulers_per_sm; ++s) {

            WarpContext *warp =
                scheduler_select_ready_warp(...);

            if (warp == NULL)
                continue;

            SimtInst *inst = program_get_inst(warp->pc);

            if (!scoreboard_can_issue(...))
                continue;

            if (!pipeline_can_accept(...))
                continue;

            scheduler_issue(...);
            pipeline_dispatch(...);
        }
    }

    simulator.cycle++;
    simulator_check_completion();
}
```

每周期事件顺序固定：

1.  完成到期 Pipeline 事件。
2.  处理 Memory 返回事件。
3.  释放寄存器依赖。
4.  更新 Warp Ready / Stall 状态。
5.  Scheduler 选择 Ready Warp。
6.  Scoreboard 检查依赖。
7.  Pipeline 检查 Issue Slot。
8.  发射指令。
9.  更新 PC / Mask / 状态。
10. 周期加一。

固定顺序可以避免同一周期内事件处理先后不同导致的结果不确定。

建议使用按完成周期排序的 Event Queue，不要每周期遍历全部 Thread
的所有事件。

------------------------------------------------------------------------

# 11. Branch Divergence 与 SIMT Control Flow

第一版采用：

-   Warp-level PC
-   Active Mask
-   SIMT Reconvergence Stack

``` c
typedef struct {
    uint32_t reconverge_pc;
    uint32_t then_pc;
    uint32_t else_pc;
    uint32_t then_mask;
    uint32_t else_mask;
} SimtReconvergenceEntry;
```

第一版支持简单结构化分支；后续增加 Nested
Divergence、Loop、Reconvergence 和 Thread-level PC。

模式配置：

``` json
{
  "simt_execution_mode": "warp_lockstep",
  "enable_divergence": true,
  "enable_independent_thread_scheduling": false
}
```

未来增加 `its_approx` 模式，允许 Thread-level PC，并将相同
PC、兼容状态的 Thread 组成执行子组。

这属于近似模型，不应声称复制 NVIDIA 的内部 ITS 实现。

------------------------------------------------------------------------

# 12. CTA / Warp 资源分配

资源管理器需要跟踪：

-   Registers / SM
-   Registers / Thread
-   Registers / CTA
-   Shared Memory / CTA
-   Threads / CTA
-   Warps / CTA
-   Blocks / SM
-   Warps / SM

基本计算：

\[ WarpsPerCTA = `\left`{=tex}`\lceil`{=tex}
`\frac{ThreadsPerCTA}{32}`{=tex} `\right`{=tex}`\rceil`{=tex} \]

\[ RegsPerCTA = ThreadsPerCTA `\times `{=tex}RegsPerThread \]

\[ CTAs\_{register} = `\left`{=tex}`\lfloor`{=tex}
`\frac{RegistersPerSM}{RegsPerCTA}`{=tex} `\right`{=tex}`\rfloor`{=tex}
\]

\[ CTAs\_{shared} = `\left`{=tex}`\lfloor`{=tex}
`\frac{SharedMemoryPerSM}{SharedPerCTA}`{=tex}
`\right`{=tex}`\rfloor`{=tex} \]

最终驻留 Block 数量受 Register、Shared Memory、Thread、Warp、Block
等资源共同限制。

``` c
typedef struct {
    uint32_t registers_per_sm;
    uint32_t shared_memory_per_sm;

    uint32_t max_threads_per_sm;
    uint32_t max_warps_per_sm;
    uint32_t max_blocks_per_sm;

    uint32_t registers_per_thread;
    uint32_t shared_memory_per_block;
} SmResourceConfig;
```

第一版使用容量估算；后续增加 Register Allocation Granularity
和实际资源分配粒度。简单除法不能完全代表真实 NVIDIA Occupancy 计算。

------------------------------------------------------------------------

# 13. Memory Model 扩展接口

第一版不实现完整 Cache，但提前设计接口：

``` text
Thread Memory Operations
          |
          v
   Warp Coalescer
          |
          v
       L1 Cache
          |
          v
       L2 Cache
          |
          v
        DRAM
```

Register File 与 Cache 是不同资源：

-   Register：Thread 的计算操作数和状态。
-   Shared Memory：Block 共享的软件管理存储。
-   L1：SM 本地 Cache。
-   L2：GPU 多 SM 共享 Cache。
-   DRAM：显存。

Memory Request：

``` c
typedef struct {
    uint32_t warp_id;
    uint32_t active_mask;

    uint64_t lane_address[SIMT_WARP_SIZE];

    uint16_t bytes_per_lane;
    uint8_t access_type;

    uint32_t transaction_count;
    uint32_t total_bytes;
} WarpMemoryRequest;
```

后续 Cache 配置：

``` c
typedef struct {
    uint32_t capacity_bytes;
    uint32_t line_size_bytes;
    uint32_t associativity;

    uint32_t hit_latency;
    uint32_t miss_latency;

    uint64_t hit_count;
    uint64_t miss_count;
} CacheConfig;
```

实现顺序：

1.  连续 / Strided / 随机访问。
2.  Warp Coalescing。
3.  Direct Mapped Cache。
4.  Set Associative Cache。
5.  L1。
6.  L2。
7.  DRAM Queue / Bandwidth。

Cache Line、Sector 和 Transaction
规则必须参数化，不要将所有访存简化为固定一个事务。第一版使用 LRU /
pseudo-LRU 作为模型策略，不宣称是 NVIDIA 的真实 Replacement Policy。

------------------------------------------------------------------------

# 14. Statistics 与 Trace

每次 C-Model 运行至少输出：

## 14.1 执行统计

  Metric                     含义
  -------------------------- ------------------------
  Total Cycles               总模拟周期
  Warp Instructions          发射的 Warp 指令
  Thread Instructions        活跃 Thread 指令
  Active Lane Instructions   实际执行 Lane 指令
  FP32 FMA Count             FMA 数量
  FP32 FLOPs                 FMA × 2
  FP32 Pipe Busy Cycles      FP32 Pipeline 忙碌周期
  Issue Utilization          Scheduler 发射利用率

## 14.2 Stall 统计

  Metric                含义
  --------------------- ---------------------
  Dependency Stall      寄存器依赖
  Memory Stall          内存等待
  Barrier Stall         Barrier 等待
  Pipeline Busy Stall   执行资源忙
  No Ready Warp         没有可发射 Warp
  Divergence Loss       分支导致的无效 Lane

## 14.3 Resource 统计

  Metric               含义
  -------------------- ------------------------
  Registers / Thread   每 Thread 寄存器数
  Registers / CTA      每 CTA 寄存器需求
  Resident Warps       驻留 Warp 数
  Active Warps         活跃 Warp 数
  Occupancy            Active / Maximum Warps
  Shared Memory        Shared Memory 用量
  Pipeline Inflight    执行中的指令数

输出目录：

``` text
results/
  raw/
    benchmark_YYYYMMDD_HHMMSS.csv
  traces/
    warp_trace.csv
    instruction_trace.csv
    memory_trace.csv
  summary/
    simt_summary.json
```

所有结果应记录 Model Version、Config Version、Workload ID 和随机种子。

------------------------------------------------------------------------

# 15. 工程目录设计

``` text
D:\workspace\simt
|
+-- CMakeLists.txt
+-- README.md
|
+-- configs
|   +-- rtx4090_ad102.json
|   +-- simt_model_v0.json
|   +-- simt_model_v1.json
|
+-- include
|   +-- simt
|       +-- simt_types.h
|       +-- simt_ir.h
|       +-- thread_context.h
|       +-- warp_context.h
|       +-- scheduler.h
|       +-- scoreboard.h
|       +-- pipeline.h
|       +-- register_file.h
|       +-- memory.h
|       +-- simulator.h
|       +-- statistics.h
|
+-- src
|   +-- ir
|   +-- execution
|   +-- scheduler
|   +-- pipeline
|   +-- memory
|   +-- simulator
|
+-- benchmark
|   +-- hardware_cuda
|   |   +-- fma_latency.cu
|   |   +-- fma_ilp.cu
|   |   +-- fma_throughput.cu
|   |   +-- register_pressure.cu
|   |
|   +-- dsp_simd
|       +-- dsp_simd.c
|
+-- tests
|   +-- test_instruction.c
|   +-- test_thread_context.c
|   +-- test_warp.c
|   +-- test_scoreboard.c
|   +-- test_scheduler.c
|   +-- test_pipeline.c
|   +-- test_divergence.c
|
+-- tools
|   +-- run_model.ps1
|   +-- run_benchmark.ps1
|   +-- analyze_results.py
|
+-- results
|   +-- raw
|   +-- traces
|   +-- summary
|
+-- reports
    +-- hardware
    +-- cmodel
    +-- calibration
```

DSP 和 GPU 的实现保持独立；统一的是 Workload 描述、结果格式和分析方法。

------------------------------------------------------------------------

# 16. 推荐 C API

``` c
typedef struct SimtModel SimtModel;
typedef struct SimtProgram SimtProgram;

typedef enum {
    SIMT_STATUS_OK,
    SIMT_STATUS_ERROR,
    SIMT_STATUS_INVALID_CONFIG,
    SIMT_STATUS_OUT_OF_RESOURCES,
    SIMT_STATUS_DEADLOCK
} SimtStatus;

SimtModel *simt_model_create(
    const SimtConfig *config
);

SimtStatus simt_model_load_program(
    SimtModel *model,
    const SimtProgram *program
);

SimtStatus simt_model_launch(
    SimtModel *model,
    const SimtLaunchConfig *launch
);

SimtStatus simt_model_step(
    SimtModel *model
);

SimtStatus simt_model_run(
    SimtModel *model,
    uint64_t max_cycles
);

void simt_model_get_stats(
    const SimtModel *model,
    SimtStats *stats
);

void simt_model_destroy(
    SimtModel *model
);
```

建议支持：

``` c
typedef enum {
    SIMT_MODE_FUNCTIONAL,
    SIMT_MODE_CYCLE_APPROX
} SimtMode;
```

Functional Mode 验证指令语义；Cycle Approx Mode 模拟
Scheduler、Scoreboard、Pipeline 和 Event Queue。

------------------------------------------------------------------------

# 17. 开发里程碑

  里程碑   实现内容                      验收目标
  -------- ----------------------------- -----------------------------------
  M0       Functional SIMT Interpreter   16 / 32 Lane FMA 结果正确
  M1       Warp Instruction Management   Warp PC、Active Mask、Issue
  M2       Scheduler + Scoreboard        RAW Stall、多个 Warp 调度
  M3       FP32 Pipeline                 Latency、II、Completion
  M4       CTA / Occupancy               Register / Shared Memory 限制驻留
  M5       Divergence                    Branch Mask、Reconvergence
  M6       Memory Hierarchy              Coalescing、L1、L2、DRAM
  M7       Calibration                   与 RTX 4090 实测结果比较

## M0：第一版只实现八个核心模块

``` text
simt_ir.c
thread_context.c
warp_context.c
warp_scheduler.c
scoreboard.c
execution_pipeline.c
simulator.c
simt_stats.c
```

第一版指令：

-   MOV
-   FADD
-   FMUL
-   FFMA
-   EXIT

第一版验收：

1.  能执行 16 个 FP32 Lane 的 FMA。
2.  能执行完整 32-thread Warp。
3.  每个 Thread 有独立寄存器值。
4.  一条 Warp Instruction 作用于所有 Active Lanes。
5.  能识别 FMA 数据依赖。
6.  能区分 Latency 和 Initiation Interval。
7.  能管理多个 Warp 的 Ready / Stall。
8.  能输出模拟周期、Warp Instructions、Thread Instructions、FP32 FLOPs。

------------------------------------------------------------------------

# 18. 第一阶段 RTX 4090 实验与模型参数对应

  实验     硬件 Benchmark          产生的 C-Model 参数
  -------- ----------------------- ---------------------------------
  Day 01   Device Query            Device Config
  Day 02   CUDA → PTX → SASS       Instruction Metadata
  Day 03   Dependent FMA Chain     Pipeline Latency
  Day 04   Independent FMA / ILP   Pipeline Throughput
  Day 05   16 Lane / 32 Thread     Lane Mapping
  Day 06   Grid / Block Scaling    SM Distribution
  Day 07   Register Pressure       Register / Occupancy
  Day 08   Nsight Compute          Scheduler / Pipeline Statistics
  Day 09   FMA vs MUL + ADD        Instruction Semantics
  Day 10   Model Calibration       Initial Model Parameters

每个实验都要保存：

-   CUDA 源代码
-   编译命令
-   PTX
-   SASS
-   ptxas Register Usage
-   CUDA Event 测量
-   Nsight Compute 报告（适用时）
-   CSV 原始数据
-   Markdown 分析报告

------------------------------------------------------------------------

# 19. 参数来源和可信度管理

每个参数都应标记来源：

``` c
typedef enum {
    PARAM_PUBLIC_SPEC,
    PARAM_RUNTIME_QUERY,
    PARAM_HARDWARE_MEASURED,
    PARAM_MODEL_ASSUMPTION
} ParameterSource;
```

  参数                              来源
  --------------------------------- --------------------------------
  Warp Size = 32                    NVIDIA Public Spec
  SM Count = 128                    RTX 4090 Spec / Runtime
  FMA Latency                       Hardware Measured
  FMA Initiation Interval           Hardware Measured / Calibrated
  Scheduler Policy = RR             Model Assumption
  Cache Replacement = LRU           Model Assumption
  Register Allocation Granularity   待查证 / 待测

不要把公开架构事实、运行时查询、实测值和模型假设混在一起。

------------------------------------------------------------------------

# 20. 关键建模原则

1.  **不要把 Warp 当成宽 Vector Register。** Warp 是执行组织单位；每个
    Thread 有自己的寄存器状态。
2.  **不要把 Warp Size 当成物理 ALU 数量。** Warp Width、Issue
    Width、Execution Width 是不同参数。
3.  **Latency 不等于 Throughput。** 必须分别建模 Latency 和 Initiation
    Interval。
4.  **不要把 Scheduler 细节写死。** 调度策略必须可替换。
5.  **不要过早实现完整 PTX Parser。** 先建立自己的 SIMT IR。
6.  **不要过早实现 Cache。** 先完成指令管理和 FP32 Pipeline。
7.  **不要把模型假设当成 NVIDIA 内部实现事实。**
8.  **DSP SIMD 和 GPU SIMT 保持独立实现。** 只共享 Workload 和结果格式。
9.  **每个模型参数必须可追溯。** 保存来源、配置版本、校准日期。
10. **每次模型更新必须运行回归测试。**

------------------------------------------------------------------------

# 21. 第一版实施顺序建议

建议按以下顺序实际编码：

**第一步：建立 SIMT IR**

先能描述 `FFMA R4, R1, R2, R3`。

**第二步：建立 Thread / Warp Context**

每个 Thread 独立寄存器，Warp 统一 PC 和 Active Mask。

**第三步：建立 Warp Scheduler**

每个 SM 四个 Scheduler，第一版 Round-Robin。

**第四步：建立 Scoreboard**

依赖寄存器未 Ready 时禁止发射。

**第五步：建立 FP32 Pipeline**

分开管理 Latency、II、Inflight 和 Completion。

**第六步：建立 Cycle Engine**

每周期推进完成事件、Memory 响应、Scheduler 和 Pipeline。

**第七步：建立统计系统**

输出周期、指令、Lane 利用率、Stall、吞吐量。

完成这七步后，再扩展 CTA / Occupancy、Divergence 和 Memory Hierarchy。

------------------------------------------------------------------------

# 22. 官方参考资料

1.  [NVIDIA Ada GPU Architecture
    Whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)
    -   AD102、Ada SM、四个 Processing Partitions、FP32 Cores、Register
        File、L1/L2。
2.  [NVIDIA Ada Tuning
    Guide](https://docs.nvidia.com/cuda/ada-tuning-guide/)
    -   Occupancy、64K Registers / SM、48 Resident Warps、FP32
        Throughput、L1/Shared Memory。
3.  [CUDA Programming Guide - Compute
    Capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)
    -   CC 8.9 Warp Size、最大 Thread、Register 和 Shared Memory 参数。
4.  [CUDA Programming
    Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)
    -   Thread / Block / Grid、SIMT、Execution、Memory、Compiler。
5.  [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
    -   FMA、Register、Predicate、Branch、Memory Instructions。
6.  [CUDA Binary
    Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/)
    -   PTX / Cubin / SASS 提取和反汇编。
7.  [Nsight Compute Profiling
    Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
    -   Pipeline、Scheduler、Occupancy、Warp Stall、Memory Profiling。

------------------------------------------------------------------------

# 23. 结论

本项目的核心不是写一个 CUDA Kernel，也不是简单模拟 32 个 Thread 的加法。

真正要建立的是：

``` text
SIMT Program
    |
    v
Instruction IR
    |
    v
Thread Context
    |
    v
Warp Context
    |
    v
Warp Scheduler
    |
    v
Scoreboard
    |
    v
Execution Pipeline
    |
    v
Writeback / Completion
    |
    v
Cycle Statistics
```

第一版聚焦 FP32 FMA，把指令语义、Thread 状态、Warp 管理、依赖和 Pipeline
做正确。

第二版加入 CTA 资源管理和 Occupancy。

第三版加入 Divergence 和 Independent Thread Scheduling 近似模式。

第四版加入 Coalescing、L1、L2 和 DRAM。

最后用 RTX 4090 的真实 CUDA Benchmark 和 Nsight Compute 数据校准参数。

这样建立出来的 C-Model 才能持续迭代，也才能与 Hexagon HVX、Cadence
Vision DSP 的 SIMD 模型进行有意义的性能比较。
