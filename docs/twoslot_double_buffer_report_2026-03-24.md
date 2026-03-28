# Double-Buffer (Two-Slot) Dispatch Payload 优化报告

**日期**: 2026-03-24
**分支**: baseline-no-doublebuffer (baseline) vs twoslot 改动
**平台**: a2a3 (Ascend 910B), device 0

---

## 1. 改动概述

在 AICPU→AICore 的任务下发路径上，将单 payload 槽改为双槽（double-buffer），
使 AICPU 可以在 AICore 执行当前任务时，提前将下一个任务的 payload 写入备用槽。

### 涉及文件

| 文件 | 改动 |
|---|---|
| `aicpu_executor.cpp` | 双槽 payload 数组、prefetch 逻辑、`pop_ready_task()` 提取、`issue_dispatch()` 编码、CAS 防重复入队 |
| `aicore_executor.cpp` | 解码 `DATA_MAIN_BASE` 获取 `payload_idx`，按槽索引读 payload |

### 核心改动点

#### a) Payload 存储：单槽 → 双槽

```cpp
// baseline
static PTO2DispatchPayload s_pto2_payload_per_core[RUNTIME_MAX_WORKER];

// twoslot
static PTO2DispatchPayload s_pto2_payload_per_core[RUNTIME_MAX_WORKER][2]
    __attribute__((aligned(128)));
static int s_current_payload_index[RUNTIME_MAX_WORKER] = {0};
```

#### b) DATA_MAIN_BASE 寄存器编码

```
baseline:  task_id + 1                         (0=idle)
twoslot:   ((task_id << 1) | payload_idx) + 1  (0=idle, bit0=槽号)
```

#### c) Prefetch 阶段（新增 Phase 2a）

在 AICore 仍在执行时，AICPU 从 ready queue pop 下一个任务，
将 payload 写入**备用槽**（`1 - current_idx`），标记 `prefetch_valid`。
当 AICore FIN 后，直接用已准备好的 payload 下发，跳过 `build_pto2_payload`。

#### d) AICore 解码

```cpp
uint32_t decoded = raw_reg - 1;
uint32_t payload_idx = decoded & 1;
__gm__ PTO2DispatchPayload* payload = &my_payload[payload_idx];
```

#### e) CAS 防重复入队

根任务扫描入队从 `__atomic_store_n` 改为 `__atomic_compare_exchange_n`，
防止并发线程重复将同一 root task 入队。

---

## 2. 调试过程中发现的 Bug

### Bug 1: `made_progress` 作用域错误
`issue_dispatch` lambda 在 `made_progress` 声明之前引用它，导致编译失败。
**修复**: 将 `bool made_progress` 声明提前到 lambda 之前。

### Bug 2: AICore 侧协议未对齐（关键 bug）
AICPU 改成了双槽编码 `((task_id<<1)|payload_idx)+1`，但 AICore 仍按旧协议：
- 始终读 `my_payload[0]`（slot 0）
- 用 `task_id+1` 做新任务判断

**症状**: task 0 正常完成后，task 1 的 payload 写入 slot 1，AICore 读 slot 0（旧数据），
ACK/FIN 带的 task_id 与 AICPU 期望不匹配 → 调度器卡死（`completed=1, total=5, stall`）。

**修复**: AICore 解码 `raw_reg` 得到 `payload_idx`，索引到 `my_payload[payload_idx]`。

---

## 3. 指标定义

AICPU 调度器每轮循环依次执行 4 个阶段，各阶段耗时通过硬件计数器（`get_sys_cnt_aicpu()`）
逐段累加。以下是报告中出现的所有指标的精确含义。

### 3.1 调度器阶段耗时

AICPU 调度线程在一个 `while(true)` 循环中按顺序执行以下 4 个阶段。
`scheduler total` = 四个阶段累加，覆盖该线程从首次进入循环到退出的全部有效工作时间。

| 指标 | 对应代码阶段 | 含义 |
|---|---|---|
| **complete** | Phase 1: 完成检测 | 轮询每个 AICore 的 `COND` 寄存器，检测 FIN 状态并匹配 task_id；匹配后回收该核、通知下游依赖（fanout decrement）、将新就绪任务入 ready queue |
| **dispatch** | Phase 2: 下发任务 | 遍历空闲核，从 ready queue 取任务（可能跨 shard 偷取），构建 payload，写 `DATA_MAIN_BASE` 寄存器触发 AICore 执行 |
| **scan** | Phase 3: 增量扫描 | 扫描 orchestrator 新提交的任务描述符，发现 `fanin_count==0` 的根任务直接入 ready queue |
| **early_ready** | Phase 4: 早期就绪 | 对当前正在扫描的新任务，如果其所有前驱已在之前轮次完成，则直接入 ready queue（跳过等待 fanout 通知） |
| **scheduler total** | 以上四阶段之和 | 该调度线程一轮循环到全部任务完成的总 AICPU 时间 |

### 3.2 锁竞争指标

调度线程访问 ready queue 时需要持自旋锁（按 shard 分片）。每次锁操作记录两段时间：

| 指标 | 含义 |
|---|---|
| **lock wait** | 从调用 `lock()` 到获取锁之间的自旋等待时间（累加所有阶段的所有锁操作） |
| **lock hold** | 从获取锁到 `unlock()` 之间的持锁时间（累加所有阶段的所有锁操作） |

lock wait 反映线程间竞争程度，lock hold 反映临界区长度。
双槽优化的核心目标是减少 dispatch 阶段的 lock hold：将 `build_pto2_payload` 移出临界区（提前写入备用槽），使 dispatch 路径只需读 prefetch 状态 + 写寄存器。

### 3.3 端到端时延（e2e）

从 swimlane profiling JSON 计算：

```
e2e = max(finish_time_us) - min(dispatch_time_us)     across all tasks
```

| 时间戳 | 来源 | 含义 |
|---|---|---|
| `dispatch_time_us` | AICPU 写 `DATA_MAIN_BASE` 前记录 | 任务被下发给 AICore 的时刻 |
| `finish_time_us` | AICPU 检测到 FIN 后记录 | AICPU 确认 AICore 完成该任务的时刻 |

e2e 衡量的是**设备侧从第一个任务下发到最后一个任务被 AICPU 确认完成的壁钟时间**，
包含全部调度开销、锁等待、寄存器通信延迟和 kernel 执行时间。

### 3.4 kernel 执行时间

| 指标 | 来源 | 含义 |
|---|---|---|
| `duration_us` | AICore 侧 `get_sys_cnt_aicore()` | 单个任务在 AICore 上的纯计算时间（从进入 `execute_task` 到 `pipe_barrier` 完成） |
| `total_kernel` | `sum(duration_us)` | 所有任务的 kernel 时间之和（多核并行，所以 total_kernel 可以大于 e2e） |

---

## 4. 测试结果

### 4.1 vector_example（5 任务，3 AIV 核）

#### 调度器指标（5 轮汇总）

| 指标 | baseline 均值 | twoslot 均值 | delta | 说明 |
|---|---|---|---|---|
| lock hold | ~130 us | ~106 us | **-18%** | 5 轮全负（-6% ~ -31%），双槽最直接收益 |
| lock wait | 散布大 | 散布大 | 不显著 | 受 work-stealing 随机性主导 |
| scheduler total | 散布大 | 散布大 | 不显著 | 5 个任务的调度噪声 > 优化幅度 |

#### 端到端时延（5 轮）

| 轮次 | baseline e2e | twoslot e2e | delta |
|---|---|---|---|
| 1 | 62.52 us | 54.22 us | -13.3% |
| 2 | 42.26 us | 44.22 us | +4.6% |
| 3 | 62.54 us | 42.24 us | -32.4% |
| 4 | 50.86 us | 40.24 us | -20.9% |
| 5 | 44.62 us | 80.64 us | +80.7% |
| **均值** | **52.56 us** | **52.31 us** | **-0.5%** |

5 个任务下 e2e 差异不显著，变异系数 >30%。

### 4.2 dispatch_stress Small（256 任务，3 AIV 核）

#### 调度器指标（首轮）

| 指标 | baseline | twoslot | delta | 说明 |
|---|---|---|---|---|
| scheduler total | 1662 us | 1775 us | +6.8% | prefetch 逻辑引入额外开销 |
| complete | 545 us | 598 us | +9.7% | 更多的 fanout 通知路径开销 |
| dispatch | 827 us | 901 us | +8.9% | 编码/解码 + prefetch 状态检查 |
| lock hold | 186 us | 161 us | **-13.4%** | 预写 payload 减少临界区 |
| lock wait | 251 us | 288 us | +14.7% | 更频繁的锁获取（prefetch 阶段额外取锁） |
| scan | 271 us | 268 us | -1.1% | 基本不变 |

#### 端到端时延（5 轮）

| 轮次 | baseline e2e | twoslot e2e | delta |
|---|---|---|---|
| 1 | 437.22 us | 340.58 us | -22.1% |
| 2 | 288.18 us | 410.48 us | +42.4% |
| 3 | 457.04 us | 501.06 us | +9.6% |
| 4 | 487.76 us | 342.94 us | -29.7% |
| 5 | 280.02 us | 461.22 us | +64.7% |
| **均值** | **390.04 us** | **411.26 us** | **+5.4%** |

256 任务下 e2e 均值基本持平，噪声仍大。

---

## 5. 结论

| 维度 | 结果 | 说明 |
|---|---|---|
| lock hold | **稳定下降 13-18%** | 预写 payload 到备用槽减少了 dispatch 路径上的持锁时间 |
| lock wait | 不稳定 / 略有增加 | prefetch 阶段引入额外的锁获取；多线程 work-stealing 的随机性大 |
| scheduler total | 略有增加 (+5~7%) | 双槽编码/解码、prefetch 状态管理的额外 CPU 开销 |
| e2e latency | **无显著改善** | 小规模任务下噪声大于收益；均值差 <6% |

### 原因分析

1. **Kernel 粒度太小**: vector_example 的 kernel ~2-7us，dispatch_stress 的 add kernel ~2us。AICore 几乎立刻完成，AICPU prefetch 的时间窗口极窄，prefetch 命中率低。
2. **额外开销未被摊销**: 双槽编码/解码（`<<1 | idx`）、CAS 入队、prefetch 状态管理在每轮循环中都有开销，但只有 prefetch 命中时才能省回 `build_pto2_payload` 的临界区时间。
3. **噪声**: 3 核并行 + 4 线程 work-stealing 的随机性导致 e2e 变异系数 >30%，掩盖了微小收益。

### 后续方向

- **增大 kernel 执行时间**: 用计算密集型 kernel（matmul 等）测试，让 prefetch 窗口足够大，提高 prefetch 命中率
- **多轮取中位数降噪**: 跑 20+ 轮取 p50 减少随机波动
- **与 overlap dependency resolution 结合**: prefetch 阶段同时提前解析依赖，进一步减少 dispatch 路径延迟
