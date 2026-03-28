# 双缓冲下发机制（AICPU→AICore）汇报版 v2

## 先回答你最关心的四个问题

1. 当前逻辑不是在 `FIN` 后才开始准备下一个 payload。
2. AICPU 写 `DATA_MAIN_BASE` 只是“指令寄存器”，真正下发内容是 `PTO2DispatchPayload`。
3. 你的收益来自“把 `build_pto2_payload` 的一部分挪到前面做”，不是功能改动本身。
4. 收益是存在的，但幅度不大，属于控制面收敛，短链路下更像噪声敏感的提升。

---

## 1）核心澄清：并不只是“只传 payload”，是“payload+地址编码”

`PTO2DispatchPayload` 包含完整任务上下文，不是只传一个 id。  
关键字段在：
[src/runtime/tensormap_and_ringbuffer/runtime/pto2_dispatch_payload.h](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/runtime/pto2_dispatch_payload.h)

写法是：
- `task_id`
- `kernel_id`
- `function_bin_addr`
- `num_args + args[]`

AICPU 通过 `DATA_MAIN_BASE` 告诉 AICore：
- 取哪个 `task_id`
- 取哪一个 payload 槽位（0/1）

AICore 解码逻辑在：
[src/runtime/tensormap_and_ringbuffer/aicore/aicore_executor.cpp](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/aicore/aicore_executor.cpp:73)

AICPU 下发写法在：
- `build_pto2_payload`：[src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp:553)
- `issue_dispatch`：[src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp:677)

你看到的编码式样是：
`(task_id << 1) | payload_idx`，再 `+1` 写寄存器避免 `0` 被当空值。

---

## 2）什么时候把下一任务“提前写”下去

现在不是 `FIN` 才写下一个，而是“空转/重叠”时机。  
在调度主循环里有两段相关逻辑（同一轮里）：

- **Phase 2a（预写）**：对仍在运行的 core（`executing_task_ids_[core] != INVALID`）提前取一条 ready 任务并写到备用槽（`next_idx = 1 - s_current_payload_index[core]`）。  
  代码：[src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp:911)

- **Phase 2（派发）**：仅当 `COND` 显示 FIN 且 `executing` 空闲时，优先使用刚预写的 payload；没有预写再走原有 pop+build+write。  
  代码：[src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp](/inspire/sj-ssd/project/hardware-native-ai-system/maoyingming-253208110273/simpler-PTO/src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp:928)

用一句话：  
**“当前任务算时，预写下一任务；前一任务结束，直接切换 payload 发起下一次执行。”**

新增状态变量：
- `prefetch_valid_`
- `prefetch_task_id_`
- `prefetch_payload_idx_`
- 每核双槽缓冲 `s_pto2_payload_per_core[core][2]`
- 当前使用槽 `s_current_payload_index[core]`

---

## 3）你问的“竞争点”到底是什么

有两类竞争会决定收益：

1. **队列竞争**（ready_q 锁）  
   任务要先弹出，弹出的时间受到 `ready_pop` 的锁等待影响。

2. **下发时间竞争（调度段内）**  
   在核心空闲瞬间，若只做 FIN 判定+`write_reg`，那很好；若还要额外 `build_pto2_payload`，则会拖长 `dispatch`。

双缓冲把第二类竞争在多数时候分摊到前面的“核心运行期”，因此可减少空闲窗口里的阻塞。

---

## 4）“头开销”定义与收益链路

把“头开销”放到你这个版本里理解为：

- 调度器到 `COND` FIN 的控制面动作（队列出队、payload 构建、寄存器写、锁等待、perf 打点）
- 并不包括 kernel 真正计算时间

对应观察：
- `dispatch`、`scan`、`lock wait`、`lock hold` 下降，表示控制面更顺
- `orchestrator` 指标下降表示下发路径与依赖调度协同更顺
- `overlap hit%` 不变（100%）意味着优化没改 TensorMap 命中策略，只改了下发链路

---

## 5）对比结论（基于你跑的样本）

### 首次两目录对比（你贴的日志）

- `orch total(us)`：`32.120 -> 29.360`（-8.6%）
- `scheduler total(us)`：`869.000 -> 806.000`（-7.2%）
- `dispatch us`：`775.000 -> 728.000`（-6.1%）
- `lock wait us`：`258.000 -> 239.000`（-7.4%）
- `lock hold us`：`141.000 -> 122.000`（-13.5%）
- `overlap hit%`：`100.00 -> 100.00`（不变）

### 20 次重复聚合（你贴的统计）

- `scheduler total(us)`：`865.900 -> 842.200`（-2.7%）
- `dispatch us`：`779.850 -> 756.800`（-2.9%）
- `lock wait us`：`307.750 -> 296.250`（-3.5%）
- `orch total(us)`：`33.152 -> 31.442`（-4.6%）
- `overlap hit%`：`100.00 -> 100.00`（不变）

`complete` 与 `scan%` 的单项抖动不直接否定优化，建议继续跑更大样本统计置信度。

---

## 6）一句话汇报模板（中文）

“本次改造在 AICPU→AICore PTO2 下发路径加了每核两槽双缓冲。AICPU 在任务仍在执行时提前构建下一任务到备用槽，核心 FIN 后只做极短的 `write_reg` 切换。对比基线，调度面（尤其 dispatch、lock、scheduler total）下降，重叠命中率无变化，说明优化是控制面有效而未改正确性策略。”

## 7）英文汇报模板（可复用）

`We implemented per-core two-slot prefetching in PTO2 AICPU→AICore dispatch. Instead of waiting for FIN and then building next payload inline, AICPU writes next-task payload into the alternate slot during in-flight execution. When the core becomes FIN and idle, dispatch uses pre-built payload and only performs register-side handoff.`

`Observed effect: control-plane latency improves (dispatch/scheduler/lock reduced) while TensorMap overlap remains 100%, indicating functional behavior is unchanged but dispatch throughput is smoother.`

---

## 8）对工程交接的建议动作

1. 保留现有 baseline 与双缓冲两套对比可复用：基线只做纯流程跑通，双缓冲保留 prefetch 与 slot 位控制。
2. 让 `run_compare_tensormap_two_dirs.sh` 每次对比都固定采样 >20 次并输出均值/方差。
3. 若再做收益复盘，优先收集：
   - `dispatch` 分解（queue hit/miss、build_time、reg_write）
   - `ready queue` 平均深度与 `ready_pop_steal` 比例
   - `complete` 及其抖动尾数（95/99 分位）

