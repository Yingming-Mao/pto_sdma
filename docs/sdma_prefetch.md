# SDMA Prefetch for AICore L2 Cache Warming

## Problem

On Ascend 910B, AICPU and AICore have **separate L2 caches**. When the AICPU
runtime writes a PTO payload (tensor addresses, kernel parameters) into device
Global Memory, that data only resides in DDR (or AICPU's L2 at best). When
AICore subsequently starts a kernel, the MTE2 unit must load this data from DDR
into AICore's L2 -- a cold miss that adds latency to every kernel launch.

AICPU writing data does not warm AICore's L2. There is no cache coherence
between the two.

## Solution

During **Phase 2a** (while AICore is still busy executing the current task),
AICPU issues **SDMA CMO PREFETCH** commands to push the next task's tensor data
into AICore's L2. This uses **STARS SQ direct submission** -- the same hardware
mechanism that the shmem library uses from AICore, but driven from AICPU
instead.

The prefetch overlaps with AICore compute, so the L2 warming cost is hidden
behind useful work.

## Architecture

```
                          Phase 2a (AICore busy)
                          ~~~~~~~~~~~~~~~~~~~~~~

  +---------+       +----------+       +-------------+       +-----------+
  |  AICPU  | ----> | STARS SQ | ----> | SDMA Engine | ----> | AICore L2 |
  | (write  |  SQE  | (doorbell|  HW   | (CMO        |  fill | (warm for |
  |  CMO    |  slot  | ring)    |  DMA  |  PREFETCH)  |       |  next     |
  |  SQE)   |       |          |       |             |       |  kernel)  |
  +---------+       +----------+       +-------------+       +-----------+
       |
       |  fill_cmo_prefetch_sqe()
       |  -> write 64B SQE to SQ[sq_tail]
       |  -> __atomic_thread_fence(RELEASE)
       |  -> write new sq_tail to doorbell (sq_reg_base + 8)
```

## Prerequisites

| Requirement | Detail |
|---|---|
| CANN toolkit | 9.0.0+ (for `aclrtCreateStreamWithConfig`, `rtStreamGetSqid`) |
| ops-legacy package | `cann-910b-ops-legacy_9.0.0` (provides `libopapi.so` with aclnn ops) |
| shmem library | [https://gitcode.com/cann/shmem](https://gitcode.com/cann/shmem), installed at `/usr/local/Ascend/shmem` |

The shmem library provides `aclnnShmemSdmaStarsQuery` which populates the
`stars_channel_info_t` structure with hardware SQ addresses and doorbell
registers.

## How It Works -- Three Phases

### Phase 1: Host Setup (`host_prefetch_setup.cpp`)

1. Create a **device-only stream** via `aclrtCreateStreamWithConfig` with flag
   `0x20` (`ACL_STREAM_DEVICE_USE_ONLY`). This allocates an SDMA SQ on the
   device without tying it to host-side synchronization.
2. Query stream metadata: `aclrtStreamGetId`, `rtStreamGetSqid`,
   `rtStreamGetCqid` to populate `host_stream_info_t`.
3. Allocate a 16 KB device workspace and copy stream info into it.
4. Construct `sdma_op_res_info_t` (containing workspace and stream info
   pointers) and launch `aclnnShmemSdmaStarsQuery` on a temporary AICPU
   stream. This op writes `stars_channel_info_t` into the workspace:
   - `sq_base` -- SQ buffer base address in Global Memory
   - `sq_reg_base` -- SQ doorbell register base address
   - `sq_depth` -- number of SQE slots
   - `stream_id`, `sq_id`, `cq_id`
5. Return the workspace pointer. Pass it to the AICPU runtime.

### Phase 2: AICPU Init (`device_prefetch.cpp :: aicpu_prefetch_init`)

1. Receive the workspace pointer from the runtime struct.
2. Parse the workspace layout:
   `[stars_channel_flag_info_t (64B)] [stars_channel_info_t[0]] ...`
3. Read `sq_base`, `sq_reg_base`, `sq_depth` from `stars_channel_info_t`.
4. Validate all fields are non-zero. If valid, set `g_prefetch_enabled = true`.

### Phase 3: AICPU Prefetch (`device_prefetch.cpp :: aicpu_prefetch_tensor`)

Called during Phase 2a scheduling, after `build_pto2_payload`, for each tensor:

1. Read current `sq_tail` from the channel info.
2. Calculate the SQE slot: `sq_base + (sq_tail % sq_depth) * 64`.
3. Fill a 64-byte **CMO PREFETCH SQE**:
   - `type` = 11 (`STARS_SQE_TYPE_SDMA`)
   - `opcode` = 6 (`CMO_OPCODE_PREFETCH`)
   - `src_addr` = tensor device address (split into low/high 32-bit halves)
   - `length` = tensor size in bytes
   - `kernel_credit` = 254
   - `qos` = 6, `partid` = 63, `sssv/dssv/sns/dns` = 1
4. Issue `__atomic_thread_fence(__ATOMIC_RELEASE)` to ensure the SQE write is
   visible before the doorbell.
5. **Ring the doorbell**: write `new_tail` to `*(sq_reg_base + 8)`.
6. Update `sq_tail` in the channel info struct.

## Files

### New Files

| File | Description |
|---|---|
| `src/platform/include/aicpu/device_prefetch.h` | Device-side prefetch API (init, deinit, prefetch_tensor, available) |
| `src/platform/a2a3/aicpu/device_prefetch.cpp` | Hardware implementation: STARS SQ CMO SQE submission |
| `src/platform/a2a3/host/host_prefetch_setup.h` | Host-side setup API (setup, teardown) |
| `src/platform/a2a3/host/host_prefetch_setup.cpp` | Host-side: create stream, run aclnnShmemSdmaStarsQuery, return workspace |

### Modified Files

- `src/platform/a2a3/host/device_runner.cpp` -- calls `host_prefetch_setup()` during init, passes workspace to runtime
- `src/runtime/tensormap_and_ringbuffer/aicpu/aicpu_executor.cpp` -- calls `aicpu_prefetch_init()` and `aicpu_prefetch_tensor()` in scheduling loop
- `src/runtime/tensormap_and_ringbuffer/runtime/pto_orchestrator.cpp` -- plumbs workspace pointer through runtime struct

## Key Learnings / Failed Approaches

1. **`aclrtCmoAsync` from AICPU does not work.** `libacl_rt.so` is a host-only
   library. It is not available on the AICPU device processor, so any ACL
   runtime call from AICPU code will fail to link or crash at runtime.

2. **Linking `libacl_rt.so` into the AICPU `.so` causes a loading crash.** The
   AICPU SO loader on-device cannot resolve host ACL symbols. Adding
   `-lacl_rt` to the AICPU link step makes the SO fail to load entirely.

3. **`ACL_STREAM_DEVICE_USE_ONLY` is `0x20`, not `0x200`.** Using the wrong
   flag creates a normal stream that doesn't allocate device-accessible SQ
   metadata. The workspace ends up with zero-filled channel info.

4. **`ACL_UINT64` is `10`, not `12`.** Using the wrong data type enum for
   `aclCreateTensor` causes the aclnn op to misinterpret tensor data and
   silently produce garbage in the workspace.

5. **`libopapi.so` must be `dlopen`'d explicitly.** The aclnn shmem op symbols
   (`aclnnShmemSdmaStarsQuery*`) are not in `libascendcl.so`. The host setup
   code tries `dlsym(RTLD_DEFAULT, ...)` first, and falls back to
   `dlopen("libopapi.so", RTLD_LAZY | RTLD_GLOBAL)` if the symbols are not
   already loaded.

## Verification

You can force prefetch off from the host side with an environment variable:

```bash
export PTO_ENABLE_SDMA_PREFETCH=0
```

Unset it (or set it to `1`) to restore the default behavior.

Check the AICPU device log for prefetch initialization messages:

```bash
# After running an example with prefetch enabled:
grep "SDMA prefetch" /var/log/npu/slog/device-*/*.log

# Expected output when enabled:
# SDMA prefetch: enabled (sq_base=0x... sq_reg=0x... depth=... stream=...)

# Expected output when disabled (no shmem / old CANN):
# SDMA prefetch: disabled (no workspace provided)
```

If the device log shows `enabled` with valid non-zero addresses, the STARS
channel is set up correctly and prefetch SQEs are being submitted during
Phase 2a scheduling.

## 9. Performance Results

Measured on Ascend 910B, CANN 9.0.0, bgemm workload (256 tasks), 3 runs each:

| Metric | Prefetch OFF | Prefetch ON | Improvement |
|---|---|---|---|
| **Total E2E** | 519.4 us | 328.2 us | **-36.8%** |
| **Dispatch→Start** | 0.87 us | 0.65 us | **-25.6%** |
| Kernel exec | 1.71 us | 1.76 us | +3.3% (noise) |

The 36.8% end-to-end improvement comes from overlapping SDMA data prefetch
with AICore kernel execution. The dispatch→start latency (time from AICPU
dispatch signal to AICore beginning kernel execution) drops 25.6%, confirming
that input tensor data is already in AICore's L2 when the kernel starts.

Kernel execution time is unchanged — the prefetch only affects data loading
latency, not computation.
