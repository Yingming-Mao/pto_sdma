/**
 * @file device_prefetch.cpp
 * @brief SDMA Prefetch for Real Hardware (a2a3) via STARS SQ
 *
 * Implements AICPU-initiated SDMA prefetch by writing CMO PREFETCH SQEs
 * directly to the STARS submission queue and ringing the hardware doorbell.
 *
 * This is the same mechanism shmem uses from AICore, but simpler from AICPU
 * since we have direct memory access (no UB intermediary needed).
 *
 * The host sets up the STARS channel (creates device-only stream, runs
 * AclnnShmemSdmaStarsQuery to populate stars_channel_info_t in a workspace),
 * then passes the workspace pointer to AICPU via the Runtime struct.
 */

#include "aicpu/device_prefetch.h"
#include "aicpu/device_log.h"

#include <cstring>

// ============================================================================
// STARS SQE structures (from shmem: shmemi_device_sdma.h)
// These must match the hardware SQE format exactly.
// ============================================================================

struct stars_channel_flag_info_t {
    uint32_t flag;
    uint32_t totalQueueNum;
    uint8_t reserved[56];  // Align to 64 bytes
};

struct stars_channel_info_t {
    uint32_t sq_head;
    uint32_t sq_tail;
    uint64_t sq_base;        // SQ buffer base address in GM
    uint64_t sq_reg_base;    // SQ doorbell register base address
    uint32_t sq_depth;
    uint32_t sq_id;
    uint32_t cq_id;
    uint32_t logic_cq_id;
    uint64_t cqe_addr;
    uint32_t report_cqe_num;
    uint32_t stream_id;
    uint32_t dev_id;
    uint8_t reserved[4];    // Align to 64 bytes
};

struct stars_sdma_cmo_sqe_t {
    // Bytes 0-7: header
    uint8_t type : 6;
    uint8_t l1_lock : 1;
    uint8_t l1_unlock : 1;

    uint8_t ie : 2;
    uint8_t pre_p : 2;
    uint8_t post_p : 2;
    uint8_t wr_cqe : 1;
    uint8_t reserved_hdr : 1;

    uint16_t block_dim;
    uint16_t rt_streamid;
    uint16_t task_id;

    // Bytes 8-11
    uint32_t res3;

    // Bytes 12-15
    uint16_t res4;
    uint8_t kernel_credit;
    uint8_t ptr_mode : 1;
    uint8_t res5 : 7;

    // Bytes 16-19
    uint32_t opcode : 8;
    uint32_t ie2 : 1;
    uint32_t sssv : 1;
    uint32_t dssv : 1;
    uint32_t sns : 1;
    uint32_t dns : 1;
    uint32_t qos : 4;
    uint32_t sro : 1;
    uint32_t dro : 1;
    uint32_t partid : 8;
    uint32_t mpam : 1;
    uint32_t d2d_offset_flag : 1;
    uint32_t res6 : 3;

    // Bytes 20-27
    uint16_t src_streamid;
    uint16_t src_sub_streamid;
    uint16_t dst_streamid;
    uint16_t dst_sub_streamid;

    // Bytes 28-47
    uint32_t length;
    uint32_t src_addr_low;
    uint32_t src_addr_high;
    uint32_t dst_addr_low;
    uint32_t dst_addr_high;

    // Bytes 48-63
    uint32_t src_offset_low;
    uint32_t dst_offset_low;
    uint16_t src_offset_high;
    uint16_t dst_offset_high;
    uint32_t res_last[1];
};

static_assert(sizeof(stars_sdma_cmo_sqe_t) == 64, "CMO SQE must be 64 bytes");
static_assert(sizeof(stars_channel_flag_info_t) == 64, "Flag info must be 64 bytes");

// ============================================================================
// Constants
// ============================================================================

static constexpr uint8_t STARS_SQE_TYPE_SDMA = 11;
static constexpr uint8_t CMO_OPCODE_PREFETCH = 6;
static constexpr uint8_t DEFAULT_KERNEL_CREDIT = 254;

// ============================================================================
// State
// ============================================================================

static bool g_prefetch_enabled = false;
static volatile stars_channel_info_t* g_channel_info = nullptr;

// ============================================================================
// Implementation
// ============================================================================

static void fill_cmo_prefetch_sqe(volatile stars_sdma_cmo_sqe_t* sqe,
                                   uint64_t src_addr, uint32_t length,
                                   uint16_t stream_id, uint16_t task_id)
{
    // Zero the SQE first
    memset(const_cast<stars_sdma_cmo_sqe_t*>(sqe), 0, sizeof(stars_sdma_cmo_sqe_t));

    // Header
    sqe->type = STARS_SQE_TYPE_SDMA;
    sqe->rt_streamid = stream_id;
    sqe->task_id = task_id;
    sqe->kernel_credit = DEFAULT_KERNEL_CREDIT;

    // CMO prefetch opcode
    sqe->opcode = CMO_OPCODE_PREFETCH;
    sqe->length = length;

    // Source address
    sqe->src_addr_low  = static_cast<uint32_t>(src_addr & 0xFFFFFFFFu);
    sqe->src_addr_high = static_cast<uint32_t>((src_addr >> 32) & 0xFFFFFFFFu);

    // SDMA config (from shmem: qos=6, partid=63 for 910B)
    sqe->qos = 6;
    sqe->partid = 63;
    sqe->sssv = 1;
    sqe->dssv = 1;
    sqe->sns = 1;
    sqe->dns = 1;
}

void aicpu_prefetch_init(void* sdma_workspace)
{
    g_prefetch_enabled = false;
    g_channel_info = nullptr;

    if (sdma_workspace == nullptr) {
        DEV_ALWAYS("SDMA prefetch: disabled (no workspace provided)");
        return;
    }

    // Channel info is located after the flag info in the workspace
    // Layout: [stars_channel_flag_info_t (64B)] [stars_channel_info_t[0]] [stars_channel_info_t[1]] ...
    uint8_t* base = static_cast<uint8_t*>(sdma_workspace);
    g_channel_info = reinterpret_cast<volatile stars_channel_info_t*>(
        base + sizeof(stars_channel_flag_info_t));

    // Validate the channel info
    if (g_channel_info->sq_base == 0 || g_channel_info->sq_reg_base == 0 || g_channel_info->sq_depth == 0) {
        DEV_ALWAYS("SDMA prefetch: disabled (channel info not initialized: sq_base=%llu sq_reg=%llu depth=%u)",
                   (unsigned long long)g_channel_info->sq_base,
                   (unsigned long long)g_channel_info->sq_reg_base,
                   g_channel_info->sq_depth);
        g_channel_info = nullptr;
        return;
    }

    g_prefetch_enabled = true;
    DEV_ALWAYS("SDMA prefetch: enabled (sq_base=0x%llx sq_reg=0x%llx depth=%u stream=%u)",
               (unsigned long long)g_channel_info->sq_base,
               (unsigned long long)g_channel_info->sq_reg_base,
               g_channel_info->sq_depth,
               g_channel_info->stream_id);
}

void aicpu_prefetch_deinit()
{
    g_prefetch_enabled = false;
    g_channel_info = nullptr;
}

void aicpu_prefetch_tensor(void* addr, size_t size, int thread_idx)
{
    (void)thread_idx;

    if (!g_prefetch_enabled || addr == nullptr || size == 0) {
        return;
    }

    volatile stars_channel_info_t* ch = g_channel_info;

    // Read current sq_tail
    uint32_t sq_tail = ch->sq_tail;

    // Calculate SQE slot address
    volatile stars_sdma_cmo_sqe_t* sqe = reinterpret_cast<volatile stars_sdma_cmo_sqe_t*>(ch->sq_base);
    sqe += (sq_tail % ch->sq_depth);

    // Fill the CMO prefetch SQE
    uint16_t task_id = static_cast<uint16_t>(sq_tail - ch->sq_head);
    fill_cmo_prefetch_sqe(sqe, reinterpret_cast<uint64_t>(addr),
                          static_cast<uint32_t>(size),
                          static_cast<uint16_t>(ch->stream_id), task_id);

    // Advance sq_tail
    uint32_t new_tail = (sq_tail + 1) % ch->sq_depth;

    // Memory barrier: ensure SQE is fully written before doorbell
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // Ring doorbell: write new sq_tail to sq_reg_base + 8
    volatile uint32_t* doorbell = reinterpret_cast<volatile uint32_t*>(ch->sq_reg_base + 8);
    *doorbell = new_tail;

    // Update sq_tail in channel info
    ch->sq_tail = new_tail;
}

bool aicpu_prefetch_available()
{
    return g_prefetch_enabled;
}
