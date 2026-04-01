/**
 * Larger BGEMM orchestration for the tensormap_and_ringbuffer runtime.
 *
 * Same kernel mix as bgemm:
 *   - Cube core GEMM tile
 *   - Vector core tile accumulation
 *
 * This variant increases task count and working set to reduce small-case noise.
 */

#include <stddef.h>
#include <stdint.h>

#include "pto_orchestration_api.h"

#define FUNC_GEMM_TILE 0
#define FUNC_TILE_ADD  1

static constexpr int TILE = 64;
static constexpr int GRID_M = 6;
static constexpr int GRID_K = 6;
static constexpr int GRID_N = 6;
static constexpr int BATCH = 2;

static constexpr uint64_t TILE_ELEMS = TILE * TILE;

#define ARG_PTR_A   0
#define ARG_PTR_B   1
#define ARG_PTR_C   2
#define ARG_SIZE_A  3
#define ARG_SIZE_B  4
#define ARG_SIZE_C  5

extern "C" {

__attribute__((visibility("default")))
PTO2OrchestrationConfig aicpu_orchestration_config(uint64_t* args, int arg_count) {
    (void)args;
    (void)arg_count;
    return PTO2OrchestrationConfig{
        .expected_arg_count = 6,
    };
}

__attribute__((visibility("default")))
void aicpu_orchestration_entry(PTO2Runtime* rt, uint64_t* args, int arg_count) {
    (void)arg_count;
    pto2_rt_init_tensor_pool(rt);

    void* dev_A = (void*)(uintptr_t)args[ARG_PTR_A];
    void* dev_B = (void*)(uintptr_t)args[ARG_PTR_B];
    void* dev_C = (void*)(uintptr_t)args[ARG_PTR_C];
    size_t size_A = (size_t)args[ARG_SIZE_A];
    size_t size_B = (size_t)args[ARG_SIZE_B];
    size_t size_C = (size_t)args[ARG_SIZE_C];

    LOG_INFO(rt, "[bgemm_large_orch] Grid: %dx%dx%d, Batch: %d, Tile: %d",
                  GRID_M, GRID_K, GRID_N, BATCH, TILE);

    uint64_t ext_A_shapes[1] = {size_A / sizeof(float)};
    Tensor ext_A = make_tensor_external(dev_A, ext_A_shapes, 1, DataType::FLOAT32);
    uint64_t ext_B_shapes[1] = {size_B / sizeof(float)};
    Tensor ext_B = make_tensor_external(dev_B, ext_B_shapes, 1, DataType::FLOAT32);
    uint64_t ext_C_shapes[1] = {size_C / sizeof(float)};
    Tensor ext_C = make_tensor_external(dev_C, ext_C_shapes, 1, DataType::FLOAT32);

    uint64_t tile_shapes[1] = {TILE_ELEMS};

    for (int batch = 0; batch < BATCH; batch++) {
        for (int m_idx = 0; m_idx < GRID_M; m_idx++) {
            for (int n_idx = 0; n_idx < GRID_N; n_idx++) {
                PTO2_SCOPE(rt) {
                    uint64_t c_elem_offset =
                        ((uint64_t)batch * GRID_M * GRID_N +
                         (uint64_t)m_idx * GRID_N +
                         (uint64_t)n_idx) * TILE_ELEMS;
                    uint64_t c_view_offsets[1] = {c_elem_offset};
                    Tensor C_view = ext_C.view(tile_shapes, c_view_offsets);

                    for (int k_idx = 0; k_idx < GRID_K; k_idx++) {
                        uint64_t a_elem_offset =
                            ((uint64_t)batch * GRID_M * GRID_K +
                             (uint64_t)m_idx * GRID_K +
                             (uint64_t)k_idx) * TILE_ELEMS;
                        uint64_t b_elem_offset =
                            ((uint64_t)batch * GRID_K * GRID_N +
                             (uint64_t)k_idx * GRID_N +
                             (uint64_t)n_idx) * TILE_ELEMS;

                        uint64_t a_view_offsets[1] = {a_elem_offset};
                        Tensor A_view = ext_A.view(tile_shapes, a_view_offsets);
                        uint64_t b_view_offsets[1] = {b_elem_offset};
                        Tensor B_view = ext_B.view(tile_shapes, b_view_offsets);
                        Tensor P = make_tensor(tile_shapes, 1, DataType::FLOAT32);

                        PTOParam params_gemm[] = {
                            make_input_param(A_view),
                            make_input_param(B_view),
                            make_output_param(P),
                        };
                        pto2_rt_submit_task(rt, FUNC_GEMM_TILE, PTO2_WORKER_CUBE,
                                           params_gemm, 3);

                        PTOParam params_add[] = {
                            make_inout_param(C_view),
                            make_input_param(P),
                        };
                        pto2_rt_submit_task(rt, FUNC_TILE_ADD, PTO2_WORKER_VECTOR,
                                           params_add, 2);
                    }
                }
            }
        }
    }

    LOG_INFO(rt,
             "[bgemm_large_orch] Submitted tasks for %d batches, %dx%d output tiles, %d K steps each",
             BATCH, GRID_M, GRID_N, GRID_K);
}

}  // extern "C"
