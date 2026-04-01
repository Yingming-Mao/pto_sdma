/**
 * Dispatch stress orchestration for tensormap_and_ringbuffer runtime.
 *
 * This is a pure dispatch micro-benchmark:
 * - one AIV add kernel
 * - no cross-task dependencies
 * - each submitted task writes to an independent output slice
 */

#include <stdint.h>
#include <stdio.h>

#include "pto_orchestration_api.h"

// Keep tile size aligned with vector example kernels.
static constexpr int kTileRows = 128;
static constexpr int kTileCols = 128;
static constexpr uint64_t kTileElements = static_cast<uint64_t>(kTileRows) * kTileCols;

#define FUNC_ADD 0

#define ARG_PTR_A 0
#define ARG_PTR_B 1
#define ARG_PTR_F 2
#define ARG_SIZE_A 3
#define ARG_SIZE_B 4
#define ARG_SIZE_F 5
#define ARG_TASK_COUNT 6

extern "C" {

__attribute__((visibility("default")))
PTO2OrchestrationConfig aicpu_orchestration_config(uint64_t* args, int arg_count) {
    (void)args;
    (void)arg_count;
    return PTO2OrchestrationConfig{
        .expected_arg_count = 7,
    };
}

__attribute__((visibility("default")))
void aicpu_orchestration_entry(PTO2Runtime* rt, uint64_t* args, int arg_count) {
    (void)arg_count;
    pto2_rt_init_tensor_pool(rt);

    void* arg_a_ptr = reinterpret_cast<void*>(args[ARG_PTR_A]);
    void* arg_b_ptr = reinterpret_cast<void*>(args[ARG_PTR_B]);
    void* arg_f_ptr = reinterpret_cast<void*>(args[ARG_PTR_F]);
    size_t size_a_bytes = static_cast<size_t>(args[ARG_SIZE_A]);
    size_t size_b_bytes = static_cast<size_t>(args[ARG_SIZE_B]);
    size_t size_f_bytes = static_cast<size_t>(args[ARG_SIZE_F]);
    uint64_t task_count = args[ARG_TASK_COUNT];

    if (size_a_bytes == 0 || size_b_bytes == 0 || size_f_bytes == 0) {
        LOG_INFO(rt, "[dispatch_stress] empty input/output, skip");
        return;
    }

    uint64_t size_a_elems = size_a_bytes / sizeof(float);
    uint64_t size_b_elems = size_b_bytes / sizeof(float);
    uint64_t size_f_elems = size_f_bytes / sizeof(float);

    if (size_a_elems == 0 || size_b_elems == 0) {
        LOG_INFO(rt, "[dispatch_stress] invalid input size");
        return;
    }

    if (size_a_elems != kTileElements) {
        LOG_INFO(rt, "[dispatch_stress] expected size_a/b = %llu", (unsigned long long)kTileElements);
        return;
    }

    uint64_t max_task_count = size_f_elems / kTileElements;
    if (task_count == 0 || task_count > max_task_count) {
        task_count = max_task_count;
    }

    if (task_count == 0) {
        LOG_INFO(rt, "[dispatch_stress] no task slots in output");
        return;
    }

    uint64_t ext_a_shapes[1] = {size_a_elems};
    uint64_t ext_b_shapes[1] = {size_b_elems};
    uint64_t out_shapes[1] = {size_f_elems};
    Tensor ext_a = make_tensor_external(arg_a_ptr, ext_a_shapes, 1, DataType::FLOAT32);
    Tensor ext_b = make_tensor_external(arg_b_ptr, ext_b_shapes, 1, DataType::FLOAT32);
    Tensor out_root = make_tensor_external(arg_f_ptr, out_shapes, 1, DataType::FLOAT32);

    uint64_t out_slice_shape[1] = {kTileElements};

    for (uint64_t i = 0; i < task_count; ++i) {
        uint64_t out_offset[1] = {i * kTileElements};
        Tensor out_task = out_root.view(out_slice_shape, out_offset);
        PTOParam params[] = {
            make_input_param(ext_a),
            make_input_param(ext_b),
            make_output_param(out_task),
        };
        pto2_rt_submit_task(rt, FUNC_ADD, PTO2_WORKER_VECTOR, params, 3);
    }

    LOG_INFO(rt, "[dispatch_stress] submitted %llu vector add tasks", (unsigned long long)task_count);
}

}  // extern "C"
