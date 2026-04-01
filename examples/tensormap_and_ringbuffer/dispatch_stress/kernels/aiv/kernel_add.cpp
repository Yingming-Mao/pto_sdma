/**
 * Dispatch stress AIV add kernel.
 *
 * out = a + b
 */

#include <cstdint>
#include <pto/pto-inst.hpp>

#include "tensor.h"

using namespace pto;

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#define __aicore__ [aicore]
#endif

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    __gm__ TensorData* src0_tensor = reinterpret_cast<__gm__ TensorData*>(args[0]);
    __gm__ TensorData* src1_tensor = reinterpret_cast<__gm__ TensorData*>(args[1]);
    __gm__ TensorData* out_tensor = reinterpret_cast<__gm__ TensorData*>(args[2]);
    __gm__ float* src0 = reinterpret_cast<__gm__ float*>(src0_tensor->buffer.addr) + src0_tensor->start_offset;
    __gm__ float* src1 = reinterpret_cast<__gm__ float*>(src1_tensor->buffer.addr) + src1_tensor->start_offset;
    __gm__ float* out = reinterpret_cast<__gm__ float*>(out_tensor->buffer.addr) + out_tensor->start_offset;

    constexpr int kRows = 128;
    constexpr int kCols = 128;

    using DynShapeDim5 = Shape<1, 1, 1, kRows, kCols>;
    using DynStrideDim5 = Stride<1, 1, 1, kCols, 1>;
    using GlobalData = GlobalTensor<float, DynShapeDim5, DynStrideDim5>;
    using TileData = Tile<TileType::Vec, float, kRows, kCols, BLayout::RowMajor, -1, -1>;

    TileData src0_tile(kRows, kCols);
    TileData src1_tile(kRows, kCols);
    TileData out_tile(kRows, kCols);

    TASSIGN(src0_tile, 0x0);
    TASSIGN(src1_tile, 0x10000);
    TASSIGN(out_tile, 0x20000);

    GlobalData src0_global(src0);
    GlobalData src1_global(src1);
    GlobalData out_global(out);

    TLOAD(src0_tile, src0_global);
    TLOAD(src1_tile, src1_global);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    TADD(out_tile, src0_tile, src1_tile);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    TSTORE(out_global, out_tile);
}
