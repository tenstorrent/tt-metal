// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a58 ring2: the compact routing of this device's rows (ring2.pack_routing) in one data-movement kernel instead of
// typecast, gather, typecast, concat. Per 32-token tile (head h, row tile rt): the top-k ids (uint16 TILE, ttnn.topk)
// and the dense fp32 routing weights' 8 tiles -> one bf16 tile: columns 0 .. K - 1 the ids (exact in bf16), K .. 2K - 1
// bf16 of each id's weight (R2_ROUND 1: round to nearest even, as ttnn.typecast; 0: truncate), the rest 0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_buf = get_compile_time_arg_val(0);
    constexpr uint32_t ET = get_compile_time_arg_val(1);  // expert tiles per row (E / 32)
    constexpr auto idx_args = TensorAccessorArgs<2>();
    constexpr auto w_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 32 * 32 * 2, F32T = 32 * 32 * 4;
#if R2_IDX32
    constexpr uint32_t IB = 32 * 32 * 4;  // uint32 index tile
#else
    constexpr uint32_t IB = TB;
#endif
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IB);
    const auto w_acc = TensorAccessor(w_args, w_addr, F32T);
    const auto out_acc = TensorAccessor(out_args, out_addr, TB);

    Noc noc;
    CircularBuffer cb(cb_buf);
    cb.reserve_back(1);
    const uint32_t buf = cb.get_write_ptr();  // 2 x (idx tile | ET weight tiles) | 2 out tiles
    constexpr uint32_t SLOT = IB + ET * F32T;
    const uint32_t out_l1 = buf + 2 * SLOT;
    const auto issue = [&](uint32_t tt, uint32_t b) {
        const uint32_t s = buf + b * SLOT;
        noc.async_read(idx_acc, CoreLocalMem<uint32_t>(s), IB, {.page_id = tt}, {});
        for (uint32_t e = 0; e < ET; ++e) {
            noc.async_read(w_acc, CoreLocalMem<uint32_t>(s + IB + e * F32T), F32T, {.page_id = tt * ET + e}, {});
        }
    };
    if (count > 0) {
        issue(start, 0);
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t tt = start + k, b = k & 1;
        noc.async_read_barrier();
        noc.async_write_barrier();  // the out buffer (b) of two tiles ago has left
        invalidate_l1_cache();
        if (k + 1 < count) {
            issue(tt + 1, b ^ 1);
        }
        const uint32_t s = buf + b * SLOT;
#if R2_IDX32
        const uint32_t* ids = reinterpret_cast<const uint32_t*>(s);
#else
        const uint16_t* ids = reinterpret_cast<const uint16_t*>(s);
#endif
        const uint32_t* w = reinterpret_cast<const uint32_t*>(s + IB);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1 + b * TB);
        for (uint32_t q = 0; q < TB / 4; ++q) {
            o32[q] = 0;
        }
        volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1 + b * TB);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t base = (i >> 4) * 512 + (i & 15) * 16;  // row i, columns 0 .. 15 (left faces)
            for (uint32_t q = 0; q < R2_K; ++q) {
                const uint32_t id = ids[base + q];
                // id as bf16: exact for id < 256 (leading bit position p, 7 mantissa bits)
                uint32_t idb = 0;
                if (id != 0) {
                    const uint32_t p = 31 - __builtin_clz(id);
                    idb = ((127 + p) << 7) | (((id << (7 - p)) & 0x7F));
                }
                const uint32_t col = id & 31;
                const uint32_t wb = w[(id >> 5) * 256 * 4 + ((i >> 4) * 2 + (col >> 4)) * 256 + (i & 15) * 16 + (col & 15)];
#if R2_ROUND
                const uint32_t lsb = (wb >> 16) & 1;
                const uint32_t rb = ((wb & 0x7F800000u) == 0x7F800000u) ? (wb >> 16) : ((wb + 0x7FFFu + lsb) >> 16);
#else
                const uint32_t rb = wb >> 16;
#endif
                o[base + q] = idb;
                o[base + R2_K + q] = rb;
            }
        }
        EX_STORE_FENCE();
        noc.async_write(CoreLocalMem<uint32_t>(out_l1 + b * TB), out_acc, TB, {}, {.page_id = tt});
    }
    noc.async_write_barrier();
}
