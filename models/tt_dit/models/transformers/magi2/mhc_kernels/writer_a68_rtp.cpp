// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a68 "rtp": route_weights (mode 3) writer that packs instead of writing the dense fp32 weights: per unit u (a row tile
// of one head) the compute kernel's ET weight tiles (CB_OUT) and the top-k index tile u (read here) -> one bf16 tile of
// ring2.pack_routing's format (reader_r2_pack.cpp, R2_ROUND 1): columns 0 .. K - 1 the ids (exact in bf16), K .. 2K - 1
// bf16 (round to nearest even) of each id's weight, the rest 0. The same bits as pack_kernel(indices, weights).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_pk = get_compile_time_arg_val(1);  // private: index tile | packed tile
    constexpr uint32_t ET = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t IB = get_compile_time_arg_val(4);  // index tile bytes
    constexpr auto idx_args = TensorAccessorArgs<5>();
    constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr uint32_t TB = 32 * 32 * 2, F32T = 32 * 32 * 4;
    const auto idx_acc = TensorAccessor(idx_args, idx_addr, IB);
    const auto out_acc = TensorAccessor(out_args, out_addr, TB);

    Noc noc;
    CircularBuffer cbo(cb_out), cbpk(cb_pk);
    cbpk.reserve_back(1);
    const uint32_t ibuf = cbpk.get_write_ptr();
    const uint32_t obuf = ibuf + IB;
    for (uint32_t u = start; u < start + count; ++u) {
        noc.async_read(idx_acc, CoreLocalMem<uint32_t>(ibuf), IB, {.page_id = u}, {});
        noc.async_write_barrier();  // the previous packed tile has left obuf
        noc.async_read_barrier();
        cbo.wait_front(ET);
        const uint32_t wbase = get_read_ptr(cb_out);
        invalidate_l1_cache();  // the index tile (NoC) and the weight tiles (packer) were written by other engines
#if RT_IDX32
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ibuf);
#else
        volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ibuf);
#endif
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wbase);
        volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(obuf);
        for (uint32_t q = 0; q < TB / 4; ++q) {
            o32[q] = 0;
        }
        volatile tt_l1_ptr uint16_t* o = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(obuf);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t base = (i >> 4) * 512 + (i & 15) * 16;
            for (uint32_t q = 0; q < K; ++q) {
                const uint32_t id = ids[base + q];
                uint32_t idb = 0;
                if (id != 0) {
                    const uint32_t p = 31 - __builtin_clz(id);
                    idb = ((127 + p) << 7) | (((id << (7 - p)) & 0x7F));
                }
                const uint32_t col = id & 31;
                const uint32_t wb = w[(id >> 5) * (F32T / 4) + ((i >> 4) * 2 + (col >> 4)) * 256 + (i & 15) * 16 + (col & 15)];
                const uint32_t lsb = (wb >> 16) & 1;
                const uint32_t rb = ((wb & 0x7F800000u) == 0x7F800000u) ? (wb >> 16) : ((wb + 0x7FFFu + lsb) >> 16);
                o[base + q] = idb;
                o[base + K + q] = rb;
            }
        }
        EX_STORE_FENCE();
        cbo.pop_front(ET);
        noc.async_write(CoreLocalMem<uint32_t>(obuf), out_acc, TB, {}, {.page_id = u});
    }
    noc.async_write_barrier();
}
