// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 routed expert combine (expert_kernel.combine), reader. Per 32-token tile of this core: the tokens' row
// index / routing weight rows (EC local experts each; SKIP = not routed), then per slot s < S (S = most routed local
// experts of a token in the tile, at least 1): the 32 tokens' s-th expert rows of y (a zero row where a token has
// fewer) as one row-major block, and a weight tile holding each token's s-th weight in column 0 (0 where none).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "store_fence.hpp"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ri_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);  // ri rows | weight rows | zero row
    constexpr uint32_t EC = get_compile_time_arg_val(4);
    constexpr uint32_t DT = get_compile_time_arg_val(5);
    constexpr uint32_t SKIP = get_compile_time_arg_val(6);
    constexpr uint32_t TABLE_ROWS = get_compile_time_arg_val(7);
    constexpr auto y_args = TensorAccessorArgs<8>();
    constexpr auto ri_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<ri_args.next_compile_time_args_offset()>();
    constexpr uint32_t ROW_BYTES = DT * 32 * 2;
    constexpr uint32_t IDX_BYTES = EC * 4;
    constexpr uint32_t IDX_STRIDE = (IDX_BYTES + 63) & ~63u;
    constexpr uint32_t MAX_SLOTS = EX_SLOTS;  // top-k: a token routes to at most this many local experts

    const auto y_acc = TensorAccessor(y_args, y_addr, ROW_BYTES);
    const auto ri_acc = TensorAccessor(ri_args, ri_addr, IDX_BYTES);
    const auto w_acc = TensorAccessor(w_args, w_addr, IDX_BYTES);

    Noc noc;
    CircularBuffer cbx(cb_x), cbw(cb_w), cbm(cb_meta), cbs(cb_scr);
    cbs.reserve_back(1);
    const uint32_t ri_l1 = cbs.get_write_ptr();
    const uint32_t w_l1 = ri_l1 + 32 * IDX_STRIDE;
    const uint32_t zero_l1 = w_l1 + 32 * IDX_STRIDE;
    for (uint32_t i = 0; i < ROW_BYTES / 4; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_l1)[i] = 0;
    }
    EX_STORE_FENCE();  // the zero rows' stores land in L1 before the NoC reads them
    const uint64_t zero_noc = get_noc_addr(zero_l1);

    uint8_t slots[32][MAX_SLOTS];
    uint8_t nslots[32];
    for (uint32_t tt = start; tt < start + count; ++tt) {
        for (uint32_t i = 0; i < 32; ++i) {
            noc.async_read(ri_acc, CoreLocalMem<uint32_t>(ri_l1 + i * IDX_STRIDE), IDX_BYTES, {.page_id = tt * 32 + i}, {});
            noc.async_read(w_acc, CoreLocalMem<uint32_t>(w_l1 + i * IDX_STRIDE), IDX_BYTES, {.page_id = tt * 32 + i}, {});
        }
        noc.async_read_barrier();
        invalidate_l1_cache();  // Blackhole: the same L1 page was read for the previous tile (stale cached lines)
        uint32_t s_max = 1;
        for (uint32_t i = 0; i < 32; ++i) {
            volatile tt_l1_ptr uint32_t* ri = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ri_l1 + i * IDX_STRIDE);
            uint32_t k = 0;
            for (uint32_t e = 0; e < EC && k < MAX_SLOTS; ++e) {
                const uint32_t r = ri[e];
                if (r != SKIP && r < TABLE_ROWS) {
                    slots[i][k++] = e;
                }
            }
            nslots[i] = k;
            s_max = k > s_max ? k : s_max;
        }
        cbm.reserve_back(1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbm.get_write_ptr())[0] = s_max;
        EX_STORE_FENCE();  // the meta store lands before the push
        cbm.push_back(1);
        cbw.reserve_back(MAX_SLOTS);  // one constant block per token tile (pages s < s_max used)
        const uint32_t w_tiles = cbw.get_write_ptr();
        for (uint32_t s = 0; s < s_max; ++s) {
            cbx.reserve_back(DT);
            const uint32_t x_l1 = cbx.get_write_ptr();
            volatile tt_l1_ptr uint32_t* wt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_tiles + s * 4096);
            for (uint32_t i = 0; i < 32; ++i) {
                uint32_t wbits = 0;
                if (s < nslots[i]) {
                    const uint32_t e = slots[i][s];
                    const uint32_t row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ri_l1 + i * IDX_STRIDE)[e];
                    wbits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_l1 + i * IDX_STRIDE)[e];
                    noc.async_read(y_acc, CoreLocalMem<uint32_t>(x_l1 + i * ROW_BYTES), ROW_BYTES, {.page_id = row}, {});
                } else {
                    noc_async_read(zero_noc, x_l1 + i * ROW_BYTES, ROW_BYTES);
                }
                // fp32 tile: datum (i, 0) in face 0 (rows 0-15) or 2 (rows 16-31), row-major 16x16 faces
                wt[(i < 16 ? 0 : 512) + (i & 15) * 16] = wbits;
            }
            noc.async_read_barrier();
            cbx.push_back(DT);
        }
        EX_STORE_FENCE();  // the weight stores land before the push
        cbw.push_back(MAX_SLOTS);
    }
}
