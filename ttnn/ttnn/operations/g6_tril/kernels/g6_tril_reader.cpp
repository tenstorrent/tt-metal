// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tril reader (NCRISC, NoC0). Regime store_route (op_design.md):
//   load_block         : block_tiles async page reads of the core's nonzero-list range, ONE barrier
//   mask_partial_block : zero the c - r > t positions of partial tiles in L1 (fill_l1_range<2>)
//   push               : one cb_push_back(block_tiles) per block (nominal; ring-wrap invariant)
// Zero tiles are never read (rule 1). Raw dataflow for the page reads: no kernel_lib helper wraps
// an interleaved-page block read (op_design.md "Helpers considered and rejected").

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "g6_tril_common.hpp"

using namespace g6tril;

// Zero the positions (r, c) with c - r > t of one bf16 tile in face order.
FORCE_INLINE void mask_partial_tile(uint32_t tile_addr, int32_t t) {
    for (uint32_t r = 0; r < TILE_DIM; ++r) {
        const int32_t c0s = static_cast<int32_t>(r) + t + 1;
        const uint32_t c0 = c0s < 0 ? 0u : static_cast<uint32_t>(c0s);
        if (c0 >= TILE_DIM) {
            break;  // c0 grows with r: every later row is kept whole
        }
        const uint32_t face_row = r / FACE_DIM;
        const uint32_t rr = r % FACE_DIM;
        if (c0 < FACE_DIM) {
            const uint32_t elem = (face_row * 2 + 0) * FACE_ELEMS + rr * FACE_DIM + c0;
            dataflow_kernel_lib::fill_l1_range<ELEM_BYTES>(
                tile_addr + elem * ELEM_BYTES, (FACE_DIM - c0) * ELEM_BYTES, 0);
        }
        const uint32_t c1 = c0 < FACE_DIM ? 0u : c0 - FACE_DIM;
        const uint32_t elem = (face_row * 2 + 1) * FACE_ELEMS + rr * FACE_DIM + c1;
        dataflow_kernel_lib::fill_l1_range<ELEM_BYTES>(tile_addr + elem * ELEM_BYTES, (FACE_DIM - c1) * ELEM_BYTES, 0);
    }
}

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(COMMON_ARG_ADDR);
    const int32_t d_eff = get_common_arg_val<int32_t>(COMMON_ARG_D_EFF);
    const uint32_t core = get_arg_val<uint32_t>(ARG_CORE_INDEX);

    constexpr auto in_args = TensorAccessorArgs<num_common_ct_args>();
    const auto in_acc = TensorAccessor(in_args, in_addr, tile_bytes);

    const Classification cl = classify(d_eff);
    const Range nz = core_range(total_nz(cl), core);
    if (nz.count == 0) {
        return;
    }

    Walk<false> walk(cl, nz.begin);
    uint32_t remaining = nz.count;
    while (remaining > 0) {
        const uint32_t extent = remaining < block_tiles ? remaining : block_tiles;

        // load_block
        cb_reserve_back(cb_input_tiles, block_tiles);
        const uint32_t base = get_write_ptr(cb_input_tiles);
        const Walk<false> block_start = walk;
        for (uint32_t s = 0; s < extent; ++s) {
            noc_async_read_page(walk.page_id(), in_acc, base + s * tile_bytes);
            if (s + 1 < remaining) {
                walk.next();
            }
        }
        noc_async_read_barrier();

        // mask_partial_block
        Walk<false> mw = block_start;
        for (uint32_t s = 0; s < extent; ++s) {
            const int32_t k = static_cast<int32_t>(mw.tj) - static_cast<int32_t>(mw.ti);
            if (k > cl.k_full_max) {
                mask_partial_tile(base + s * tile_bytes, cl.d - TILE_DIM_I * k);
            }
            if (s + 1 < extent) {
                mw.next();
            }
        }

        cb_push_back(cb_input_tiles, block_tiles);
        remaining -= extent;
    }
}
