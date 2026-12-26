// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The row reduce-scatter's sum in ttnn's line reduce-scatter order (reduce_scatter_minimal_async, Linear): on device
// `rank` the forward partial f = x_{rank-1} + (... + (x_1 + x_0)), then o = x_rank + f, the backward partial
// b = x_{rank+1} + (... + (x_{n-2} + x_{n-1})), then o + b; every add is one FPU add_tiles packed to bf16 between
// steps, as the line kernels' hops do, so the result is bitwise ttnn's on the moved rows.
// Compile-time args: 0 line_devices, 1 input CB (the ranks' slots in rank order, pages_per_slot pages each), 2 output
//   CB, 3 pages_per_slot, 4 rank, 5 forward partial CB, 6 backward partial CB (two pages each).

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t line_devices = get_compile_time_arg_val(0);
constexpr uint32_t cb_in = get_compile_time_arg_val(1);
constexpr uint32_t cb_out = get_compile_time_arg_val(2);
constexpr uint32_t pages_per_slot = get_compile_time_arg_val(3);
constexpr uint32_t rank = get_compile_time_arg_val(4);
constexpr uint32_t cb_fwd = get_compile_time_arg_val(5);
constexpr uint32_t cb_bwd = get_compile_time_arg_val(6);

// cb_a page ia + cb_b page ib (srcA, srcB) into the next page of cb_dst
FORCE_INLINE void add_page(uint32_t cb_a, uint32_t ia, uint32_t cb_b, uint32_t ib, uint32_t cb_dst) {
    CircularBuffer(cb_dst).reserve_back(1);
    add_init(cb_a, cb_b);
    tile_regs_acquire();
    add_tiles(cb_a, cb_b, ia, ib, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_dst);
    tile_regs_release();
    CircularBuffer(cb_dst).push_back(1);
}

// cb_in page ia + the front page of `cb` into a new page of `cb`, which replaces the front
FORCE_INLINE void add_into(uint32_t ia, uint32_t cb) {
    CircularBuffer(cb).wait_front(1);
    add_page(cb_in, ia, cb, 0, cb);
    CircularBuffer(cb).pop_front(1);
}

// a copy of cb_in page ia into `cb` (a chain's first term)
FORCE_INLINE void start(uint32_t ia, uint32_t cb) {
    CircularBuffer(cb).reserve_back(1);
    copy_init(cb_in);
    tile_regs_acquire();
    copy_tile(cb_in, ia, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb);
    tile_regs_release();
    CircularBuffer(cb).push_back(1);
}

void kernel_main() {
    compute_kernel_hw_startup(cb_in, cb_in, cb_out);
    CircularBuffer(cb_in).wait_front(line_devices * pages_per_slot);
    CircularBuffer(cb_out).reserve_back(pages_per_slot);
    for (uint32_t h = 0; h < pages_per_slot; ++h) {
        const auto page = [h](uint32_t q) { return q * pages_per_slot + h; };
        if constexpr (rank > 0) {
            start(page(0), cb_fwd);
            for (uint32_t q = 1; q < rank; ++q) {
                add_into(page(q), cb_fwd);
            }
            add_into(page(rank), cb_fwd);  // o = x_rank + f
        } else {
            start(page(rank), cb_fwd);  // o = x_0
        }
        if constexpr (rank + 1 < line_devices) {
            start(page(line_devices - 1), cb_bwd);
            for (uint32_t q = line_devices - 2; q > rank; --q) {
                add_into(page(q), cb_bwd);
            }
            CircularBuffer(cb_fwd).wait_front(1);
            CircularBuffer(cb_bwd).wait_front(1);
            add_init(cb_fwd, cb_bwd);
            tile_regs_acquire();
            add_tiles(cb_fwd, cb_bwd, 0, 0, 0);  // o + b
            tile_regs_commit();
            CircularBuffer(cb_fwd).pop_front(1);
            CircularBuffer(cb_bwd).pop_front(1);
        } else {
            CircularBuffer(cb_fwd).wait_front(1);
            copy_init(cb_fwd);
            tile_regs_acquire();
            copy_tile(cb_fwd, 0, 0);
            tile_regs_commit();
            CircularBuffer(cb_fwd).pop_front(1);
        }
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    CircularBuffer(cb_out).push_back(pages_per_slot);
    CircularBuffer(cb_in).pop_front(line_devices * pages_per_slot);
}
