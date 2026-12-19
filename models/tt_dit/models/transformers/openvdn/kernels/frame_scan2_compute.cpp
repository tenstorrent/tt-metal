// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OpenVDN frame scan, one output tile per core: core (head, direction, row block r, column tile c) carries tile
// (r, c) of the [128, 128] state through the frames,
//
//     S[r, c] <- sum_k S[r, k] T[f][k, c] + J[f][r, c]
//
// The four cores of a row block exchange their new tiles every step (as bf16 hi / lo parts, the split the matmul
// takes): each core sends its tile to the four (itself included), so every core has its row block's four tiles for
// the next step. T arrives already split (the delta solve writes it so), so no core splits T. Products of the three
// leading split terms accumulate in fp32 DST at HiFi4 and J is added in fp32, as `frame_scan_compute.cpp`.
//
// Per step: one 12-matmul tile, the add, the split of one tile; the step's latency is the exchange.
//
// Compile-time args: has_start, updates (frames, or frames - 1 without a start state). No runtime args.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

namespace {
constexpr uint32_t NT = 4;
constexpr uint32_t cb_t = 0;      // bf16: T[f]'s column c, hi tiles k = 0..3 then lo
constexpr uint32_t cb_j = 1;      // fp32: J[f][r, c]
constexpr uint32_t cb_seed = 2;   // fp32: the start tile (start state, or J of the first frame)
constexpr uint32_t cb_inbox = 3;  // bf16: the row block's tiles, hi k = 0..3 then lo
constexpr uint32_t cb_new = 6;    // fp32: the new tile, for its split
constexpr uint32_t cb_hi = 8;     // bf16: the new tile's parts, sent by the writer
constexpr uint32_t cb_lo = 9;
constexpr uint32_t cb_out = 16;   // fp32: the prefix / suffix bank

ALWI void copy_to(uint32_t cb, uint32_t tile, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, tile, dst);
}

ALWI void pack_to(uint32_t dst, uint32_t cb) {
    cb_reserve_back(cb, 1);
    pack_reconfig_data_format(cb);
    pack_tile(dst, cb);
    cb_push_back(cb, 1);
}

// The new tile (packed to cb_new and cb_hi) -> lo = new - hi into cb_lo.
ALWI void make_lo() {
    cb_wait_front(cb_new, 1);
    cb_wait_front(cb_hi, 1);
    tile_regs_acquire();
    copy_to(cb_new, 0, 0);
    copy_to(cb_hi, 0, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_lo);
    tile_regs_release();
    cb_pop_front(cb_new, 1);
}
}  // namespace

void kernel_main() {
    constexpr bool has_start = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t updates = get_compile_time_arg_val(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_inbox, cb_t, cb_out);

    cb_wait_front(cb_seed, 1);
    tile_regs_acquire();
    copy_to(cb_seed, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    if constexpr (!has_start) {
        pack_to(0, cb_out);
    }
    pack_to(0, cb_new);
    pack_to(0, cb_hi);
    tile_regs_release();
    cb_pop_front(cb_seed, 1);
    make_lo();

    for (uint32_t u = 0; u < updates; ++u) {
        cb_wait_front(cb_inbox, 2 * NT);
        cb_wait_front(cb_t, 2 * NT);
        cb_wait_front(cb_j, 1);
        tile_regs_acquire();
        reconfig_data_format<SrcOrder::Reverse>(cb_inbox, cb_t);
        matmul_init(cb_inbox, cb_t);
        for (uint32_t k = 0; k < NT; ++k) {
            matmul_tiles(cb_inbox, cb_t, k, k, 0);           // S hi T hi
            matmul_tiles(cb_inbox, cb_t, k, NT + k, 0);      // S hi T lo
            matmul_tiles(cb_inbox, cb_t, NT + k, k, 0);      // S lo T hi
        }
        copy_to(cb_j, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out);
        const bool more = u + 1 < updates;
        if (more) {
            pack_to(0, cb_new);
            pack_to(0, cb_hi);
        }
        tile_regs_release();
        cb_pop_front(cb_inbox, 2 * NT);
        cb_pop_front(cb_t, 2 * NT);
        cb_pop_front(cb_j, 1);
        if (more) {
            make_lo();
        }
    }
}
