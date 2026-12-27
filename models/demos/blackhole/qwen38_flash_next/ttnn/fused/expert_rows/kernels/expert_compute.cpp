// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows rectangle core, compute (LoFi, fp32 dest): a helper's router partial (HiFi4), this core's experts, then
// the sum of the landed tiles of its output column.  Compile-time args: 0 rows.  Runtime args: expert_rows.h.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "expert_rows.h"
#include "expert_ops.h"

constexpr uint32_t rows = get_compile_time_arg_val(0);

ALWI void router_partial(uint32_t quarter) {
    cb_wait_front(CB_X, RUN_TILES);
    cb_wait_front(CB_RW, RUN_TILES);
    expert_ops::operands(CB_RW, CB_X);
    tile_regs_acquire();
    matmul_block_init(CB_X, CB_RW, 0, 1, 1, 1);
    MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(CB_X, CB_RW, 0, 1, 1)));
    for (uint32_t k = 0; k < RUN_TILES; ++k) {
        UNPACK((llk_unpack_AB_matmul(CB_X, CB_RW, quarter * RUN_TILES + k, k, 1, 1, 1)));
        MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(0, 1, 1)));
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_RP, 1);
    pack_reconfig_data_format(CB_RP);
    pack_tile(0, CB_RP);
    tile_regs_release();
    cb_push_back(CB_RP, 1);
    cb_pop_front(CB_RW, RUN_TILES);
}

// Partial tiles of up to 8 rows are summed by the packer, 16 x 32 ones in dest.
constexpr bool accumulate = TILE_ROWS <= 8;

// `width` gate and up columns of one expert into CB_GU.
ALWI void gate_up(uint32_t width) {
    expert_ops::operands(CB_W, CB_X);
    pack_reconfig_data_format(CB_GU);
    matmul_block_init(CB_X, CB_W, 0, 1, 1, 1);
    for (uint32_t u = 0; u < width; ++u) {
        cb_wait_front(CB_W, GU_CHUNK);
        tile_regs_acquire();
        for (uint32_t d = 0; d < 2; ++d) {
            matmul_block_k(CB_X, CB_W, 0, d * K_TILES, d, 0, 1, 1, 1, K_TILES, 1, 1);
        }
        tile_regs_commit();
        cb_pop_front(CB_W, GU_CHUNK);
        tile_regs_wait();
        cb_reserve_back(CB_GU, 2);
        pack_tile(0, CB_GU);
        pack_tile(1, CB_GU);
        tile_regs_release();
        cb_push_back(CB_GU, 2);
    }
}

ALWI void chunk_done() {
    cb_reserve_back(CB_DONE, 1);
    cb_push_back(CB_DONE, 1);
}

// The `width` weighted intermediate columns of CB_H times their down tiles into the running partial tiles (CB_PART goes
// round once per expert, or with `accumulate` is reserved whole until the last expert, whose chunks are the writer's as
// they come: CB_DONE).
ALWI void down(uint32_t width, bool first, bool last) {
    cb_wait_front(CB_H, PIECE);
    if constexpr (accumulate) {
        // the packer adds to the partials in L1: the unpackers keep one configuration over all the columns
        if (first) {
            cb_reserve_back(CB_PART, OUT_TILES);
        }
        pack_reconfig_data_format(CB_PART);
        pack_reconfig_l1_acc(!first);
        expert_ops::operands(CB_WD, CB_H);
        matmul_block_init(CB_H, CB_WD, 0, 1, 1, 1);
        for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {
            cb_wait_front(CB_WD, DOWN_CHUNK);
            for (uint32_t t = 0; t < DOWN_COLUMNS; t += 4) {
                tile_regs_acquire();
                for (uint32_t d = 0; d < 4; ++d) {
                    matmul_block_k(CB_H, CB_WD, 0, (t + d) * PIECE, d, 0, 1, 1, 1, width, 1, 1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < 4; ++d) {
                    pack_tile<true>(d, CB_PART, c * DOWN_COLUMNS + t + d);
                }
                tile_regs_release();
            }
            cb_pop_front(CB_WD, DOWN_CHUNK);
            if (last) {
                chunk_done();
            }
        }
        pack_reconfig_l1_acc(0);
        cb_pop_front(CB_H, PIECE);
        return;
    }
    if (!first) {
        cb_wait_front(CB_PART, OUT_TILES);
    }
    pack_reconfig_data_format(CB_PART);
    for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {
        cb_wait_front(CB_WD, DOWN_CHUNK);
        for (uint32_t t = 0; t < DOWN_COLUMNS; t += 4) {
            tile_regs_acquire();
            if (!first) {
                expert_ops::operand_a(CB_PART);
                copy_init(CB_PART);
                for (uint32_t d = 0; d < 4; ++d) {
                    copy_tile(CB_PART, d, d);
                }
            }
            if (!first || (c == 0 && t == 0)) {
                expert_ops::operands(CB_WD, CB_H);
                matmul_block_init(CB_H, CB_WD, 0, 1, 1, 1);
            }
            for (uint32_t d = 0; d < 4; ++d) {
                matmul_block_k(CB_H, CB_WD, 0, (t + d) * PIECE, d, 0, 1, 1, 1, width, 1, 1);
            }
            tile_regs_commit();
            if (!first) {
                cb_pop_front(CB_PART, 4);
            }
            tile_regs_wait();
            cb_reserve_back(CB_PART, 4);
            for (uint32_t d = 0; d < 4; ++d) {
                pack_tile(d, CB_PART);
            }
            tile_regs_release();
            cb_push_back(CB_PART, 4);
        }
        cb_pop_front(CB_WD, DOWN_CHUNK);
    }
    cb_pop_front(CB_H, PIECE);
}

void kernel_main() {
    const uint32_t x = get_absolute_logical_x(), y = get_absolute_logical_y();
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_W, CB_GU);
    if (x < 8) {
        router_partial((8 * y + x) / SCAN_CORES);
    }
    const uint32_t guess = get_arg_val<uint32_t>(ARG_UNITS);
    if (guess != 0) {  // its intermediate waits for the rows' weights
        cb_wait_front(CB_X, K_TILES);
        gate_up(guess);
        expert_ops::intermediate<rows, PIECE>(CB_GU, guess, CB_SCORE, CB_H);
    }
    cb_wait_front(CB_CTL, 1);
    const uint32_t first = read_tile_value(CB_CTL, 0, 0), last = read_tile_value(CB_CTL, 0, 1);
    cb_pop_front(CB_CTL, 1);
    if (guess != 0) {
        down(guess, true, last == first);
    }
    cb_wait_front(CB_X, K_TILES);
    for (uint32_t u = first; u < last;) {
        const uint32_t width = piece_at(u, last);
        gate_up(width);
        expert_ops::intermediate<rows, PIECE>(CB_GU, width, CB_SCORE, CB_H);
        down(width, u == first && guess == 0, u + width == last);
        u += width;
    }
    if constexpr (!accumulate) {
        if (last != first || guess != 0) {
            cb_wait_front(CB_PART, OUT_TILES);  // every tile is packed
            for (uint32_t c = 0; c < DOWN_CHUNKS; ++c) {
                chunk_done();
            }
        }
    }

    cb_wait_front(CB_CTL, 1);
    const uint32_t senders = read_tile_value(CB_CTL, 0, 0);
    expert_ops::operands(CB_LAND, CB_LAND);
    tile_regs_acquire();
    uint32_t s = 0;
    if (senders & 1) {
        cb_wait_front(CB_LAND, 1);
        copy_init(CB_LAND);
        copy_tile(CB_LAND, 0, 0);
        s = 1;
    }
    add_init(CB_LAND, CB_LAND, true);
    for (; s < senders; s += 2) {
        cb_wait_front(CB_LAND, s + 2);
        add_tiles(CB_LAND, CB_LAND, s, s + 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_OUT, 1);
    pack_reconfig_data_format(CB_OUT);
    pack_tile(0, CB_OUT);
    tile_regs_release();
    cb_push_back(CB_OUT, 1);
}
