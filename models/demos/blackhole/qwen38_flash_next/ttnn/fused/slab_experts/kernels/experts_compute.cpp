// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Slab experts, compute. Per job: tilize the rows, silu(x W0) * (x W1) -> cb_act, act W2 -> cb_x (freed by then),
// untilize. Two row tiles share DEST; a job of more row tiles keeps their partials in cb_partials between weight chunks
// of two units.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/tilize.h"
#include "api/dataflow/circular_buffer.h"
#include "experts_common.h"
#ifdef TRISC_PACK
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_silu.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif

namespace {
constexpr uint32_t ROW2 = 4;  // DEST tile of the pair's second row tile

// silu(DEST a) * DEST b on the packer's SFPU (moe_activation.h's SILU, at any DEST tile)
FORCE_INLINE void activate(uint32_t a, uint32_t b) {
    PACK(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), a, ::ckernel::VectorMode::RC));
    PACK((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_sfpu_binary,
        (true, ckernel::BinaryOp::MUL, 8, DST_ACCUM_MODE),
        a,
        b,
        a,
        ::ckernel::VectorMode::RC)));
}

// The packer thread takes DEST for its SFPU once math has committed it
FORCE_INLINE void packer_sfpu_wait() {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
}

FORCE_INLINE void reload(uint32_t pair_rows, uint32_t width) {
    CircularBuffer partials(cb_partials);
    reconfig_data_format_srca(cb_w, cb_partials);
    copy_init(cb_partials);
    partials.wait_front(2 * ROW2);
    for (uint32_t r = 0; r < pair_rows; ++r) {
        for (uint32_t c = 0; c < width; ++c) {
            copy_tile(cb_partials, r * ROW2 + c, r * ROW2 + c);
        }
    }
    partials.pop_front(2 * ROW2);
    reconfig_data_format_srca(cb_partials, cb_w);
    matmul_block_init<true>(cb_x, cb_w, 0, width, 1, 1);
}

// One W0/W1 group: `width` tiles per K row (4: two columns, 2: one), first intermediate column `column`.
void gate_up_group(uint32_t tiles, uint32_t width, uint32_t column) {
    CircularBuffer w(cb_w), partials(cb_partials);
    constexpr uint32_t CHUNK = 2 * UNIT;
    const uint32_t k_chunk = CHUNK / width, chunks = HIDDEN / k_chunk;
    matmul_block_init<true>(cb_x, cb_w, 0, width, 1, 1);
    const auto emit = [&](uint32_t first_row, uint32_t pair_rows) {  // activation and pack
        packer_sfpu_wait();
        for (uint32_t r = 0; r < pair_rows; ++r) {
            for (uint32_t c = 0; c < width; c += 2) {
                activate(r * ROW2 + c, r * ROW2 + c + 1);
            }
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t r = 0; r < pair_rows; ++r) {
            for (uint32_t c = 0; c < width; c += 2) {
                pack_tile<true>(r * ROW2 + c, cb_act, (first_row + r) * INTERMEDIATE + column + c / 2);
            }
        }
    };
    if (tiles <= 2) {  // DEST holds the job over all chunks
        tile_regs_acquire();
        for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
            w.wait_front(CHUNK);
            for (uint32_t r = 0; r < tiles; ++r) {
                matmul_block_k<true>(
                    cb_x, cb_w, r * HIDDEN + chunk * k_chunk, 0, r * ROW2, 0, width, 1, 1, k_chunk, width);
            }
            w.pop_front(CHUNK);
        }
        tile_regs_commit();
        emit(0, tiles);
        tile_regs_release();
        return;
    }
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        w.wait_front(CHUNK);
        for (uint32_t row = 0; row < tiles; row += 2) {
            const uint32_t pair_rows = tiles - row < 2 ? tiles - row : 2;
            tile_regs_acquire();
            if (chunk) {
                reload(pair_rows, width);
            }
            for (uint32_t r = 0; r < pair_rows; ++r) {
                matmul_block_k<true>(
                    cb_x, cb_w, (row + r) * HIDDEN + chunk * k_chunk, 0, r * ROW2, 0, width, 1, 1, k_chunk, width);
            }
            tile_regs_commit();
            if (chunk + 1 == chunks) {
                emit(row, pair_rows);
            } else {
                tile_regs_wait();
                partials.reserve_back(2 * ROW2);
                for (uint32_t r = 0; r < pair_rows; ++r) {
                    for (uint32_t c = 0; c < width; ++c) {
                        pack_tile<true>(r * ROW2 + c, cb_partials, r * ROW2 + c);
                    }
                }
                partials.push_back(2 * ROW2);
            }
            tile_regs_release();
        }
        w.pop_front(CHUNK);
    }
}

// One W2 group of position p: output tiles [out, out + width) of every row tile.
void down_group(uint32_t tiles, uint32_t p, uint32_t width, uint32_t out) {
    CircularBuffer w(cb_w);
    matmul_block_init<true>(cb_act, cb_w, 0, width, 1, 1);
    w.wait_front(UNIT);
    for (uint32_t row = 0; row < tiles; row += 2) {
        const uint32_t pair_rows = tiles - row < 2 ? tiles - row : 2;
        tile_regs_acquire();
        for (uint32_t r = 0; r < pair_rows; ++r) {
            uint32_t k = 0;
            for (uint32_t i = 0; i < POSITIONS; ++i) {  // the K rows: p's columns, then p - 1's, ...
                const uint32_t q = (p + POSITIONS - i) % POSITIONS, n = columns_of(q);
                matmul_block_k<true>(
                    cb_act,
                    cb_w,
                    (row + r) * INTERMEDIATE + first_column(q),
                    k * width,
                    r * ROW2,
                    0,
                    width,
                    1,
                    1,
                    n,
                    width);
                k += n;
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < pair_rows; ++r) {
            for (uint32_t c = 0; c < width; ++c) {
                pack_tile<true>(r * ROW2 + c, cb_x, (row + r) * HIDDEN + out + c);
            }
        }
        tile_regs_release();
    }
    w.pop_front(UNIT);
}

// Split weights, W0/W1: DEST holds the job's up to four row tiles of one column's gate (0..3) and up (4..7) over all of
// K.
void split_gate_up(uint32_t tiles) {
    CircularBuffer w(cb_w);
    constexpr uint32_t K_TILES = 4 * GU_RUN, UP = 4;
    static_assert(!SPLIT || (K_TILES == HIDDEN && JOB_TILES <= UP), "a job's gate and up columns share DEST");
    matmul_block_init<true>(cb_x, cb_w, 0, 1, tiles, HIDDEN);
    for (uint32_t c = 0; c < INTERMEDIATE; ++c) {
        w.wait_front(BATCH * UNIT);
        tile_regs_acquire();
        matmul_block_k<true>(cb_x, cb_w, 0, 0, 0, 0, 1, tiles, HIDDEN, K_TILES, 1);
        matmul_block_k<true>(cb_x, cb_w, 0, K_TILES, UP, 0, 1, tiles, HIDDEN, K_TILES, 1);
        tile_regs_commit();
        packer_sfpu_wait();
        for (uint32_t r = 0; r < tiles; ++r) {
            activate(r, UP + r);
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t r = 0; r < tiles; ++r) {
            pack_tile<true>(r, cb_act, r * INTERMEDIATE + c);
        }
        tile_regs_release();
        w.pop_front(BATCH * UNIT);
    }
}

// Split weights, W2: two output columns of the job share DEST.
void split_down(uint32_t tiles) {
    CircularBuffer w(cb_w);
    constexpr uint32_t PAIR = 4;  // DEST tile of the pair's second column
    matmul_block_init<true>(cb_act, cb_w, 0, 1, tiles, INTERMEDIATE);
    for (uint32_t u = 0; u < D_BATCHES; ++u) {
        const uint32_t left = D_BANK_TILES / INTERMEDIATE - u * D_BATCH_COLUMNS;
        const uint32_t columns = left < D_BATCH_COLUMNS ? left : D_BATCH_COLUMNS;  // per bank, even
        w.wait_front(BATCH * UNIT);
        for (uint32_t b = 0; b < BANKS; ++b) {
            for (uint32_t i = 0; i < columns; i += 2) {
                tile_regs_acquire();
                for (uint32_t n = 0; n < 2; ++n) {
                    matmul_block_k<true>(
                        cb_act,
                        cb_w,
                        0,
                        b * GU_RUN + (i + n) * INTERMEDIATE,
                        n * PAIR,
                        0,
                        1,
                        tiles,
                        INTERMEDIATE,
                        INTERMEDIATE,
                        1);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t n = 0; n < 2; ++n) {
                    const uint32_t m = b + BANKS * (u * D_BATCH_COLUMNS + i + n);
                    for (uint32_t r = 0; r < tiles; ++r) {
                        pack_tile<true>(n * PAIR + r, cb_x, r * HIDDEN + m);
                    }
                }
                tile_regs_release();
            }
        }
        w.pop_front(BATCH * UNIT);
    }
}
}  // namespace

void kernel_main() {
    CircularBuffer ctl(cb_ctl), x(cb_x), rm(cb_rm), act(cb_act), rows(cb_rows);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_act);
    ctl.wait_front(1);
    const uint32_t jobs = ctl.read_tile_value(0, 0);
    constexpr uint32_t JOB = JOB_TILES * HIDDEN;
    for (uint32_t j = 0; j < jobs; ++j) {
        const uint32_t job = ctl.read_tile_value(0, 1 + j), tiles = job & 0xFF, start = job >> 8;
        x.reserve_back(JOB);
        reconfig_data_format_srca(cb_rm);
        tilize_init(cb_rm, PART, cb_x);
        for (uint32_t part = 0; part < tiles * PARTS; ++part) {
            rm.wait_front(PART);
            tilize_block(cb_rm, PART, cb_x, 0, part * PART);
            rm.pop_front(PART);
        }
        tilize_uninit(cb_rm, cb_x);
        x.push_back(JOB);
        x.wait_front(JOB);

        reconfig_data_format<SrcOrder::Reverse>(cb_x, cb_w);
        PACK(SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (true)));
        act.reserve_back(JOB_TILES * INTERMEDIATE);
        if constexpr (SPLIT) {
            split_gate_up(tiles);
        } else {
            for (uint32_t i = 0; i < POSITIONS; ++i) {
                const uint32_t p = (start + i) % POSITIONS;
                gate_up_group(tiles, 4, first_column(p));
                if (columns_of(p) == 3) {
                    gate_up_group(tiles, 2, first_column(p) + 2);
                }
            }
        }
        act.push_back(JOB_TILES * INTERMEDIATE);
        x.pop_front(JOB);

        act.wait_front(JOB_TILES * INTERMEDIATE);
        x.reserve_back(JOB);
        if constexpr (SPLIT) {
            split_down(tiles);
        } else {
            for (uint32_t i = 0; i < POSITIONS; ++i) {
                const uint32_t p = (start + i) % POSITIONS;
                down_group(tiles, p, 4, p * OUT_PER_POSITION);
                down_group(tiles, p, 4, p * OUT_PER_POSITION + 4);
                down_group(tiles, p, 2, p * OUT_PER_POSITION + 8);
            }
        }
        act.pop_front(JOB_TILES * INTERMEDIATE);
        x.push_back(JOB);
        x.wait_front(JOB);

        reconfig_data_format_srca(cb_x);
        constexpr uint32_t BLOCK = 4;
        pack_untilize_init<BLOCK, PART>(cb_x, cb_rows);
        for (uint32_t part = 0; part < tiles * PARTS; ++part) {
            rows.reserve_back(PART);
            for (uint32_t b = 0; b < PART / BLOCK; ++b) {
                pack_untilize_block<BLOCK, PART>(cb_x, 1, cb_rows, b);
                x.pop_front(BLOCK);
            }
            rows.push_back(PART);
        }
        pack_untilize_uninit(cb_rows);
        if (tiles < JOB_TILES) {
            x.pop_front((JOB_TILES - tiles) * HIDDEN);
        }
    }
    ctl.pop_front(1);
}
