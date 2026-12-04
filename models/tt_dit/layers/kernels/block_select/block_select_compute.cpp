// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_select compute. Unit = (head h, W tile row it): 32 query blocks against all NBGT * 32 key blocks, in fp32
// DST (full-sync). Selection tiles are unpacked straight to DST (UnpackToDestFp32), so no weight is rounded.
//
// sort: cb_acc holds KT descending tiles in the transposed domain (row j of tile p = position 32 p + j, column r =
// query block r). Each W tile is inserted level by level with the SFPU bitonic network.
//
// top-k: the sorted tiles go to the writer. top-p: so do their running sums down the positions and tau times the
// row total. The writer returns the threshold of every query block, broadcast along its row (cb_thr).
//
// mask: m[c] = (W[c] >= thr) as 0 / 1 in bf16; mask tile o (64-token blocks) = m[c] @ selector, as uint32,
// untilized into row-major pages of MC tiles.
//
// Named compile-time args: NBPT, NBGT (W tiles per shard, per row), NBPT64, NBGT64 (mask tiles), F (64-token blocks
// per W block side), KT, MC, NX, UNITS, NCORES (cores that take units, row-major), TOP_P, CAPPED (sort below the row).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cumsum.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/topk.h"
#include "api/compute/transpose.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t cb_s = 0, cb_sel = 1, cb_req = 2, cb_mask = 16, cb_fin = 19, cb_thr = 20, cb_cum = 21, cb_tgt = 22,
                   cb_m = 24, cb_acc = 25, cb_loser = 26;
// Selector tiles: zero, SENTINEL, the F full-tile selectors, then per shard the selector of its last real tile.
constexpr uint32_t ZERO = 0, SENT = 1, FULL = 2;
// Request words: tau as fp32 bits (top-p); from REQ_KEY the real 64-token key blocks of every shard.
constexpr uint32_t REQ_VALUE = 0, REQ_KEY = 2;
constexpr uint32_t QUAD = 4;
constexpr int RUN = 32, LOG_RUN = 5;

ALWI void mm_begin(uint32_t in0, uint32_t in1, uint32_t transpose) {
    reconfig_data_format<SrcOrder::Reverse>(in0, in1);
    matmul_init(in0, in1, transpose);
}

ALWI void copy_begin(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
}

// DST 0 holds a descending and DST 1 an ascending 32-run per column. Afterwards DST 0 holds the larger 32 descending,
// DST 1 the smaller 32 ascending, so DST 1 is a valid partner for the next level's descending buffer tile.
ALWI void merge_runs() {
    ckernel::topk_merge(0, 0, RUN);
    ckernel::topk_rebuild(0, false, 0, RUN, LOG_RUN, 0);
}

// Level 0: the incoming tile is unsorted, so both tiles are first sorted into 32-runs.
ALWI void insert_unsorted() {
    ckernel::topk_tile_init();
    ckernel::topk_local_sort(0, 0, LOG_RUN - 1);
    merge_runs();
}

ALWI void insert_sorted() {
    ckernel::topk_tile_init();
    merge_runs();
}

ALWI void pack_one(uint32_t dst, uint32_t cb) {
    CircularBuffer out(cb);
    out.reserve_back(1);
    pack_tile(dst, cb);
    out.push_back(1);
}

ALWI void take_front(uint32_t cb, uint32_t dst) {
    CircularBuffer in(cb);
    in.wait_front(1);
    copy_tile(cb, 0, dst);
    in.pop_front(1);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t NBPT = get_named_compile_time_arg_val("NBPT");
    constexpr uint32_t NBGT = get_named_compile_time_arg_val("NBGT");
    constexpr uint32_t NBPT64 = get_named_compile_time_arg_val("NBPT64");
    constexpr uint32_t NBGT64 = get_named_compile_time_arg_val("NBGT64");
    constexpr uint32_t F = get_named_compile_time_arg_val("F");
    constexpr uint32_t KT = get_named_compile_time_arg_val("KT");
    constexpr uint32_t MC = get_named_compile_time_arg_val("MC");
    constexpr uint32_t NX = get_named_compile_time_arg_val("NX");
    constexpr uint32_t UNITS = get_named_compile_time_arg_val("UNITS");
    constexpr uint32_t NCORES = get_named_compile_time_arg_val("NCORES");
    constexpr bool TOP_P = get_named_compile_time_arg_val("TOP_P") == 1;
    constexpr bool CAPPED = get_named_compile_time_arg_val("CAPPED") == 1;
    constexpr uint32_t S = NBGT / NBPT;
    constexpr uint32_t EDGE = FULL + F, N_SEL = EDGE + S;
    static_assert(NBGT % QUAD == 0 && MC % QUAD == 0 && NBGT64 % MC == 0, "tiles go in batches of 4");
    static_assert(KT >= 1 && KT <= NBGT && NBPT64 <= F * NBPT);

    compute_kernel_hw_startup(cb_s, cb_sel, cb_acc);

    const uint32_t ci = static_cast<uint32_t>(get_absolute_logical_y()) * NX + get_absolute_logical_x();
    const uint32_t unit_start = ci * UNITS / NCORES;
    const uint32_t unit_count = (ci + 1) * UNITS / NCORES - unit_start;
    if (unit_count == 0) {
        return;
    }
    CircularBuffer cs(cb_s), csel(cb_sel), creq(cb_req), cmask(cb_mask), cthr(cb_thr), cm(cb_m);
    csel.wait_front(N_SEL);
    creq.wait_front(1);
    [[maybe_unused]] const uint32_t tau = read_tile_value(cb_req, 0, REQ_VALUE);
    uint32_t real[S];
    for (uint32_t s = 0; s < S; ++s) {
        real[s] = read_tile_value(cb_req, 0, REQ_KEY + s);
    }

    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        // ---- running sort. The buffer holds min(c, KT) tiles before tile c: the level after them merges with a
        // SENTINEL tile, the levels past it are skipped; the loser of the last level is dropped.
        for (uint32_t c = 0; c < NBGT; ++c) {
            cs.wait_front(c + 1);
            const uint32_t levels = c < KT ? c + 1 : KT;
            for (uint32_t p = 0; p < levels; ++p) {
                tile_regs_acquire();
                if (p == 0) {
                    reconfig_data_format_srca(cb_s);
                    transpose_init(cb_s);
                    transpose_tile(cb_s, c, 1);
                } else {
                    copy_begin(cb_loser);
                    take_front(cb_loser, 1);
                }
                if (p < c) {
                    copy_begin(cb_acc);
                    take_front(cb_acc, 0);
                } else {
                    copy_begin(cb_sel);
                    copy_tile(cb_sel, SENT, 0);
                }
                if (p == 0) {
                    insert_unsorted();
                } else {
                    insert_sorted();
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_one(0, cb_acc);
                if (p + 1 < levels) {
                    pack_one(1, cb_loser);
                }
                tile_regs_release();
            }
        }

        if constexpr (TOP_P) {
            // ---- sorted weights clamped at 0: to the writer, and back to cb_acc for the running sum
            copy_begin(cb_acc);
            relu_tile_init();
            for (uint32_t p = 0; p < KT; ++p) {
                tile_regs_acquire();
                take_front(cb_acc, 0);
                relu_tile(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_one(0, cb_fin);
                pack_one(0, cb_acc);
                tile_regs_release();
            }
            // ---- running sum down the sorted positions; its last row is the row total unless CAPPED
            cumsum_tile_init();
            for (uint32_t p = 0; p < KT; ++p) {
                tile_regs_acquire();
                take_front(cb_acc, 0);
                cumsum_tile(0, p == 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_one(0, cb_cum);
                if (!CAPPED && p + 1 == KT) {
                    pack_one(0, cb_acc);
                }
                tile_regs_release();
            }
            // ---- target = tau * row total; CAPPED: the total is the running sum over the unsorted tiles
            tile_regs_acquire();
            if constexpr (CAPPED) {
                reconfig_data_format_srca(cb_s);
                transpose_init(cb_s);
                cumsum_tile_init();
                for (uint32_t c = 0; c < NBGT; ++c) {
                    transpose_tile(cb_s, c, 0);
                    cumsum_tile(0, c == 0);
                }
            } else {
                take_front(cb_acc, 0);
            }
            binop_with_scalar_tile_init();
            mul_unary_tile(0, tau);
            tile_regs_commit();
            tile_regs_wait();
            pack_one(0, cb_tgt);
            tile_regs_release();
        } else {
            copy_begin(cb_acc);
            for (uint32_t p = 0; p < KT; ++p) {
                tile_regs_acquire();
                take_front(cb_acc, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_one(0, cb_fin);
                tile_regs_release();
            }
        }

        // ---- m = (W >= thr)
        cthr.wait_front(1);
        pack_reconfig_data_format(cb_m);
        for (uint32_t c0 = 0; c0 < NBGT; c0 += QUAD) {
            tile_regs_acquire();
            copy_begin(cb_s);
            for (uint32_t i = 0; i < QUAD; ++i) {
                copy_tile(cb_s, c0 + i, i);
            }
            copy_begin(cb_thr);
            copy_tile(cb_thr, 0, 5);
            ge_binary_tile_init();
            for (uint32_t i = 0; i < QUAD; ++i) {
                ge_binary_tile(i, 5, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            cm.reserve_back(QUAD);
            for (uint32_t i = 0; i < QUAD; ++i) {
                pack_tile(i, cb_m);
            }
            cm.push_back(QUAD);
            tile_regs_release();
        }
        cthr.pop_front(1);
        cs.pop_front(NBGT);

        // ---- mask tile o = m[c] @ selector: the selector doubles the columns of half a 128-token tile (F = 2) and
        // keeps only the shard's real blocks.
        cm.wait_front(NBGT);
        pack_reconfig_data_format(cb_mask);
        pack_untilize_dest_init<QUAD, MC>(cb_mask);
        for (uint32_t chunk = 0; chunk < NBGT64 / MC; ++chunk) {
            cmask.reserve_back(1);
            for (uint32_t b = 0; b < MC / QUAD; ++b) {
                tile_regs_acquire();
                mm_begin(cb_m, cb_sel, 0);
                for (uint32_t i = 0; i < QUAD; ++i) {
                    const uint32_t o = chunk * MC + b * QUAD + i;
                    const uint32_t s = o / NBPT64, j = o % NBPT64;
                    const uint32_t sel = (j + 1) * 32 <= real[s] ? FULL + j % F : j * 32 >= real[s] ? ZERO : EDGE + s;
                    matmul_tiles(cb_m, cb_sel, s * NBPT + j / F, sel, i);
                }
                typecast_tile_init<
                    static_cast<uint32_t>(DataFormat::Float32),
                    static_cast<uint32_t>(DataFormat::UInt32)>();
                for (uint32_t i = 0; i < QUAD; ++i) {
                    typecast_tile<
                        static_cast<uint32_t>(DataFormat::Float32),
                        static_cast<uint32_t>(DataFormat::UInt32)>(i);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_untilize_dest<QUAD, MC>(cb_mask, 1, b);
                tile_regs_release();
            }
            cmask.push_back(1);
        }
        pack_untilize_uninit(cb_mask);
        cm.pop_front(NBGT);
        pack_reconfig_data_format(cb_acc);
    }
}
