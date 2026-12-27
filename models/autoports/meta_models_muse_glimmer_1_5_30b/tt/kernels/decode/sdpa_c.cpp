// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core P compute. Per user: e = exp(Q @ K^T) (scores are bounded by 43.8, no max needed), e @ V and the row sums of the
// same rounded e, over this core's KV blocks; then the sums of its group for the users it leads, members in order.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "attend.hpp"
#include "attend_unit.hpp"
#include "common.hpp"
#include "reduce.hpp"
#include "ring.hpp"
#ifndef ABL
#define ABL 0  // tests: parts left out (tests/probe/sdpa_ablate.py)
#endif
namespace {
constexpr uint32_t UNITS = d::KVB / 64;  // MAXB: blocks per accumulation, at most the ring
FORCE_INLINE void take(uint32_t t) {
    cb_wait_front(t, 1);
    cb_pop_front(t, 1);
}
// the tile CB over the ring points at the b-th waiting block
FORCE_INLINE void point(uint32_t b) {
    UNPACK(({
        const LocalCBInterface& r = get_local_cb_interface(d::KRING);
        uint32_t p = r.fifo_rd_ptr + b * (d::KVB / 16);
        get_local_cb_interface(d::KV).fifo_rd_ptr = p >= r.fifo_limit ? p - r.fifo_size : p;
    }));
}
FORCE_INLINE void copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}
// the packer's format and tile shape
FORCE_INLINE void pack_to(uint32_t cb) {
    pack_reconfig_data_format(cb);
    pack_init(cb);
}
// V sums and exp sums (reduce.hpp)
FORCE_INLINE void pack_sums(uint32_t cb, uint32_t values, uint32_t sums) {
    tile_regs_commit();
    tile_regs_wait();
    pack_to(cb);
    cb_reserve_back(cb, 2);
    pack_tile(values, cb);
    pack_tile(sums, cb);
    cb_push_back(cb, 2);
    tile_regs_release();
    pack_to(d::E);
}
// exp(scores) of the block's tokens from .. to - 1 = 0
FORCE_INLINE void drop(uint32_t from, uint32_t to) {
    for (uint32_t i = from / 32; i <= (to - 1) / 32; ++i) {
        attn::drop_columns(i, static_cast<int>(from) - static_cast<int>(32 * i), static_cast<int>(to) - static_cast<int>(32 * i));
    }
}
// this core's blocks of the rows u0 .. u1 - 1 (more than one: they share the blocks), a chunk at a time, every row on each chunk.
// C: the logical core; hi: the last row's last block. A row's sums between chunks wait in EACC, in row order, in halves (attend.hpp):
// the bits do not depend on the size of the chunks.
void attend(uint32_t l, uint32_t u0, uint32_t u1, uint32_t C, uint32_t nb, uint32_t hi) {
    bool tail = hi % d::SDPA == C || d::straddles(d::range(l, d::position(u1 - 1)), u0, C);
    for (uint32_t done = 0, m; done < nb; done += m) {
        m = nb - done < MAXB ? nb - done : MAXB;
        for (uint32_t u = u0; u < u1; ++u) {
            const uint32_t pos = d::position(u);
            const d::Range r = d::range(l, pos);
            const uint32_t all = d::n_blocks(r, C);  // a unit's last block may be none of the first row's, its first block none of the last row's
            if (all <= done) {
                continue;
            }
            const uint32_t k = all - done < m ? all - done : m;
            const bool end = done + k == all;
            // tokens of the first block before the window, and of the last block after the row's own
            const uint32_t from = done == 0 && r.lo % d::SDPA == C && !d::is_global(l) && pos >= d::WINDOW ? (pos - d::WINDOW + 1) % d::BLOCK : 0;
            const uint32_t to = end && r.hi % d::SDPA == C ? pos % d::BLOCK + 1 : d::BLOCK;
            cb_reserve_back(d::E, 4 * MAXB);
            reconfig_full_operand<SrcOrder::Reverse>(d::Q, d::KV);
            attn::mm_init(d::Q, d::KV, true);
            attn::exp_init();
            for (uint32_t b = 0; b < k; ++b) {
                cb_wait_front(d::KRING, (b + 1) * UNITS);
                if (tail && done + b + 1 == nb) {
                    take(d::T_TAIL);
                    tail = false;
                }
                point(b);
                tile_regs_acquire();
                if (!(ABL & 2)) {
                    for (uint32_t i = 0; i < 4; ++i) {
                        attn::mm_unpack(d::Q, d::KV, 5 * u + i, 4 * i);
                    }
                    attn::mm_math(0, 4);
                }
                for (uint32_t i = 0; i < 4 && !(ABL & 1); ++i) {
                    attn::exp_halves(i);
                }
                const bool first = from && b == 0, last = to < d::BLOCK && b == k - 1;
                if (first || last) {
                    attn::sfpi_init();
                    if (first) {
                        drop(0, from);
                    }
                    if (last) {
                        drop(to, d::BLOCK);
                    }
                    attn::exp_init();
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) {
                    pack_tile<true>(i, d::E, 4 * b + i);
                }
                tile_regs_release();
            }
            cb_push_back(d::E, 4 * MAXB);
            cb_wait_front(d::E, 4 * MAXB);
            tile_regs_acquire();
            if (done) {
                cb_wait_front(d::EACC, 5);
                copy_from(d::EACC);
                for (uint32_t i = 0; i < 5; ++i) {
                    copy_tile(d::EACC, i, i);
                }
                cb_pop_front(d::EACC, 5);
                reconfig_full_operand<SrcOrder::Reverse>(d::E, d::KV);
            }
            attn::mm_init(d::E, d::KV, false);
            if (!(ABL & 4)) {
                for (uint32_t b = 0; b < k; ++b) {
                    point(b);
                    for (uint32_t i = 0; i < 4; ++i) {
                        attn::mm_unpack(d::E, d::KV, 4 * b + i, 16 + 4 * i);
                    }
                }
                attn::mm_math(0, 4 * k);
            }
            reconfig_full_operand(d::E, d::E);
            add_init(d::E, d::E, true);
            for (uint32_t i = 0; i < 2 * k && !(ABL & 8); ++i) {
                add_tiles(d::E, d::E, 2 * i, 2 * i + 1, 4);
            }
            if (end) {
                strips::init();
                strips::fold();
                sfpu_row_sum_init();
                sfpu_row_sum_band_pair<0, 1>(4);
                pack_sums(d::R_OUT, 5, 4);
            } else {
                tile_regs_commit();
                tile_regs_wait();
                pack_to(d::EACC);
                cb_reserve_back(d::EACC, 5);
                for (uint32_t i = 0; i < 5; ++i) {
                    pack_tile(i, d::EACC);
                }
                cb_push_back(d::EACC, 5);
                tile_regs_release();
                pack_to(d::E);
            }
            cb_pop_front(d::E, 4 * MAXB);
        }
        cb_pop_front(d::KRING, m * UNITS);
    }
}
// EACCU may lie in a larger buffer: the sums of the s-th 4 rows are always at its s-th place, not where the CB's pointers have got to
FORCE_INLINE void sums_at(uint32_t s) {
    UNPACK(({
        LocalCBInterface& c = get_local_cb_interface(d::EACCU);
        c.fifo_rd_ptr = c.fifo_limit - c.fifo_size + 9 * s * c.fifo_page_size;
    }));
    PACK(({
        LocalCBInterface& c = get_local_cb_interface(d::EACCU);
        c.fifo_wr_ptr = c.fifo_limit - c.fifo_size + 9 * s * c.fifo_page_size;
    }));
}
// The same for the rows u0 .. u1 - 1 of a group, 4 at once (attend_unit.hpp), all of them on each chunk. Every row runs over all blocks of
// the span: outside its own tokens e is 0.
void attend_unit(uint32_t l, uint32_t u0, uint32_t u1, uint32_t C, uint32_t nb, d::Range span) {
    const uint32_t j0 = d::first_block(span, C);
    const int window = d::is_global(l) ? 1 << 30 : static_cast<int>(d::WINDOW);
    bool tail = span.hi % d::SDPA == C || d::straddles(d::range(l, d::position(u1 - 1)), u0, C);
    cb_wait_front(d::QU, d::SHARE);
    for (uint32_t done = 0, m; done < nb; done += m) {
        m = nb - done < MAXB ? nb - done : MAXB;
        for (uint32_t u = u0; u < u1; u += d::UNIT) {
            const uint32_t r = u1 - u < d::UNIT ? u1 - u : d::UNIT;
            const bool half = r <= 2;
            sums_at((u - u0) / d::UNIT);
            cb_reserve_back(d::EU, 4 * MAXB);
            reconfig_full_operand<SrcOrder::Reverse>(d::QU, d::KV);
            pack_to(d::EU);
            unit::mm_init<true>(d::QU, d::KV, 2, half);
            unit::exp_init();
            uint32_t bank = 0;
            for (uint32_t b = 0; b < m; ++b) {
                cb_wait_front(d::KRING, (b + 1) * UNITS);
                if (tail && done + b + 1 == nb) {
                    take(d::T_TAIL);
                    tail = false;
                }
                point(b);
                const int first = static_cast<int>(d::BLOCK * (j0 + d::SDPA * (done + b)));  // the block's first token; a row attends to the window up to its position
                const bool all = static_cast<int>(d::position(u)) - first >= static_cast<int>(d::BLOCK) - 1 && static_cast<int>(d::position(u + r - 1)) - first < window;
                for (uint32_t s = 0; s < 4; s += 2, bank ^= 1) {
                    unit::acquire(bank);
                    if (!(ABL & 2)) {
                        for (uint32_t i = 0; i < 4; ++i) {
                            unit::mm_unpack(d::QU, d::KV, u - u0 + i, 4 * i + s, 2);
                        }
                        unit::mm_math(4 * bank, 2, 4);
                    }
                    unit::commit(bank);
                    unit::wait(bank);
                    for (uint32_t c = 0; c < 2 && !(ABL & 1); ++c) {
                        unit::exp(4 * bank + 2 * c, half);
                    }
                    if (!all) {
                        for (uint32_t c = 0; c < 2; ++c) {
                            for (uint32_t v = 0; v < r; ++v) {
                                const int to = static_cast<int>(d::position(u + v)) + 1 - first - static_cast<int>(32 * (s + c)), from = to - window;
                                if (to < 32 || from > 0) {
                                    unit::drop(4 * bank + 2 * c, v, from, to);
                                }
                            }
                        }
                        unit::exp_init();
                    }
                    unit::exp_done();
                    for (uint32_t c = 0; c < 2; ++c) {
                        pack_tile<true>(4 * bank + 2 * c, d::EU, 4 * b + s + c);
                    }
                    unit::release(bank);
                }
            }
            cb_push_back(d::EU, 4 * MAXB);
            cb_wait_front(d::EU, 4 * MAXB);  // the banks are clear, too
            const bool end = done + m == nb;
            tile_regs_acquire();
            if (done) {
                cb_wait_front(d::EACCU, 9);
                copy_from(d::EACCU);
                for (uint32_t i = 0; i < 8; ++i) {
                    copy_tile(d::EACCU, i, i);
                }
                cb_pop_front(d::EACCU, 8);
            }
            reconfig_full_operand<SrcOrder::Reverse>(d::EU, d::KV);
            unit::mm_init<false>(d::EU, d::KV, 4, half);
            if (!(ABL & 4)) {
                for (uint32_t b = 0; b < m; ++b) {
                    point(b);
                    for (uint32_t i = 0; i < 4; ++i) {
                        unit::mm_unpack(d::EU, d::KV, 4 * b + i, 16 + 4 * i, 4);
                    }
                }
                unit::mm_math(0, 4, 4 * m);
            }
            if (end) {
                strips::init();
                unit::fold(r);  // the rows' V sums: tiles 1, 3, 5, 7
            } else {
                tile_regs_commit();
                tile_regs_wait();
                pack_to(d::EACCU);
                cb_reserve_back(d::EACCU, 8);
                for (uint32_t i = 0; i < 8; ++i) {
                    pack_tile(i, d::EACCU);
                }
                cb_push_back(d::EACCU, 8);
                tile_regs_release();
                tile_regs_acquire();
            }
            if (done) {
                copy_from(d::EACCU);
                copy_tile(d::EACCU, 0, 0);
                cb_pop_front(d::EACCU, 1);
            } else if (end) {
                unit::zero();
            }
            reconfig_full_operand(d::EU, d::EU);
            add_init(d::EU, d::EU, true);
            for (uint32_t i = 0; i < 2 * m && !(ABL & 8); ++i) {
                add_tiles(d::EU, d::EU, 2 * i, 2 * i + 1, 0);
            }
            if (end) {
                sfpu_row_sum_init();
                sfpu_row_sum_band_pair<0, 1>(0);
                sfpu_row_sum_band_pair<2, 3>(0);
                if (!half) {
                    sfpu_row_sum_band_pair<4, 5>(0);
                    sfpu_row_sum_band_pair<6, 7>(0);
                }
                unit::sum_strips(r);
            }
            tile_regs_commit();
            tile_regs_wait();
            if (end) {
                pack_to(d::R_OUT);
                for (uint32_t v = 0; v < r; ++v) {
                    if (!d::n_blocks(d::range(l, d::position(u + v)), C)) {
                        continue;  // nobody waits for it
                    }
                    cb_reserve_back(d::R_OUT, 2);
                    pack_tile(2 * v + 1, d::R_OUT);
                    pack_tile(2 * v, d::R_OUT);
                    cb_push_back(d::R_OUT, 2);
                }
            } else {
                cb_reserve_back(d::EACCU, 1);
                pack_tile(0, d::EACCU);
                cb_push_back(d::EACCU, 1);
            }
            tile_regs_release();
            cb_pop_front(d::EU, 4 * MAXB);
        }
        cb_pop_front(d::KRING, m * UNITS);
    }
    cb_pop_front(d::QU, d::SHARE);
    pack_to(d::E);
}
// a helper's part of the FFN: 6 gate, then 6 up columns over n groups of K, activations from tile k0 of ACT_H on
void help(uint32_t n, uint32_t k0) {
    take(d::T_AH);
    cb_reserve_back(d::HP, 12);
    for (uint32_t m = 0; m < 2; ++m) {
        reconfig_full_operand<SrcOrder::Reverse>(d::ACT_H, d::HW);
        matmul_block_init(d::ACT_H, d::HW, 0, d::FC, 1, 4);
        tile_regs_acquire();
        for (uint32_t g = 0; g < n; ++g) {
            ring::front<d::HRING>(d::HW, UM);
            for (uint32_t j = 0; j < 4; ++j) {
                matmul_block(d::ACT_H, d::HW, k0 + 4 * g + j, j * d::FC, 0, 0, d::FC, 1, 4);
            }
            ring::pop<d::HRING>(UM);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(d::HP);
        for (uint32_t i = 0; i < d::FC; ++i) {
            pack_tile<true>(i, d::HP, d::FC * m + i);
        }
        tile_regs_release();
    }
    cb_push_back(d::HP, 12);
    if constexpr (d::TWO) {  // HP lies in R1, which is larger: always from its base
        PACK((get_local_cb_interface(d::HP).fifo_wr_ptr = get_local_cb_interface(d::HP).fifo_limit - get_local_cb_interface(d::HP).fifo_size));
    }
    pack_to(d::E);
}
}  // namespace
void kernel_main() {
    d::await_inputs();
    d::place();
    const uint32_t P = get_arg_val<uint32_t>(0), me = P % 8, grp = P / 8;
    const uint32_t helps = HELP ? get_arg_val<uint32_t>(1) : 0, k0 = helps ? get_arg_val<uint32_t>(2) : 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::Q, d::KV, d::E);
#if JOINT
    unit::start();
#endif
    for (uint32_t l = 0; l < LAYERS; ++l) {
        const bool global = d::is_global(l);
        for (uint32_t u = 0, e; u < NV; u = e) {
            e = d::unit_end(global, u);
            const uint32_t C = d::logical(P, global, u);
            const d::Range r = d::span(global, u, e);
            const uint32_t nb = d::n_blocks(r, C);
            if (nb) {
                take(d::T_Q);
#if JOINT
                if (d::joint(global, u, e)) {
                    attend_unit(l, u, e, C, nb, r);
                    continue;
                }
#endif
                attend(l, u, e, C, nb, r.hi);
            }
        }
        for (uint32_t u = me; u < NV; u += 8) {
            const d::Range r = d::range(l, d::position(u));
            uint32_t members = 0;
            for (uint32_t m = 0; m < 8; ++m) {
                members |= (d::n_blocks(r, 8 * grp + m) > 0) << m;
            }
            if (!members) {
                continue;
            }
            take(d::T_R1);
            tile_regs_acquire();
            copy_from(d::R1);
            strips::reduce(d::R1, d::R1_AT + u / 8 * 8, d::R1_S, d::S1_AT + u / 8, members);
            pack_sums(d::R1_OUT, 0, 7);
        }
        if (helps) {
            help(helps, k0);
        }
    }
}
