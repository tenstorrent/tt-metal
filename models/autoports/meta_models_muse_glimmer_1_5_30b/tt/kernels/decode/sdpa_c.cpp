// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core P compute. Per user: e = exp(Q @ K^T) (scores are bounded by 43.8, no max needed), e @ V and the row sums of the
// same rounded e, over this core's KV blocks; then the sums of its group for the users it leads, members in order.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/attend.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/reduce.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/ring.hpp"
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
            const uint32_t all = d::n_blocks(r, C);  // a row before the last may end a block earlier
            if (all <= done) {
                continue;
            }
            const uint32_t k = all - done < m ? all - done : m;
            const bool end = done + k == all;
            // tokens of the first block before the window, and of the last block after the row's own
            const uint32_t from = done == 0 && r.lo % d::SDPA == C && r.lo > 0 ? (pos - d::WINDOW + 1) % d::BLOCK : 0;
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
#if EXPV == 0  // tests: LLK's exp
                attn::sfpi_init();
                for (uint32_t i = 0; i < 4; ++i) {
                    attn::fold(i);
                }
                exp_tile_init<false>();
                for (uint32_t i = 0; i < 4; ++i) {
                    exp_tile<false, false, InputClamping::ClampToNegative, 4>(i, VectorMode::R);
                }
#else
                for (uint32_t i = 0; i < 4 && !(ABL & 1); ++i) {
                    attn::exp_halves(i);
                }
#endif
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
            attn::exp_done();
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
    pack_to(d::E);
}
}  // namespace
void kernel_main() {
    d::await_inputs();
    const uint32_t P = get_arg_val<uint32_t>(0), me = P % 8, grp = P / 8;
    const uint32_t helps = HELP ? get_arg_val<uint32_t>(1) : 0, k0 = helps ? get_arg_val<uint32_t>(2) : 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::Q, d::KV, d::E);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        for (uint32_t u = 0, e; u < NV; u = e) {
            e = d::unit_end(l, u);
            const uint32_t C = d::logical(P, l, u);
            const d::Range r = d::range(l, d::position(e - 1));
            const uint32_t nb = d::n_blocks(r, C);
            if (nb) {
                take(d::T_Q);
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
            strips::reduce(d::R1, u / 8 * 8, d::R1_S, u / 8, members);
            pack_sums(d::R1_OUT, 0, 7);
        }
        if (helps) {
            help(helps, k0);
        }
    }
}
