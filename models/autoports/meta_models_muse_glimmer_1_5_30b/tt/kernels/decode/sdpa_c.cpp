// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// SDPA core P compute. Per user: e = exp(Q @ K^T) (scores are bounded by 43.8, no max needed), e @ V and the row sums of the
// same rounded e, over this core's KV blocks; then the sums of its group for the users it leads, members in order.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/ring.hpp"
namespace {
constexpr VectorMode TOP = VectorMode::R;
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
FORCE_INLINE void pack5(uint32_t cb) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb);
    cb_reserve_back(cb, 5);
    for (uint32_t i = 0; i < 5; ++i) {
        pack_tile(i, cb);
    }
    cb_push_back(cb, 5);
    tile_regs_release();
}
void attend(uint32_t u, uint32_t nb, bool mask_first, bool tail, bool mask_last) {
    for (uint32_t done = 0; done < nb;) {
        const uint32_t m = nb - done < MAXB ? nb - done : MAXB;
        cb_wait_front(d::KRING, m * UNITS);
        if (tail && done + m == nb) {
            take(d::T_TAIL);
        }
        cb_reserve_back(d::E, 4 * MAXB);
        for (uint32_t b = 0; b < m; ++b) {
            point(b);
            reconfig_full_operand<SrcOrder::Reverse>(d::Q, d::KV);
            matmul_block_init(d::Q, d::KV, 1, 4, 1, 4);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) {
                matmul_block(d::Q, d::KV, 5 * u + i, 4 * i, 0, 1, 4, 1, 4);
            }
            exp_tile_init<false>();
            for (uint32_t i = 0; i < 4; ++i) {
                exp_tile<false>(i, TOP);
            }
            if ((mask_first && done + b == 0) || (mask_last && done + b == nb - 1)) {
                cb_wait_front(d::MASK, 4);
                copy_from(d::MASK);
                for (uint32_t i = 0; i < 4; ++i) {
                    copy_tile(d::MASK, i, 4);
                    sfpu_mul_bcast_row_init();
                    sfpu_mul_bcast_row(i, 4);
                }
                cb_pop_front(d::MASK, 4);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(d::E);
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
        }
        reconfig_full_operand<SrcOrder::Reverse>(d::E, d::KV);
        matmul_block_init(d::E, d::KV, 0, 4, 1, 4);
        for (uint32_t b = 0; b < m; ++b) {
            point(b);
            for (uint32_t i = 0; i < 4; ++i) {
                matmul_block(d::E, d::KV, 4 * b + i, 16 + 4 * i, 0, 0, 4, 1, 4);
            }
        }
        reconfig_full_operand(d::E, d::E);
        add_init(d::E, d::E, true);
        for (uint32_t i = 0; i < 2 * m; ++i) {
            add_tiles(d::E, d::E, 2 * i, 2 * i + 1, 4);
        }
        done += m;
        if (done == nb) {
            sfpu_row_sum_init();
            sfpu_row_sum_band_pair<0, 1>(4);
            sfpu_row_sum_band_pair<2, 3>(4);
        }
        pack5(done == nb ? d::R_OUT : d::EACC);
        cb_pop_front(d::E, 4 * MAXB);
        cb_pop_front(d::KRING, m * UNITS);
    }
}
// a helper's part: `ms` times C columns over n groups of 24 / C activations from tile k0 of ACT_H on
template <uint32_t WCB, uint32_t U, uint32_t C>
void help(uint32_t ms, uint32_t n, uint32_t k0) {
    constexpr uint32_t KG = 24 / C;
    take(d::T_AH);
    cb_reserve_back(d::HP, 12);
    for (uint32_t m = 0; m < ms; ++m) {
        reconfig_full_operand<SrcOrder::Reverse>(d::ACT_H, WCB);
        matmul_block_init(d::ACT_H, WCB, 0, C, 1, KG);
        tile_regs_acquire();
        for (uint32_t g = 0; g < n; ++g) {
            ring::front<d::HRING>(WCB, U);
            for (uint32_t j = 0; j < KG; ++j) {
                matmul_block(d::ACT_H, WCB, k0 + KG * g + j, j * C, 0, 0, C, 1, KG);
            }
            ring::pop<d::HRING>(U);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(d::HP);
        if constexpr (ROWS != 16) {  // the packer's tile shape
            pack_init(d::HP);
        }
        for (uint32_t i = 0; i < C; ++i) {
            pack_tile<true>(i, d::HP, C * m + i);
        }
        tile_regs_release();
    }
    cb_push_back(d::HP, 12);
    if constexpr (ROWS != 16) {
        pack_reconfig_data_format(d::E);
        pack_init(d::E);
    }
}
}  // namespace
void kernel_main() {
    d::await_inputs();
    const uint32_t P = get_arg_val<uint32_t>(0), me = P % 8, grp = P / 8;
    const uint32_t helps = HELP ? get_arg_val<uint32_t>(1) : 0, k0 = helps ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t qkvg = helps ? get_arg_val<uint32_t>(3) : 0, q0 = helps ? get_arg_val<uint32_t>(4) : 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::Q, d::KV, d::E);
    for (uint32_t l = 0; l < LAYERS; ++l) {
        if (qkvg) {
            help<d::HWA, UA, 3>(1, qkvg, q0);
        }
        for (uint32_t u = 0; u < NV; ++u) {
            const uint32_t pos = d::position(u), C = d::logical(P, u);
            const d::Range r = d::range(l, pos);
            const uint32_t nb = d::n_blocks(r, C);
            if (nb) {
                take(d::T_Q);
                attend(u, nb, r.lo % d::SDPA == C && r.lo > 0 && (pos - d::WINDOW + 1) % d::BLOCK,
                       r.hi % d::SDPA == C, r.hi % d::SDPA == C && pos % d::BLOCK != d::BLOCK - 1);
            }
        }
        for (uint32_t u = me; u < NV; u += 8) {
            const d::Range r = d::range(l, d::position(u));
            bool any = false;
            for (uint32_t m = 0; m < 8; ++m) {
                any |= d::n_blocks(r, 8 * grp + m) > 0;
            }
            if (!any) {
                continue;
            }
            take(d::T_R1);
            tile_regs_acquire();
            copy_from(d::R1);
            bool first = true;
            for (uint32_t m = 0; m < 8; ++m) {
                if (!d::n_blocks(r, 8 * grp + m)) {
                    continue;
                }
                for (uint32_t t = 0; t < 5; ++t) {
                    copy_tile(d::R1, (u / 8 * 8 + m) * 5 + t, first ? t : 5);
                    if (!first) {
                        add_binary_tile_init();
                        add_binary_tile(t, 5, t, TOP);
                    }
                }
                first = false;
            }
            pack5(d::R1_OUT);
        }
        if (helps) {
            help<d::HW, UM, d::FC>(2, helps, k0);
        }
    }
}
