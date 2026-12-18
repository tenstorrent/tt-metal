// SPDX-License-Identifier: Apache-2.0
// Fused decode attention (P2) compute: per split a flash-attention partial (row max m, row sum l, unnormalized O)
// over the user's q tile with the stock SDPA decode helpers (same arithmetic as the stock decode kernel's bf16
// path), then the fixed binary-tree merge over the splits: inside the worker by a binary counter over level
// buffers, across workers through the writer's inbox. Every merge is merge(left = lower splits, right = upper
// splits) with left as correction_block's "prev" and right as its "worker", whichever core runs it, so the result
// does not depend on how many splits a core holds. The root normalizes O and hands it to the writer.
//
// Compile-time args: q, k, v, mask, scale, ctrl, qk, oim, acc, cmax, pmax, csum, psum, ed1, ed2, io, im, il, so, sm,
//                    sl, fin, then 5 x (lo, lm, ll) level buffers, then B, G, S, DHt, BT, NKV, WIN, CK, ipw, R,
//                    rounds, nlev, HPG, TH, scale_fp32
// Runtime args: w
#define REDUCE_OP (PoolType::MAX)
#define REDUCE_DIM (ReduceDim::REDUCE_ROW)

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/bcast.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "ttnn/operations/transformer/sdpa/device/kernels/compute/compute_common.hpp"
#include "api/debug/kernel_profiler.hpp"
#include "at_geom.hpp"

constexpr uint32_t cb_q = get_compile_time_arg_val(0);
constexpr uint32_t cb_k = get_compile_time_arg_val(1);
constexpr uint32_t cb_v = get_compile_time_arg_val(2);
constexpr uint32_t cb_mask = get_compile_time_arg_val(3);
constexpr uint32_t cb_scale = get_compile_time_arg_val(4);
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(5);
constexpr uint32_t cb_qk = get_compile_time_arg_val(6);
constexpr uint32_t cb_oim = get_compile_time_arg_val(7);
constexpr uint32_t cb_acc = get_compile_time_arg_val(8);
constexpr uint32_t cb_cmax = get_compile_time_arg_val(9);
constexpr uint32_t cb_pmax = get_compile_time_arg_val(10);
constexpr uint32_t cb_csum = get_compile_time_arg_val(11);
constexpr uint32_t cb_psum = get_compile_time_arg_val(12);
constexpr uint32_t cb_ed1 = get_compile_time_arg_val(13);
constexpr uint32_t cb_ed2 = get_compile_time_arg_val(14);
constexpr uint32_t cb_io = get_compile_time_arg_val(15);
constexpr uint32_t cb_im = get_compile_time_arg_val(16);
constexpr uint32_t cb_il = get_compile_time_arg_val(17);
constexpr uint32_t cb_so = get_compile_time_arg_val(18);
constexpr uint32_t cb_sm = get_compile_time_arg_val(19);
constexpr uint32_t cb_sl = get_compile_time_arg_val(20);
constexpr uint32_t cb_fin = get_compile_time_arg_val(21);
constexpr uint32_t LV0 = 22;
constexpr uint32_t MAXLEV = 5;
constexpr uint32_t C0 = LV0 + 3 * MAXLEV;
constexpr uint32_t S = get_compile_time_arg_val(C0 + 2);
constexpr uint32_t DHt = get_compile_time_arg_val(C0 + 3);
constexpr uint32_t WIN = get_compile_time_arg_val(C0 + 6);
constexpr uint32_t CK = get_compile_time_arg_val(C0 + 7);
constexpr uint32_t ipw = get_compile_time_arg_val(C0 + 8);
constexpr uint32_t rounds = get_compile_time_arg_val(C0 + 10);
constexpr uint32_t TH = get_compile_time_arg_val(C0 + 13);
constexpr uint32_t SCALE = get_compile_time_arg_val(C0 + 14);
// [TH, 32] q-row tiles: faces 0 and 1 only (as the stock decode kernel's half tiles)
constexpr VectorMode VM = TH < 32 ? VectorMode::R : VectorMode::RC;
constexpr uint32_t SBW = 4;                // PV output subblock width (DEST holds 4 fp32 tiles)
constexpr uint32_t QSW = CK < 4 ? CK : 4;  // QK output subblock width
static_assert(DHt % SBW == 0 && CK % QSW == 0, "subblock shapes");

inline uint32_t lev_o(uint32_t L) {
    constexpr uint32_t t[MAXLEV] = {
        get_compile_time_arg_val(LV0 + 0),
        get_compile_time_arg_val(LV0 + 3),
        get_compile_time_arg_val(LV0 + 6),
        get_compile_time_arg_val(LV0 + 9),
        get_compile_time_arg_val(LV0 + 12)};
    return t[L];
}
inline uint32_t lev_m(uint32_t L) {
    constexpr uint32_t t[MAXLEV] = {
        get_compile_time_arg_val(LV0 + 1),
        get_compile_time_arg_val(LV0 + 4),
        get_compile_time_arg_val(LV0 + 7),
        get_compile_time_arg_val(LV0 + 10),
        get_compile_time_arg_val(LV0 + 13)};
    return t[L];
}
inline uint32_t lev_l(uint32_t L) {
    constexpr uint32_t t[MAXLEV] = {
        get_compile_time_arg_val(LV0 + 2),
        get_compile_time_arg_val(LV0 + 5),
        get_compile_time_arg_val(LV0 + 8),
        get_compile_time_arg_val(LV0 + 11),
        get_compile_time_arg_val(LV0 + 14)};
    return t[L];
}

// acc = acc * bcast_cols(e_acc) + other [* bcast_cols(e_other) if scale_other], one pass with an fp32 add in DEST;
// acc in place, other and the factors popped. The sum is symmetric, so merge(left, right) gives the same bits
// whichever side is acc.
template <bool scale_other>
void scale_add(uint32_t other, uint32_t e_acc, uint32_t e_other) {
    constexpr uint32_t GR = 2;  // tiles per DEST acquire (fp32 half-sync DEST holds 4: 2 results + 2 addends)
    static_assert(DHt % GR == 0);
    cb_wait_front(cb_acc, DHt);
    cb_wait_front(other, DHt);
    cb_wait_front(e_acc, 1);
    cb_wait_front(e_other, 1);
    reconfig_data_format(cb_acc, e_acc);
    pack_reconfig_data_format(cb_acc);
    for (uint32_t i = 0; i < DHt; i += GR) {
        tile_regs_acquire();
        mul_bcast_cols_init(cb_acc, e_acc);
        for (uint32_t t = 0; t < GR; ++t) {
            mul_tiles_bcast_cols(cb_acc, e_acc, t, 0, t);
        }
        if constexpr (scale_other) {
            mul_bcast_cols_init(other, e_other);
            for (uint32_t t = 0; t < GR; ++t) {
                mul_tiles_bcast_cols(other, e_other, i + t, 0, GR + t);
            }
        } else {
            copy_init(other);
            for (uint32_t t = 0; t < GR; ++t) {
                copy_tile(other, i + t, GR + t);
            }
        }
        add_binary_tile_init();
        for (uint32_t t = 0; t < GR; ++t) {
            add_binary_tile(t, GR + t, t);
        }
        tile_regs_commit();
        cb_pop_front(cb_acc, GR);
        cb_reserve_back(cb_acc, GR);
        tile_regs_wait();
        for (uint32_t t = 0; t < GR; ++t) {
            pack_tile(t, cb_acc);
        }
        tile_regs_release();
        cb_push_back(cb_acc, GR);
    }
    cb_pop_front(other, DHt);
    cb_pop_front(e_acc, 1);
    if (e_other != e_acc) {
        cb_pop_front(e_other, 1);
    }
}

// one split: flash loop over its chunks; leaves (acc, pmax, psum)
void flash_split(const AtGeom& gm, uint32_t j) {
    const uint32_t nch = at_split_chunks(gm, j, CK);
    for (uint32_t k = 0; k < nch; ++k) {
        matmul_blocks(cb_q, cb_k, cb_qk, 1, CK, DHt, 1, CK / QSW, DHt, 1, QSW, true, false, cb_mask, cb_mask);
        if (at_masked(gm, j, k, nch)) {
            reconfig_data_format(cb_qk, cb_mask);
            add_block_inplace<true>(cb_qk, cb_mask, CK);
        }
        reconfig_data_format(cb_qk, cb_scale);
        pack_reconfig_data_format(cb_cmax);
        reduce_c<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_qk, cb_scale, 1, VM>(cb_cmax, cb_pmax, CK, k > 0);
        reconfig_data_format(cb_qk, cb_cmax);
        pack_reconfig_data_format(cb_qk);
        sub_exp_block_bcast_cols_inplace<cb_qk, 1, SCALE, true, false, VM>(cb_cmax, cb_csum, CK);
        cb_wait_front(cb_qk, CK);
        reconfig_data_format(cb_qk, cb_scale);
        pack_reconfig_data_format(cb_csum);
        reduce_c<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_qk, cb_scale, 1, VM>(cb_csum, cb_csum, CK, false);
        reconfig_data_format(cb_v, cb_qk);
        pack_reconfig_data_format(cb_oim);
        const uint32_t out_cb = k == 0 ? cb_acc : cb_oim;
        matmul_blocks(cb_qk, cb_v, out_cb, 1, DHt, CK, 1, DHt / SBW, CK, 1, SBW, false, false, cb_mask, cb_mask);
        reconfig_data_format_srca(cb_oim);
        cb_pop_front(cb_qk, CK);
        if (k > 0) {
            reconfig_data_format(cb_pmax, cb_cmax);
            pack_reconfig_data_format(cb_ed1);
            sub_exp_block<SCALE>(cb_pmax, cb_cmax, cb_ed1, 1);
            cb_pop_front(cb_pmax, 1);
            mul_block_inplace(cb_psum, cb_ed1, 1);
            reconfig_data_format(cb_csum, cb_psum);
            pack_reconfig_data_format(cb_csum);
            add_block_inplace<true>(cb_csum, cb_psum, 1);
            scale_add<false>(cb_oim, cb_ed1, cb_ed1);
        }
        reconfig_data_format(cb_cmax, cb_cmax);
        pack_reconfig_data_format(cb_pmax);
        move_block<true>(cb_cmax, cb_pmax, 1);
        move_block<true>(cb_csum, cb_psum, 1);
    }
}

// merge(left = (lo, lm, ll), right = (ro, rm, rl)) -> (acc, pmax, psum); acc is lo or ro, (pmax, psum) is (lm, ll)
// or (rm, rl); the other side is only read and popped.
void merge(uint32_t lo, uint32_t lm, uint32_t ll, uint32_t ro, uint32_t rm, uint32_t rl) {
    reconfig_data_format(rm, lm);
    pack_reconfig_data_format(cb_cmax);
    correction_block<SCALE, VM>(rm, rl, cb_cmax, lm, cb_csum, ll, cb_ed1, cb_ed2, 1);
    cb_pop_front(lm, 1);
    cb_pop_front(rm, 1);
    if (lo == cb_acc) {
        scale_add<true>(ro, cb_ed1, cb_ed2);
    } else {
        scale_add<true>(lo, cb_ed2, cb_ed1);
    }
    reconfig_data_format(cb_cmax, cb_cmax);
    pack_reconfig_data_format(cb_pmax);
    move_block<true>(cb_cmax, cb_pmax, 1);
    move_block<true>(cb_csum, cb_psum, 1);
}

void move_partial(uint32_t fo, uint32_t fm, uint32_t fl, uint32_t to, uint32_t tm, uint32_t tl) {
    reconfig_data_format(fo, fo);
    pack_reconfig_data_format(to);
    move_block<true>(fo, to, DHt);
    move_block<true>(fm, tm, 1);
    move_block<true>(fl, tl, 1);
}

void kernel_main() {
    const uint32_t w = get_arg_val<uint32_t>(0);
    if (w == 0xFFFFFFFFu) {
        return;  // not a worker (the program spans the grid so its binaries go out by multicast)
    }
    const uint32_t j0 = (w * ipw) % S;
    const uint32_t b = j0 / ipw;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_qk);
    matmul_init(cb_q, cb_k);

    {
        DeviceZoneScopedN("AT-WAITQ");
        cb_wait_front(cb_ctrl, 1);
        cb_wait_front(cb_q, DHt);
    }
    const int32_t pos = (int32_t)read_tile_value(cb_ctrl, 0, 0);
    const AtGeom gm = at_geom(pos, WIN, S, CK);

    bool full[MAXLEV] = {false, false, false, false, false};
    bool cur = false;  // (acc, pmax, psum) holds a partial
    for (uint32_t i = 0; i < ipw; ++i) {
        const uint32_t j = j0 + i;
        cur = j < gm.nne;
        if (cur) {
            DeviceZoneScopedN("AT-LEAF");
            flash_split(gm, j);
        }
        uint32_t idx = i, L = 0;
        while (idx & 1) {
            DeviceZoneScopedN("AT-FOLD");
            if (cur) {
                merge(lev_o(L), lev_m(L), lev_l(L), cb_acc, cb_pmax, cb_psum);
            } else if (full[L]) {
                move_partial(lev_o(L), lev_m(L), lev_l(L), cb_acc, cb_pmax, cb_psum);
                cur = true;
            }
            full[L] = false;
            idx >>= 1;
            ++L;
        }
        if (i + 1 < ipw) {
            if (cur) {
                move_partial(cb_acc, cb_pmax, cb_psum, lev_o(L), lev_m(L), lev_l(L));
            }
            full[L] = cur;
        }
    }

    bool root = true;
    for (uint32_t l = 0; l < rounds; ++l) {
        DeviceZoneScopedN("AT-RND");
        if ((b >> l) & 1) {
            root = false;
            if (cur) {
                move_partial(cb_acc, cb_pmax, cb_psum, cb_so, cb_sm, cb_sl);
            }
            break;
        }
        if ((b + (1u << l)) * ipw < gm.nne) {
            merge(cb_acc, cb_pmax, cb_psum, cb_io, cb_im, cb_il);  // the inbox is only read and popped
        }
    }

    if (root) {
        DeviceZoneScopedN("AT-FIN");
        reconfig_data_format(cb_psum, cb_psum);
        pack_reconfig_data_format(cb_psum);
        recip_block_inplace(cb_psum, 1);
        reconfig_data_format(cb_acc, cb_psum);
        pack_reconfig_data_format(cb_fin);
        mul_block_bcast_cols<1, DHt, true, false>(cb_acc, cb_psum, cb_fin);
        cb_pop_front(cb_pmax, 1);
    }
    cb_pop_front(cb_q, DHt);
    cb_pop_front(cb_ctrl, 1);
}
