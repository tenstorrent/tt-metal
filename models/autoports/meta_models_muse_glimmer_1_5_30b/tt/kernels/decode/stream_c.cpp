// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core compute: matmuls of the weight stream, SwiGLU, all-reduce sum, post norm + residual. fp32 DEST, full sync.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/sfpu_binary_bcast.h"
#include "api/compute/sfpu_row_sum.h"
#include "api/compute/silu_glu.h"
#include "api/compute/tile_move_copy.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/common.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/ring.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/sum_rows.hpp"

namespace {
uint32_t me, sync, n_ar;
constexpr VectorMode TOP = VectorMode::R;  // faces 0 and 1: all rows of a ROWS <= 16 tile

FORCE_INLINE void mark(uint32_t i) {
    PACK((reinterpret_cast<volatile uint32_t*>(sync + d::MARKS)[128 + i] = (uint32_t)ckernel::read_wall_clock()));
}
FORCE_INLINE void token(uint32_t t) {
    cb_reserve_back(t, 1);
    cb_push_back(t, 1);
}
FORCE_INLINE void take(uint32_t t) {
    cb_wait_front(t, 1);
    cb_pop_front(t, 1);
}
// K x C weight tiles from the ring times K activation tiles of `in`, C columns left in DEST (acquired, not committed)
template <uint32_t WCB, uint32_t U, uint32_t K, uint32_t C>
void matmul(uint32_t in, uint32_t k0 = 0) {  // K tiles from k0 on
    constexpr uint32_t KG = 24 / C;
    reconfig_full_operand<SrcOrder::Reverse>(in, WCB);
    matmul_block_init(in, WCB, 0, C, 1, KG);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K; k += KG) {
        cb_wait_front(in, k0 + (k + KG < K ? k + KG : K));
        ring::front<d::RING>(WCB, U);
        for (uint32_t j = 0; j < KG && k + j < K; ++j) {
            matmul_block(in, WCB, k0 + k + j, j * C, 0, 0, C, 1, KG);
        }
        ring::pop<d::RING>(U);
    }
}
// packs DEST 0..n-1 to tiles at.. of cb without moving its pointers
FORCE_INLINE void pack_at(uint32_t cb, uint32_t at, uint32_t n) {
    pack_reconfig_data_format(cb);
    for (uint32_t i = 0; i < n; ++i) {
        pack_tile<true>(i, cb, at + i);
    }
}
// C columns over K activations from k0 on, to tiles at.. of cb
template <uint32_t WCB, uint32_t U, uint32_t K, uint32_t C>
void part(uint32_t k0, uint32_t cb, uint32_t at) {
    matmul<WCB, U, K, C>(d::ACT_H, k0);
    tile_regs_commit();
    tile_regs_wait();
    pack_at(cb, at, C);
    tile_regs_release();
}
FORCE_INLINE void copy_from(uint32_t cb) {
    reconfig_full_operand_srca(cb);
    copy_init(cb);
}
// DEST 4 = sum of squares of DEST 0..3 (scratch 5)
FORCE_INLINE void squares() {
    for (uint32_t i = 0; i < 4; ++i) {
        mul_binary_tile_init();
        mul_binary_tile(i, i, i ? 5 : 4, TOP);
        if (i) {
            add_binary_tile_init();
            add_binary_tile(4, 5, 4, TOP);
        }
    }
}
// second half of the squares: add the first half's (ACC), sum each row into column 0
FORCE_INLINE void finish_sum() {
    copy_from(d::ACC);
    cb_wait_front(d::ACC, 1);
    copy_tile(d::ACC, 0, 5);
    cb_pop_front(d::ACC, 1);
    add_binary_tile_init();
    add_binary_tile(4, 5, 4, TOP);
    sum_rows(4);
}
FORCE_INLINE void pack_sum(bool last) {
    const uint32_t cb = last ? d::S : d::ACC;
    pack_reconfig_data_format(cb);
    cb_reserve_back(cb, 1);
    pack_tile(4, cb);
    cb_push_back(cb, 1);
}
// h = the token embeddings / their rms, a hidden row from DRAM (EMBED 2), or the residual X left by the host (tests): X,
// multicast copy, sum of squares
void emit_x() {
    if constexpr (EMBED) {
        cb_wait_front(d::EMB, d::HC);
        if constexpr (EMBED == 1) {
            cb_wait_front(d::SCL, 1);
        }
    } else {
        cb_reserve_back(d::X, d::HC);  // the residual is a tensor, already filled
        cb_push_back(d::X, d::HC);
        cb_wait_front(d::X, d::HC);
    }
    for (uint32_t b = 0; b < 2; ++b) {
        tile_regs_acquire();
        copy_from(EMBED ? d::EMB : d::X);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(EMBED ? d::EMB : d::X, 4 * b + i, i);
        }
        if constexpr (EMBED == 1) {
            copy_from(d::SCL);
            copy_tile(d::SCL, 0, 4);
            sfpu_mul_bcast_col_init();
            for (uint32_t i = 0; i < 4; ++i) {
                sfpu_mul_bcast_col(i, 4, TOP);
            }
        }
        squares();
        if (b) {
            finish_sum();
        }
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (EMBED) {
            pack_reconfig_data_format(d::X);
            cb_reserve_back(d::X, 4);
            for (uint32_t i = 0; i < 4; ++i) {
                pack_tile(i, d::X);
            }
            cb_push_back(d::X, 4);
        }
        pack_at(d::ACT_H, d::HC * me + 4 * b, 4);
        pack_sum(b);
        tile_regs_release();
    }
    if constexpr (EMBED) {
        cb_pop_front(d::EMB, d::HC);
        if constexpr (EMBED == 1) {
            cb_pop_front(d::SCL, 1);
        }
    }
    token(d::T_H);
}
// Y = sum over the chips, in chip order, + its sum of squares
void reduce_chips() {
    take(d::T_LAND);
    const uint32_t base = (n_ar & 1) * 32;
    ++n_ar;
    for (uint32_t b = 0; b < 2; ++b) {
        tile_regs_acquire();
        reconfig_full_operand(d::LAND, d::LAND);
        for (uint32_t p = 0; p < 2; ++p) {
            add_init(d::LAND, d::LAND, p > 0);
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t t = base + 16 * p + 4 * b + i;
                add_tiles(d::LAND, d::LAND, t, t + 8, i);
            }
        }
        squares();
        if (b) {
            finish_sum();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(d::Y);
        cb_reserve_back(d::Y, 4);
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, d::Y);
        }
        cb_push_back(d::Y, 4);
        pack_sum(b);
        tile_regs_release();
    }
}
// X += Y * (1 + w) / rms(Y); the new X is also multicast as the next half layer's input, with its sum of squares
void residual(bool emit) {
    cb_wait_front(d::INV, 1);
    cb_wait_front(d::W, d::HC);
    cb_wait_front(d::Y, d::HC);
    for (uint32_t b = 0; b < 2; ++b) {
        cb_wait_front(d::X, 4);
        tile_regs_acquire();
        copy_from(d::Y);  // Y, W, INV and X have one format and shape
        copy_tile(d::INV, 0, 6);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::Y, 4 * b + i, i);
            copy_tile(d::W, 4 * b + i, 7);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(i, 7);
            sfpu_mul_bcast_col_init();
            sfpu_mul_bcast_col(i, 6, TOP);
            copy_tile(d::X, i, 7);
            add_binary_tile_init();
            add_binary_tile(7, i, i, TOP);
        }
        cb_pop_front(d::X, 4);
        if (emit) {
            squares();
            if (b) {
                finish_sum();
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(d::X);
        cb_reserve_back(d::X, 4);
        for (uint32_t i = 0; i < 4; ++i) {
            pack_tile(i, d::X);
        }
        cb_push_back(d::X, 4);
        if (emit) {
            pack_at(d::ACT_H, d::HC * me + 4 * b, 4);
            pack_sum(b);
        }
        tile_regs_release();
    }
    cb_pop_front(d::INV, 1);
    cb_pop_front(d::W, d::HC);
    cb_pop_front(d::Y, d::HC);
    if (emit) {
        token(d::T_H);
    }
}
template <uint32_t WCB, uint32_t U>
void ffn() {
    cb_reserve_back(d::G, 2 * d::FC);
    for (uint32_t m = 0; m < 2; ++m) {
        part<WCB, U, 4 * d::OWN, d::FC>(0, d::G, m * d::FC);
        if constexpr (!HELP) {
            part<WCB, U, 4 * HA, d::FC>(4 * d::OWN, d::GH, m * d::FC);
            part<WCB, U, 4 * HB, d::FC>(4 * (d::OWN + HA), d::GH, (2 + m) * d::FC);
        }
    }
    cb_push_back(d::G, 2 * d::FC);
    if constexpr (HELP) {
        cb_wait_front(d::ACT_H, d::HT);
        take(d::T_GH);
    }
    cb_pop_front(d::ACT_H, d::HT);
    mark(1);
    cb_wait_front(d::G, 2 * d::FC);
    cb_wait_front(d::INV, 1);
    for (uint32_t b = 0; b < 2; ++b) {
        tile_regs_acquire();
        copy_from(d::G);
        copy_tile(d::INV, 0, 6);
        for (uint32_t i = 0; i < 3; ++i) {  // DEST i = gate, 3 + i = up
            copy_tile(d::G, 3 * b + i, i);
            copy_tile(d::G, d::FC + 3 * b + i, 3 + i);
        }
        add_binary_tile_init();
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t i = 0; i < 6; ++i) {
                copy_tile(d::GH, 12 * h + (i < 3 ? 0 : d::FC) + 3 * b + i % 3, 7);
                add_binary_tile(i, 7, i, TOP);
            }
        }
        sfpu_mul_bcast_col_init();
        for (uint32_t i = 0; i < 6; ++i) {
            sfpu_mul_bcast_col(i, 6, TOP);
        }
        silu_glu_tile_init();
        for (uint32_t i = 0; i < 3; ++i) {
            silu_glu_tile(i, 3 + i, i, TOP);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_at(d::ACT_F, d::FC * me + 3 * b, 3);
        tile_regs_release();
    }
    cb_pop_front(d::G, 2 * d::FC);
    cb_pop_front(d::INV, 1);
    token(d::T_F);
    mark(2);
    matmul<WCB, U, d::FT, d::HC>(d::ACT_F);
    tile_regs_commit();
    tile_regs_wait();
    pack_at(d::LAND, (n_ar & 1) * 32 + CHIP * 8, d::HC);
    tile_regs_release();
    cb_pop_front(d::ACT_F, d::FT);
    token(d::T_PART);
    mark(3);
}
// q, k, v, g of the unnormalised h (3 columns per core) for the prep cores, then o_proj of what comes back
template <uint32_t WCB, uint32_t U>
void attention() {
    if (me < 24) {
        cb_reserve_back(d::G, 2 * d::FC);
        part<WCB, U, 8 * d::AOWN, 3>(0, d::G, 0);
        if constexpr (!HELPQ) {
            part<WCB, U, 8 * d::AA, 3>(8 * d::AOWN, d::GH, 0);
            part<WCB, U, 8 * d::AB, 3>(8 * (d::AOWN + d::AA), d::GH, 12);
        }
        cb_push_back(d::G, 2 * d::FC);
        cb_wait_front(d::G, 2 * d::FC);
        cb_wait_front(d::ACT_H, d::HT);
        if constexpr (HELPQ) {
            take(d::T_GH);
        }
        tile_regs_acquire();
        copy_from(d::G);
        for (uint32_t i = 0; i < 3; ++i) {
            copy_tile(d::G, i, i);
        }
        add_binary_tile_init();
        for (uint32_t h = 0; h < 2; ++h) {
            for (uint32_t i = 0; i < 3; ++i) {
                copy_tile(d::GH, 12 * h + i, 7);
                add_binary_tile(i, 7, i, TOP);
            }
        }
        cb_pop_front(d::G, 2 * d::FC);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(d::QKV);
        cb_reserve_back(d::QKV, 3);
        for (uint32_t i = 0; i < 3; ++i) {
            pack_tile(i, d::QKV);
        }
        cb_push_back(d::QKV, 3);
        tile_regs_release();
    } else {
        cb_wait_front(d::ACT_H, d::HT);
    }
    cb_pop_front(d::ACT_H, d::HT);
    take(d::INV);  // the pre norm's 1 / rms is applied on the prep cores
    mark(11);
    matmul<WCB, U, 32, d::HC>(d::ACT_O);
    tile_regs_commit();
    tile_regs_wait();
    pack_at(d::LAND, (n_ar & 1) * 32 + CHIP * 8, d::HC);
    tile_regs_release();
    cb_pop_front(d::ACT_O, 32);
    token(d::T_PART);
    mark(12);
}
// raw logits = h @ head / rms(h), 8 columns at a time; the division waits for nothing the next columns need
template <uint32_t WCB, uint32_t U>
void head() {
    const uint32_t blocks = me < 24 ? 8 : 4;
    for (uint32_t c = 0; c < blocks; ++c) {
        matmul<WCB, U, d::HT, 8>(d::ACT_H);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(d::Y);
        cb_reserve_back(d::Y, 8);
        for (uint32_t i = 0; i < 8; ++i) {
            pack_tile(i, d::Y);
        }
        cb_push_back(d::Y, 8);
        tile_regs_release();
        cb_wait_front(d::INV, 1);
        cb_wait_front(d::Y, 8);
        for (uint32_t b = 0; b < 2; ++b) {
            tile_regs_acquire();
            copy_from(d::Y);
            copy_tile(d::INV, 0, 4);
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(d::Y, 4 * b + i, i);
            }
            sfpu_mul_bcast_col_init();
            for (uint32_t i = 0; i < 4; ++i) {
                sfpu_mul_bcast_col(i, 4, TOP);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_at(d::LOGITS, 8 * c + 4 * b, 4);
            tile_regs_release();
        }
        cb_pop_front(d::Y, 8);
    }
    cb_pop_front(d::INV, 1);
    cb_pop_front(d::ACT_H, d::HT);
}
}  // namespace

void kernel_main() {
    sync = get_arg_val<uint32_t>(0);
    me = get_arg_val<uint32_t>(1);
    n_ar = get_arg_val<uint32_t>(2);  // parity of the all-reduces of earlier launches
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::ACT_H, d::WM, d::G);
    mark(0);
    emit_x();
    for (uint32_t l = 0; l < LAYERS; ++l) {
        if constexpr (HALVES & 1) {
            attention<d::WA, UA>();
            reduce_chips();
            mark(13);
            residual(HALVES & 2 || HEAD || l + 1 < LAYERS);
            mark(14);
        }
        if constexpr (HALVES & 2) {
            ffn<d::WM, UM>();
            reduce_chips();
            mark(4);
            residual(HEAD || l + 1 < LAYERS);
            mark(5);
        }
    }
    if constexpr (HEAD) {
        head<d::WH, UH>();
    }
    PACK((tensix_sync()));
    mark(6);
}
