// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Stream core compute: every product with weights, the convolutions over the rows on the core's own 256 channels, norms, SwiGLU, head.
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/compute.hpp"
#include "api/compute/silu_glu.h"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/decode/ring.hpp"
#include "models/autoports/meta_models_muse_glimmer_1_5_30b/tt/kernels/draft/row_max.hpp"
namespace {
uint32_t me, n_ar, n_inv = 0;
constexpr uint32_t H = d::ACT_H, F = d::ACT_F;
ALWI void mark(uint32_t i) {
    PACK((reinterpret_cast<volatile uint32_t*>(SYNC + d::MARKS)[128 + i] = (uint32_t)ckernel::read_wall_clock()));
}
// K x C weight tiles from the ring times K activation tiles from arena unit `in`, C columns left in DEST (acquired); the activations are
// counted as they land and freed at the end
template <uint32_t WCB, uint32_t U, uint32_t K, uint32_t C>
void matmul(uint32_t in, bool counted = true) {
    constexpr uint32_t KG = 24 / C;
    reconfig_full_operand<SrcOrder::Reverse>(d::A16, WCB);
    matmul_block_init(d::A16, WCB, 0, C, 1, KG);
    tile_regs_acquire();
    for (uint32_t k = 0; k < K; k += KG) {
        if (counted) {
            cb_wait_front(d::T_ACT, k + KG < K ? k + KG : K);
        }
        ring::front<d::RING>(WCB, U);
        for (uint32_t j = 0; j < KG && k + j < K; ++j) {
            matmul_block(d::A16, WCB, in + k + j, j * C, 0, 0, C, 1, KG);
        }
        ring::pop<d::RING>(U);
    }
}
ALWI void landed(uint32_t n) {
    cb_wait_front(d::T_ACT, n);
    cb_pop_front(d::T_ACT, n);
}
// the next norm's 1 / rms, in DEST t
ALWI void inverse(uint32_t t) {
    c::from(d::F32);
    copy_tile(d::F32, d::INV / 2 + (n_inv & 1), t);
}
// DEST 0 .. n - 1 *= column 0 of DEST t
ALWI void scale(uint32_t n, uint32_t t) {
    sfpu_mul_bcast_col_init();
    for (uint32_t i = 0; i < n; ++i) {
        sfpu_mul_bcast_col(i, t, c::TOP);
    }
}
// row `row` of layer l's constants, channels of tiles i .. i + n - 1, in every row of DEST t ..
ALWI void constant(uint32_t l, uint32_t row, uint32_t i, uint32_t t, uint32_t n) {
    c::fine(d::A16, d::T16, d::S + row, d::B0 + (l & 1) * 8 + i, t, n);
}
// sums of squares of the 8 tiles from fp32 index x, to the root
void sums(uint32_t x) {
    tile_regs_acquire();
    c::from(d::F32);
    for (uint32_t i = 0; i < d::HC; ++i) {
        copy_tile(d::F32, x + i, 1);
        c::mul(1, 1, i ? 2 : 0);
        if (i) {
            c::add(0, 2, 0);
        }
    }
    c::sum_rows(0);
    c::begin_pack();
    c::put(d::F32, d::SQ / 2, 1);
    tile_regs_release();
    c::push(d::T_OUT);
}
// partial of 8 columns in DEST -> LAND, then Y = sum over the chips in chip order
void reduce_chips() {
    c::begin_pack();
    c::put(d::A16, d::LAND + (n_ar & 1) * 32 + CHIP * 8, 8);
    tile_regs_release();
    c::push(d::T_OUT);
    c::take(d::T_EV);
    const uint32_t base = d::LAND + (n_ar & 1) * 32;
    ++n_ar;
    tile_regs_acquire();
    reconfig_full_operand(d::A16, d::A16);
    for (uint32_t p = 0; p < 2; ++p) {
        add_init(d::A16, d::A16, p > 0);
        for (uint32_t i = 0; i < 8; ++i) {
            add_tiles(d::A16, d::A16, base + 16 * p + i, base + 16 * p + i + 8, i);
        }
    }
    c::begin_pack();
    c::put(d::F32, d::YT, 8);
    tile_regs_release();
    c::fence();
}
// read cb one row lower: row r of every face is row r - 1 (row 0: the last one of the face before, for a leader masked by S)
template <bool FP32>
ALWI void shift(int32_t sign) {
    UNPACK((get_local_cb_interface(FP32 ? d::F32 : d::A16).fifo_rd_ptr -= sign * (FP32 ? 4 : 2)));
}
// Convolution cv of layer l, side 0 (HN -> slice of ACT_H) or 1 (Y -> X += .. -> slice of ACT_H): out[t] = c0[t] h[t] + c1[t] h[t - 1],
// c_tap = DK[tap] @ E4 + base[tap]
template <uint32_t SIDE>
void convolve(uint32_t l, uint32_t cv, bool emit) {
    constexpr uint32_t CB = SIDE ? d::F32 : d::A16, T0 = SIDE ? d::YT : d::HT0;
    for (uint32_t i = 0; i < d::HC; i += 2) {
        tile_regs_acquire();
        c::fine_init(d::A16, d::E4, 0, 2);
        c::fine(d::A16, d::E4, d::DK, 8 * SIDE + i, 0, 2);
        c::fine(d::A16, d::E4, d::DK + 1, 8 * SIDE + i, 2, 2);
        c::fine_init(d::A16, d::T16, 0, 2);
        constant(l, 4 * cv + 2 * SIDE, i, 0, 2);
        constant(l, 4 * cv + 2 * SIDE + 1, i, 2, 2);
        c::from(CB);
        copy_tile(CB, T0 + i, 4);
        copy_tile(CB, T0 + i + 1, 5);
        shift<SIDE>(1);
        copy_tile(CB, T0 + i, 6);
        copy_tile(CB, T0 + i + 1, 7);
        shift<SIDE>(-1);
        c::mul(0, 4, 0);
        mul_binary_tile(1, 5, 1, c::TOP);
        mul_binary_tile(2, 6, 2, c::TOP);
        mul_binary_tile(3, 7, 3, c::TOP);
        if constexpr (SIDE) {
            copy_tile(CB, d::X / 2 + i, 4);
            copy_tile(CB, d::X / 2 + i + 1, 5);
        }
        c::add(0, 2, 0);
        add_binary_tile(1, 3, 1, c::TOP);
        if constexpr (SIDE) {
            add_binary_tile(0, 4, 0, c::TOP);
            add_binary_tile(1, 5, 1, c::TOP);
        }
        c::begin_pack();
        if constexpr (SIDE) {
            c::put(d::F32, d::X / 2 + i, 2);
        }
        if (emit) {
            c::put(d::A16, H + d::HC * me + i, 2);
        }
        tile_regs_release();
    }
    if (emit) {
        c::push(d::T_OUT);
    }
}
// x is on every strip: convolution kernels DK = x @ KP / rms(x); HN = x * gain / rms(x); first convolution, out to the strips
void prologue(uint32_t l, uint32_t cv) {
    matmul<d::WA, UA, d::HT, 2>(H);
    landed(d::HT);
    c::take(d::T_EV);
    inverse(2);
    scale(2, 2);
    copy_tile(d::F32, d::M1 / 2, 3);
    sfpu_mul_bcast_col(1, 3, c::TOP);
    c::begin_pack();
    c::put(d::A16, d::DK, 2);
    tile_regs_release();
    for (uint32_t b = 0; b < d::HC; b += 4) {
        tile_regs_acquire();
        c::fine_init(d::A16, d::T16, 0, 4);
        constant(l, d::ROW_GAIN + cv, b, 4, 4);
        c::from(d::F32);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::F32, d::X / 2 + b + i, i);
        }
        c::mul(0, 4, 0);
        for (uint32_t i = 1; i < 4; ++i) {
            mul_binary_tile(i, 4 + i, i, c::TOP);
        }
        inverse(4);
        scale(4, 4);
        c::begin_pack();
        c::put(d::A16, d::HT0 + b, 4);
        tile_regs_release();
    }
    ++n_inv;
    c::fence();
    convolve<0>(l, cv, true);
}
void attention(uint32_t l) {
    prologue(l, 0);
    if (me < 24) {
        matmul<d::WA, UA, d::HT, 2>(H);
        c::begin_pack();
        c::put(d::A16, d::MX, 2);
        tile_regs_release();
        c::push(d::T_OUT);
    }
    landed(d::HT);
    c::take(d::T_EV);  // the attention's output, 32 tiles
    matmul<d::WA, UA, 32, d::HC>(F, false);
    reduce_chips();
}
void ffn(uint32_t l) {
    prologue(l, 1);
    for (uint32_t m = 0; m < 2; ++m) {
        matmul<d::WM, UM, d::HT, d::FC>(H);
        c::begin_pack();
        c::put(d::F32, d::G / 2 + m * d::FC, d::FC);
        tile_regs_release();
    }
    landed(d::HT);
    c::fence();
    for (uint32_t b = 0; b < d::FC; b += 3) {
        tile_regs_acquire();
        c::from(d::F32);
        for (uint32_t i = 0; i < 3; ++i) {
            copy_tile(d::F32, d::G / 2 + b + i, i);
            copy_tile(d::F32, d::G / 2 + d::FC + b + i, 3 + i);
        }
        silu_glu_tile_init();
        for (uint32_t i = 0; i < 3; ++i) {
            silu_glu_tile(i, 3 + i, i, c::TOP);
        }
        c::begin_pack();
        c::put(d::A16, F + d::FC * me + b, 3);
        tile_regs_release();
    }
    c::push(d::T_OUT);
    matmul<d::WM, UM, d::FT, d::HC>(F);
    landed(d::FT);
    reduce_chips();
}
// taps -> fc -> c -> k, v of the context
void context() {
    matmul<d::WA, UA, d::TT, d::HC>(H);
    landed(d::TT);
    reduce_chips();
    for (uint32_t b = 0; b < d::HC; b += 4) {
        tile_regs_acquire();
        c::fine_init(d::A16, d::T16, 0, 4);
        constant(0, d::ROW_C, b, 4, 4);
        c::from(d::F32);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::F32, d::YT + b + i, i);
        }
        c::mul(0, 4, 0);
        for (uint32_t i = 1; i < 4; ++i) {
            mul_binary_tile(i, 4 + i, i, c::TOP);
        }
        c::begin_pack();
        c::put(d::A16, H + d::HC * me + b, 4);
        tile_regs_release();
    }
    c::push(d::T_OUT);
    sums(d::YT);
    if (me < 20) {
        matmul<d::WA, UA, d::HT, 4>(H);
    }
    landed(d::HT);
    c::take(d::T_EV);
    if (me < 20) {
        inverse(4);
        scale(4, 4);
        if (me % 4 < 2) {
            c::take(d::T_EV);  // RoPE tables
            c::norm_rope(d::KG / 2, d::ROPE / 2);
        }
        c::begin_pack();
        c::put(d::P8, 0, 4);
        tile_regs_release();
        c::push(d::T_OUT);
    }
    ++n_inv;
}
void embed() {
    for (uint32_t b = 0; b < d::HC; b += 4) {
        tile_regs_acquire();
        c::from(d::A16);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::A16, d::G + b + i, i);
        }
        c::begin_pack();
        c::put(d::F32, d::X / 2 + b, 4);
        c::put(d::A16, H + d::HC * me + b, 4);
        tile_regs_release();
    }
    c::push(d::T_OUT);
    c::fence();
    sums(d::X / 2);
}
// raw logits of h * norm / the target's norm (the head tensor has the latter folded in), the selector's projection, row maxima
void head() {
    for (uint32_t b = 0; b < d::HC; b += 4) {
        tile_regs_acquire();
        c::fine_init(d::A16, d::T16, 0, 4);
        constant(LAYERS - 1, d::ROW_OUT, b, 4, 4);
        c::from(d::F32);
        for (uint32_t i = 0; i < 4; ++i) {
            copy_tile(d::F32, d::X / 2 + b + i, i);
        }
        c::mul(0, 4, 0);
        for (uint32_t i = 1; i < 4; ++i) {
            mul_binary_tile(i, 4 + i, i, c::TOP);
        }
        c::begin_pack();
        c::put(d::A16, H + d::HC * me + b, 4);
        tile_regs_release();
    }
    c::push(d::T_OUT);
    sums(d::X / 2);
    if (me < 8) {
        matmul<d::WA, UA, d::HT, 1>(H);
    }
    cb_wait_front(d::T_ACT, d::HT);
    c::take(d::T_EV);
    if (me < 8) {
        inverse(1);
        scale(1, 1);
        c::begin_pack();
        c::put(d::F32, d::MX / 2, 1);
        tile_regs_release();
        c::push(d::T_OUT);
        c::take(d::T_EV);
    }
    const uint32_t blocks = me < 24 ? 8 : 4;
    for (uint32_t k = 0; k < blocks; ++k) {
        matmul<d::WH, UH, d::HT, 8>(H);
        c::begin_pack();
        c::put(d::F32, d::YT, 8);
        tile_regs_release();
        c::fence();
        for (uint32_t b = 0; b < 2; ++b) {
            tile_regs_acquire();
            inverse(4);
            for (uint32_t i = 0; i < 4; ++i) {
                copy_tile(d::F32, d::YT + 4 * b + i, i);
            }
            scale(4, 4);
            if (b) {
                copy_tile(d::F32, d::MX / 2 + (k & 1), 5);
            }
            row_max_init();
            for (uint32_t i = 0; i < 4; ++i) {
                row_max(i, 4 * b + i, 5 - i);
            }
            c::begin_pack();
            c::put(d::F32, F / 2 + 8 * k + 4 * b, 4);
            c::put(d::F32, d::MX / 2 + (k & 1), 1, 5);
            tile_regs_release();
            c::fence();
        }
        c::push(d::T_OUT);
    }
    landed(d::HT);
    ++n_inv;
}
}  // namespace

void kernel_main() {
    me = get_arg_val<uint32_t>(0);
    n_ar = (d::launch() - 1) * d::NAR;
    compute_kernel_hw_startup<SrcOrder::Reverse>(d::A16, d::WA, d::F32);
    mark(0);
    c::take(d::T_EV);  // the constants are in
    if constexpr (STAGE_A) {
        context();
        mark(1);
    }
    if constexpr (STAGE_B) {
        embed();
        for (uint32_t l = 0; l < LAYERS; ++l) {
            attention(l);
            const bool stop = HALVES == 1 && l + 1 == LAYERS, last = l + 1 == LAYERS;
            convolve<1>(l, 0, !stop);
            mark(2 + 2 * l);
            if (stop) {
                break;
            }
            c::fence();
            sums(d::X / 2);
            ffn(l);
            convolve<1>(l, 1, !last);
            c::fence();
            if (!last) {
                sums(d::X / 2);
            }
            mark(3 + 2 * l);
        }
        if constexpr (HEAD) {
            head();
        }
    }
    PACK((tensix_sync()));
    mark(20);
}
