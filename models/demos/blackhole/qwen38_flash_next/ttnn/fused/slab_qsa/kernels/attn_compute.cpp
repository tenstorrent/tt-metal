// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Attention core, compute. Per unit (query tile, head): the RMS-normalized, weighted, rotated query over sqrt(d) once;
// then per key chunk p = exp(q k^T - hide) over the chunk's live key tiles, and [p V | sum p] accumulated in fp32; at
// the end p V / sum p x sigmoid(gate).  The logits stay in the 32-bit DEST: |q k| / sqrt(d) <= 16 max|w_q| max|w_k| <
// 72 for this checkpoint, so exp needs no running maximum (fp32 holds e^+-87).  The hidden keys are one more inner step
// of the logits' matmul: (query row x block, 1 = hidden) x (block x key, HIDE).  q is kept negated, so DEST holds hide
// - q k^T, and in the 7 mantissa bits that HiFi2 reads of SrcB. The exponential runs on the packer's SFPU while math
// goes on: a unit's logits, two key tiles to a DEST half, alternate with the value products of the unit before it.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "attn_common.h"
#ifdef TRISC_PACK
#include <utility>
#include "ckernel_sfpu_exp.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
constexpr uint32_t EXP_STEPS = 20;
#endif

constexpr uint32_t units_max = get_named_compile_time_arg_val("units_max"),
                   query_tiles_max = get_named_compile_time_arg_val("query_tiles_max");
constexpr uint32_t W = 4;                      // DEST window (fp32, half sync)
constexpr uint32_t QK = 2;                     // key tiles of one section of logits
constexpr uint32_t ACC_TILES = DIM_TILES + 1;  // per unit: p V, then sum p

// Every operand of the chunk loop is bf16: its matmuls differ in geometry only.
constexpr auto QF = ckernel::MathFidelity::HiFi2;
FORCE_INLINE void logits_init() {
    UNPACK((llk_unpack_AB_matmul_init(cb_q, cb_kv, /*transpose=*/1, QK, 1, DIM_TILES)));
    MATH((llk_math_matmul_init<QF, MM_THROTTLE, true>(cb_q, cb_kv, /*transpose=*/1, QK, 1)));
}

// Logits of unit u over the key tiles w, w + 1; `own`: the key tile of the query tile's own positions + 1, or 0.
FORCE_INLINE void logits(uint32_t u, uint32_t query, uint32_t w, uint32_t own) {
    const bool open = own != 0 && ((own - 1) & ~(QK - 1)) == w;
    UNPACK(({
        for (uint32_t d = 0; d < DIM_TILES; ++d) {
            llk_unpack_AB_matmul(
                cb_q, cb_kv, u * DIM_TILES + d, CHUNK_TILES * DIM_TILES + d * CHUNK_TILES + w, QK, 1, DIM_TILES);
        }
        llk_unpack_AB_matmul(cb_mask, cb_fixed, query * HIDE_TILES + w / 4, FIXED_BLOCKS + w % 4, QK, 1, DIM_TILES);
        if (open) {
            llk_unpack_AB_matmul(cb_fixed, cb_fixed, FIXED_OPEN, FIXED_KEYS + 1 - (own - 1 - w), QK, 1, DIM_TILES);
        }
    }));
    MATH((llk_math_matmul<QF, MM_THROTTLE, true>(0, QK, 1, DIM_TILES + 1 + open)));
}

// The value product and the row sums of p at HiFi2: it reads p (SrcB) without its last mantissa bits, in the sum p V
// and in the sum p that divides it alike.
template <uint32_t CT>
FORCE_INLINE void product_init() {
    UNPACK((llk_unpack_AB_matmul_init(cb_probs, cb_kv, 0, CT, 1, CHUNK_TILES)));
    MATH((llk_math_matmul_init<ckernel::MathFidelity::HiFi2, MM_THROTTLE, true>(cb_probs, cb_kv, 0, CT, 1)));
}
// sum over the live key tiles j of p[j] x in1[stride * j + first, + CT)
template <uint32_t CT>
FORCE_INLINE void product(uint32_t cb_in1, uint32_t live, uint32_t first, uint32_t stride) {
    UNPACK(({
        for (uint32_t j = 0; j < CHUNK_TILES; ++j) {
            if (live & (1u << j)) {
                llk_unpack_AB_matmul(cb_probs, cb_in1, j, first + stride * j, CT, 1, CHUNK_TILES);
            }
        }
    }));
    MATH((llk_math_matmul<ckernel::MathFidelity::HiFi2, MM_THROTTLE, true>(0, CT, 1, __builtin_popcount(live))));
}

#ifdef TRISC_PACK
// exp(-x) of two DEST row pairs side by side, 10 instructions each, none waiting for a multiply-add.  129 + x log2 e
// in 8.8 fixed point: the conversion saturates at 65535, whose complement is 0, so a hidden key's exponential is 0. The
// complement is 127 - x log2 e, below its sign bit: the integer part is the exponent, and a quadratic (minimax, 0.17 %)
// takes the mantissa -(1 + f) to 2^f.
inline void exp_pair() {
    const auto element = [](auto step) {
        constexpr uint32_t E = decltype(step)::value & 1, I = decltype(step)::value >> 1;
        constexpr uint32_t X = 3 * E, M = X + 1, F = X + 2, C0 = p_sfpu::LREG6, C1 = p_sfpu::LREG7,
                           SCALE = p_sfpu::LREG12, C2 = p_sfpu::LREG13, BIAS = p_sfpu::LREG14, ZERO = p_sfpu::LCONST_0;
        if constexpr (I == 0) {
            TTI_SFPLOAD(X, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * E);
        } else if constexpr (I == 1) {
            TTI_SFPMAD(X, SCALE, BIAS, X, 0);
        } else if constexpr (I == 2) {
            TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_EVEN, 0, ZERO, X, X, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        } else if constexpr (I == 3) {
            TTI_SFPSHFT(15, X, X, 1);
        } else if constexpr (I == 4) {
            TTI_SFPNOT(0, X, X, 0);
        } else if constexpr (I == 5) {
            TTI_SFPSETEXP(127, X, F, 1);
        } else if constexpr (I == 6) {
            TTI_SFPMAD(F, C2, C1, M, 0);
        } else if constexpr (I == 7) {
            TTI_SFPMAD(M, F, C0, F, 0);
        } else if constexpr (I == 8) {
            TTI_SFPSETEXP(0, F, X, 2);
        } else {
            TTI_SFPSTORE(X, InstrModLoadStore::DEFAULT, E ? ADDR_MOD_6 : ADDR_MOD_7, 2 * E);
        }
    };
    [&]<uint32_t... S>(std::integer_sequence<uint32_t, S...>) __attribute__((always_inline)) {
        (element(std::integral_constant<uint32_t, S>{}), ...);
    }(std::make_integer_sequence<uint32_t, EXP_STEPS>{});
}

// The constant register `REG` <- the float with these bits
template <uint32_t REG, uint32_t BITS>
FORCE_INLINE void exp_constant() {
    constexpr uint32_t L = REG < 8 ? REG : uint32_t(p_sfpu::LREG0);
    TTI_SFPLOADI(L, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
    TTI_SFPLOADI(L, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFF);
    if constexpr (REG >= 8) {
        TTI_SFPCONFIG(0, REG, 0);
    }
}

inline void exp_init_pack() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>([] {});
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
    exp_constant<p_sfpu::LREG12, 0x43b8aa3b>();  // 256 log2 e
    exp_constant<p_sfpu::LREG14, 0x47010000>();  // 256 * 129
    exp_constant<p_sfpu::LREG6, 0x3f2e683b>();   // the quadratic
    exp_constant<p_sfpu::LREG7, 0x3c8927c4>();
    exp_constant<p_sfpu::LREG13, 0x3eaca418>();
    load_replay_buf(0, EXP_STEPS, [] { exp_pair(); });
}

// exp over the live faces (bits) of DEST tile `dst`, 0 over the others
inline void exp_faces(uint32_t dst, uint32_t faces) {
    _llk_math_eltwise_unary_sfpu_params_(
        [&faces]() __attribute__((always_inline)) {
            if (faces & 1) {
                TTI_REPLAY(0, EXP_STEPS, 0, 0);
                TTI_REPLAY(0, EXP_STEPS, 0, 0);
                TTI_REPLAY(0, EXP_STEPS, 0, 0);
                TTI_REPLAY(0, EXP_STEPS, 0, 0);
            } else {
#pragma GCC unroll 4
                for (uint32_t i = 0; i < 4; ++i) {
                    TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
                    TTI_SFPSTORE(p_sfpu::LCONST_0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 2);
                }
            }
            faces >>= 1;
        },
        dst,
        VectorMode::RC);
}
#endif

// cb_tmp <- column 0: f(row sum of cb_from's tile `index`)
template <typename F>
FORCE_INLINE void row_sum(uint32_t cb_from, uint32_t index, uint32_t tiles, F&& f) {
    reconfig_data_format<SrcOrder::Reverse>(cb_from, cb_ones);
    pack_reconfig_data_format(cb_tmp);
    matmul_init(cb_from, cb_ones);
    tile_regs_acquire();
    for (uint32_t i = 0; i < tiles; ++i) {
        matmul_tiles(cb_from, cb_ones, index + i, 0, 0);
    }
    f();
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_tmp).reserve_back(1);
    pack_tile(0, cb_tmp);
    tile_regs_release();
    CircularBuffer(cb_tmp).push_back(1);
}

// DEST tile `i`, negated, to the nearest seven mantissa bits: HiFi2 cuts SrcB off there, which would bias the logits
#ifdef TRISC_MATH
template <int ITERATIONS>
inline void round_to_seven_bits() {
    for (int d = 0; d < ITERATIONS; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0], up = x * -131073.0f;  // -(2^17 + 1)
        sfpi::vFloat low = up + x;
        sfpi::dst_reg[0] = up - low;
        ++sfpi::dst_reg;
    }
}
#endif
FORCE_INLINE void round_query(uint32_t i) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(round_to_seven_bits<8>, i, VectorMode::RC)));
}

FORCE_INLINE void prepare_query() {
    CircularBuffer tmp(cb_tmp), qn(cb_qn), q(cb_q), raw(cb_q_raw), rope(cb_rope);
    raw.wait_front(DIM_TILES);
    rope.wait_front(2 * ROPE_TILES);
    // the squares' sum in one tile, then its row sum
    reconfig_data_format(cb_q_raw, cb_q_raw);
    pack_reconfig_data_format(cb_tmp);
    mul_init(cb_q_raw, cb_q_raw, true);
    tile_regs_acquire();
    for (uint32_t d = 0; d < DIM_TILES; ++d) {
        mul_tiles(cb_q_raw, cb_q_raw, d, d, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    tmp.reserve_back(1);
    pack_tile(0, cb_tmp);
    tile_regs_release();
    tmp.push_back(1);
    tmp.wait_front(1);
    row_sum(cb_tmp, 0, 1, [] {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3B800000u, VectorMode::C);  // 1 / 256
        add_unary_tile(0, get_named_compile_time_arg_val("eps"), VectorMode::C);
        rsqrt_tile_init();
        rsqrt_tile(0, VectorMode::C);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3D800000u, VectorMode::C);  // the attention scale, 1 / 16
    });
    tmp.pop_front(1);
    tmp.wait_front(1);
    qn.reserve_back(DIM_TILES);
    pack_reconfig_data_format(cb_qn);
    for (uint32_t d = 0; d < DIM_TILES; d += W) {
        tile_regs_acquire();
        reconfig_data_format(cb_q_raw, cb_tmp);
        mul_bcast_cols_init(cb_q_raw, cb_tmp);
        for (uint32_t i = 0; i < W; ++i) {
            mul_tiles_bcast_cols(cb_q_raw, cb_tmp, d + i, 0, i);
        }
        reconfig_data_format_srca(cb_gamma);
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gamma);
        for (uint32_t i = 0; i < W; ++i) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gamma, d + i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < W; ++i) {
            pack_tile(i, cb_qn);
        }
        tile_regs_release();
    }
    qn.push_back(DIM_TILES);
    tmp.pop_front(1);
    qn.wait_front(DIM_TILES);
    // rotary columns: [a | b] -> [a cos - b sin | b cos + a sin]
    q.reserve_back(DIM_TILES);
    reconfig_data_format(cb_qn, cb_rope);
    pack_reconfig_data_format(cb_q);
    mul_init(cb_qn, cb_rope, true);
    tile_regs_acquire();
    mul_tiles(cb_qn, cb_rope, 0, 0, 0);
    mul_tiles(cb_qn, cb_rope, 1, ROPE_TILES, 1);
    mul_tiles(cb_qn, cb_rope, 1, 1, 2);
    mul_tiles(cb_qn, cb_rope, 0, ROPE_TILES + 1, 2);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    round_query(0);
    round_query(2);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_q);
    pack_tile(2, cb_q);
    tile_regs_release();
    copy_init(cb_qn);
    for (uint32_t d = ROPE_TILES; d < DIM_TILES; d += 2) {
        tile_regs_acquire();
        copy_tile(cb_qn, d, 0);
        copy_tile(cb_qn, d + 1, 1);
        round_query(0);
        round_query(1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_q);
        pack_tile(1, cb_q);
        tile_regs_release();
    }
    q.push_back(DIM_TILES);
    qn.pop_front(DIM_TILES);
    raw.pop_front(DIM_TILES);
    rope.pop_front(2 * ROPE_TILES);
}

void kernel_main() {
    const uint32_t units = get_arg_val<uint32_t>(0), first_head = get_arg_val<uint32_t>(1);
    CircularBuffer kv(cb_kv), ctl(cb_ctl), mask(cb_mask), flags(cb_flags), probs(cb_probs), acc(cb_acc), tmp(cb_tmp),
        sig(cb_sig), out(cb_out);
    compute_kernel_hw_startup(cb_q_raw, cb_q_raw, cb_tmp);
    CircularBuffer(cb_ones).wait_front(1);
    ctl.wait_front(1);
    const uint32_t chunks = ctl.read_tile_value(0, 0);
    CircularBuffer(cb_gamma).wait_front(DIM_TILES);
    for (uint32_t u = 0; u < units; ++u) {
        prepare_query();
    }
    CircularBuffer(cb_q).wait_front(units * DIM_TILES);
    // the accumulators start at zero: an empty DEST packed once
    acc.reserve_back(units_max * ACC_TILES);
    pack_reconfig_data_format(cb_acc);
    for (uint32_t i = 0; i < units * ACC_TILES; ++i) {
        tile_regs_acquire();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_acc, i);
        tile_regs_release();
    }

    // One section of logits: math commits it, the packer's SFPU takes the exponentials and packs them to tiles `at` + w
    // of cb_probs
    const auto section = [&](uint32_t u, uint32_t query, uint32_t faces, uint32_t own, uint32_t w) {
        tile_regs_acquire();
        logits(u, query, w, own);
        tile_regs_commit();
        PACK(TTI_SEMWAIT(
            p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        for (uint32_t i = 0; i < QK; ++i) {
            const uint32_t tile = (faces >> (4 * (w + i))) & 0xF;
            if (tile) {
                PACK((exp_faces(i, tile)));
            }
        }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t i = 0; i < QK; ++i) {
            if ((faces >> (4 * (w + i))) & 0xF) {
                pack_tile<true>(i, cb_probs, w + i);
            }
        }
        tile_regs_release();
    };
    const auto logits_half = [&](uint32_t u, uint32_t query, uint32_t faces, uint32_t own, uint32_t half) {
        if (!((faces >> (16 * half)) & 0xFFFF)) {
            return;
        }
        logits_init();
        pack_reconfig_data_format(cb_probs);
        for (uint32_t w = 4 * half; w < 4 * half + 4; w += QK) {
            if ((faces >> (4 * w)) & 0xFF) {
                section(u, query, faces, own, w);
            }
        }
    };
    // Half of a unit's products: V columns 0..3, or 4..7 and the row sum of p
    const auto products_half = [&](uint32_t u, uint32_t live, uint32_t half) {
        probs.wait_front(CHUNK_TILES);
        pack_reconfig_data_format(cb_acc);
        pack_reconfig_l1_acc(1);
        product_init<W>();
        tile_regs_acquire();
        product<W>(cb_kv, live, half * W, DIM_TILES);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < W; ++i) {
            pack_tile<true>(i, cb_acc, u * ACC_TILES + half * W + i);
        }
        tile_regs_release();
        if (half) {
            product_init<1>();
            tile_regs_acquire();
            product<1>(cb_ones, live, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_acc, u * ACC_TILES + DIM_TILES);
            tile_regs_release();
        }
        pack_reconfig_l1_acc(0);
        if (half) {
            probs.pop_front(CHUNK_TILES);
        }
    };
    PACK((exp_init_pack()));
    CircularBuffer(cb_fixed).wait_front(FIXED_TILES);
    for (uint32_t c = 0; c < chunks; ++c) {
        kv.wait_front(KV_TILES);
        mask.wait_front(query_tiles_max * HIDE_TILES);
        flags.wait_front(1);
        uint32_t faces_of[query_tiles_max], own_of[query_tiles_max];
        for (uint32_t i = 0; i < query_tiles_max; ++i) {
            faces_of[i] = flags.read_tile_value(0, 2 * i);
            own_of[i] = flags.read_tile_value(0, 2 * i + 1);
        }
        uint32_t before = units, before_live = 0;
        for (uint32_t u = 0; u < units; ++u) {
            const uint32_t query = (first_head + u) / HEADS, faces = faces_of[query], own = own_of[query];
            if (!faces) {
                continue;
            }
            probs.reserve_back(CHUNK_TILES);
            uint32_t live = 0;
            for (uint32_t j = 0; j < CHUNK_TILES; ++j) {
                live |= (faces >> (4 * j)) & 0xF ? 1u << j : 0;
            }
            for (uint32_t half = 0; half < 2; ++half) {
                logits_half(u, query, faces, own, half);
                if (before != units) {
                    products_half(before, before_live, half);
                }
            }
            probs.push_back(CHUNK_TILES);
            before = u;
            before_live = live;
        }
        for (uint32_t half = 0; before != units && half < 2; ++half) {
            products_half(before, before_live, half);
        }
        kv.pop_front(KV_TILES);
        mask.pop_front(query_tiles_max * HIDE_TILES);
        flags.pop_front(1);
    }

    acc.push_back(units_max * ACC_TILES);
    acc.wait_front(units_max * ACC_TILES);
    for (uint32_t u = 0; u < units; ++u) {
        // 1 / sum p
        reconfig_data_format_srca(cb_acc);
        pack_reconfig_data_format(cb_tmp);
        copy_init(cb_acc);
        tile_regs_acquire();
        copy_tile(cb_acc, u * ACC_TILES + DIM_TILES, 0);
        recip_tile_init();
        recip_tile(0, VectorMode::C);
        tile_regs_commit();
        tile_regs_wait();
        tmp.reserve_back(1);
        pack_tile(0, cb_tmp);
        tile_regs_release();
        tmp.push_back(1);
        // sigmoid(gate)
        CircularBuffer(cb_gate).wait_front(DIM_TILES);
        reconfig_data_format_srca(cb_gate);
        pack_reconfig_data_format(cb_sig);
        copy_init(cb_gate);
        sigmoid_tile_init<false>();
        sig.reserve_back(DIM_TILES);
        for (uint32_t d = 0; d < DIM_TILES; d += W) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < W; ++i) {
                copy_tile(cb_gate, d + i, i);
                sigmoid_tile<VectorMode::RC, false, false>(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < W; ++i) {
                pack_tile(i, cb_sig);
            }
            tile_regs_release();
        }
        CircularBuffer(cb_gate).pop_front(DIM_TILES);
        sig.push_back(DIM_TILES);
        sig.wait_front(DIM_TILES);
        tmp.wait_front(1);
        out.reserve_back(DIM_TILES);
        pack_reconfig_data_format(cb_out);
        for (uint32_t d = 0; d < DIM_TILES; d += W) {
            tile_regs_acquire();
            reconfig_data_format(cb_acc, cb_tmp);
            mul_bcast_cols_init(cb_acc, cb_tmp);
            for (uint32_t i = 0; i < W; ++i) {
                mul_tiles_bcast_cols(cb_acc, cb_tmp, u * ACC_TILES + d + i, 0, i);
            }
            reconfig_data_format_srca(cb_sig);
            mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_sig);
            for (uint32_t i = 0; i < W; ++i) {
                mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_sig, d + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < W; ++i) {
                pack_tile(i, cb_out);
            }
            tile_regs_release();
        }
        out.push_back(DIM_TILES);
        tmp.pop_front(1);
        sig.pop_front(DIM_TILES);
    }
}
