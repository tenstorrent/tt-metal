// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fused DSA indexer's compute (FUSED_INDEXER, Wormhole), run before the score: this core's share of
//     q_idx = RoPE(s_q * (q_a @ wq_b)),  s_q = rsqrt(mean(q_a^2) + eps)      RoPE on each head's LEADING rope tiles
//     k     = RoPE(LayerNorm(k_raw) * weight + bias)                         RoPE on the leading rope tiles
// The tiles are 32x32 with the data in row 0 (the reader lays the row out that way): every product, sum and RoPE
// below keeps row 0's result a function of row 0 alone, so the other rows never reach the outputs (the
// mla.qkv_decode scheme). Every switch between CB formats or tile shapes reconfigures the packer's tile dims too.
//
// Buffers: in (bf16, the reader's tiles at fixed offsets), wqb (this core's wq_b columns, k-major), sc (one fp32
// scale tile), mm (fp32: the q matmul results, then the centered key, sized so neither wraps), tmp / rot / a / b (one
// fp32 temporary each), out (finished bf16 tiles for the writer: this core's q tiles, then its key tiles).
// LLKs read tile i of a buffer at its read pointer + i tiles without wrapping at the buffer's end, so a buffer read
// at an index > 0 must never hold a run of tiles that wraps: the temporaries hold one tile and are read at index 0.

#pragma once

#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"

namespace indexer_prologue {

// out += rsqrt(sum over src tiles [first, first + count) of row 0 squared * inv_n + eps), in [0][0]: matmul(src,
// src^T) accumulated, whose [0][0] is row 0's dot product with itself.
template <uint32_t count, typename Out>
ALWI void rms_scale(uint32_t src, uint32_t first, Out& out, uint32_t o, uint32_t inv_n_bits, uint32_t eps_bits) {
    reconfig_full_operand(src, src);
    pack_reconfig_data_format<true>(o);
    matmul_init(src, src, /*transpose=*/1);
    out.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < count; ++t) {
        matmul_tiles(src, src, first + t, first + t, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_n_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    out.push_back(1);
}

// out += src[idx] * scale[0][0].
template <typename Out>
ALWI void scale_tile(uint32_t src, uint32_t idx, uint32_t scale, Out& out, uint32_t o) {
    reconfig_full_operand(src, scale);
    pack_reconfig_data_format<true>(o);
    mul_bcast_scalar_init(src, scale);
    out.reserve_back(1);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(src, scale, idx, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    out.push_back(1);
}

enum class Bin { Mul, Add, Sub };

// out += op(a[ia], b[ib]).
template <Bin op, typename Out>
ALWI void binary_tile(uint32_t a, uint32_t ia, uint32_t b, uint32_t ib, Out& out, uint32_t o) {
    reconfig_full_operand(a, b);
    pack_reconfig_data_format<true>(o);
    if constexpr (op == Bin::Mul) {
        mul_init(a, b);
    } else if constexpr (op == Bin::Add) {
        add_init(a, b);
    } else {
        sub_init(a, b);
    }
    out.reserve_back(1);
    tile_regs_acquire();
    if constexpr (op == Bin::Mul) {
        mul_tiles(a, b, ia, ib, 0);
    } else if constexpr (op == Bin::Add) {
        add_tiles(a, b, ia, ib, 0);
    } else {
        sub_tiles(a, b, ia, ib, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, o);
    tile_regs_release();
    out.push_back(1);
}

// out += src[0] * cos + (src[0] @ trans) * sin: the interleaved pairs of the tile rotated in place. src's tile is
// left in place (the caller pops it).
template <typename Rot, typename A, typename B, typename Out>
ALWI void rope_tile(
    uint32_t src,
    uint32_t in_id,
    Rot& rot,
    uint32_t rot_id,
    A& a,
    uint32_t a_id,
    B& b,
    uint32_t b_id,
    Out& out,
    uint32_t out_id,
    uint32_t cos_tile,
    uint32_t sin_tile,
    uint32_t trans_tile) {
    reconfig_full_operand(in_id, src);
    pack_reconfig_data_format<true>(rot_id);
    matmul_init(src, in_id, /*transpose=*/0);
    rot.reserve_back(1);
    tile_regs_acquire();
    matmul_tiles(src, in_id, 0, trans_tile, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, rot_id);
    tile_regs_release();
    rot.push_back(1);

    binary_tile<Bin::Mul>(src, 0, in_id, cos_tile, a, a_id);
    rot.wait_front(1);
    binary_tile<Bin::Mul>(rot_id, 0, in_id, sin_tile, b, b_id);
    rot.pop_front(1);
    a.wait_front(1);
    b.wait_front(1);
    binary_tile<Bin::Add>(a_id, 0, b_id, 0, out, out_id);
    a.pop_front(1);
    b.pop_front(1);
}

}  // namespace indexer_prologue

// The whole prologue. Offsets of the reader's tiles in `in`, compile-time args of the kernel.
template <
    typename In,
    typename Wqb,
    typename Sc,
    typename Mm,
    typename Tmp,
    typename Rot,
    typename A,
    typename B,
    typename Out>
ALWI void run_indexer_prologue(In& in, Wqb& wqb, Sc& sc, Mm& mm, Tmp& tmp, Rot& rot, A& a, B& b, Out& out) {
    using namespace indexer_prologue;
    constexpr uint32_t q_lora_t = get_arg(args::ix_q_lora_t);
    constexpr uint32_t rope_t = get_arg(args::ix_rope_t);
    constexpr uint32_t head_t = get_arg(args::ix_head_t);  // D / 32: the key's tiles, a query head's tiles
    constexpr uint32_t t_q = get_arg(args::ix_t_q);
    constexpr uint32_t n_in = get_arg(args::ix_n_in);
    constexpr uint32_t inv_q_bits = get_arg(args::ix_inv_q_bits);
    constexpr uint32_t q_eps_bits = get_arg(args::ix_q_eps_bits);
    constexpr uint32_t inv_k_bits = get_arg(args::ix_inv_k_bits);
    constexpr uint32_t k_eps_bits = get_arg(args::ix_k_eps_bits);
    constexpr uint32_t kCos = q_lora_t, kSin = kCos + rope_t, kTrans = kSin + rope_t, kKey = kTrans + 1,
                       kKw = kKey + head_t, kKb = kKw + head_t, kOnes = kKb + head_t;
    static_assert(kOnes + 1 == n_in, "the reader's tile layout");

    const uint32_t num_q = get_arg(args::ix_num_q);
    const uint32_t q_first = get_arg(args::ix_q_first);
    const uint32_t num_k = get_arg(args::ix_num_k);
    const uint32_t k_tiles[2] = {get_arg(args::ix_k0), get_arg(args::ix_k1)};
    if (num_q == 0 && num_k == 0) {
        return;
    }
    // LLK operand ids straight from the binding tokens: compile-time constants, as the math thread's inits need
    constexpr uint32_t in_id = dfb::ix_in, wqb_id = dfb::ix_wqb, sc_id = dfb::ix_sc, mm_id = dfb::ix_mm,
                       tmp_id = dfb::ix_tmp, rot_id = dfb::ix_rot, a_id = dfb::ix_a, b_id = dfb::ix_b,
                       out_id = dfb::ix_out;
    auto rope = [&](uint32_t r) {  // RoPE of tmp's tile into out, with the pair r's tables; pops tmp
        tmp.wait_front(1);
        rope_tile(tmp_id, in_id, rot, rot_id, a, a_id, b, b_id, out, out_id, kCos + r, kSin + r, kTrans);
        tmp.pop_front(1);
    };
    in.wait_front(n_in);

    // ---- query tiles ----
    if (num_q > 0) {
        rms_scale<q_lora_t>(in_id, 0, sc, sc_id, inv_q_bits, q_eps_bits);
        constexpr uint32_t k_chunk = get_arg(args::ix_k_chunk);  // wq_b arrives k_chunk k rows at a time
        reconfig_full_operand(wqb_id, in_id);
        pack_reconfig_data_format<true>(mm_id);
        matmul_init(in_id, wqb_id, /*transpose=*/0);
        mm.reserve_back(num_q);
        tile_regs_acquire();
        for (uint32_t k = 0; k < q_lora_t; ++k) {
            if (k % k_chunk == 0) {
                const uint32_t upto = k + k_chunk < q_lora_t ? k + k_chunk : q_lora_t;
                wqb.wait_front(upto * t_q);  // everything up to this chunk (nothing popped before the end: no wrap)
            }
            for (uint32_t j = 0; j < num_q; ++j) {
                matmul_tiles(in_id, wqb_id, k, k * t_q + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < num_q; ++j) {
            pack_tile(j, mm_id);
        }
        tile_regs_release();
        mm.push_back(num_q);

        sc.wait_front(1);
        mm.wait_front(num_q);
        for (uint32_t j = 0; j < num_q; ++j) {
            const uint32_t r = (q_first + j) % head_t;
            if (r < rope_t) {
                scale_tile(mm_id, j, sc_id, tmp, tmp_id);
                rope(r);
            } else {
                scale_tile(mm_id, j, sc_id, out, out_id);
            }
        }
        mm.pop_front(num_q);
        sc.pop_front(1);
        wqb.pop_front(q_lora_t * t_q);
    }

    // ---- key tiles: LayerNorm statistics over the whole key, then this core's tiles ----
    if (num_k > 0) {
        // mean: row 0 of sum_t k_t @ ONES is the key's sum in every column  (a)
        reconfig_full_operand(in_id, in_id);
        pack_reconfig_data_format<true>(a_id);
        matmul_init(in_id, in_id, /*transpose=*/0);
        a.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t u = 0; u < head_t; ++u) {
            matmul_tiles(in_id, in_id, kKey + u, kOnes, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_k_bits);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, a_id);
        tile_regs_release();
        a.push_back(1);
        a.wait_front(1);
        for (uint32_t u = 0; u < head_t; ++u) {
            binary_tile<Bin::Sub>(in_id, kKey + u, a_id, 0, mm, mm_id);  // kc
        }
        a.pop_front(1);
        // after this core's (popped) q results, inside the buffer (t_q + head_t tiles): read at indices without a wrap
        mm.wait_front(head_t);
        rms_scale<head_t>(mm_id, 0, sc, sc_id, inv_k_bits, k_eps_bits);  // rstd
        sc.wait_front(1);
        for (uint32_t s = 0; s < num_k; ++s) {
            const uint32_t u = k_tiles[s];
            scale_tile(mm_id, u, sc_id, tmp, tmp_id);  // kc * rstd
            tmp.wait_front(1);
            binary_tile<Bin::Mul>(tmp_id, 0, in_id, kKw + u, a, a_id);  // * weight
            tmp.pop_front(1);
            a.wait_front(1);
            if (u < rope_t) {
                binary_tile<Bin::Add>(a_id, 0, in_id, kKb + u, tmp, tmp_id);  // + bias
                a.pop_front(1);
                rope(u);
            } else {
                binary_tile<Bin::Add>(a_id, 0, in_id, kKb + u, out, out_id);
                a.pop_front(1);
            }
        }
        sc.pop_front(1);
        mm.pop_front(head_t);
    }
    in.pop_front(n_in);
}
