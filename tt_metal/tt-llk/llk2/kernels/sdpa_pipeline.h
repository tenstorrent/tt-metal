// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The streaming SDPA of one Q chunk as a continuous group pipeline (spec experiment 2026-12-13: B1 accuracy bound,
// B2 kernel-owned buffers, B4 accumulate in Dest), shared by the SDPA compute kernels (ring_joint_sdpa.cpp, sdpa.cpp).
//
// The including kernel defines, before including this file, namespace sdpa_cfg with:
//   Sq, Sk, DHt, vDHt          Q chunk rows, K chunk columns, Q/K and V head widths (tiles)
//   scale_fp32                 the attention scale (FP32 bits): P = exp(scale (S - m))
//   in_format, im_format       Q/K/V's format and the intermediates' (S, P, m, L, U, alpha, masks)
//   out_format                 the normalized output's (and the staging buffers')
//
// Work unit: a group of GR = 2 Q tile rows against one K chunk. The units of a Q chunk run in order (chunk-major:
// every group of chunk 0, then of chunk 1, ...) as one pipeline: the pass of unit `cur` also computes the scores of
// unit `next` (the next group, possibly of the next K chunk), so nothing drains between K chunks. Per pass:
//   P(cur) and S(next), alternating blocks of one Q row x one Dest section of keys: the matmul of S(next) on the FPU
//                      runs while the pack thread's SFPU takes the exp of the P(cur) block before it
//     P = exp(scale (S - m)) -> cb_p, its tiles also summed by the packer into the row's L tile
//     S = Q K^T          -> cb_s (two groups: S(cur) at the front, S(next) behind it), the partial-key mask tile
//                         added onto the last live key tile when the chunk ends inside a tile
//   K popped once the last S of its chunk is issued
//   U(cur) row 0 = P V + alpha U_prev    one Dest tensor, one pack (B4); its P row was packed early in the pass
//   m(next) = rowmax(S(next) [, m_prev])   -> cb_m (read by P(next) and alpha(next)) and the carried m
//   L(cur) += alpha(cur) L_prev            (the packer adds it onto the P sums in L1)
//   U(cur) row 1, as row 0
//   alpha(next) = exp(scale (m_prev - m))  -> cb_alpha (two groups), its exp on pack (m(next) long in L1 by now)
//   V popped after the chunk's last U. On the Q chunk's last K chunk: 1 / rowsum(L) of the group right after its U,
//   out = U x (1 / rowsum) one pass later (after that pass's P || S blocks).
// q_chunk may run several Q chunks as one pipeline (the plain SDPA kernel does): the last pass of a Q chunk computes
// the next Q chunk's first S.
// Carried state (m, L, U) moves through per-chunk read / write buffers (Chunk::rd, Chunk::wr), a group at a time in
// group order, so the A/B halves, the ring's staging buffers or both mix freely.
// Rounding differs from 1.0 (no split drain, no L1 SALAD for U; L sums per block): held to the op-level bound (B1).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/vec.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"
#if defined(LLK2_SDPA_ZONES)
#include "api/debug/kernel_profiler.hpp" // measurement only (the factory's LLK2_SDPA_DEFINES)
#define SDPA3_ZONE(name) DeviceZoneScopedN(name)
#else
#define SDPA3_ZONE(name)
#endif

namespace sdpa3
{

using sdpa_cfg::DHt;
using sdpa_cfg::Sk;
using sdpa_cfg::Sq;
using sdpa_cfg::vDHt;

inline constexpr std::uint32_t dest_tiles = llk::kernel_settings.dest_fp32 ? 4 : 8;
static_assert(!llk::kernel_settings.dest_fp32, "the SDPA pipeline: a 16-bit Dest");

// Q tile rows of a group: 2, or LLK2_SDPA_GR (the ring factory sets 4 for Q chunks of 8+ tiles in steps of 4; its
// llk2_cb_p then holds two rows of P with u_split (u_interleave), GR rows otherwise, llk2_cb_m two groups of m).
// With GR x vDHt past a Dest section the normalization runs row by row (norm_group off).
#if defined(LLK2_SDPA_GR)
inline constexpr std::uint32_t GR = LLK2_SDPA_GR;
#else
inline constexpr std::uint32_t GR = 2;
#endif
// L's new part as P times a column of ones on the FPU (one matmul beside U's) instead of the packer's tile sums:
// the factory defines LLK2_SDPA_L_MATMUL and adds the ones buffer (llk2_cb_ones, Sk tiles).
#if defined(LLK2_SDPA_L_MATMUL)
inline constexpr bool l_on_fpu = true;
#else
inline constexpr bool l_on_fpu = false;
#endif
// U a Q row at a time, P pushed a row at a time: U(cur)'s first row right after the P || S blocks (its P row long
// packed, so the FPU has work while the pack thread finishes the last blocks), then m(next) and alpha(next) (S(next)
// packed by then), L(cur), U(cur)'s other rows. Each row's U = P V + alpha U_prev is still one Dest tensor, one pack.
// The default; LLK2_SDPA_NO_U_SPLIT (experiment) forms U of the whole group after m(next) and alpha(next).
// U of the whole group in one Dest tensor ([GR x VW], as 1.0's and the hand port's subblock: a V tile unpacked once
// for both rows), over the keys one P block at a time: P pushed a block at a time, and U's first key block waits only
// for the P blocks it reads (the last row's last block is the pass's last pack). Then m(next), L(cur), alpha(next).
// Option LLK2_SDPA_U_KSPLIT (replaces u_split).
#if defined(LLK2_SDPA_U_KSPLIT) && !defined(LLK2_SDPA_L_MATMUL)
inline constexpr bool u_ksplit = true;
#else
inline constexpr bool u_ksplit = false;
#endif
#if defined(LLK2_SDPA_NO_U_SPLIT) || defined(LLK2_SDPA_L_MATMUL) || defined(LLK2_SDPA_U_KSPLIT)
inline constexpr bool u_split = false;
#else
inline constexpr bool u_split = true;
#endif
// Normalization a group at a time, its multiply one pass late: 1 / rowsum of the group's two rows in one go right after
// its U, and out = U x (1 / rowsum) in the next pass, after its P || S blocks, when both are long in L1 (the factory's
// llk2_cb_inv, two tiles). The default; LLK2_SDPA_NO_NORM_GROUP (experiment): row by row, at once.
// u_split: alpha(next) at the end of the pass, after U(cur)'s last row, instead of right after m(next): the unpacker
// then never waits for m(next) to come back through the packer (the L and U rows in between cover it), and alpha's
// exp on pack runs beside the next pass's first blocks. The default; LLK2_SDPA_NO_ALPHA_LATE (experiment): right after
// m(next).
// u_split with groups of more than two rows: U(cur)'s rows 0 .. GR-3 run inside the P || S pass, row r right after
// row r+1's blocks, so P needs only two rows of buffer (llk2_cb_p, 2 Sk tiles) whatever the group size; the LU
// section then forms rows GR-2 (before m(next)) and GR-1 as with two rows.
inline constexpr bool u_interleave = u_split && GR > 2;
#if defined(LLK2_SDPA_NO_ALPHA_LATE)
inline constexpr bool alpha_late = false;
#else
inline constexpr bool alpha_late = true;
#endif
#if defined(LLK2_SDPA_NO_NORM_GROUP)
inline constexpr bool norm_group = false;
#else
inline constexpr bool norm_group = GR * vDHt <= dest_tiles;
#endif
static_assert(Sq % GR == 0 && Sq >= 2 * GR, "the SDPA pipeline: whole groups, two of them in cb_s and cb_alpha");
inline constexpr std::uint32_t G = Sq / GR;
static_assert(Sk <= 16, "reduce takes at most 16 tile columns");

constexpr std::uint32_t largest_divisor_le(const std::uint32_t n, const std::uint32_t bound)
{
    std::uint32_t w = bound < n ? bound : n;
    while (n % w != 0)
    {
        --w;
    }
    return w;
}

// Key block of S and P (one Q row x BW keys: one Dest section), U column block.
inline constexpr std::uint32_t BW  = largest_divisor_le(Sk, dest_tiles);
inline constexpr std::uint32_t VW  = largest_divisor_le(vDHt, dest_tiles / GR);
inline constexpr std::uint32_t NVB = vDHt / VW;
inline constexpr std::uint32_t VW1  = largest_divisor_le(vDHt, dest_tiles); // U of one row
inline constexpr std::uint32_t NVB1 = vDHt / VW1;

inline constexpr llk::DataFormat in_f   = sdpa_cfg::in_format;
inline constexpr llk::DataFormat im_f   = sdpa_cfg::im_format;
inline constexpr llk::DataFormat out_f  = sdpa_cfg::out_format;
inline constexpr llk::DataFormat dest_f = llk::kernel_dest_format;

// L1
inline constexpr const llk::Spec& q_spec        = llk::l1_spec<32 * Sq, 32 * DHt, in_f>;
inline constexpr const llk::Spec& kt_spec       = llk::l1_spec<32 * DHt, 32 * Sk, in_f>;
inline constexpr const llk::Spec& v_spec        = llk::l1_spec<32 * Sk, 32 * vDHt, in_f>;
inline constexpr const llk::Spec& s_spec        = llk::l1_spec<32 * GR, 32 * Sk, im_f>; // S or P of a group
inline constexpr const llk::Spec& p_row_spec    = llk::l1_spec<32, 32 * Sk, im_f>;      // P of a row (u_split)
inline constexpr const llk::Spec& p_blk_spec    = llk::l1_spec<32, 32 * BW, im_f>;      // P of a block (u_ksplit)
inline constexpr const llk::Spec& stat_spec     = llk::l1_spec<32 * GR, 32, im_f>;      // m, L or alpha of a group
inline constexpr const llk::Spec& u_spec        = llk::l1_spec<32 * GR, 32 * vDHt, im_f>;
inline constexpr const llk::Spec& u_row_spec    = llk::l1_spec<32, 32 * vDHt, im_f>;
inline constexpr const llk::Spec& norm_row_spec = llk::l1_spec<32, 32 * vDHt, out_f>;
inline constexpr const llk::Spec& tile_spec     = llk::l1_spec<32, 32, im_f>;
inline constexpr const llk::Spec& ones_spec     = llk::l1_spec<32 * Sk, 32, im_f>; // Sk column-identity tiles
inline constexpr const llk::Spec& norm_spec     = llk::l1_spec<32 * GR, 32 * vDHt, out_f>;

// Dest
using BlockRing = llk::DestRing<llk::dst_spec<32, 32 * BW, dest_f>>;
using URing     = llk::DestRing<llk::dst_spec<32 * GR, 32 * VW, dest_f>>;
using StatRing  = llk::DestRing<llk::dst_spec<32 * GR, 32, dest_f>>;
using TileRing  = llk::DestRing<llk::dst_spec<32, 32, dest_f>>;
using RowRing   = llk::DestRing<llk::dst_spec<32, 32 * vDHt, dest_f>>;
using URowRing  = llk::DestRing<llk::dst_spec<32, 32 * VW1, dest_f>>;
static_assert(!(u_split && l_on_fpu), "u_split forms L with the packer");
using GroupRing = llk::DestRing<llk::dst_spec<32 * GR, 32 * vDHt, dest_f>>; // norm_group only
static_assert(!norm_group || GR * vDHt <= dest_tiles, "a group's output fits a Dest section");
static_assert(vDHt <= dest_tiles, "an output row fits a Dest section");

// Modifiers
inline constexpr llk::matmul_modifiers qk_mm {.transpose_in1 = true};
// U = P V at LoFi (LLK2_SDPA_PV_LOFI; the ring factory's default for Q chunks of 8+ tiles): one fidelity phase
// instead of the kernel's.
#if defined(LLK2_SDPA_PV_LOFI)
inline constexpr llk::matmul_modifiers pv_mm {.low_fidelity = true};
#else
inline constexpr llk::matmul_modifiers pv_mm {};
#endif
inline constexpr llk::reduce_modifiers row_max {.kind = llk::ReduceKind::Max};
inline constexpr llk::sub_modifiers sub_col {.bcast = llk::Broadcast::Col};
inline constexpr llk::mul_modifiers mul_col {.bcast = llk::Broadcast::Col};
inline constexpr llk::mul_modifiers mul_col_acc {.bcast = llk::Broadcast::Col, .accumulate = true};
// P = exp(scale x): 1.0's exp_packthread_tile<true, false, InputClamping::None> (init with the FP32 scale).
inline constexpr llk::vec_modifiers p_exp {
    .form = llk::VecForm::Fast, .region = llk::VecRegion::All, .thread = llk::Thread::Pack, .clamp_input = false, .input_scale = sdpa_cfg::scale_fp32};
// Configured state, compile-time scope form (spec A1): each pass configures P's exp up front (llk::prepare_vec,
// before its waits); the pass's exps of P run kept (the pack thread runs no other vec function in between, and packs
// leave the SFPU as it is). LLK2_SDPA_NO_VEC_KEEP (experiment): configure on every call.
#if defined(LLK2_SDPA_NO_VEC_KEEP)
inline constexpr bool p_exp_kept = false;
#else
inline constexpr bool p_exp_kept = true;
#endif
inline constexpr llk::vec_modifiers p_exp_in_pass {
    .form        = llk::VecForm::Fast,
    .region      = llk::VecRegion::All,
    .thread      = llk::Thread::Pack,
    .clamp_input = false,
    .input_scale = sdpa_cfg::scale_fp32,
    .kept        = p_exp_kept};
// alpha = exp(scale x) on the first column: 1.0's exp_tile_first_column<false, scale_bf16> on pack.
inline constexpr llk::vec_modifiers alpha_exp {
    .form = llk::VecForm::Polynomial, .region = llk::VecRegion::LeftFacesEvenColumns, .thread = llk::Thread::Pack, .input_scale = sdpa_cfg::scale_fp32};
inline constexpr llk::vec_modifiers recip_cols {.region = llk::VecRegion::LeftFaces, .thread = llk::Thread::Pack};
inline constexpr llk::pack_modifiers plain {};
inline constexpr llk::pack_modifiers relu {.relu = llk::Relu::Zero};
inline constexpr llk::pack_modifiers relu_summed {.relu = llk::Relu::Zero, .l1_acc = llk::Toggle::Runtime, .sum_tiles = true};
inline constexpr llk::pack_modifiers added {.l1_acc = llk::Toggle::On};

// A tensor in L1 at an address the caller waited for: read by unpack, nothing released with it.
template <const auto& S>
using Front = llk::Tensor<llk::spec_object<llk::with_owner(S, llk::Thread::Unpack, llk::Exu::Unpacker)>>;

template <const auto& S>
inline Front<S> front_at_address(const std::uint32_t address)
{
    return Front<S>(address);
}

template <const auto& S, class Buf>
inline Front<S> front_if(Buf& buf, const bool when)
{
    if (when)
    {
        buf.wait_front(llk::pages_of<S>);
    }
    return Front<S>(llk::read_address(buf));
}

// Carried state of a group: running sum L, max m, numerator U (each a FIFO of groups).
struct State
{
    DataflowBuffer* sum;
    DataflowBuffer* max;
    DataflowBuffer* out;
};

struct Buffers
{
    DataflowBuffer* q;
    DataflowBuffer* kt;
    DataflowBuffer* v;
    DataflowBuffer* s;            // S of two groups
    DataflowBuffer* p;            // P of a group
    DataflowBuffer* m;            // m of the group P and alpha read
    DataflowBuffer* alpha;        // alpha of two groups
    DataflowBuffer* recip;        // 1 / rowsum scratch (one tile)
    DataflowBuffer* out;          // the normalized output
    DataflowBuffer* signal;       // a page when a chunk with Chunk::signal starts, or nullptr
    std::uint32_t mask_tile_addr; // the partial-key mask tile (L1, read on unpack)
    DataflowBuffer* ones = nullptr; // l_on_fpu: Sk column-identity tiles (filled once by fill_ones, never popped)
    DataflowBuffer* inv  = nullptr; // norm_group: 1 / rowsum of a group (two tiles)
};

// l_on_fpu: the ones column, Sk copies of the column identity (ones in column 0), so P [GR, Sk] x ones gives each
// row's sum over the live keys in column 0 (as 1.0's normalization takes it from L x column identity).
template <class Ci>
inline void fill_ones(const Buffers& b, const Ci& col_identity)
{
    auto slot = llk::reserve_back<ones_spec>(*b.ones);
    for (std::uint32_t j = 0; j < Sk; ++j)
    {
        const auto t = llk::copy(col_identity, llk::reserve_back<TileRing>());
        llk::pack<plain>(t, llk::tile(slot, j));
        llk::release(t);
    }
    llk::release(slot);
}

// One K chunk of the Q chunk.
struct Chunk
{
    std::uint32_t active; // live key tiles (Sk unless the key range ends inside the chunk)
    bool first;           // no state before it
    bool stamp;           // add the mask tile onto the last live key tile of every row
    bool normalize;       // the Q chunk's last K chunk: out = U / rowsum(L)
    bool keep_m;          // m goes to wr.max (a later chunk or the writer reads it)
    bool signal;          // push a signal page before its first S
    State rd;             // m_prev, L_prev, U_prev (when !first)
    State wr;             // L, U (and m when keep_m)
};

// S of one block: Q row qr x keys [blk BW, +BW) -> row i of the S slot.
template <class Qt, class Kt, class Ss>
inline void s_block(const Qt& q, const Kt& kt, const Ss& s_slot, const std::uint32_t qr, const std::uint32_t i, const std::uint32_t blk)
{
#if defined(LLK2_ABL_S) // timing ablation: half the K of S
    const auto s =
        llk::matmul<qk_mm>(llk::cols<DHt / 2>(llk::rows<1>(q, qr), 0), llk::rows<DHt / 2>(llk::cols<BW>(kt, blk * BW), 0), llk::reserve_back<BlockRing>());
#else
    const auto s = llk::matmul<qk_mm>(llk::rows<1>(q, qr), llk::cols<BW>(kt, blk * BW), llk::reserve_back<BlockRing>());
#endif
    llk::pack<plain>(s, llk::cols<BW>(llk::rows<1>(s_slot, i), blk * BW));
    llk::release(s);
}

// P of one block: exp(scale (S - m)) of row i, keys [blk BW, +BW) -> P slot, its live tiles summed into L's tile i.
template <class St, class Mt, class Ps, class Ls>
inline void p_block(
    const St& s,
    const Mt& m,
    const Ps& p_slot,
    const Ls& l_slot,
    const std::uint32_t i,
    const std::uint32_t pi,
    const std::uint32_t blk,
    const std::uint32_t active,
    const std::uint32_t pc0) // P's first column in p_slot
{
    const std::uint32_t c0 = blk * BW;
#if defined(LLK2_ABL_SUB) // timing ablation: a copy instead of the broadcast sub
    const auto d = llk::copy(llk::cols<BW>(llk::rows<1>(s, i), c0), llk::reserve_back<BlockRing>());
#else
    const auto d = llk::sub<sub_col>(llk::cols<BW>(llk::rows<1>(s, i), c0), llk::rows<1>(m, i), llk::reserve_back<BlockRing>());
#endif
#if defined(LLK2_ABL_EXP) // timing ablation: no exp
    const auto& e = d;
#else
    const auto e = llk::vec_exp<p_exp_in_pass>(d);
#endif
    llk::pack<relu>(e, llk::cols<BW>(llk::rows<1>(p_slot, pi), pc0));
#if defined(LLK2_ABL_SUM) // timing ablation: no L sums
    if constexpr (false)
#else
    if constexpr (!l_on_fpu)
#endif
    {
        const auto l = llk::tile(l_slot, i);
        if (active - c0 >= BW)
        {
            llk::pack<relu_summed>(e, l, blk > 0);
        }
        else
        {
            for (std::uint32_t j = 0; j < active - c0; ++j)
            {
                llk::pack<relu_summed>(llk::tile(e, j), l, c0 + j > 0);
            }
        }
    }
    llk::release(e);
}

inline std::uint32_t blocks_of(const std::uint32_t active)
{
    return (active + BW - 1) / BW;
}

// The partial-key mask tile added onto the last live key tile of every row of an S slot.
template <class Ss>
inline void stamp_mask(const Buffers& b, const Ss& s_slot, const std::uint32_t active)
{
    const auto mask_tile = front_at_address<tile_spec>(b.mask_tile_addr);
    const auto mt        = llk::copy(mask_tile, llk::reserve_back<TileRing>());
    for (std::uint32_t r = 0; r < GR; ++r)
    {
        llk::pack<added>(mt, llk::tile(s_slot, r * Sk + active - 1));
    }
    llk::release(mt);
}

// m of the group whose S is at cb_s's front: -> cb_m (and the carried m).
template <class Sc>
inline void group_max(const Buffers& b, const Chunk& c, const Sc& scaler)
{
    const auto s  = llk::peek_front<s_spec>(*b.s);
#if defined(LLK2_ABL_MAX) // timing ablation: pool one key tile
    const auto in = llk::cols_up_to<Sk>(s, 0, 1u);
#else
    const auto in = llk::cols_up_to<Sk>(s, 0, c.active);
#endif
    const auto m  = [&]
    {
        if (c.first)
        {
            return llk::reduce<row_max>(in, scaler, llk::reserve_back<StatRing>());
        }
        return llk::reduce<row_max>(in, scaler, llk::peek_front<stat_spec>(*c.rd.max), llk::reserve_back<StatRing>());
    }();
    auto slot = llk::reserve_back<stat_spec>(*b.m);
    llk::pack<plain>(m, slot);
    llk::release(slot);
    if (c.keep_m)
    {
        auto carried = llk::reserve_back<stat_spec>(*c.wr.max);
        llk::pack<plain>(m, carried);
        llk::release(carried);
    }
    llk::release(m);
}

// alpha = exp(scale (m_prev - m)) of the group whose m is at cb_m's front; pops m_prev.
inline void group_alpha(const Buffers& b, const Chunk& c)
{
    const auto mp = llk::wait_front<stat_spec>(*c.rd.max);
    const auto mn = llk::peek_front<stat_spec>(*b.m);
    const auto x  = llk::vec_exp<alpha_exp>(llk::sub(mp, mn, llk::reserve_back<StatRing>()));
    auto slot     = llk::reserve_back<stat_spec>(*b.alpha);
    llk::pack<plain>(x, slot);
    llk::release(x);
    llk::release(slot);
    llk::release(mp);
}

// out = U / rowsum(L) for the group at the front of w.sum / w.out (1.0's normalize_row_streaming).
template <class Ci>
inline void normalize_group(const Buffers& b, const State& w, const Ci& col_identity)
{
    for (std::uint32_t r = 0; r < GR; ++r)
    {
        {
            const auto l   = llk::wait_front<tile_spec>(*w.sum);
            const auto inv = llk::vec_recip<recip_cols>(llk::matmul(l, col_identity, llk::reserve_back<TileRing>()));
            auto slot      = llk::reserve_back<tile_spec>(*b.recip);
            llk::pack<plain>(inv, slot);
            llk::release(inv);
            llk::release(slot);
            llk::release(l);
        }
        const auto w_inv = llk::wait_front<tile_spec>(*b.recip);
        const auto u     = llk::wait_front<u_row_spec>(*w.out);
        const auto y     = llk::mul<mul_col>(u, w_inv, llk::reserve_back<RowRing>());
        auto o           = llk::reserve_back<norm_row_spec>(*b.out);
        llk::pack<plain>(y, o);
        llk::release(y);
        llk::release(o);
        llk::release(u);
        llk::release(w_inv);
    }
}

// norm_group, first half: 1 / rowsum(L) of the group at the front of w.sum -> b.inv (L popped).
template <class Ci>
inline void group_inverse(const Buffers& b, const State& w, const Ci& col_identity)
{
    const auto l   = llk::wait_front<stat_spec>(*w.sum);
    const auto inv = llk::vec_recip<recip_cols>(llk::matmul(l, col_identity, llk::reserve_back<StatRing>()));
    auto slot      = llk::reserve_back<stat_spec>(*b.inv);
    llk::pack<plain>(inv, slot);
    llk::release(inv);
    llk::release(slot);
    llk::release(l);
}

// norm_group, second half: out = U x (1 / rowsum) for the group at the front of w.out and b.inv (both popped).
// A template so that nothing of it is instantiated without norm_group.
template <bool On = norm_group>
inline void group_output(const Buffers& b, const State& w)
{
    if constexpr (On)
    {
        const auto inv = llk::wait_front<stat_spec>(*b.inv);
        const auto u   = llk::wait_front<u_spec>(*w.out);
        const auto y   = llk::mul<mul_col>(u, inv, llk::reserve_back<GroupRing>());
        auto o         = llk::reserve_back<norm_spec>(*b.out);
        llk::pack<plain>(y, o);
        llk::release(y);
        llk::release(o);
        llk::release(u);
        llk::release(inv);
    }
}

// u_split: row r of U(cur) = P V + alpha U_prev (one Dest tensor, one pack); pops P's row r and U_prev's.
template <class Vt, class At>
inline void u_row(const Buffers& b, const Chunk& c, const Vt& v, const At& alpha, const std::uint32_t r)
{
    const auto p  = llk::wait_front<p_row_spec>(*b.p);
    const auto up = llk::wait_front<u_row_spec>(*c.rd.out, !c.first);
    auto u_slot   = llk::reserve_back<u_row_spec>(*c.wr.out);
    for (std::uint32_t j = 0; j < NVB1; ++j)
    {
        const auto acc =
#if defined(LLK2_ABL_U) // timing ablation: half the K of U
            llk::matmul(
                llk::cols_up_to<Sk>(p, 0, c.active / 2), llk::rows_up_to<Sk>(llk::cols<VW1>(v, j * VW1), 0, c.active / 2), llk::reserve_back<URowRing>());
#else
            llk::matmul<pv_mm>(
                llk::cols_up_to<Sk>(p, 0, c.active), llk::rows_up_to<Sk>(llk::cols<VW1>(v, j * VW1), 0, c.active), llk::reserve_back<URowRing>());
#endif
        if (!c.first)
        {
            llk::mul<mul_col_acc>(llk::cols<VW1>(up, j * VW1), llk::rows<1>(alpha, r), acc);
        }
        llk::pack<plain>(acc, llk::cols<VW1>(u_slot, j * VW1));
        llk::release(acc);
    }
    llk::release(u_slot);
    llk::release(up);
    llk::release(p);
}

// S of group g of a chunk, alone (the Q chunk's first unit: nothing to pair it with).
template <class Qt>
inline void group_scores(const Buffers& b, const Qt& q, const Chunk& c, const std::uint32_t g)
{
    if (c.signal)
    {
        b.signal->reserve_back(1);
        b.signal->push_back(1);
    }
    const auto kt          = llk::peek_front<kt_spec>(*b.kt);
    auto s_slot            = llk::reserve_back<s_spec>(*b.s);
    const std::uint32_t nb = blocks_of(c.active);
    for (std::uint32_t i = 0; i < GR; ++i)
    {
        for (std::uint32_t blk = 0; blk < nb; ++blk)
        {
            s_block(q, kt, s_slot, g * GR + i, i, blk);
        }
    }
    if (c.stamp)
    {
        stamp_mask(b, s_slot, c.active);
    }
    llk::release(s_slot);
    if (g + 1 == G)
    {
        llk::pop_front<kt_spec>(*b.kt);
    }
}

// n_q Q chunks (one pipeline across them) of n_chunks K chunks each; chunk_at(j) describes the j-th K chunk met
// (j counts on across the Q chunks). pops_q: Q popped once the last S of its Q chunk is issued (else the caller pops). Q at the front of b.q (kept); K^T and V
// of each chunk at their fronts in turn (popped).
template <class ChunkAt, class Sc, class Ci>
inline void q_chunk(
    const Buffers& b,
    const std::uint32_t n_chunks,
    ChunkAt&& chunk_at,
    const Sc& scaler,
    const Ci& col_identity,
    const std::uint32_t n_q = 1,
    const bool pops_q       = false)
{
    if (n_q == 0)
    {
        return;
    }
    const std::uint32_t q_units = n_chunks * G; // units of one Q chunk
    Chunk cc                    = chunk_at(0);
    {
        SDPA3_ZONE("PRO");
        group_scores(b, front_if<q_spec>(*b.q, true), cc, 0);
        group_max(b, cc, scaler);
        if (!cc.first)
        {
            group_alpha(b, cc);
        }
    }
    bool out_pending = false; // norm_group: a group's out = U x (1 / rowsum) not issued yet
    State out_of {};

    const std::uint32_t units = n_q * q_units;
    Chunk nc                  = cc;
    std::uint32_t g           = 0;
    for (std::uint32_t u = 0; u < units; ++u)
    {
        const bool has_next    = u + 1 < units;
        const std::uint32_t ng = g + 1 == G ? 0 : g + 1;
        if (has_next && ng == 0)
        {
            nc = chunk_at(u / G + 1);
        }

        // P(cur) || S(next)
        {
            SDPA3_ZONE("PASS");
            if constexpr (p_exp_kept)
            {
                llk::prepare_vec<llk::VecFunction::Exp, p_exp, BlockRing::spec>();
            }
            if (has_next && ng == 0 && nc.signal)
            {
                b.signal->reserve_back(1);
                b.signal->push_back(1);
            }
            const auto s           = llk::wait_front<s_spec>(*b.s);
            const auto m           = llk::wait_front<stat_spec>(*b.m);
#if defined(LLK2_ABL_KNOWAIT) // timing ablation: S of a K chunk's first group from K's front without waiting for it
            const auto kt = front_if<kt_spec>(*b.kt, has_next && ng != 0);
#else
            const auto kt          = front_if<kt_spec>(*b.kt, has_next);
#endif
            const auto q           = front_if<q_spec>(*b.q, has_next);
            auto p_slot            = llk::reserve_back<s_spec>(*b.p, !u_split && !u_ksplit);
            auto l_slot            = llk::reserve_back<stat_spec>(*cc.wr.sum);
            auto s_slot            = llk::reserve_back<s_spec>(*b.s, has_next);
            const std::uint32_t pb = blocks_of(cc.active);
            const std::uint32_t nb = has_next ? blocks_of(nc.active) : 0;
            const std::uint32_t mb = pb > nb ? pb : nb;
            // u_interleave: V and alpha(cur) at their fronts, waited for only before the first in-pass U row.
            const auto v_in_pass     = front_if<v_spec>(*b.v, false);
            const auto alpha_in_pass = front_if<stat_spec>(*b.alpha, false);
            for (std::uint32_t i = 0; i < GR; ++i)
            {
                SDPA3_ZONE("PS");
                auto p_row = llk::reserve_back<p_row_spec>(*b.p, u_split);
                for (std::uint32_t blk = 0; blk < mb; ++blk)
                {
                    if (blk < pb)
                    {
                        if constexpr (u_split)
                        {
                            p_block(s, m, p_row, l_slot, i, 0, blk, cc.active, blk * BW);
                        }
                        else if constexpr (u_ksplit)
                        {
                            auto p_blk = llk::reserve_back<p_blk_spec>(*b.p);
                            p_block(s, m, p_blk, l_slot, i, 0, blk, cc.active, 0);
                            llk::release(p_blk); // push P(cur)'s block (row i, keys blk)
                        }
                        else
                        {
                            p_block(s, m, p_slot, l_slot, i, i, blk, cc.active, blk * BW);
                        }
                    }
                    if (blk < nb)
                    {
                        s_block(q, kt, s_slot, ng * GR + i, i, blk);
                    }
                }
                if constexpr (u_ksplit)
                {
                    for (std::uint32_t blk = pb; blk < Sk / BW; ++blk)
                    {
                        llk::release(llk::reserve_back<p_blk_spec>(*b.p)); // keys past the live ones: pages only
                    }
                }
                llk::release(p_row); // u_split: push P(cur)'s row i
                if constexpr (u_interleave)
                {
                    if (i >= 1 && i + 1 < GR)
                    {
                        if (i == 1)
                        {
                            (void)front_if<v_spec>(*b.v, true); // pages only: the in-pass front is v_in_pass
                            if (!cc.first)
                            {
                                (void)front_if<stat_spec>(*b.alpha, true);
                            }
                        }
                        u_row(b, cc, v_in_pass, alpha_in_pass, i - 1); // P's row i-1 long packed
                    }
                }
            }
            if (has_next && nc.stamp)
            {
                stamp_mask(b, s_slot, nc.active);
            }
            llk::release(s_slot); // push S(next)
            if (has_next && ng + 1 == G)
            {
                llk::pop_front<kt_spec>(*b.kt); // every S of next's chunk is issued
            }
            if (pops_q && has_next && (u + 2) % q_units == 0)
            {
                llk::pop_front<q_spec>(*b.q); // every S of next's Q chunk is issued
            }
            llk::release(p_slot); // push P(cur)
            llk::release(m);      // pop m(cur)
            llk::release(s);      // pop S(cur)

            if (out_pending)
            {
                SDPA3_ZONE("OUT");
                group_output(b, out_of);
                out_pending = false;
            }

            if constexpr (u_split)
            {
                SDPA3_ZONE("LU");
                const auto v     = llk::peek_front<v_spec>(*b.v);
                const auto alpha = llk::wait_front<stat_spec>(*b.alpha, !cc.first);
                constexpr std::uint32_t r0 = u_interleave ? GR - 2 : 0; // rows before it ran in the pass
                u_row(b, cc, v, alpha, r0);
                if (has_next)
                {
                    group_max(b, nc, scaler);
                    if (!alpha_late && !nc.first)
                    {
                        group_alpha(b, nc);
                    }
                }
                if (!cc.first)
                {
                    const auto lp = llk::wait_front<stat_spec>(*cc.rd.sum);
                    const auto l  = llk::mul<mul_col>(lp, alpha, llk::reserve_back<StatRing>());
                    llk::pack<added>(l, l_slot);
                    llk::release(l);
                    llk::release(lp);
                }
                llk::release(l_slot); // push L(cur)
                for (std::uint32_t r = r0 + 1; r < GR; ++r)
                {
                    u_row(b, cc, v, alpha, r);
                }
                llk::release(alpha);
                if (alpha_late && has_next && !nc.first)
                {
                    group_alpha(b, nc); // m(next) long in L1 by now: unpack does not wait on its pack
                }
            }
            else if constexpr (u_ksplit)
            {
                SDPA3_ZONE("LU");
                const auto v     = llk::peek_front<v_spec>(*b.v);
                const auto alpha = llk::wait_front<stat_spec>(*b.alpha, !cc.first);
                // U(cur) = P V + alpha U_prev, [GR x VW] in one Dest tensor, the keys a P block at a time: block kb
                // waits for P's pages up to the last row's block kb (P is [GR x Sk] tiles, row-major).
                const auto up = llk::wait_front<u_spec>(*cc.rd.out, !cc.first);
                auto u_slot   = llk::reserve_back<u_spec>(*cc.wr.out);
                const auto pv = front_at_address<s_spec>(llk::read_address(*b.p));
                for (std::uint32_t c = 0; c < NVB; ++c)
                {
                    const std::uint32_t kn0 = cc.active < BW ? cc.active : BW;
                    if (c == 0)
                    {
                        b.p->wait_front((GR - 1) * Sk + BW);
                    }
                    const auto acc =
                        llk::matmul(llk::cols_up_to<BW>(pv, 0, kn0), llk::rows_up_to<BW>(llk::cols<VW>(v, c * VW), 0, kn0), llk::reserve_back<URing>());
                    for (std::uint32_t k0 = BW; k0 < cc.active; k0 += BW)
                    {
                        const std::uint32_t kn = cc.active - k0 < BW ? cc.active - k0 : BW;
                        if (c == 0)
                        {
                            b.p->wait_front((GR - 1) * Sk + k0 + BW);
                        }
                        llk::matmul(llk::cols_up_to<BW>(pv, k0, kn), llk::rows_up_to<BW>(llk::cols<VW>(v, c * VW), k0, kn), acc);
                    }
                    if (!cc.first)
                    {
                        llk::mul<mul_col_acc>(llk::cols<VW>(up, c * VW), alpha, acc);
                    }
                    llk::pack<plain>(acc, llk::cols<VW>(u_slot, c * VW));
                    llk::release(acc);
                }
                llk::release(u_slot);
                llk::release(up);
                llk::pop_front<s_spec>(*b.p); // pop P(cur)
                if (has_next)
                {
                    group_max(b, nc, scaler);
                }
                if (!cc.first)
                {
                    const auto lp = llk::wait_front<stat_spec>(*cc.rd.sum);
                    const auto l  = llk::mul<mul_col>(lp, alpha, llk::reserve_back<StatRing>());
                    llk::pack<added>(l, l_slot);
                    llk::release(l);
                    llk::release(lp);
                }
                llk::release(l_slot); // push L(cur)
                llk::release(alpha);
                if (has_next && !nc.first)
                {
                    group_alpha(b, nc);
                }
            }
            else
            {
                // m(next), alpha(next): the FPU pools while pack finishes P(cur); alpha's exp on pack beside U(cur).
                if (has_next)
                {
                    SDPA3_ZONE("MA");
                    group_max(b, nc, scaler);
                    if (!nc.first)
                    {
                        group_alpha(b, nc);
                    }
                }

                // L(cur) = P sums + alpha L_prev
                SDPA3_ZONE("LU");
                const auto alpha = llk::wait_front<stat_spec>(*b.alpha, !cc.first);
                if (!l_on_fpu && !cc.first)
                {
                    const auto lp = llk::wait_front<stat_spec>(*cc.rd.sum);
                    const auto l  = llk::mul<mul_col>(lp, alpha, llk::reserve_back<StatRing>());
                    llk::pack<added>(l, l_slot);
                    llk::release(l);
                    llk::release(lp);
                }
                if constexpr (!l_on_fpu)
                {
                    llk::release(l_slot); // push L(cur)
                }

                // U(cur) = P V + alpha U_prev: one Dest tensor, one pack.
                const auto p = llk::wait_front<s_spec>(*b.p);
                if constexpr (l_on_fpu)
                {
                    // L(cur) = P ones + alpha L_prev: one Dest tensor, one pack.
                    const auto ones = llk::peek_front<ones_spec>(*b.ones);
                    const auto acc  = llk::matmul(llk::cols_up_to<Sk>(p, 0, cc.active), llk::rows_up_to<Sk>(ones, 0, cc.active), llk::reserve_back<StatRing>());
                    const auto lp   = llk::wait_front<stat_spec>(*cc.rd.sum, !cc.first);
                    if (!cc.first)
                    {
                        llk::mul<mul_col_acc>(lp, alpha, acc);
                    }
                    llk::pack<plain>(acc, l_slot);
                    llk::release(acc);
                    llk::release(lp);
                    llk::release(l_slot); // push L(cur)
                }
                const auto v  = llk::peek_front<v_spec>(*b.v);
                const auto up = llk::wait_front<u_spec>(*cc.rd.out, !cc.first);
                auto u_slot   = llk::reserve_back<u_spec>(*cc.wr.out);
                for (std::uint32_t c = 0; c < NVB; ++c)
                {
                    const auto acc = llk::matmul(
                        llk::cols_up_to<Sk>(p, 0, cc.active), llk::rows_up_to<Sk>(llk::cols<VW>(v, c * VW), 0, cc.active), llk::reserve_back<URing>());
                    if (!cc.first)
                    {
                        llk::mul<mul_col_acc>(llk::cols<VW>(up, c * VW), alpha, acc);
                    }
                    llk::pack<plain>(acc, llk::cols<VW>(u_slot, c * VW));
                    llk::release(acc);
                }
                llk::release(u_slot);
                llk::release(up);
                llk::release(p);
                llk::release(alpha);
            }
            if (g + 1 == G)
            {
                llk::pop_front<v_spec>(*b.v); // the chunk's last U
            }
            if (cc.normalize)
            {
                SDPA3_ZONE("N");
                if constexpr (norm_group)
                {
                    group_inverse(b, cc.wr, col_identity);
                    out_pending = true;
                    out_of      = cc.wr;
                }
                else
                {
                    normalize_group(b, cc.wr, col_identity);
                }
            }
        }

        if (ng == 0)
        {
            cc = nc;
        }
        g = ng;
    }
    if (out_pending)
    {
        group_output(b, out_of);
    }
}

} // namespace sdpa3
