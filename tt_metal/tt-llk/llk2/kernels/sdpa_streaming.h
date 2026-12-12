// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The streaming SDPA K step on LLK 2.0, shared by the SDPA compute kernels (ring_joint_sdpa.cpp, sdpa.cpp): one
// Q chunk against one K chunk of the online softmax, on the 1.0 kernels' own circular buffers.
//
// The including kernel defines, before including this file, namespace sdpa_cfg with:
//   Sq, Sk, DHt, vDHt          Q chunk rows, K chunk columns, Q/K and V head widths (tiles)
//   qk_subblock_w, pv_rows     1.0's QK subblock width and P V row group height (qktv_h), for its rounding order
//   scale_fp32                 the attention scale (FP32 bits): P = exp(scale (S - m))
//   in_format, im_format       Q/K/V's format and the intermediates' (S, P, m, L, U, alpha, masks)
//   out_format                 the normalized output's (and the staging buffers')
//
// One K step, for every row group g of RG Q tile rows (1.0's sdpa_inner_loop_step, streaming path):
//   S_g  = Q_g K^T (+ the mask tile on the last key tile when the key range ends inside it)
//   m_g  = rowmax(S_g [, m_prev_g])                    -> cur.max (and the staging max when saving)
//   P_g  = exp(scale (S_g - m_g)), ReLU                -> qk_im;  L_g = sum of P_g's tiles (+ alpha L_prev_g)
//   alpha_g = exp(scale (m_prev_g - m_g))              (first column; not on a first step)
//   U_g  = P_g V (+ alpha U_prev_g)                    -> cur.out or the staging out
// and, on the step that ends the Q chunk's last K range, per Q tile row: 1 / rowsum(L) (a matmul with the column
// identity, then a reciprocal) times U -> the output.
//
// What differs from 1.0 by construction (the 2.0 spec has no pack -> unpack hand-off but a buffer push): qk_im is
// a FIFO of row groups. S_g is pushed, read by the row max and the subtraction, and replaced by P_g (pushed behind
// it, S_g popped); P_g V runs right after, so at most two row groups (2 RG Sk tiles <= Sq Sk) sit in qk_im. 1.0
// holds the whole S / P block and overwrites it in place under its PACK_DONE semaphore. The roundings follow 1.0's
// order (the frozen tolerance is close to 1.0's own rounding): S, P and L as 1.0; U of the first row group summed
// over column blocks of the QK subblock width in L1, of the others in Dest; alpha U_prev and alpha L_prev added in
// L1 after them.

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

namespace sdpa2
{

using sdpa_cfg::DHt;
using sdpa_cfg::Sk;
using sdpa_cfg::Sq;
using sdpa_cfg::vDHt;

// Dest section: 8 tiles with a 16-bit Dest.
inline constexpr std::uint32_t dest_tiles = llk::kernel_settings.dest_fp32 ? 4 : 8;
static_assert(!llk::kernel_settings.dest_fp32, "the streaming SDPA step: a 16-bit Dest (1.0 runs fp32 Dest elsewhere)");

// Rows of a row group: 1.0's P V row group (qktv_h), so the first group's split drain rounds as 1.0's; two
// groups must fit qk_im (S_g and P_g).
inline constexpr std::uint32_t RG = sdpa_cfg::pv_rows;
static_assert(RG >= 1 && 2 * RG <= Sq && Sq % RG == 0, "the streaming SDPA step: whole row groups, two in qk_im");
// 1.0's QK subblock width: the column blocks of the first row group's P V.
inline constexpr std::uint32_t QSBW = sdpa_cfg::qk_subblock_w;
static_assert(QSBW >= 1 && Sk % QSBW == 0, "the QK subblock width divides Sk_chunk_t");
inline constexpr std::uint32_t G = Sq / RG;

constexpr std::uint32_t largest_divisor_le(const std::uint32_t n, const std::uint32_t bound)
{
    std::uint32_t w = bound < n ? bound : n;
    while (n % w != 0)
    {
        --w;
    }
    return w;
}

// 1.0's largest_factor_le (compute_streaming.hpp): the largest factor of n in [2, bound], else 1.
constexpr std::uint32_t largest_factor_le(const std::uint32_t n, const std::uint32_t bound)
{
    for (std::uint32_t f = bound; f >= 2; --f)
    {
        if (n % f == 0)
        {
            return f;
        }
    }
    return 1;
}

// S / P column block (one Dest section) and P V column block.
inline constexpr std::uint32_t CBW = largest_divisor_le(Sk, dest_tiles / RG);
inline constexpr std::uint32_t VW  = largest_divisor_le(vDHt, dest_tiles / RG);
inline constexpr std::uint32_t NCB = Sk / CBW;
inline constexpr std::uint32_t NVB = vDHt / VW;
static_assert(Sk <= 16, "reduce takes at most 16 tile columns");

inline constexpr llk::DataFormat in_f   = sdpa_cfg::in_format;
inline constexpr llk::DataFormat im_f   = sdpa_cfg::im_format;
inline constexpr llk::DataFormat out_f  = sdpa_cfg::out_format;
inline constexpr llk::DataFormat dest_f = llk::kernel_dest_format;

// L1
inline constexpr const llk::Spec& q_spec        = llk::l1_spec<32 * Sq, 32 * DHt, in_f>;  // a Q chunk
inline constexpr const llk::Spec& kt_spec       = llk::l1_spec<32 * DHt, 32 * Sk, in_f>;  // K^T's tile grid
inline constexpr const llk::Spec& v_spec        = llk::l1_spec<32 * Sk, 32 * vDHt, in_f>; // a V chunk
inline constexpr const llk::Spec& s_spec        = llk::l1_spec<32 * RG, 32 * Sk, im_f>;   // S_g or P_g
inline constexpr const llk::Spec& stat_g_spec   = llk::l1_spec<32 * RG, 32, im_f>;        // m, L or alpha of a group
inline constexpr const llk::Spec& stat_spec     = llk::l1_spec<32 * Sq, 32, im_f>;        // m or L of a Q chunk
inline constexpr const llk::Spec& out_g_spec    = llk::l1_spec<32 * RG, 32 * vDHt, im_f>; // U of a group
inline constexpr const llk::Spec& out_row_spec  = llk::l1_spec<32, 32 * vDHt, im_f>;      // U of a Q tile row
inline constexpr const llk::Spec& norm_row_spec = llk::l1_spec<32, 32 * vDHt, out_f>;     // an output tile row
inline constexpr const llk::Spec& tile_spec     = llk::l1_spec<32, 32, im_f>;

// Dest
using BlockRing = llk::DestRing<llk::dst_spec<32 * RG, 32 * CBW, dest_f>>;
using OutRing   = llk::DestRing<llk::dst_spec<32 * RG, 32 * VW, dest_f>>;
using StatRing  = llk::DestRing<llk::dst_spec<32 * RG, 32, dest_f>>;
using TileRing  = llk::DestRing<llk::dst_spec<32, 32, dest_f>>;
using RowRing   = llk::DestRing<llk::dst_spec<32, 32 * vDHt, dest_f>>;
static_assert(RG * vDHt <= 2 * dest_tiles && vDHt <= dest_tiles, "an output row fits a Dest section");

// Modifiers
inline constexpr llk::matmul_modifiers qk_mm {.transpose_in1 = true};
inline constexpr llk::reduce_modifiers row_max {.kind = llk::ReduceKind::Max};
inline constexpr llk::sub_modifiers sub_col {.bcast = llk::Broadcast::Col};
inline constexpr llk::mul_modifiers mul_col {.bcast = llk::Broadcast::Col};
// P = exp(scale x): 1.0's exp_packthread_tile<true, false, InputClamping::None> (init with the FP32 scale).
inline constexpr llk::vec_modifiers p_exp {
    .form = llk::VecForm::Fast, .region = llk::VecRegion::All, .thread = llk::Thread::Pack, .clamp_input = false, .input_scale = sdpa_cfg::scale_fp32};
// alpha = exp(scale x) on the first column: 1.0's exp_tile_first_column<false, scale_bf16> on pack.
inline constexpr llk::vec_modifiers alpha_exp {
    .form = llk::VecForm::Polynomial, .region = llk::VecRegion::LeftFacesEvenColumns, .thread = llk::Thread::Pack, .input_scale = sdpa_cfg::scale_fp32};
// 1 / rowsum: 1.0's recip_tile(VectorMode::C); on pack, as the exps (the SFPU work of one thread).
inline constexpr llk::vec_modifiers recip_cols {.region = llk::VecRegion::LeftFaces, .thread = llk::Thread::Pack};
inline constexpr llk::pack_modifiers plain {};
inline constexpr llk::pack_modifiers relu {.relu = llk::Relu::Zero};
inline constexpr llk::pack_modifiers relu_summed {.relu = llk::Relu::Zero, .l1_acc = llk::Toggle::Runtime, .sum_tiles = true};
inline constexpr llk::pack_modifiers added {.l1_acc = llk::Toggle::On};
inline constexpr llk::pack_modifiers acc_rt {.l1_acc = llk::Toggle::Runtime};

// A tensor at a buffer's front: read by unpack, nothing released with it.
template <const auto& S>
using Front = llk::Tensor<llk::spec_object<llk::with_owner(S, llk::Thread::Unpack, llk::Exu::Unpacker)>>;

// The S pages of a buffer's front, offset_pages pages in (a buffer pushed in parts and popped at once).
template <const auto& S, class Buf>
inline Front<S> front_at(Buf& buf, const std::uint32_t offset_pages)
{
    buf.wait_front(offset_pages + llk::pages_of<S>);
    return Front<S>(llk::read_address(buf) + offset_pages * llk::tile_bytes(S));
}

// An S tensor at an L1 address (a page of a buffer the caller waited for).
template <const auto& S>
inline Front<S> front_at_address(const std::uint32_t address)
{
    return Front<S>(address);
}

// The S pages at a buffer's front when `when`, without popping them (the caller pops).
template <const auto& S, class Buf>
inline Front<S> front_if(Buf& buf, const bool when)
{
    if (when)
    {
        buf.wait_front(llk::pages_of<S>);
    }
    return Front<S>(llk::read_address(buf));
}

// One state half (1.0's AccumulatorHalf): the running sum L, max m and numerator U.
struct Half
{
    DataflowBuffer* sum;
    DataflowBuffer* max;
    DataflowBuffer* out;
};

// The buffers a step reads and writes besides the state.
struct Buffers
{
    DataflowBuffer* q;
    DataflowBuffer* kt;
    DataflowBuffer* v;
    DataflowBuffer* qk;       // cb_qkt_im: the S / P FIFO
    DataflowBuffer* alpha;    // cb_exp_max_diff
    DataflowBuffer* recip;    // cb_recip_scratch
    DataflowBuffer* norm_out; // the normalized output
};

// What changes per step.
struct StepArgs
{
    bool first;                   // no state before it (no seed, no alpha, no correction)
    bool normalize;               // the Q chunk's last K step: normalize into norm_out
    DataflowBuffer* out_dst;      // where U goes (cur.out, or the staging out when saving)
    DataflowBuffer* sum_dst;      // where L goes (cur.sum, or the staging sum)
    DataflowBuffer* max_mirror;   // the staging max (m written twice), or nullptr
    std::uint32_t active;         // live key tiles of the chunk (Sk unless the key range ends inside it)
    bool stamp;                   // add the mask tile onto the last live key tile of every row
    std::uint32_t mask_tile_addr; // its L1 address (read on unpack only)
};

// S_g = Q_g K^T, packed into the qk FIFO, with the partial-key mask tile added onto the last live column.
template <class Kt, class Qt>
inline void scores(const Buffers& b, const Kt& kt, const Qt& q, const std::uint32_t g, const StepArgs& a)
{
    auto s_slot = llk::reserve_back<s_spec>(*b.qk);
    for (std::uint32_t c = 0; c < NCB; ++c)
    {
        const auto s = llk::matmul<qk_mm>(llk::rows<RG>(q, g * RG), llk::cols<CBW>(kt, c * CBW), llk::reserve_back<BlockRing>());
        llk::pack<plain>(s, llk::cols<CBW>(s_slot, c * CBW));
        llk::release(s);
    }
    if (a.stamp)
    {
        const auto mask_tile = front_at_address<tile_spec>(a.mask_tile_addr);
        const auto m         = llk::copy(mask_tile, llk::reserve_back<TileRing>());
        for (std::uint32_t r = 0; r < RG; ++r)
        {
            llk::pack<added>(m, llk::tile(s_slot, r * Sk + a.active - 1));
        }
        llk::release(m);
    }
    llk::release(s_slot); // push: the row max reads it
}

// P_g's tiles summed into L_g's slot, block c of the row: its live columns (all of them but in the chunk that
// ends the key range), in column order as 1.0's L1 accumulation.
template <class E, class L>
inline void sum_block(const E& e, const L& l_slot, const std::uint32_t c, const std::uint32_t active)
{
    const std::uint32_t c0   = c * CBW;
    const std::uint32_t live = active - c0 < CBW ? active - c0 : CBW;
    if (live == CBW)
    {
        for (std::uint32_t r = 0; r < RG; ++r)
        {
            llk::pack<relu_summed>(llk::rows<1>(e, r), llk::tile(l_slot, r), c > 0);
        }
    }
    else
    {
        for (std::uint32_t r = 0; r < RG; ++r)
        {
            for (std::uint32_t j = 0; j < live; ++j)
            {
                llk::pack<relu_summed>(llk::tile(e, r * CBW + j), llk::tile(l_slot, r), c0 + j > 0);
            }
        }
    }
}

// out = U / rowsum(L) for the RG Q tile rows at the front of sum_dst / out_dst (1.0's normalize_row_streaming):
// rowsum by a matmul with the column identity, its reciprocal through the scratch tile, U times it by column.
template <class Ci>
inline void normalize_rows(const Buffers& b, const StepArgs& a, const Ci& col_identity)
{
    for (std::uint32_t r = 0; r < RG; ++r)
    {
        {
            const auto l   = llk::wait_front<tile_spec>(*a.sum_dst);
            const auto inv = llk::vec_recip<recip_cols>(llk::matmul(l, col_identity, llk::reserve_back<TileRing>()));
            auto slot      = llk::reserve_back<tile_spec>(*b.recip);
            llk::pack<plain>(inv, slot);
            llk::release(inv);
            llk::release(slot);
            llk::release(l);
        }
        const auto w = llk::wait_front<tile_spec>(*b.recip);
        const auto u = llk::wait_front<out_row_spec>(*a.out_dst);
        const auto y = llk::mul<mul_col>(u, w, llk::reserve_back<RowRing>());
        auto o       = llk::reserve_back<norm_row_spec>(*b.norm_out);
        llk::pack<plain>(y, o);
        llk::release(y);
        llk::release(o);
        llk::release(u);
        llk::release(w);
    }
}

// One row group of a K step (see the top of the file). between() runs once P_g is pushed and S_g popped, before
// P_g V: the step may issue the next group's scores there, so its matmul overlaps P_g's exponentials on the packer
// (qk then holds P_g and S_g+1, P_g at the front).
template <class Vt, class Sc, class Ci, class Pm, class Ps, class F>
inline void row_group(
    const Buffers& b,
    const Half& prev,
    const Half& cur,
    const StepArgs& a,
    const std::uint32_t g,
    const Vt& v,
    const Sc& scaler,
    const Ci& col_identity,
    const Pm& prev_max,
    const Ps& prev_sum,
    F&& between)
{
    // m_g
    {
        const auto s = llk::wait_front<s_spec>(*b.qk);
        const auto m = [&]
        {
            const auto in = llk::cols_up_to<Sk>(s, 0, a.active);
            if (a.first)
            {
                return llk::reduce<row_max>(in, scaler, llk::reserve_back<StatRing>());
            }
            return llk::reduce<row_max>(in, scaler, llk::rows<RG>(prev_max, g * RG), llk::reserve_back<StatRing>());
        }();
        auto m_slot = llk::reserve_back<stat_g_spec>(*cur.max);
        llk::pack<plain>(m, m_slot);
        if (a.max_mirror != nullptr)
        {
            auto mirror = llk::reserve_back<stat_g_spec>(*a.max_mirror);
            llk::pack<plain>(m, mirror);
            llk::release(mirror);
        }
        llk::release(m);
        llk::release(m_slot);

        // P_g and L_g's tile sums
        const auto m_g = front_at<stat_g_spec>(*cur.max, g * RG);
        auto p_slot    = llk::reserve_back<s_spec>(*b.qk);
        auto l_slot    = llk::reserve_back<stat_g_spec>(*a.sum_dst);
        for (std::uint32_t c = 0; c < NCB; ++c)
        {
            if (c * CBW >= a.active)
            {
                break;
            }
            const auto d = llk::sub<sub_col>(llk::cols<CBW>(s, c * CBW), m_g, llk::reserve_back<BlockRing>());
            const auto e = llk::vec_exp<p_exp>(d);
            llk::pack<relu>(e, llk::cols<CBW>(p_slot, c * CBW));
            sum_block(e, l_slot, c, a.active);
            llk::release(e);
        }
        llk::release(p_slot); // push P_g
        llk::release(s);      // pop S_g

        // alpha_g
        if (!a.first)
        {
            const auto diff = llk::sub(llk::rows<RG>(prev_max, g * RG), m_g, llk::reserve_back<StatRing>());
            const auto x    = llk::vec_exp<alpha_exp>(diff);
            auto alpha_slot = llk::reserve_back<stat_g_spec>(*b.alpha);
            llk::pack<plain>(x, alpha_slot);
            llk::release(x);
            llk::release(alpha_slot);
        }

        between();

        // U_g = P_g V (+ alpha U_prev_g), rounded as 1.0: the first row group's P V in column blocks of the QK
        // subblock width accumulated in L1 (1.0's split drain), the others over the whole key range in Dest; then
        // alpha U_prev added in L1 (1.0's SALAD correction).
        const auto p      = llk::wait_front<s_spec>(*b.qk);
        const auto alpha  = llk::wait_front<stat_g_spec>(*b.alpha, !a.first);
        const auto u_prev = llk::wait_front<out_g_spec>(*prev.out, !a.first);
        auto u_slot       = llk::reserve_back<out_g_spec>(*a.out_dst);
        if (g == 0)
        {
            const std::uint32_t sbw = a.active == Sk ? QSBW : largest_factor_le(a.active, QSBW);
            const std::uint32_t nb  = a.active / sbw;
            for (std::uint32_t kb = 0; kb < nb; ++kb)
            {
                for (std::uint32_t c = 0; c < NVB; ++c)
                {
                    const auto u = llk::matmul(
                        llk::cols_up_to<QSBW>(p, kb * sbw, sbw), llk::rows_up_to<QSBW>(llk::cols<VW>(v, c * VW), kb * sbw, sbw), llk::reserve_back<OutRing>());
                    llk::pack<acc_rt>(u, llk::cols<VW>(u_slot, c * VW), kb > 0);
                    llk::release(u);
                }
            }
        }
        else
        {
            for (std::uint32_t c = 0; c < NVB; ++c)
            {
                const auto u =
                    llk::matmul(llk::cols_up_to<Sk>(p, 0, a.active), llk::rows_up_to<Sk>(llk::cols<VW>(v, c * VW), 0, a.active), llk::reserve_back<OutRing>());
                llk::pack<plain>(u, llk::cols<VW>(u_slot, c * VW));
                llk::release(u);
            }
        }
        if (!a.first)
        {
            for (std::uint32_t c = 0; c < NVB; ++c)
            {
                const auto d = llk::mul<mul_col>(llk::cols<VW>(u_prev, c * VW), alpha, llk::reserve_back<OutRing>());
                llk::pack<added>(d, llk::cols<VW>(u_slot, c * VW));
                llk::release(d);
            }
        }
        llk::release(u_slot);
        llk::release(p); // pop P_g
        if (!a.first)
        {
            const auto l = llk::mul<mul_col>(llk::rows<RG>(prev_sum, g * RG), alpha, llk::reserve_back<StatRing>());
            llk::pack<added>(l, l_slot);
            llk::release(l);
        }
        llk::release(u_prev);
        llk::release(alpha);
        llk::release(l_slot); // push L_g
    }

    if (a.normalize)
    {
        normalize_rows(b, a, col_identity);
    }
}

// One K step: every row group, Q at the front of q (kept), K^T and V at their fronts (popped). The caller pops
// prev's m and L after it (when not first), and cur's m after a normalizing step, as 1.0's sdpa_ring_v2 does.
// The key range is run-time (a.active) in one instantiation: the kernel's text must fit the kernel config buffer
// beside the ring's reader and writer.
template <class Sc, class Ci>
inline void step(const Buffers& b, const Half& prev, const Half& cur, const StepArgs& a, const Sc& scaler, const Ci& col_identity)
{
    const auto q        = llk::peek_front<q_spec>(*b.q);
    const auto kt       = llk::wait_front<kt_spec>(*b.kt);
    const auto prev_max = front_if<stat_spec>(*prev.max, !a.first);
    const auto prev_sum = front_if<stat_spec>(*prev.sum, !a.first);
    const auto v        = front_if<v_spec>(*b.v, false); // waited for before the first P V (the read pointer is fixed)
    // More than two row groups: the next group's scores between P_g and P_g V (overlap; cross-attention went from
    // +7% to +2% vs 1.0). Two (the ring's Sq 4): in order, about 1% faster there on the board.
    constexpr bool overlap = G > 2;
    scores(b, kt, q, 0, a);
    if (G == 1)
    {
        llk::release(kt); // pop K
    }
    for (std::uint32_t g = 0; g < G; ++g)
    {
        if constexpr (!overlap)
        {
            if (g > 0)
            {
                scores(b, kt, q, g, a);
                if (g == G - 1)
                {
                    llk::release(kt); // pop K
                }
            }
            if (g == 0)
            {
                (void)front_if<v_spec>(*b.v, true); // V
            }
        }
        row_group(
            b,
            prev,
            cur,
            a,
            g,
            v,
            scaler,
            col_identity,
            prev_max,
            prev_sum,
            [&]
            {
                if constexpr (overlap)
                {
                    if (g + 1 < G)
                    {
                        scores(b, kt, q, g + 1, a);
                        if (g + 2 == G)
                        {
                            llk::release(kt); // pop K
                        }
                    }
                    if (g == 0)
                    {
                        (void)front_if<v_spec>(*b.v, true); // V
                    }
                }
            });
    }
    llk::pop_front<v_spec>(*b.v);
}

} // namespace sdpa2
