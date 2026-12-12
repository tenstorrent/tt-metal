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
// qk_im holds the chunk's G row groups, one slot each (as 1.0's whole S / P block), and P_g is packed in place over
// S_g, as 1.0 does; the order of the work follows 1.0 so the packer's exponentials run beside the FPU's matmuls
// (see "The step's pipeline" below). The pack -> unpack hand-offs that 1.0 makes with its PACK_DONE semaphore are
// buffer pushes here: of the next group's S, or of the alpha page. The roundings follow 1.0's order (the frozen
// tolerance is close to 1.0's own rounding): S, P and L as 1.0; U of the first row group summed over column blocks of
// the QK subblock width in L1, of the others in Dest; alpha U_prev and alpha L_prev added in L1 after them.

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
inline constexpr std::uint32_t s_pages          = llk::pages_of<s_spec>; // a qk slot (S_g / P_g)
inline constexpr std::uint32_t s_slot_bytes     = s_pages * llk::tile_bytes(s_spec);
inline constexpr std::uint32_t l_g_bytes        = RG * llk::tile_bytes(stat_g_spec);

// Dest
using BlockRing = llk::DestRing<llk::dst_spec<32 * RG, 32 * CBW, dest_f>>;
using OutRing   = llk::DestRing<llk::dst_spec<32 * RG, 32 * VW, dest_f>>;
using StatRing  = llk::DestRing<llk::dst_spec<32 * RG, 32, dest_f>>;
using TileRing  = llk::DestRing<llk::dst_spec<32, 32, dest_f>>;
using RowRing   = llk::DestRing<llk::dst_spec<32, 32 * vDHt, dest_f>>;
static_assert(RG * vDHt <= 2 * dest_tiles && vDHt <= dest_tiles, "an output row fits a Dest section");

// Modifiers
inline constexpr llk::matmul_modifiers qk_mm {.transpose_in1 = true};
inline constexpr llk::reduce_modifiers row_max_mods {.kind = llk::ReduceKind::Max};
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

// An S tensor at an L1 address the caller reserved (written by pack in place; nothing pushed with it).
template <const auto& S>
inline auto back_at_address(const std::uint32_t address)
{
    return llk::Tensor<S>(address);
}

// Column block c of S_g = Q_g K^T into s_slot.
template <class Kt, class Qt, class Ss>
inline void scores_block(const Kt& kt, const Qt& q, const std::uint32_t g, const std::uint32_t c, const Ss& s_slot)
{
    const auto s = llk::matmul<qk_mm>(llk::rows<RG>(q, g * RG), llk::cols<CBW>(kt, c * CBW), llk::reserve_back<BlockRing>());
    llk::pack<plain>(s, llk::cols<CBW>(s_slot, c * CBW));
    llk::release(s);
}

// The partial-key mask tile added onto the last live column of every row of s_slot.
template <class Ss>
inline void stamp(const Ss& s_slot, const StepArgs& a)
{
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

// The step's pipeline (1.0's sdpa_inner_loop_step order; every value is computed as before, so the result is the
// same bit for bit). qk holds the G row groups of the chunk, one slot each (G slots fill it); P_g is packed in place
// over S_g, column block by column block, after that block was read (the sub that reads it precedes the pack
// that overwrites it on every thread), as 1.0 does:
//   S_0, m_0
//   for g = 1 .. G-1:  P_g-1 block c, S_g block c (c = 0 ..): the exps on pack || the scores on the FPU; m_g
//   P_G-1 block c, U_0 column block c of the split first P V (c = 0 ..): the exps on pack || the FPU again
//   for g = 0 .. G-1:  alpha_g, U_g (the split first P V done above for g = 0), alpha U_prev_g, alpha L_prev_g,
//                      then the group's normalization on the last step
// Pack -> unpack: P_g (g < G-1) is complete when S_g+1 is pushed (the same thread packs it later), which m_g+1
// waits for; P_G-1 when alpha_G-1 is pushed (packed after it; on a first step an empty page pushed as the token),
// which U_G-1 waits for. L of the Q chunk is reserved at once (the groups' sums are written out of order) and
// pushed a group at a time.

// The running max of group g: m_g = rowmax(S_g [, m_prev_g]) -> cur.max (and the staging max when saving).
template <class Sc, class Pm>
inline void row_max(const Buffers& b, const Half& cur, const StepArgs& a, const std::uint32_t g, const Sc& scaler, const Pm& prev_max)
{
    const auto s = front_at<s_spec>(*b.qk, g * s_pages);
    const auto m = [&]
    {
        const auto in = llk::cols_up_to<Sk>(s, 0, a.active);
        if (a.first)
        {
            return llk::reduce<row_max_mods>(in, scaler, llk::reserve_back<StatRing>());
        }
        return llk::reduce<row_max_mods>(in, scaler, llk::rows<RG>(prev_max, g * RG), llk::reserve_back<StatRing>());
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
}

// Column block c of P_g = exp(scale (S_g - m_g)), ReLU, packed over S_g's block (p_address: S_g's slot as pack
// writes it), and its tiles summed into L_g. Nothing for a block past the key range.
template <class Ss, class Mg, class Lg>
inline void p_block(const Ss& s, const Mg& m_g, const std::uint32_t p_address, const Lg& l_g, const std::uint32_t c, const std::uint32_t active)
{
    if (c * CBW >= active)
    {
        return;
    }
    const auto d = llk::sub<sub_col>(llk::cols<CBW>(s, c * CBW), m_g, llk::reserve_back<BlockRing>());
    const auto e = llk::vec_exp<p_exp>(d);
    llk::pack<relu>(e, llk::cols<CBW>(back_at_address<s_spec>(p_address), c * CBW));
    sum_block(e, l_g, c, active);
    llk::release(e);
}

// alpha_g = exp(scale (m_prev_g - m_g)) on the first column -> the alpha buffer; on a first step an empty page.
template <class Pm>
inline void alpha_of(const Buffers& b, const Half& cur, const StepArgs& a, const std::uint32_t g, const Pm& prev_max)
{
    auto alpha_slot = llk::reserve_back<stat_g_spec>(*b.alpha);
    if (!a.first)
    {
        const auto m_g  = front_at<stat_g_spec>(*cur.max, g * RG);
        const auto diff = llk::sub(llk::rows<RG>(prev_max, g * RG), m_g, llk::reserve_back<StatRing>());
        const auto x    = llk::vec_exp<alpha_exp>(diff);
        llk::pack<plain>(x, alpha_slot);
        llk::release(x);
    }
    llk::release(alpha_slot);
}

// Column block kb of the first row group's P V (1.0's split drain: the QK subblock width, accumulated in L1).
template <class P, class Vt, class Us>
inline void pv_first_block(const P& p, const Vt& v, const Us& u_slot, const std::uint32_t kb, const std::uint32_t sbw)
{
    for (std::uint32_t c = 0; c < NVB; ++c)
    {
        const auto u =
            llk::matmul(llk::cols_up_to<QSBW>(p, kb * sbw, sbw), llk::rows_up_to<QSBW>(llk::cols<VW>(v, c * VW), kb * sbw, sbw), llk::reserve_back<OutRing>());
        llk::pack<acc_rt>(u, llk::cols<VW>(u_slot, c * VW), kb > 0);
        llk::release(u);
    }
}

// Group g's end: U_g (+ alpha U_prev_g) into u_slot (U_0's P V already there), alpha L_prev_g added onto L_g,
// both pushed, S_g / P_g's slot popped, the group normalized on the last step.
template <class Vt, class Ci, class Ps, class Us, class Lg>
inline void finish_group(
    const Buffers& b,
    const Half& prev,
    const StepArgs& a,
    const std::uint32_t g,
    const std::uint32_t p_read_address,
    const Vt& v,
    const Ci& col_identity,
    const Ps& prev_sum,
    const Us& u_slot,
    const Lg& l_g)
{
    const auto alpha  = llk::wait_front<stat_g_spec>(*b.alpha); // also P_G-1's token (see above)
    const auto u_prev = llk::wait_front<out_g_spec>(*prev.out, !a.first);
    if (g > 0)
    {
        const auto p = front_at_address<s_spec>(p_read_address);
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
    llk::pop_front<s_spec>(*b.qk); // P_g
    if (!a.first)
    {
        const auto l = llk::mul<mul_col>(llk::rows<RG>(prev_sum, g * RG), alpha, llk::reserve_back<StatRing>());
        llk::pack<added>(l, l_g);
        llk::release(l);
    }
    llk::release(u_prev);
    llk::release(alpha);
    a.sum_dst->push_back(RG); // L_g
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
    // qk's slots: read addresses (unpack) and write addresses (pack) of S_g / P_g.
    std::uint32_t s_read[G];
    std::uint32_t s_write[G];
    a.sum_dst->reserve_back(Sq);
    const std::uint32_t l_write = llk::write_address(*a.sum_dst);

    // S_0, m_0
    {
        auto s_slot = llk::reserve_back<s_spec>(*b.qk);
        s_write[0]  = s_slot.address;
        for (std::uint32_t c = 0; c < NCB; ++c)
        {
            scores_block(kt, q, 0, c, s_slot);
        }
        stamp(s_slot, a);
        llk::release(s_slot);
    }
    s_read[0] = llk::read_address(*b.qk);
    row_max(b, cur, a, 0, scaler, prev_max);

    // P_g-1 || S_g, m_g
    for (std::uint32_t g = 1; g < G; ++g)
    {
        const auto s   = front_at_address<s_spec>(s_read[g - 1]);
        const auto m_g = front_at<stat_g_spec>(*cur.max, (g - 1) * RG);
        const auto l_g = back_at_address<stat_g_spec>(l_write + (g - 1) * l_g_bytes);
        auto s_slot    = llk::reserve_back<s_spec>(*b.qk);
        s_write[g]     = s_slot.address;
        for (std::uint32_t c = 0; c < NCB; ++c)
        {
            p_block(s, m_g, s_write[g - 1], l_g, c, a.active);
            scores_block(kt, q, g, c, s_slot);
        }
        stamp(s_slot, a);
        llk::release(s_slot);
        s_read[g] = s_read[0] + g * s_slot_bytes;
        row_max(b, cur, a, g, scaler, prev_max);
    }
    llk::release(kt); // pop K

    // P_G-1 || the split first P V
    const auto v = front_if<v_spec>(*b.v, true);
    auto u_0     = llk::reserve_back<out_g_spec>(*a.out_dst);
    {
        const auto s            = front_at_address<s_spec>(s_read[G - 1]);
        const auto m_g          = front_at<stat_g_spec>(*cur.max, (G - 1) * RG);
        const auto l_g          = back_at_address<stat_g_spec>(l_write + (G - 1) * l_g_bytes);
        const auto p_0          = front_at_address<s_spec>(s_read[0]);
        const std::uint32_t sbw = a.active == Sk ? QSBW : largest_factor_le(a.active, QSBW);
        const std::uint32_t nb  = a.active / sbw;
        const std::uint32_t n   = nb > NCB ? nb : NCB;
        for (std::uint32_t i = 0; i < n; ++i)
        {
            if (i < NCB)
            {
                p_block(s, m_g, s_write[G - 1], l_g, i, a.active);
            }
            if (i < nb)
            {
                pv_first_block(p_0, v, u_0, i, sbw);
            }
        }
    }

    // alpha, U, the corrections and L, group by group
    for (std::uint32_t g = 0; g < G; ++g)
    {
        alpha_of(b, cur, a, g, prev_max);
        const auto l_g = back_at_address<stat_g_spec>(l_write + g * l_g_bytes);
        if (g == 0)
        {
            finish_group(b, prev, a, g, s_read[g], v, col_identity, prev_sum, u_0, l_g);
        }
        else
        {
            finish_group(b, prev, a, g, s_read[g], v, col_identity, prev_sum, llk::reserve_back<out_g_spec>(*a.out_dst), l_g);
        }
    }
    llk::pop_front<v_spec>(*b.v);
}

} // namespace sdpa2
