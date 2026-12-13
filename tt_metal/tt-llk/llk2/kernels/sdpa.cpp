// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn's SDPA compute kernel (transformer/sdpa/device/kernels/compute/sdpa.cpp), with the 1.0
// kernel's compile-time args, runtime args and circular buffers. 1.0 picks its path by the Dest mode (the factory's
// use_streaming_compute = !fp32_dest_acc_en); so does this file:
//   LLK2_DEST_FP32 = 0   the streaming path (sdpa_standard_v2) as sdpa_pipeline.h's group pipeline (the factory adds
//                        llk2_cb_p and llk2_cb_m). Per Q chunk of this
//                        core: the K chunks in order, m / L / U ping-ponging between the A and B halves, the last one
//                        normalizing into cb_out; Q popped after its last K chunk.
//                        Supported (the factory keeps 1.0 otherwise): non-causal, no provided mask, no chunked
//                        prefill, no sliding window, no attention sink, no zigzag, no windowed narrowing, no K/V
//                        retention; a last K chunk narrower than Sk_chunk_t (valid_Skt) and its partial key tile
//                        (k_partial_col, the writer's mask tile) as 1.0's padded mask; Sq_chunk_t even;
//                        Sk_chunk_t <= 16; float formats as named args.
//   LLK2_DEST_FP32 = 1   the standard path (sdpa_standard -> sdpa_inner_loop<STANDARD>) with SDPA_EXACT_FP32_ROW_MAX:
//                        per Q chunk and K chunk, S = Q K^T (+ the writer's padded mask on the last K chunk), m = the
//                        SFPU row max of S (with m_prev), P = exp(scale (S - m)) in place with L's tile sums, U = P V,
//                        then alpha = exp(scale (m_prev - m)) on the first column, L += alpha L_prev and
//                        U += alpha U_prev in L1; after the last K chunk L's row sum (a matmul with the column
//                        identity), its reciprocal, U times it into cb_out. Every step in 1.0's op order, rounding and
//                        buffer hand-offs (in place: pop, reserve, push, as 1.0), so the result is 1.0's bit for bit.
//                        Supported: non-causal, no provided mask, no chunked prefill, no sliding window, no attention
//                        sink, no zigzag, no windowed narrowing, no K/V retention; the padded mask or none; the 1.0
//                        granularity defines within one fp32 Dest section (4 tiles).

#if LLK2_DEST_FP32

// The pack thread runs vec functions and packs only: keep its SFPU configured between calls of the same vec function
// (llk_lib/vec.h, opt-in LLK2_VEC_KEEP_CONFIGURED). LLK2_SDPA_NO_VEC_KEEP (experiment): configure on every call.
#if !defined(LLK2_SDPA_NO_VEC_KEEP) && !defined(LLK2_VEC_KEEP_CONFIGURED)
#define LLK2_VEC_KEEP_CONFIGURED 1
#endif
// Its packs share one base configuration (bf16 from a 16-bit Dest, tiled): keep the packer's configured state in parts
// (llk_lib/pack.h, opt-in LLK2_PACK_KEEP_BASE). LLK2_SDPA_NO_PACK_KEEP (experiment): configure in full on every pack.
#if !defined(LLK2_SDPA_NO_PACK_KEEP) && !defined(LLK2_PACK_KEEP_BASE)
#define LLK2_PACK_KEEP_BASE 1
#endif
// Its operands share one unpack base (bf16 32x32 tiles): keep the unpackers' configured state in parts, with no drain
// between ops (llk_lib/unpack.h, opt-in LLK2_UNPACK_KEEP_BASE). LLK2_SDPA_NO_UNPACK_KEEP (experiment): full configure.
#if !defined(LLK2_SDPA_NO_UNPACK_KEEP) && !defined(LLK2_UNPACK_KEEP_BASE)
#define LLK2_UNPACK_KEEP_BASE 1
#endif

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "compute_api/sync.h"
#include "compute_api/vec.h"
#include "compute_api/vec_binary.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace
{

constexpr std::uint32_t Skt          = get_compile_time_arg_val(0);
constexpr std::uint32_t DHt          = get_compile_time_arg_val(1);
constexpr std::uint32_t vDHt         = get_compile_time_arg_val(2);
constexpr std::uint32_t Sq           = get_compile_time_arg_val(3);
constexpr std::uint32_t Sk           = get_compile_time_arg_val(5);
constexpr std::uint32_t k_num_chunks = get_compile_time_arg_val(6);
// 1.0's matmul_blocks subblocks: QK (M = Sq, N = Sk, K = DHt) and P V (M = Sq, N = vDHt, K = Sk).
constexpr std::uint32_t qk_sbw        = get_compile_time_arg_val(8);
constexpr std::uint32_t qk_sbh        = get_compile_time_arg_val(9);
constexpr std::uint32_t out_sbw       = get_compile_time_arg_val(13);
constexpr std::uint32_t out_sbh       = get_compile_time_arg_val(14);
constexpr bool use_padded_mask        = get_compile_time_arg_val(19) == 1;
constexpr std::uint32_t scale_fp32    = get_compile_time_arg_val(21);
constexpr std::uint32_t cb_arg_offset = 30;

static_assert(get_compile_time_arg_val(24) == 0, "fp32 Dest: 1.0's standard (non-streaming) path");
static_assert(
    get_compile_time_arg_val(17) == 0 && get_compile_time_arg_val(18) == 0 && get_compile_time_arg_val(20) == 0,
    "not ported: causal, provided mask, chunked prefill");
static_assert(
    get_compile_time_arg_val(22) == 0 && get_compile_time_arg_val(23) == 0 && get_compile_time_arg_val(27) == 0 && get_compile_time_arg_val(28) == 0 &&
        get_compile_time_arg_val(29) == 0,
    "not ported: sliding window, attention sink, zigzag, windowed narrowing, K/V retention");
static_assert(get_compile_time_arg_val(7) == DHt && get_compile_time_arg_val(12) == Sk, "1.0's matmul_blocks: one K block");
static_assert((Skt + Sk - 1) / Sk == k_num_chunks, "non-causal: the K chunks of Skt");
#ifndef SDPA_EXACT_FP32_ROW_MAX
#error "the fp32-Dest SDPA path ports SDPA_EXACT_FP32_ROW_MAX (1.0's reduce_max_row_fp32)"
#endif

// 1.0's granularity defines (sdpa_program_factory), each a Dest section's tile count at most.
#ifdef SUB_EXP_GRANULARITY
constexpr std::uint32_t SEW = Sk < SUB_EXP_GRANULARITY ? Sk : SUB_EXP_GRANULARITY;
#else
constexpr std::uint32_t SEW = Sk;
#endif
#ifdef DHT_GRANULARITY
constexpr std::uint32_t DGW = vDHt < DHT_GRANULARITY ? vDHt : DHT_GRANULARITY;
#else
constexpr std::uint32_t DGW = 1;
#endif
#ifdef STATS_GRANULARITY
constexpr std::uint32_t SGH = STATS_GRANULARITY;
#else
constexpr std::uint32_t SGH = 1;
#endif
constexpr std::uint32_t dest_tiles = 4; // a 32-bit Dest section
static_assert(llk::kernel_settings.dest_fp32, "this path is 1.0's fp32-Dest one");
static_assert(Sk % SEW == 0 && vDHt % DGW == 0 && Sq % SGH == 0, "1.0's granularities divide their extents");
static_assert(
    SEW <= dest_tiles && DGW <= dest_tiles && SGH <= dest_tiles && qk_sbw * qk_sbh <= dest_tiles && out_sbw * out_sbh <= dest_tiles,
    "every Dest block fits one 32-bit Dest section");
static_assert(Sq % qk_sbh == 0 && Sk % qk_sbw == 0 && Sq % out_sbh == 0 && vDHt % out_sbw == 0, "whole matmul subblocks");
static_assert(Sk >= 2, "the row max folds at least two tiles");

constexpr llk::DataFormat in_f    = LLK2_FORMAT_ARG("llk2_in_format");    // Q, K, V
constexpr llk::DataFormat qk_f    = LLK2_FORMAT_ARG("llk2_qk_format");    // S / P (cb_qk_im)
constexpr llk::DataFormat mask_f  = LLK2_FORMAT_ARG("llk2_mask_format");  // the padded mask
constexpr llk::DataFormat max_f   = LLK2_FORMAT_ARG("llk2_max_format");   // m
constexpr llk::DataFormat sum_f   = LLK2_FORMAT_ARG("llk2_sum_format");   // L
constexpr llk::DataFormat alpha_f = LLK2_FORMAT_ARG("llk2_alpha_format"); // cb_exp_max_diff
constexpr llk::DataFormat im_f    = LLK2_FORMAT_ARG("llk2_im_format");    // U (cb_out_im_A / B)
constexpr llk::DataFormat ident_f = LLK2_FORMAT_ARG("llk2_ident_format"); // the column identity
constexpr llk::DataFormat out_f   = LLK2_FORMAT_ARG("llk2_out_format");
constexpr llk::DataFormat dest_f  = llk::kernel_dest_format;

// L1
constexpr const llk::Spec& q_spec     = llk::l1_spec<32 * Sq, 32 * DHt, in_f>;
constexpr const llk::Spec& kt_spec    = llk::l1_spec<32 * DHt, 32 * Sk, in_f>; // K^T's tile grid
constexpr const llk::Spec& v_spec     = llk::l1_spec<32 * Sk, 32 * vDHt, in_f>;
constexpr const llk::Spec& s_spec     = llk::l1_spec<32 * Sq, 32 * Sk, qk_f>;
constexpr const llk::Spec& s_blk_spec = llk::l1_spec<32, 32 * SEW, qk_f>;
constexpr const llk::Spec& mask_spec  = llk::l1_spec<32 * Sq, 32 * Sk, mask_f>;
constexpr const llk::Spec& max_spec   = llk::l1_spec<32 * Sq, 32, max_f>;
constexpr const llk::Spec& sum_spec   = llk::l1_spec<32 * Sq, 32, sum_f>;
constexpr const llk::Spec& sum_tile   = llk::l1_spec<32, 32, sum_f>;
constexpr const llk::Spec& sum_rows   = llk::l1_spec<32 * SGH, 32, sum_f>;
constexpr const llk::Spec& alpha_spec = llk::l1_spec<32 * Sq, 32, alpha_f>;
constexpr const llk::Spec& u_spec     = llk::l1_spec<32 * Sq, 32 * vDHt, im_f>;
constexpr const llk::Spec& out_spec   = llk::l1_spec<32 * Sq, 32 * vDHt, out_f>;
constexpr const llk::Spec& ident_spec = llk::l1_spec<32, 32, ident_f>;

// Dest
using QkRing   = llk::DestRing<llk::dst_spec<32 * qk_sbh, 32 * qk_sbw, dest_f>>;
using OutRing  = llk::DestRing<llk::dst_spec<32 * out_sbh, 32 * out_sbw, dest_f>>;
using BlkRing  = llk::DestRing<llk::dst_spec<32, 32 * SEW, dest_f>>;
using DgRing   = llk::DestRing<llk::dst_spec<32, 32 * DGW, dest_f>>;
using PairRing = llk::DestRing<llk::dst_spec<32, 64, dest_f>>;
using TileRing = llk::DestRing<llk::dst_spec<32, 32, dest_f>>;
using StatRing = llk::DestRing<llk::dst_spec<32 * SGH, 32, dest_f>>;

// Modifiers
constexpr llk::matmul_modifiers qk_mm {.transpose_in1 = true};
constexpr llk::sub_modifiers sub_col {.bcast = llk::Broadcast::Col};
constexpr llk::mul_modifiers mul_col {.bcast = llk::Broadcast::Col};
// A Float32 tile through SrcA as Tf32: 1.0's copy_tile in the Default unpack mode.
constexpr llk::copy_modifiers through_srca {.straight = false};
// 1.0's sub_exp_block_bcast_cols_inplace (EXP_APPROX_MODE 0, RC): mul_unary_tile(scale), then the accurate exp.
constexpr llk::vec_modifiers p_exp {};
// 1.0's exp_tile_first_column<false, scale_bf16> (sub_exp_block) and recip_tile_first_column (recip_block_inplace).
constexpr llk::vec_modifiers alpha_exp {.form = llk::VecForm::Polynomial, .region = llk::VecRegion::LeftFacesEvenColumns, .input_scale = scale_fp32};
constexpr llk::vec_modifiers recip_first_col {.region = llk::VecRegion::LeftFacesEvenColumns};
constexpr llk::reduce_modifiers row_max {.kind = llk::ReduceKind::Max};
constexpr llk::pack_modifiers plain {};
constexpr llk::pack_modifiers relu {.relu = llk::Relu::Zero};
// L's tile sums: every tile of a block into the row's one tile, the row's first tile overwriting (1.0's
// pack_tile<true> with L1 accumulation turned on after a row's first tile), ReLU as 1.0's packer is set there.
constexpr llk::pack_modifiers relu_summed {.relu = llk::Relu::Zero, .l1_acc = llk::Toggle::Runtime, .sum_tiles = true};
constexpr llk::pack_modifiers added {.l1_acc = llk::Toggle::On};

// One state half (1.0's alias_*): L, m and U.
struct Half
{
    DataflowBuffer* sum;
    DataflowBuffer* max;
    DataflowBuffer* out;
};

// cb_qk_im += mask, in place (1.0's add_block_inplace on the last K chunk), a block at a time: the block popped,
// the sum pushed behind the rest.
inline void add_mask(DataflowBuffer& qk, DataflowBuffer& mask_in)
{
    const auto mask = llk::peek_front<mask_spec>(mask_in);
    for (std::uint32_t i = 0; i < Sq; ++i)
    {
        for (std::uint32_t u = 0; u < Sk / SEW; ++u)
        {
            const auto s = llk::wait_front<s_blk_spec>(qk);
            const auto y = llk::add(s, llk::cols<SEW>(llk::rows<1>(mask, i), u * SEW), llk::reserve_back<BlkRing>());
            llk::release(s);
            auto slot = llk::reserve_back<s_blk_spec>(qk);
            llk::pack<plain>(y, slot);
            llk::release(y);
            llk::release(slot);
        }
    }
    llk::pop_front<mask_spec>(mask_in);
}

// m = rowmax(S) [max m_prev] per Q tile row (1.0's reduce_max_row_fp32): S's tiles folded by the SFPU max through
// SrcA (Tf32), reduced along the row into column 0, then the max with m_prev.
inline void row_max_fp32(DataflowBuffer& qk, const Half& prev, const Half& cur, const bool first)
{
    const auto s = llk::peek_front<s_spec>(qk);
    auto m_slot  = llk::reserve_back<max_spec>(*cur.max);
    for (std::uint32_t i = 0; i < Sq; ++i)
    {
        const auto acc  = llk::reserve_back<PairRing>();
        const auto slot = llk::tile(acc, 1);
        auto m = llk::vec_max(llk::copy<through_srca>(llk::tile(s, i * Sk), llk::tile(acc, 0)), llk::copy<through_srca>(llk::tile(s, i * Sk + 1), slot));
        for (std::uint32_t j = 2; j < Sk; ++j)
        {
            llk::complete<llk::Thread::Math>(llk::as_owned<llk::Thread::Math, llk::Exu::Sfpu>(slot));
            m = llk::vec_max(m, llk::copy<through_srca>(llk::tile(s, i * Sk + j), slot));
        }
        const auto r = llk::vec_reduce<row_max>(m);
        if (first)
        {
            llk::pack<plain>(r, llk::tile(m_slot, i));
        }
        else
        {
            const auto pm = llk::peek_front<max_spec>(*prev.max);
            llk::complete<llk::Thread::Math>(llk::as_owned<llk::Thread::Math, llk::Exu::Sfpu>(slot));
            const auto y = llk::vec_max(r, llk::copy<through_srca>(llk::tile(pm, i), slot));
            llk::pack<plain>(y, llk::tile(m_slot, i));
        }
        llk::release(acc);
    }
    llk::release(m_slot);
}

// P = exp(scale (S - m)) in place, ReLU, and L's tile sums (1.0's sub_exp_block_bcast_cols_inplace<.., true>).
inline void sub_exp(DataflowBuffer& qk, const Half& cur)
{
    const auto m = llk::peek_front<max_spec>(*cur.max);
    auto l_slot  = llk::reserve_back<sum_spec>(*cur.sum);
    for (std::uint32_t i = 0; i < Sq; ++i)
    {
        for (std::uint32_t u = 0; u < Sk / SEW; ++u)
        {
            const auto s = llk::wait_front<s_blk_spec>(qk);
            const auto d = llk::sub<sub_col>(s, llk::tile(m, i), llk::reserve_back<BlkRing>());
            const auto e = llk::vec_exp<p_exp>(llk::vec_mul_scalar(d, scale_fp32));
            llk::release(s);
            auto p_slot = llk::reserve_back<s_blk_spec>(qk);
            llk::pack<relu>(e, p_slot);
            llk::release(p_slot);
            llk::pack<relu_summed>(e, llk::tile(l_slot, i), u > 0);
            llk::release(e);
        }
    }
    llk::release(l_slot);
}

// in L1, rows at a time: y = op(front) popped, pushed behind (1.0's in-place updates of a statistics buffer).
template <const auto& S, class Buf, class F>
inline void in_place(Buf& buf, F&& op)
{
    const auto x = llk::wait_front<S>(buf);
    const auto y = op(x);
    llk::release(x);
    auto slot = llk::reserve_back<S>(buf);
    llk::pack<plain>(y, slot);
    llk::release(y);
    llk::release(slot);
}

// One K chunk of a Q chunk (1.0's sdpa_inner_loop<STANDARD> body).
inline void k_step(
    DataflowBuffer& q_in,
    DataflowBuffer& k_in,
    DataflowBuffer& v_in,
    DataflowBuffer& qk,
    DataflowBuffer& mask_in,
    DataflowBuffer& alpha_buf,
    const Half& prev,
    const Half& cur,
    const bool first,
    const bool last)
{
    // S = Q K^T (matmul_blocks, transpose)
    {
        const auto q  = llk::peek_front<q_spec>(q_in);
        const auto kt = llk::wait_front<kt_spec>(k_in);
        auto s_slot   = llk::reserve_back<s_spec>(qk);
        for (std::uint32_t r = 0; r < Sq / qk_sbh; ++r)
        {
            for (std::uint32_t c = 0; c < Sk / qk_sbw; ++c)
            {
                const auto y = llk::matmul<qk_mm>(llk::rows<qk_sbh>(q, r * qk_sbh), llk::cols<qk_sbw>(kt, c * qk_sbw), llk::reserve_back<QkRing>());
                llk::pack<plain>(y, llk::cols<qk_sbw>(llk::rows<qk_sbh>(s_slot, r * qk_sbh), c * qk_sbw));
                llk::release(y);
            }
        }
        llk::release(s_slot);
        llk::release(kt);
    }
    if constexpr (use_padded_mask)
    {
        if (last)
        {
            add_mask(qk, mask_in);
        }
    }
    row_max_fp32(qk, prev, cur, first);
    sub_exp(qk, cur);

    // U = P V (matmul_blocks), held reserved for alpha U_prev's L1 accumulation
    auto u_slot = llk::reserve_back<u_spec>(*cur.out);
    {
        const auto p = llk::wait_front<s_spec>(qk);
        const auto v = llk::wait_front<v_spec>(v_in);
        for (std::uint32_t r = 0; r < Sq / out_sbh; ++r)
        {
            for (std::uint32_t c = 0; c < vDHt / out_sbw; ++c)
            {
                const auto y = llk::matmul(llk::rows<out_sbh>(p, r * out_sbh), llk::cols<out_sbw>(v, c * out_sbw), llk::reserve_back<OutRing>());
                llk::pack<plain>(y, llk::cols<out_sbw>(llk::rows<out_sbh>(u_slot, r * out_sbh), c * out_sbw));
                llk::release(y);
            }
        }
        llk::release(v);
        llk::release(p);
    }

    if (!first)
    {
        // alpha = exp(scale (m_prev - m)) on the first column (sub_exp_block); m_prev popped
        {
            const auto pm = llk::wait_front<max_spec>(*prev.max);
            const auto cm = llk::peek_front<max_spec>(*cur.max);
            auto a_slot   = llk::reserve_back<alpha_spec>(alpha_buf);
            for (std::uint32_t i = 0; i < Sq; ++i)
            {
                const auto x = llk::vec_exp<alpha_exp>(llk::sub(llk::tile(pm, i), llk::tile(cm, i), llk::reserve_back<TileRing>()));
                llk::pack<plain>(x, llk::tile(a_slot, i));
                llk::release(x);
            }
            llk::release(a_slot);
            llk::release(pm);
        }
        const auto alpha = llk::peek_front<alpha_spec>(alpha_buf);
        // L_prev *= alpha (mul_tiles_bcast_cols_inplace), tile by tile in place
        for (std::uint32_t i = 0; i < Sq; ++i)
        {
            in_place<sum_tile>(*prev.sum, [&](const auto& l) { return llk::mul<mul_col>(l, llk::tile(alpha, i), llk::reserve_back<TileRing>()); });
        }
        // L += L_prev (add_block_inplace); L_prev popped
        {
            const auto lp = llk::peek_front<sum_spec>(*prev.sum);
            for (std::uint32_t i = 0; i < Sq; ++i)
            {
                in_place<sum_tile>(*cur.sum, [&](const auto& l) { return llk::add(l, llk::tile(lp, i), llk::reserve_back<TileRing>()); });
            }
            llk::pop_front<sum_spec>(*prev.sum);
        }
        // U += alpha U_prev in L1 (mul_block_bcast_cols<.., false, true>); U_prev and alpha popped
        {
            const auto up = llk::wait_front<u_spec>(*prev.out);
            for (std::uint32_t i = 0; i < Sq; ++i)
            {
                for (std::uint32_t c = 0; c < vDHt / DGW; ++c)
                {
                    const auto y = llk::mul<mul_col>(llk::cols<DGW>(llk::rows<1>(up, i), c * DGW), llk::tile(alpha, i), llk::reserve_back<DgRing>());
                    llk::pack<added>(y, llk::cols<DGW>(llk::rows<1>(u_slot, i), c * DGW));
                    llk::release(y);
                }
            }
            llk::release(up);
            llk::pop_front<alpha_spec>(alpha_buf);
        }
    }
    llk::release(u_slot);
}

// out = U / rowsum(L) (matmul_reduce, recip_block_inplace, mul_block_bcast_cols<.., false, false>); L, U, m popped.
template <class Ci>
inline void normalize(const Half& h, DataflowBuffer& out, const Ci& col_identity)
{
    for (std::uint32_t r = 0; r < Sq / SGH; ++r)
    {
        in_place<sum_rows>(*h.sum, [&](const auto& l) { return llk::matmul(l, col_identity, llk::reserve_back<StatRing>()); });
    }
    for (std::uint32_t i = 0; i < Sq; ++i)
    {
        in_place<sum_tile>(*h.sum, [&](const auto& l) { return llk::vec_recip<recip_first_col>(llk::copy<through_srca>(l, llk::reserve_back<TileRing>())); });
    }
    const auto inv = llk::wait_front<sum_spec>(*h.sum);
    const auto u   = llk::wait_front<u_spec>(*h.out);
    auto o         = llk::reserve_back<out_spec>(out);
    for (std::uint32_t i = 0; i < Sq; ++i)
    {
        for (std::uint32_t c = 0; c < vDHt / DGW; ++c)
        {
            const auto y = llk::mul<mul_col>(llk::cols<DGW>(llk::rows<1>(u, i), c * DGW), llk::tile(inv, i), llk::reserve_back<DgRing>());
            llk::pack<plain>(y, llk::cols<DGW>(llk::rows<1>(o, i), c * DGW));
            llk::release(y);
        }
    }
    llk::release(o);
    llk::release(u);
    llk::release(inv);
    llk::pop_front<max_spec>(*h.max);
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer q_in(get_compile_time_arg_val(cb_arg_offset + 0));
    DataflowBuffer k_in(get_compile_time_arg_val(cb_arg_offset + 1));
    DataflowBuffer v_in(get_compile_time_arg_val(cb_arg_offset + 2));
    DataflowBuffer mask_in(get_compile_time_arg_val(cb_arg_offset + (use_padded_mask ? 3 : 0)));
    DataflowBuffer col_identity_in(get_compile_time_arg_val(cb_arg_offset + 6));
    DataflowBuffer out(get_compile_time_arg_val(cb_arg_offset + 9));
    DataflowBuffer qk(get_compile_time_arg_val(cb_arg_offset + 10));
    DataflowBuffer out_im_A(get_compile_time_arg_val(cb_arg_offset + 11));
    DataflowBuffer out_im_B(get_compile_time_arg_val(cb_arg_offset + 12));
    DataflowBuffer max_A(get_compile_time_arg_val(cb_arg_offset + 13));
    DataflowBuffer max_B(get_compile_time_arg_val(cb_arg_offset + 14));
    DataflowBuffer sum_A(get_compile_time_arg_val(cb_arg_offset + 15));
    DataflowBuffer sum_B(get_compile_time_arg_val(cb_arg_offset + 16));
    DataflowBuffer exp_max_diff(get_compile_time_arg_val(cb_arg_offset + 17));

    const std::uint32_t q_count = get_arg_val<std::uint32_t>(5);
    const auto col_identity     = llk::peek_front<ident_spec>(col_identity_in);

    for (std::uint32_t q = 0; q < q_count; ++q)
    {
        Half prev {&sum_A, &max_A, &out_im_A};
        Half cur {&sum_B, &max_B, &out_im_B};
        for (std::uint32_t k_chunk = 0; k_chunk < k_num_chunks; ++k_chunk)
        {
            k_step(q_in, k_in, v_in, qk, mask_in, exp_max_diff, prev, cur, k_chunk == 0, k_chunk == k_num_chunks - 1);
            const Half t = prev;
            prev         = cur;
            cur          = t;
        }
        normalize(prev, out, col_identity);
        llk::pop_front<q_spec>(q_in);
    }
}

#else // LLK2_DEST_FP32

#include <cstdint>

#include "api/compute/common.h"
#include "api/dataflow/dataflow_buffer.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

namespace sdpa_cfg
{
constexpr std::uint32_t Sq            = get_compile_time_arg_val(3);
constexpr std::uint32_t Sk            = get_compile_time_arg_val(5);
constexpr std::uint32_t DHt           = get_compile_time_arg_val(1);
constexpr std::uint32_t vDHt          = get_compile_time_arg_val(2);
constexpr std::uint32_t scale_fp32    = get_compile_time_arg_val(21);
constexpr std::uint32_t qk_subblock_w = get_compile_time_arg_val(8);
// 1.0's P V row group: ttnn::transformer::sdpa::streaming_qktv_h(out_subblock_h, out_subblock_w, 8, Sq).
constexpr std::uint32_t pv_rows = (get_compile_time_arg_val(14) == 1 && 2 * get_compile_time_arg_val(13) <= 8 && Sq >= 2) ? 2u : get_compile_time_arg_val(14);
constexpr llk::DataFormat in_format  = LLK2_FORMAT_ARG("llk2_in_format");
constexpr llk::DataFormat im_format  = LLK2_FORMAT_ARG("llk2_im_format");
constexpr llk::DataFormat out_format = LLK2_FORMAT_ARG("llk2_out_format");
} // namespace sdpa_cfg

#include "tt_metal/tt-llk/llk2/kernels/sdpa_pipeline.h"

namespace
{

using sdpa_cfg::Sk;
constexpr std::uint32_t k_num_chunks  = get_compile_time_arg_val(6);
constexpr bool use_padded_mask        = get_compile_time_arg_val(19) == 1;
constexpr std::uint32_t valid_Skt     = get_compile_time_arg_val(25);
constexpr std::uint32_t k_partial_col = get_compile_time_arg_val(26);
constexpr std::uint32_t cb_arg_offset = 30;

static_assert(get_compile_time_arg_val(24) == 1, "the 2.0 SDPA kernel ports the streaming path");
static_assert(
    get_compile_time_arg_val(17) == 0 && get_compile_time_arg_val(18) == 0 && get_compile_time_arg_val(20) == 0,
    "not ported: causal, provided mask, chunked prefill");
static_assert(
    get_compile_time_arg_val(22) == 0 && get_compile_time_arg_val(23) == 0 && get_compile_time_arg_val(27) == 0 && get_compile_time_arg_val(28) == 0 &&
        get_compile_time_arg_val(29) == 0,
    "not ported: sliding window, attention sink, zigzag, windowed narrowing, K/V retention");

// The last K chunk: its live tiles, and the partial key tile's mask (1.0's padded-mask path, sdpa_standard_v2).
constexpr std::uint32_t padded_k_tiles = (Sk - (valid_Skt % Sk)) % Sk;
constexpr std::uint32_t last_chunk_Sk  = Sk - padded_k_tiles;
constexpr bool partial_mask            = use_padded_mask && k_partial_col > 0;
constexpr std::uint32_t last_active    = []
{
    if constexpr (partial_mask)
    {
        constexpr std::uint32_t first = valid_Skt > Sk ? ((valid_Skt - 1) / Sk) * Sk : 0;
        return valid_Skt - first;
    }
    return last_chunk_Sk;
}();
constexpr std::uint32_t partial_mask_tile_idx = 1; // [neginf][partial] (no causal or sliding tiles)
constexpr const llk::Spec& unit_spec          = llk::l1_spec<32, 32, sdpa_cfg::im_format>;

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();
    DataflowBuffer q_in(get_compile_time_arg_val(cb_arg_offset + 0));
    DataflowBuffer k_in(get_compile_time_arg_val(cb_arg_offset + 1));
    DataflowBuffer v_in(get_compile_time_arg_val(cb_arg_offset + 2));
    DataflowBuffer identity_scale_in(get_compile_time_arg_val(cb_arg_offset + 5));
    DataflowBuffer col_identity_in(get_compile_time_arg_val(cb_arg_offset + 6));
    DataflowBuffer recip_scratch(get_compile_time_arg_val(cb_arg_offset + 8));
    DataflowBuffer out(get_compile_time_arg_val(cb_arg_offset + 9));
    DataflowBuffer qk_im(get_compile_time_arg_val(cb_arg_offset + 10));
    DataflowBuffer out_im_A(get_compile_time_arg_val(cb_arg_offset + 11));
    DataflowBuffer out_im_B(get_compile_time_arg_val(cb_arg_offset + 12));
    DataflowBuffer max_A(get_compile_time_arg_val(cb_arg_offset + 13));
    DataflowBuffer max_B(get_compile_time_arg_val(cb_arg_offset + 14));
    DataflowBuffer sum_A(get_compile_time_arg_val(cb_arg_offset + 15));
    DataflowBuffer sum_B(get_compile_time_arg_val(cb_arg_offset + 16));
    DataflowBuffer exp_max_diff(get_compile_time_arg_val(cb_arg_offset + 17));

    const std::uint32_t q_count = get_arg_val<std::uint32_t>(5);

    const auto scaler               = llk::peek_front<unit_spec>(identity_scale_in);
    const auto col_identity         = llk::peek_front<unit_spec>(col_identity_in);
    std::uint32_t partial_mask_addr = 0;
    if constexpr (partial_mask)
    {
        DataflowBuffer mask_in(get_compile_time_arg_val(cb_arg_offset + 3));
        mask_in.wait_front(2);
        partial_mask_addr = llk::read_address(mask_in) + partial_mask_tile_idx * llk::tile_bytes(unit_spec);
    }

    DataflowBuffer p_buf(get_named_compile_time_arg_val("llk2_cb_p"));
    DataflowBuffer m_buf(get_named_compile_time_arg_val("llk2_cb_m"));
#if defined(LLK2_SDPA_L_MATMUL)
    DataflowBuffer ones_buf(get_named_compile_time_arg_val("llk2_cb_ones"));
#else
    DataflowBuffer& ones_buf = m_buf; // unused
#endif
    sdpa3::Buffers bufs {&q_in, &k_in, &v_in, &qk_im, &p_buf, &m_buf, &exp_max_diff, &recip_scratch, &out, nullptr, partial_mask_addr};
    if constexpr (sdpa3::l_on_fpu)
    {
        bufs.ones = &ones_buf;
        sdpa3::fill_ones(bufs, col_identity);
    }
    DataflowBuffer inv_buf(get_named_compile_time_arg_val("llk2_cb_inv"));
    bufs.inv                     = &inv_buf;
    const sdpa3::State halves[2] = {{&sum_A, &max_A, &out_im_A}, {&sum_B, &max_B, &out_im_B}};
    auto chunk_at                = [&](const std::uint32_t jj)
    {
        const std::uint32_t j = jj % k_num_chunks; // jj counts on across the Q chunks (one pipeline)
        const bool last       = j + 1 == k_num_chunks;
        sdpa3::Chunk c {};
        c.active    = last ? last_active : Sk;
        c.first     = j == 0;
        c.stamp     = partial_mask && last;
        c.normalize = last;
        c.keep_m    = !last;
        c.signal    = false;
        c.rd        = halves[jj % 2];
        c.wr        = halves[(jj + 1) % 2];
        return c;
    };
#if !defined(LLK2_SDPA_NO_XQ)
    // One pipeline across the core's Q chunks: the last pass of a Q chunk computes the next one's first scores
    // (LLK2_SDPA_NO_XQ, experiment: one call per Q chunk).
    sdpa3::q_chunk(bufs, k_num_chunks, chunk_at, scaler, col_identity, q_count, true);
#else
    for (std::uint32_t q = 0; q < q_count; ++q)
    {
        sdpa3::q_chunk(bufs, k_num_chunks, chunk_at, scaler, col_identity);
        llk::pop_front<sdpa3::q_spec>(q_in);
    }
#endif
}

#endif // LLK2_DEST_FP32
