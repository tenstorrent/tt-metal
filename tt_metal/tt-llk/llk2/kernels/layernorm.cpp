// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm.cpp, selected by
// LayerNormDeviceOperation's factory (layernorm_op_multi_core.cpp) behind the LLK 2.0 switch. Same DFBs (in, out,
// scaler, eps, ex2, xmm2, ex2pe, fusion, gamma, and in_rm / out_rm with TILIZE_IN / UNTILIZE_OUT), named compile-time
// args (Wt, block_size, do_gamma, do_beta, fp32_dest_acc_en, W, tile_width, float32_reduction), runtime arg NCHt and
// defines as the 1.0 kernel; the factory adds LLK2_DEST_FP32, LLK2_MATH_FIDELITY and LLK2_MATH_APPROX. Formats come
// from the DFB binding tokens.
//
// Ported: the traced forms, RMSNorm with gamma, no beta, no fused pre-add, an optional fused SFPU activation (silu)
// applied after gamma, an optional row-major input / output (tilize in, untilize out), W a whole number of tiles.
// The factory keeps 1.0 for every other form (LayerNorm, beta, pre-add, other activations), which then prints
// LLK2_SWITCH_MISS.
//
// Per row of Wt tiles (blocks of block_size; the last block may be partial, and every intermediate buffer is still
// reserved, pushed and popped in whole blocks, as 1.0):
//   [TILIZE_IN] in_rm -> in, block by block (1.0 tilize_block, the exact plan)
//   xmm2 = x * x                                   (FPU mul, per block; in stays resident: RMSNorm's xmm is in)
//   ex2  = sum_row(xmm2) * (1 / W)                 (reduce<Sum> by the scaler into one Dest tile, then SFPU * 1/W)
//   ex2pe = rsqrt(ex2 + eps)                       (FPU add of the eps tile, SFPU rsqrt)
//   per block: fusion = x * ex2pe (column bcast); out = act(fusion * gamma (row bcast))
//   pop in (the whole padded row) and ex2pe
//   [UNTILIZE_OUT] out -> out_rm, block by block (1.0 pack_untilize_block, the plain plan)

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/tilize.h"
#include "compute_api/untilize.h"
#include "compute_api/vec.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if !defined(RMSNORM) || defined(FUSE_PRE_ADD) || defined(FUSE_BETA) || !defined(FUSE_GAMMA)
#error "layernorm 2.0: only RMSNorm with gamma, no beta, no pre-add is ported (the factory keeps 1.0 for the rest)"
#endif
#if defined(TILIZE_IN) != defined(UNTILIZE_OUT)
#error "layernorm 2.0: TILIZE_IN and UNTILIZE_OUT come together (row-major input and output)"
#endif
#ifndef LLK2_MATH_APPROX
#define LLK2_MATH_APPROX 0
#endif

namespace
{

constexpr std::uint32_t Wt         = get_arg(args::Wt);
constexpr std::uint32_t block_size = get_arg(args::block_size);
constexpr std::uint32_t do_gamma   = get_arg(args::do_gamma);
constexpr std::uint32_t do_beta    = get_arg(args::do_beta);
constexpr std::uint32_t W          = get_arg(args::W);
constexpr std::uint32_t tile_width = get_arg(args::tile_width);
static_assert(do_gamma == 1 && do_beta == 0, "layernorm 2.0: gamma, no beta");
static_assert(tile_width == 32 && W == 32 * Wt, "layernorm 2.0: W a whole number of 32-wide tiles (one scaler tile)");
static_assert(get_arg(args::fp32_dest_acc_en) == LLK2_DEST_FP32, "fp32_dest_acc_en and LLK2_DEST_FP32 agree");

#ifdef SFPU_OP_INIT_ACTIVATION
constexpr bool fused_activation = true;
#else
constexpr bool fused_activation = false;
#endif

constexpr std::uint32_t num_full_blocks = Wt / block_size;
constexpr std::uint32_t tail            = Wt % block_size;
constexpr std::uint32_t num_blocks      = num_full_blocks + (tail != 0 ? 1 : 0);
constexpr std::uint32_t padded_tiles    = num_blocks * block_size; // 1.0's total_with_remainder

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr llk::DataFormat in_format     = format_of(dfb::in);
constexpr llk::DataFormat out_format    = format_of(dfb::out);
constexpr llk::DataFormat scaler_format = format_of(dfb::scaler);
constexpr llk::DataFormat eps_format    = format_of(dfb::eps);
constexpr llk::DataFormat ex2_format    = format_of(dfb::ex2);
constexpr llk::DataFormat xmm2_format   = format_of(dfb::xmm2);
constexpr llk::DataFormat ex2pe_format  = format_of(dfb::ex2pe);
constexpr llk::DataFormat fusion_format = format_of(dfb::fusion);
constexpr llk::DataFormat gamma_format  = format_of(dfb::gamma);

constexpr std::uint32_t BW = 32 * block_size;

constexpr const llk::Spec& in_row       = llk::l1_spec<32, 32 * padded_tiles, in_format>; // the whole (padded) row
constexpr const llk::Spec& gamma_row    = llk::l1_spec<32, 32 * padded_tiles, gamma_format>;
constexpr const llk::Spec& xmm2_block   = llk::l1_spec<32, BW, xmm2_format>;
constexpr const llk::Spec& fusion_block = llk::l1_spec<32, BW, fusion_format>;
constexpr const llk::Spec& out_block    = llk::l1_spec<32, BW, out_format>;
constexpr const llk::Spec& scaler_tile  = llk::l1_spec<32, 32, scaler_format>;
constexpr const llk::Spec& eps_tile     = llk::l1_spec<32, 32, eps_format>;
constexpr const llk::Spec& ex2_tile     = llk::l1_spec<32, 32, ex2_format>;
constexpr const llk::Spec& ex2pe_tile   = llk::l1_spec<32, 32, ex2pe_format>;

constexpr llk::DataFormat dest_format = llk::kernel_dest_format;
constexpr const llk::Spec& acc_tile   = llk::dst_spec<32, 32, dest_format>;
using TileRing                        = llk::DestRing<acc_tile>;
template <std::uint32_t N>
using BlockRing = llk::DestRing<llk::dst_spec<32, 32 * N, dest_format>>;

#ifdef TILIZE_IN
constexpr const llk::Spec& in_block_tiles = llk::l1_spec<32, BW, in_format>;
constexpr const llk::Spec& in_rm_block    = llk::l1_rows_spec<32, BW, format_of(dfb::in_rm)>;
constexpr llk::tilize_modifiers tilize_exact {.exact = true};
constexpr llk::DataFormat tilize_format = llk::tilize_dest_format(in_rm_block, tilize_exact, llk::kernel_settings);
using TilizeRing                        = llk::DestRing<llk::dst_spec<32, BW, tilize_format>>;
#endif
#ifdef UNTILIZE_OUT
constexpr const llk::Spec& out_rm_block = llk::l1_rows_spec<32, BW, format_of(dfb::out_rm)>;
constexpr llk::untilize_modifiers untilize_plain {.fast = false, .straight = false};
#endif

constexpr llk::eltwise_binary_modifiers plain     = llk::eltwise_binary_modifiers {llk::Broadcast::None, false};
constexpr llk::eltwise_binary_modifiers bcast_col = llk::eltwise_binary_modifiers {llk::Broadcast::Col, false};
constexpr llk::eltwise_binary_modifiers bcast_row = llk::eltwise_binary_modifiers {llk::Broadcast::Row, false};
constexpr llk::reduce_modifiers row_sum           = llk::reduce_modifiers {llk::ReduceKind::Sum};
constexpr llk::vec_modifiers rsqrt_mods {.form = LLK2_MATH_APPROX ? llk::VecForm::Fast : llk::VecForm::Exact};

constexpr std::uint32_t recip_w_bits = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(W));

// The front S of buf as a tensor, without waiting (the caller waited at least as many pages).
template <const auto& S, class Buf>
inline llk::Tensor<llk::spec_object<llk::with_owner(S, llk::Thread::Unpack, llk::Exu::Unpacker)>> front_view(Buf& buf)
{
    return llk::Tensor<llk::spec_object<llk::with_owner(S, llk::Thread::Unpack, llk::Exu::Unpacker)>>(llk::read_address(buf));
}

// The blocks of a row: a run-time loop over the whole ones, then the tail (a compile-time width). F has a
// `template <std::uint32_t N> void operator()(std::uint32_t start)` (C++17: no template lambdas).
template <class F>
inline void for_each_block(const F& f)
{
    for (std::uint32_t b = 0; b < num_full_blocks; ++b)
    {
        f.template operator()<block_size>(b * block_size);
    }
    if constexpr (tail != 0)
    {
        f.template operator()<tail>(num_full_blocks * block_size);
    }
}

// xmm2 = x * x for one block (x read in place from the resident row).
struct SquareBlock
{
    DataflowBuffer& in;
    DataflowBuffer& xmm2;

    template <std::uint32_t N>
    void operator()(const std::uint32_t start) const
    {
        in.wait_front(start + block_size);
        const auto x = llk::cols<N>(front_view<in_row>(in), start);
        auto o       = llk::reserve_back<xmm2_block>(xmm2);
        auto y       = llk::mul<plain>(x, x, llk::reserve_back<BlockRing<N>>());
        llk::pack(y, llk::cols<N>(o, 0));
        llk::release(o);
        llk::release(y);
    }
};

// The row sum of one xmm2 block added into acc.
template <class Scaler, class Acc>
struct SumBlock
{
    DataflowBuffer& xmm2;
    const Scaler& scaler;
    const Acc& acc;

    template <std::uint32_t N>
    void operator()(const std::uint32_t) const
    {
        auto x2 = llk::wait_front<xmm2_block>(xmm2);
        llk::reduce<row_sum>(llk::cols<N>(x2, 0), scaler, acc);
        llk::release(x2);
    }
};

// One block of the normalization: x * inv -> fusion, then fusion * gamma (+ activation) -> out.
template <class Inv>
struct NormBlock
{
    DataflowBuffer& in;
    DataflowBuffer& fusion;
    DataflowBuffer& gamma;
    DataflowBuffer& out;
    const Inv& inv;

    template <std::uint32_t N>
    void operator()(const std::uint32_t start) const
    {
        {
            const auto x = llk::cols<N>(front_view<in_row>(in), start);
            auto o       = llk::reserve_back<fusion_block>(fusion);
            auto y       = llk::mul<bcast_col>(x, inv, llk::reserve_back<BlockRing<N>>());
            llk::pack(y, llk::cols<N>(o, 0));
            llk::release(o);
            llk::release(y);
        }
        {
            auto f = llk::wait_front<fusion_block>(fusion);
            gamma.wait_front(start + block_size);
            const auto g = llk::cols<N>(front_view<gamma_row>(gamma), start);
            auto y       = llk::mul<bcast_row>(llk::cols<N>(f, 0), g, llk::reserve_back<BlockRing<N>>());
            auto o       = llk::reserve_back<out_block>(out);
            if constexpr (fused_activation)
            {
                llk::pack(llk::vec_silu(y), llk::cols<N>(o, 0));
            }
            else
            {
                llk::pack(y, llk::cols<N>(o, 0));
            }
            llk::release(o);
            llk::release(y);
            llk::release(f);
        }
    }
};

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t NCHt = get_arg(args::NCHt);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    DataflowBuffer scaler_buf(dfb::scaler);
    DataflowBuffer eps_buf(dfb::eps);
    DataflowBuffer ex2(dfb::ex2);
    DataflowBuffer xmm2(dfb::xmm2);
    DataflowBuffer ex2pe(dfb::ex2pe);
    DataflowBuffer fusion(dfb::fusion);
    DataflowBuffer gamma(dfb::gamma);
#ifdef TILIZE_IN
    DataflowBuffer in_rm(dfb::in_rm);
#endif
#ifdef UNTILIZE_OUT
    DataflowBuffer out_rm(dfb::out_rm);
#endif

    const auto eps = llk::peek_front<eps_tile>(eps_buf); // from the reader, held for the whole kernel

    for (std::uint32_t ncht = 0; ncht < NCHt; ++ncht)
    {
#ifdef TILIZE_IN
        // Row-major staging -> tiles in `in`, a whole block at a time (the last block's padding too, as 1.0).
        for (std::uint32_t b = 0; b < num_blocks; ++b)
        {
            auto rm = llk::wait_front<in_rm_block>(in_rm);
            auto o  = llk::reserve_back<in_block_tiles>(in);
            auto t  = llk::tilize<tilize_exact>(rm, llk::reserve_back<TilizeRing>());
            llk::pack(t, o);
            llk::release(o);
            llk::release(t);
            llk::release(rm);
        }
#endif

        // xmm2 = x * x, block by block; `in` stays resident for the normalization pass.
        for_each_block(SquareBlock {in, xmm2});

        // ex2 = mean of the squares: the row sum into one Dest tile, then * 1/W on the SFPU.
        {
            const auto scaler = llk::peek_front<scaler_tile>(scaler_buf);
            auto acc          = llk::reserve_back<TileRing>();
            for_each_block(SumBlock<decltype(scaler), decltype(acc)> {xmm2, scaler, acc});
            auto m = llk::vec_mul_scalar(acc, recip_w_bits);
            auto o = llk::reserve_back<ex2_tile>(ex2);
            llk::pack(m, o);
            llk::release(o);
            llk::release(acc);
        }

        // ex2pe = 1 / sqrt(ex2 + eps).
        {
            auto e = llk::wait_front<ex2_tile>(ex2);
#ifdef LLK2_TEST_DROP_EPS
            // Test-only negative control (compare cases negk_*): eps not added. Never defined in a real build.
            auto s = llk::copy(e, llk::reserve_back<TileRing>());
#else
            auto s = llk::add<plain>(e, eps, llk::reserve_back<TileRing>());
#endif
            llk::release(e);
            auto r = llk::vec_rsqrt<rsqrt_mods>(s);
            auto o = llk::reserve_back<ex2pe_tile>(ex2pe);
            llk::pack(r, o);
            llk::release(o);
            llk::release(s);
        }

        // Per block: x * ex2pe -> fusion; fusion * gamma (+ activation) -> out.
        {
            const auto inv = llk::peek_front<ex2pe_tile>(ex2pe);
            for_each_block(NormBlock<decltype(inv)> {in, fusion, gamma, out, inv});
            llk::pop_front<ex2pe_tile>(ex2pe);
            llk::pop_front<in_row>(in);
        }

#ifdef UNTILIZE_OUT
        // out -> row-major out_rm, a whole block at a time.
        for (std::uint32_t b = 0; b < num_blocks; ++b)
        {
            auto t = llk::wait_front<out_block>(out);
            auto o = llk::reserve_back<out_rm_block>(out_rm);
            llk::untilize<untilize_plain>(t, o);
            llk::release(o);
            llk::release(t);
        }
#endif
    }

    // The reader's singletons and the resident gamma row, popped once (1.0 pops them at the end too).
    llk::pop_front<scaler_tile>(scaler_buf);
    llk::pop_front<eps_tile>(eps_buf);
    if (NCHt > 0)
    {
        llk::pop_front<gamma_row>(gamma);
    }
}
