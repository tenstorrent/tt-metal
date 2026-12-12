// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm_large_tensor.cpp
// for its traced variant (the text encoder's Float32 RMSNorm with a bf16 gamma, rows too wide for L1: the reader
// streams each row twice), selected by LayerNormDeviceOperation's factory (layernorm_op_multi_core.cpp) behind the
// LLK 2.0 switch. Same DFBs (in, out, scaler, eps, xmm, ex2, xmm2, ex2pe, fusion, accumulate, gamma), named
// compile-time args (Wt, block_size, do_gamma, do_beta, fp32_dest_acc_en, float32_reduction, W, tile_width), runtime
// arg NCHt and defines as the 1.0 kernel; the factory adds LLK2_DEST_FP32 and LLK2_MATH_FIDELITY. Formats come from
// the DFB binding tokens.
//
// Ported: RMSNorm with gamma, no beta, no pre-add, no fused activation, tiled input and output, a 32-bit Dest, W a
// whole number of blocks of whole tiles. The factory keeps 1.0 for every other form (LLK2_SWITCH_MISS).
//
// Per row, as 1.0 (Float32 operands through Src as Tf32, the factory's UnpackToSrc, except the running sum in
// `accumulate`, which goes straight to Dest, the factory's UnpackToDest):
//   pass 1, per block: xmm2 = square(x) (copy, then SFPU square);
//                      sum = [the running sum from `accumulate`] + row sum of xmm2 (reduce by the scaler);
//                      pack sum to `accumulate`, or on the last block sum * 1/W to ex2
//   ex2pe = rsqrt(ex2 + eps) (FPU add, SFPU rsqrt), then its column 0 spread over the tile (copy with column bcast)
//   pass 2, per block: xmm = x (copy); fusion = xmm * ex2pe; out = fusion * gamma (gamma streamed per block, row bcast)

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"
#include "compute_api/reduce.h"
#include "compute_api/vec.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if !defined(RMSNORM) || defined(FUSE_PRE_ADD) || defined(FUSE_BETA) || !defined(FUSE_GAMMA) || defined(TILIZE_IN) || defined(UNTILIZE_OUT) || \
    defined(SFPU_OP_INIT_ACTIVATION)
#error "layernorm_large_tensor 2.0: only RMSNorm with gamma (no beta, pre-add, activation or row-major I/O) is ported"
#endif

namespace
{

constexpr std::uint32_t Wt         = get_arg(args::Wt);
constexpr std::uint32_t block_size = get_arg(args::block_size);
constexpr std::uint32_t W          = get_arg(args::W);
static_assert(get_arg(args::do_gamma) == 1 && get_arg(args::do_beta) == 0, "layernorm_large_tensor 2.0: gamma, no beta");
static_assert(get_arg(args::tile_width) == 32 && W == 32 * Wt, "layernorm_large_tensor 2.0: W a whole number of tiles (one scaler tile)");
static_assert(Wt % block_size == 0, "layernorm_large_tensor 2.0: whole blocks");
static_assert(get_arg(args::fp32_dest_acc_en) == 1 && get_arg(args::float32_reduction) == 1 && LLK2_DEST_FP32, "layernorm_large_tensor 2.0: fp32");

constexpr std::uint32_t num_blocks = Wt / block_size;

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr std::uint32_t BW = 32 * block_size;

constexpr const llk::Spec& in_block     = llk::l1_spec<32, BW, format_of(dfb::in)>;
constexpr const llk::Spec& xmm2_block   = llk::l1_spec<32, BW, format_of(dfb::xmm2)>;
constexpr const llk::Spec& xmm_block    = llk::l1_spec<32, BW, format_of(dfb::xmm)>;
constexpr const llk::Spec& fusion_block = llk::l1_spec<32, BW, format_of(dfb::fusion)>;
constexpr const llk::Spec& gamma_block  = llk::l1_spec<32, BW, format_of(dfb::gamma)>;
constexpr const llk::Spec& out_block    = llk::l1_spec<32, BW, format_of(dfb::out)>;
constexpr const llk::Spec& scaler_tile  = llk::l1_spec<32, 32, format_of(dfb::scaler)>;
constexpr const llk::Spec& eps_tile     = llk::l1_spec<32, 32, format_of(dfb::eps)>;
constexpr const llk::Spec& ex2_tile     = llk::l1_spec<32, 32, format_of(dfb::ex2)>;
constexpr const llk::Spec& ex2pe_tile   = llk::l1_spec<32, 32, format_of(dfb::ex2pe)>;
constexpr const llk::Spec& acc_tile_l1  = llk::l1_spec<32, 32, format_of(dfb::accumulate)>;

constexpr llk::DataFormat dest_format = llk::kernel_dest_format;
using TileRing                        = llk::DestRing<llk::dst_spec<32, 32, dest_format>>;
using BlockRing                       = llk::DestRing<llk::dst_spec<32, BW, dest_format>>;

constexpr llk::copy_modifiers via_src {.straight = false}; // 1.0's UnpackToSrc for Float32 (Tf32 in Src)
constexpr llk::copy_modifiers bcast_col_copy {.bcast = llk::Broadcast::Col};
constexpr llk::eltwise_binary_modifiers plain     = llk::eltwise_binary_modifiers {llk::Broadcast::None, false};
constexpr llk::eltwise_binary_modifiers bcast_col = llk::eltwise_binary_modifiers {llk::Broadcast::Col, false};
constexpr llk::eltwise_binary_modifiers bcast_row = llk::eltwise_binary_modifiers {llk::Broadcast::Row, false};
constexpr llk::reduce_modifiers row_sum           = llk::reduce_modifiers {llk::ReduceKind::Sum};

constexpr std::uint32_t recip_w_bits = __builtin_bit_cast(std::uint32_t, 1.0f / static_cast<float>(W));

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    const std::uint32_t NCHt = get_arg(args::NCHt);

    DataflowBuffer in(dfb::in);
    DataflowBuffer out(dfb::out);
    DataflowBuffer scaler_buf(dfb::scaler);
    DataflowBuffer eps_buf(dfb::eps);
    DataflowBuffer xmm(dfb::xmm);
    DataflowBuffer ex2(dfb::ex2);
    DataflowBuffer xmm2(dfb::xmm2);
    DataflowBuffer ex2pe(dfb::ex2pe);
    DataflowBuffer fusion(dfb::fusion);
    DataflowBuffer accumulate(dfb::accumulate);
    DataflowBuffer gamma(dfb::gamma);

    // From the reader, held for the whole kernel.
    const auto scaler = llk::peek_front<scaler_tile>(scaler_buf);
    const auto eps    = llk::peek_front<eps_tile>(eps_buf);

    for (std::uint32_t ncht = 0; ncht < NCHt; ++ncht)
    {
        // Pass 1: the row sum of x^2, block by block, carried in `accumulate`.
        for (std::uint32_t b = 0; b < num_blocks; ++b)
        {
            {
                auto x       = llk::wait_front<in_block>(in);
                const auto y = llk::vec_square(llk::copy<via_src>(x, llk::reserve_back<BlockRing>()));
                llk::release(x);
                auto o = llk::reserve_back<xmm2_block>(xmm2);
                llk::pack(y, o);
                llk::release(o);
                llk::release(y);
            }
            auto acc = llk::reserve_back<TileRing>();
            if (b != 0)
            {
                auto a = llk::wait_front<acc_tile_l1>(accumulate);
                llk::copy(a, acc);
                llk::release(a);
            }
            auto x2      = llk::wait_front<xmm2_block>(xmm2);
            const auto s = llk::reduce<row_sum>(x2, scaler, acc);
            llk::release(x2);
            if (b + 1 < num_blocks)
            {
                auto o = llk::reserve_back<acc_tile_l1>(accumulate);
                llk::pack(s, o);
                llk::release(o);
            }
            else
            {
                auto o = llk::reserve_back<ex2_tile>(ex2);
                llk::pack(llk::vec_mul_scalar(s, recip_w_bits), o);
                llk::release(o);
            }
            llk::release(acc);
        }

        // ex2pe = 1 / sqrt(ex2 + eps), then column 0 spread over the tile.
        {
            auto e       = llk::wait_front<ex2_tile>(ex2);
            const auto s = llk::add<plain>(e, eps, llk::reserve_back<TileRing>());
            llk::release(e);
            const auto r = llk::vec_rsqrt(s);
            auto o       = llk::reserve_back<ex2pe_tile>(ex2pe);
            llk::pack(r, o);
            llk::release(o);
            llk::release(s);
        }
        {
            auto e       = llk::wait_front<ex2pe_tile>(ex2pe);
            const auto c = llk::copy<bcast_col_copy>(e, llk::reserve_back<TileRing>());
            llk::release(e);
            auto o = llk::reserve_back<ex2pe_tile>(ex2pe);
            llk::pack(c, o);
            llk::release(o);
            llk::release(c);
        }

        // Pass 2: x * ex2pe * gamma, block by block.
        const auto inv = llk::peek_front<ex2pe_tile>(ex2pe);
        for (std::uint32_t b = 0; b < num_blocks; ++b)
        {
            {
                auto x       = llk::wait_front<in_block>(in);
                const auto y = llk::copy<via_src>(x, llk::reserve_back<BlockRing>());
                llk::release(x);
                auto o = llk::reserve_back<xmm_block>(xmm);
                llk::pack(y, o);
                llk::release(o);
                llk::release(y);
            }
            {
                // ex2pe holds its value in every column, so the column broadcast is 1.0's plain tile-by-tile mul.
                auto x       = llk::wait_front<xmm_block>(xmm);
                const auto y = llk::mul<bcast_col>(x, inv, llk::reserve_back<BlockRing>());
                llk::release(x);
                auto o = llk::reserve_back<fusion_block>(fusion);
                llk::pack(y, o);
                llk::release(o);
                llk::release(y);
            }
            {
                auto f       = llk::wait_front<fusion_block>(fusion);
                auto g       = llk::wait_front<gamma_block>(gamma);
                const auto y = llk::mul<bcast_row>(f, g, llk::reserve_back<BlockRing>());
                llk::release(f);
                llk::release(g);
                auto o = llk::reserve_back<out_block>(out);
                llk::pack(y, o);
                llk::release(o);
                llk::release(y);
            }
        }
        llk::pop_front<ex2pe_tile>(ex2pe);
    }

    llk::pop_front<scaler_tile>(scaler_buf);
    llk::pop_front<eps_tile>(eps_buf);
}
