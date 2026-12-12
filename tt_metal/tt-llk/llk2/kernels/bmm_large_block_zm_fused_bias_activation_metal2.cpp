// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 2.0 twin of ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation_metal2.cpp
// for its traced variants, selected by MatmulDeviceOperation's factories (the 1D multicast factory for the DiT's
// Float32 linears with a fused row bias; the factory of the text encoder's batched bf16 attention matmuls) behind the
// LLK 2.0 switch. Same DFBs (in0, in1, out, intermed0, intermed0_reload_alias, bias), named compile-time args, defines
// as the 1.0 kernel; the factory adds LLK2_DEST_FP32 and LLK2_MATH_FIDELITY. Formats come from the DFB binding tokens.
//
// Ported forms (the factory keeps 1.0 for every other, which then prints LLK2_SWITCH_MISS):
//   FUSE_BIAS with a row bias (row_broadcast_bias), one-tile-high subblocks, and PACKER_L1_ACC or a single K block
//   (1.0 never reloads the partials there); without FUSE_BIAS, PACKER_L1_ACC (the last K block reloads the partials)
//   or a single K block. Not ported: SFPU_ACTIVATION, PACK_RELU, FUSE_BIAS_SFPU, untilize_out, in0 / in1 tile
//   transposes, MATMUL_DRAM_SHARDED, get_batch_from_reader, the spill-and-reload form without L1 accumulation.
//
// As 1.0, per batch, output block (bh, bw) and K block, per output subblock (out_subblock_h x out_subblock_w tiles):
//   y = matmul(in0 rows of the subblock, in1 columns of the subblock)   (1.0's matmul_block over in0_block_w K steps)
//   [last K block without FUSE_BIAS, more than one K block] the partials' sum copied into Dest first (1.0's reload)
//   last K block, no FUSE_BIAS: pack y to out
//   else: pack y to intermed0, L1-accumulated from the second K block on (PACKER_L1_ACC); every K block but the last
//         pops what it packed once the whole output block is done (without FUSE_BIAS, but the one before the last,
//         which the last reloads)
//   FUSE_BIAS, after the K blocks: per subblock, out = intermed0 + bias (row 0 broadcast down each tile), 1.0's
//         add_tiles_bcast_rows
// The bias is waited once (num_blocks_w_dim == 1, popped at the end) or per output block (popped after it).

#include <cstdint>

#include "api/dataflow/dataflow_buffer.h"
#include "compute_api/copy.h"
#include "compute_api/dataflow.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/matmul.h"
#include "compute_api/pack.h"
#include "experimental/kernel_args.h"
#include "tt_metal/tt-llk/llk2/kernels/kernel_args.h"

#if defined(SFPU_ACTIVATION) || defined(PACK_RELU) || defined(FUSE_BIAS_SFPU) || defined(IN0_TRANSPOSE_TILE) || defined(IN1_TRANSPOSE_TILE) || \
    defined(MATMUL_DRAM_SHARDED) || defined(BIAS_PER_GROUP) || defined(BATCH_VALID_DFB) || defined(SKIP_COMPUTE)
#error "bmm 2.0: an unported form (the factory keeps 1.0 for it)"
#endif

namespace
{

constexpr std::uint32_t in0_block_w            = get_arg(args::in0_block_w);
constexpr std::uint32_t in0_num_subblocks      = get_arg(args::in0_num_subblocks);
constexpr std::uint32_t in0_block_num_tiles    = get_arg(args::in0_block_num_tiles);
constexpr std::uint32_t in0_subblock_num_tiles = get_arg(args::in0_subblock_num_tiles);
constexpr std::uint32_t in1_num_subblocks      = get_arg(args::in1_num_subblocks);
constexpr std::uint32_t in1_block_num_tiles    = get_arg(args::in1_block_num_tiles);
constexpr std::uint32_t in1_block_w            = get_arg(args::in1_block_w);
constexpr std::uint32_t num_blocks_inner_dim   = get_arg(args::num_blocks_inner_dim);
constexpr std::uint32_t num_blocks_w_dim       = get_arg(args::num_blocks_w_dim);
constexpr std::uint32_t num_blocks_h_dim       = get_arg(args::num_blocks_h_dim);
constexpr std::uint32_t out_subblock_h         = get_arg(args::out_subblock_h);
constexpr std::uint32_t out_subblock_w         = get_arg(args::out_subblock_w);
constexpr std::uint32_t out_subblock_num_tiles = get_arg(args::out_subblock_num_tiles);
constexpr std::uint32_t batch                  = get_arg(args::batch);
constexpr std::uint32_t out_block_num_tiles    = get_arg(args::out_block_num_tiles);
static_assert(get_arg(args::untilize_out) == 0, "bmm 2.0: untilize_out is not ported");
static_assert(get_arg(args::get_batch_from_reader) == 0, "bmm 2.0: get_batch_from_reader is not ported");

// The block shapes as 1.0 lays them out: in0 [M, K] and in1 [K, N] tile grids, row-major.
constexpr std::uint32_t block_m = in0_num_subblocks * out_subblock_h;
constexpr std::uint32_t block_n = in1_num_subblocks * out_subblock_w;
static_assert(in0_block_num_tiles == block_m * in0_block_w && in0_subblock_num_tiles == out_subblock_h * in0_block_w, "in0 block");
static_assert(in1_block_num_tiles == in0_block_w * in1_block_w && in1_block_w == block_n, "in1 block");
static_assert(out_subblock_num_tiles == out_subblock_h * out_subblock_w && out_block_num_tiles == block_m * block_n, "out block");

#ifdef PACKER_L1_ACC
constexpr bool l1_acc = true;
#else
constexpr bool l1_acc = false;
#endif
#ifdef FUSE_BIAS
constexpr bool fuse_bias = true;
static_assert(get_arg(args::row_broadcast_bias) != 0, "bmm 2.0: the row bias only (add_tiles_bcast_rows)");
static_assert(out_subblock_h == 1, "bmm 2.0: the fused bias with one-tile-high subblocks");
constexpr std::uint32_t bias_ntiles = get_arg(args::bias_ntiles);
#else
constexpr bool fuse_bias = false;
#endif
// 1.0 reloads the partials into Dest on the last K block only without FUSE_BIAS, after L1 accumulation; without L1
// accumulation it spills and reloads every block, which is not ported.
static_assert(l1_acc || num_blocks_inner_dim == 1, "bmm 2.0: more than one K block needs PACKER_L1_ACC");
constexpr bool reload_last = !fuse_bias && l1_acc && num_blocks_inner_dim > 1;

template <class Token>
constexpr llk::DataFormat format_of(const Token& token)
{
    return static_cast<llk::DataFormat>(static_cast<std::uint8_t>(get_dataformat(token)));
}

constexpr std::uint32_t SH = 32 * out_subblock_h;
constexpr std::uint32_t SW = 32 * out_subblock_w;

constexpr const llk::Spec& in0_block    = llk::l1_spec<32 * block_m, 32 * in0_block_w, format_of(dfb::in0)>;
constexpr const llk::Spec& in1_block    = llk::l1_spec<32 * in0_block_w, 32 * block_n, format_of(dfb::in1)>;
constexpr const llk::Spec& partials_sub = llk::l1_spec<SH, SW, format_of(dfb::intermed0)>;
constexpr const llk::Spec& out_sub      = llk::l1_spec<SH, SW, format_of(dfb::out)>;

constexpr llk::DataFormat dest_format = llk::kernel_dest_format;
using AccRing                         = llk::DestRing<llk::dst_spec<SH, SW, dest_format>>;

constexpr llk::pack_modifiers partials_pack {.l1_acc = l1_acc ? llk::Toggle::Runtime : llk::Toggle::Off};

#ifdef FUSE_BIAS
constexpr const llk::Spec& bias_row = llk::l1_spec<32, 32 * bias_ntiles, format_of(dfb::bias)>;
constexpr llk::eltwise_binary_modifiers bias_add {llk::Broadcast::Row, false};
#endif

// One output block's K loop.
inline void k_blocks(DataflowBuffer& in0, DataflowBuffer& in1, DataflowBuffer& partials, DataflowBuffer& out)
{
    for (std::uint32_t block = 0; block < num_blocks_inner_dim; ++block)
    {
        const bool last_out = block == num_blocks_inner_dim - 1;
        auto x              = llk::wait_front<in0_block>(in0);
        auto w              = llk::wait_front<in1_block>(in1);
        for (std::uint32_t sm = 0; sm < in0_num_subblocks; ++sm)
        {
            const auto xs = llk::rows<out_subblock_h>(x, sm * out_subblock_h);
            for (std::uint32_t sn = 0; sn < in1_num_subblocks; ++sn)
            {
                const auto ws = llk::cols<out_subblock_w>(w, sn * out_subblock_w);
                auto acc      = llk::reserve_back<AccRing>();
                if constexpr (reload_last)
                {
                    if (last_out)
                    {
                        // The L1-accumulated sum of the earlier K blocks back into Dest (1.0's reload_from_dfb_to_dst).
                        auto p = llk::wait_front<partials_sub>(partials);
                        llk::copy(p, acc);
                        llk::release(p);
                    }
                }
                const auto y = llk::matmul(xs, ws, acc);
                if (last_out && !fuse_bias)
                {
                    auto o = llk::reserve_back<out_sub>(out);
                    llk::pack(y, o);
                    llk::release(o);
                }
                else
                {
                    auto o = llk::reserve_back<partials_sub>(partials);
                    llk::pack<partials_pack>(y, o, l1_acc && block != 0);
                    llk::release(o);
                }
                llk::release(acc);
            }
        }
        // Every K block but the last frees what it packed (L1 accumulation reserves the same pages again); without
        // FUSE_BIAS the one before the last stays for the last block's reload.
        const bool keep = last_out || (reload_last && block == num_blocks_inner_dim - 2);
        if (!keep)
        {
            for (std::uint32_t s = 0; s < out_block_num_tiles; s += out_subblock_num_tiles)
            {
                llk::release(llk::wait_front<partials_sub>(partials));
            }
        }
        llk::release(x);
        llk::release(w);
    }
}

} // namespace

void kernel_main()
{
    LLK2_CHECK_DEST_MODE();

    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer partials(dfb::intermed0);
    DataflowBuffer out(dfb::out);
#ifdef FUSE_BIAS
    DataflowBuffer bias(dfb::bias);
#endif

    for (std::uint32_t b = 0; b < batch; ++b)
    {
        for (std::uint32_t bh = 0; bh < num_blocks_h_dim; ++bh)
        {
            for (std::uint32_t bw = 0; bw < num_blocks_w_dim; ++bw)
            {
                k_blocks(in0, in1, partials, out);
#ifdef FUSE_BIAS
                // out = partials + bias, per subblock (the bias row's tiles of the subblock's columns).
                // Waited once and held (num_blocks_w_dim == 1), or per output block and popped after it.
                const auto bias_t = llk::peek_front<bias_row>(bias);
                for (std::uint32_t sm = 0; sm < in0_num_subblocks; ++sm)
                {
                    for (std::uint32_t sn = 0; sn < in1_num_subblocks; ++sn)
                    {
                        auto p       = llk::wait_front<partials_sub>(partials);
                        const auto y = llk::add<bias_add>(p, llk::cols<out_subblock_w>(bias_t, sn * out_subblock_w), llk::reserve_back<AccRing>());
                        llk::release(p);
                        auto o = llk::reserve_back<out_sub>(out);
                        llk::pack(y, o);
                        llk::release(o);
                        llk::release(y);
                    }
                }
                if constexpr (num_blocks_w_dim > 1)
                {
                    llk::pop_front<bias_row>(bias);
                }
#endif
            }
        }
    }
#ifdef FUSE_BIAS
    if constexpr (num_blocks_w_dim == 1)
    {
        llk::pop_front<bias_row>(bias);
    }
#endif
}
