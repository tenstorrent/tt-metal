// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-COPY-BCAST: llk::copy<copy_modifiers{.bcast}>(src, acc), L1 -> Dest with a broadcast, then pack. One kernel
// body for all three threads. acc is BLOCKS blocks of TILES tiles (tile row b of [32*BLOCKS, 32*TILES]); src per
// block, by BCAST (ckernel::BroadcastType value):
//   COL (1)    tile b of a one-tile-column src ([32*BLOCKS, 32]): its datum column 0 across every tile of the block
//   ROW (2)    the one-tile-row src ([32, 32*TILES]), every block: datum row 0 of tile t down every row of tile t
//   SCALAR (3) the one-tile src: datum (0, 0) everywhere
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: unary_bcast_init / unary_bcast (32-bit data: unpack to Dest + A2D; else SrcB +
//                     B2D), tile_regs_*, pack_tile
//   LLK2_TEST_IMPL 1  hybrid: llk::copy<{.bcast}> into the LLK1 Dest section; LLK1 Dest sync and pack around it
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Tensors, llk::copy<{.bcast}>, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_eltwise.h" // llk1_ref.h -> params.h: formats, TILES, BLOCKS, BCAST, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr ckernel::BroadcastType bcast_type = static_cast<ckernel::BroadcastType>(BCAST);
static_assert(bcast_type != ckernel::BroadcastType::NONE, "OP-COPY-BCAST: plain copy is test_llk2_copy");

/// The src tile the t-th tile of block b reads (index into buffer_A).
constexpr std::uint32_t src_tile(std::uint32_t b, std::uint32_t t)
{
    return bcast_type == ckernel::BroadcastType::ROW ? t : bcast_type == ckernel::BroadcastType::COL ? b : 0;
}

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
// The Dest format copy writes (CONTRACT.md OP-COPY): Float32 with a 32-bit Dest, else the 16-bit float of the
// source's exponent width; integers keep their format.
constexpr DataFormat acc_format = (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) ? in_format
                                  : llk::kernel_dest_format == DataFormat::Float32                                                       ? DataFormat::Float32
                                  : in_format == DataFormat::Float16                                                                     ? DataFormat::Float16
                                                                     : DataFormat::Float16_b;

constexpr llk::Broadcast llk_bcast = BCAST == 1 ? llk::Broadcast::Col : BCAST == 2 ? llk::Broadcast::Row : llk::Broadcast::Scalar;
constexpr std::uint32_t src_w      = BCAST == 2 ? TILES * llk::default_tile_dim : llk::default_tile_dim;

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, src_w, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::copy_modifiers mods {.bcast = llk_bcast};

// R-082: the Resolver picks the register / pack formats the harness picked for the same test.
static_assert(llk::resolved<llk::copy_op, src_spec, acc_spec, mods>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT));
static_assert(llk::resolved<llk::copy_op, src_spec, acc_spec, mods>.config.result.format == acc_format);
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x   = llk::Tensor<src_spec>(params.buffer_A[src_tile(b, 0)]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * TILES]);
        const auto y   = llk::copy<mods>(x, llk::reserve_back<AccRing>());
        llk::pack(y, out);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    llk1_ref::unary_bcast_init<bcast_type>();
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::unary_bcast_tile<bcast_type>(params.buffer_A[src_tile(b, t)], t);
        }
#else
        const auto x = llk::Tensor<src_spec>(params.buffer_A[src_tile(b, 0)]);
        llk::copy<mods>(x, llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[b * TILES + t]);
        }
        llk1_ref::tile_regs_release();
    }
    llk1_ref::unary_bcast_uninit<bcast_type>();
#endif
    (void)tile_out;
}
