// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-UNPACK: the unpack walk (no Compute API function of its own), reached through llk::copy and llk::add. One
// kernel body for all three threads; BLOCKS blocks of TILES tiles go through Dest one block at a time.
//   MODE 0  copy, contiguous src (block b = tiles b*TILES ..): the boundary formats of llk_unpack_A (incl.
//           unpack to Dest for 32-bit data in a 32-bit Dest)
//   MODE 1  add over windows: in0 and in1 are GRID_W-tile-wide grids; block b reads cols<TILES> at tile column C0
//           of tile row b of each (LLK1: get_tile_address with a column offset and a row stride of GRID_W tiles)
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_init/copy_tile or add_tiles at the windowed addresses, tile_regs_*, pack_tile
//   LLK2_TEST_IMPL 1  hybrid: llk::copy / llk::add (views) into the LLK1 Dest section; LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Tensors and views, llk::copy / llk::add, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_eltwise.h" // llk1_ref.h -> params.h: formats, TILES, BLOCKS, MODE, GRID_W, C0, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

/// The L1 tile index (into buffer_A / buffer_B) of tile t of block b.
constexpr std::uint32_t in_tile(std::uint32_t b, std::uint32_t t)
{
    return MODE == 0 ? b * TILES + t : b * GRID_W + C0 + t;
}

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/eltwise_binary.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = MODE == 1 ? llk::kernel_dest_format
                                  : (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) ? in_format
                                  : llk::kernel_dest_format == DataFormat::Float32                                                         ? DataFormat::Float32
                                  : in_format == DataFormat::Float16                                                                       ? DataFormat::Float16
                                                                     : DataFormat::Float16_b;

constexpr std::uint32_t row_w = (MODE == 0 ? TILES : GRID_W) * llk::default_tile_dim;

inline constexpr auto& row_spec = llk::l1_spec<llk::default_tile_dim, row_w, in_format>; // one tile row of the input
inline constexpr auto& win_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;

// R-082: the unpacker writes the register format the harness picked; pack starts from the format it picked.
static_assert(
    MODE == 1 ? llk::resolved<llk::add_op, win_spec, win_spec, llk::eltwise_binary_modifiers {}>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT)
              : llk::resolved<llk::copy_op, win_spec, acc_spec, llk::copy_modifiers {}>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT));
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));

/// Block b's op into acc: copy of a contiguous tile row, or add of the cols<TILES> windows at C0.
template <class D>
inline auto block_op(const RUNTIME_PARAMETERS& params, std::uint32_t b, const D& acc)
{
    const auto a = llk::Tensor<row_spec>(params.buffer_A[in_tile(b, 0) - (MODE == 1 ? C0 : 0)]);
    if constexpr (MODE == 0)
    {
        return llk::copy(a, acc);
    }
    else
    {
        const auto c = llk::Tensor<row_spec>(params.buffer_B[in_tile(b, 0) - C0]);
        return llk::add(llk::cols<TILES>(a, C0), llk::cols<TILES>(c, C0), acc);
    }
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * TILES]);
        const auto y   = block_op(params, b, llk::reserve_back<AccRing>());
        llk::pack(y, out);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    if constexpr (MODE == 0)
    {
        llk1_ref::copy_init<false>();
    }
    else
    {
        llk1_ref::binary_init<ckernel::EltwiseBinaryType::ELWADD, ckernel::BroadcastType::NONE, ckernel::MathFidelity::LoFi>();
    }
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            if constexpr (MODE == 0)
            {
                llk1_ref::copy_tile(params.buffer_A[in_tile(b, t)], t);
            }
            else
            {
                llk1_ref::binary_tile<ckernel::EltwiseBinaryType::ELWADD, ckernel::BroadcastType::NONE, ckernel::MathFidelity::LoFi>(
                    params.buffer_A[in_tile(b, t)], params.buffer_B[in_tile(b, t)], t);
            }
        }
#else
        block_op(params, b, llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::pack_tile(t, params.buffer_Res[b * TILES + t]);
        }
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
