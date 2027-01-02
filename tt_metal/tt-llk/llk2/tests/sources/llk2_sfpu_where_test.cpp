// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-WHERE in Qwen's fill_pad usage (fill_pad_compute.cpp): per block of one tile, data (A) -> Dest tile 0,
// padding value -> Dest tile 1 (vec_fill / fill_tile_bitcast | fill_tile_int<fmt>), mask (B) -> Dest tile 2,
// where(mask, padding, data) -> mask's tile; LT_CORNER = 1 adds the corner-tile chain: bottom mask (C) -> Dest tile 3,
// where(bottom, padding, previous) -> bottom's tile. The result tile is packed. LT_FILL is the padding bit pattern.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile x 2|3, fill_tile_init + fill, where_tile_init + where_tile<fmt>(m, p, d, m)
//   LLK2_TEST_IMPL 1  hybrid: everything LLK1 except the where calls: llk::vec_where on the LLK1 Dest section
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::vec_fill, llk::vec_where, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu_ops.h" // llk1_ref.h, llk1_ref_sfpu.h, params.h: formats, LT_BLOCKS, LT_FILL, LT_CORNER

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

inline constexpr std::uint32_t tile_dest_rows = 64; // one 32x32 tile in Dest rows of 16 datums

// where_tile<fmt> takes the format Dest holds: a Float16_b tensor in a 32-bit Dest is Float32 there (fill_pad never
// runs bf16 with a 32-bit Dest; where_tile<Float16_b> on a 32-bit Dest reads garbage, see ops-24-52.md).
inline constexpr DataFormat where_format = is_fp32_dest_acc_en && llk1_ref::sfpu_format == DataFormat::Float16_b ? DataFormat::Float32 : llk1_ref::sfpu_format;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr bool int_format       = in_format == DataFormat::Int32 || in_format == DataFormat::UInt32;
constexpr DataFormat acc_format = int_format ? in_format : llk::kernel_dest_format == DataFormat::Float32 ? DataFormat::Float32 : DataFormat::Float16_b;

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, llk::default_tile_dim, acc_format>;
inline constexpr auto& blk_spec = llk::dst_spec<llk::default_tile_dim, 4 * llk::default_tile_dim, acc_format>; // 4 tiles: one section
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using Ring = llk::DestRing<blk_spec>;
    for (std::uint32_t b = 0; b < LT_BLOCKS; ++b)
    {
        const auto blk        = llk::reserve_back<Ring>();
        const std::uint32_t r = blk.address;
        const auto d          = llk::copy(llk::Tensor<src_spec>(params.buffer_A[b]), llk::Tensor<acc_spec>(r));
        const auto pad        = llk::vec_fill(llk::Tensor<acc_spec>(r + tile_dest_rows), LT_FILL);
        const auto m          = llk::copy(llk::Tensor<src_spec>(params.buffer_B[b]), llk::Tensor<acc_spec>(r + 2 * tile_dest_rows));
        const auto y          = llk::vec_where(m, pad, d);
#if LT_CORNER
        const auto m2 = llk::copy(llk::Tensor<src_spec>(params.buffer_C[b]), llk::Tensor<acc_spec>(r + 3 * tile_dest_rows));
        llk::pack(llk::vec_where(m2, pad, y), llk::Tensor<out_spec>(params.buffer_Res[b]));
#else
        llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b]));
#endif
        llk::release(blk);
    }
#else
    llk1_ref::hw_configure(tile_out);
    constexpr std::uint32_t out_tile = LT_CORNER ? 3 : 2;
    for (std::uint32_t b = 0; b < LT_BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        llk1_ref::copy_tile(params.buffer_A[b], 0);
        llk1_ref::copy_tile(params.buffer_B[b], 2);
#if LT_CORNER
        llk1_ref::copy_tile(params.buffer_C[b], 3);
#endif
        llk1_ref::copy_done();
        llk1_ref::unary_init<FN_FILL>();
        llk1_ref::unary<FN_FILL>(1, ckernel::VectorMode::RC, LT_FILL, 0, 0);
#if LLK2_TEST_IMPL == 0
        llk1_ref::where_init();
        llk1_ref::where<where_format>(2, 1, 0, 2);
#if LT_CORNER
        llk1_ref::where<where_format>(3, 1, 2, 3);
#endif
#else
        const std::uint32_t base = llk1_ref::section_row(b);
        const auto y =
            llk::vec_where(llk::Tensor<acc_spec>(base + 2 * tile_dest_rows), llk::Tensor<acc_spec>(base + tile_dest_rows), llk::Tensor<acc_spec>(base));
#if LT_CORNER
        llk::vec_where(llk::Tensor<acc_spec>(base + 3 * tile_dest_rows), llk::Tensor<acc_spec>(base + tile_dest_rows), y);
#else
        (void)y;
#endif
#endif
        llk1_ref::tile_regs_commit();
        llk1_ref::tile_regs_wait();
        llk1_ref::pack_tile(out_tile, params.buffer_Res[b]);
        llk1_ref::tile_regs_release();
    }
#endif
    (void)tile_out;
}
