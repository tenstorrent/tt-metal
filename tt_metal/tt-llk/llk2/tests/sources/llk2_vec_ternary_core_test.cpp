// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-VEC-TERNARY-CORE through vec_where: copy cond (A), on_true (B), on_false (C) L1 -> Dest,
// llk::vec_where(acc = cond, on_true, on_false) in place (acc = cond != 0 ? on_true : on_false), pack acc. BLOCKS
// blocks of TILES tiles; per block cond goes to Dest tiles 0..TILES-1, on_true to TILES.., on_false to 2*TILES..
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile x 3*TILES, where_tile_init + where_tile<fmt>(t, TILES+t, 2*TILES+t, t)
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copies, llk::vec_where on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy x 3, llk::vec_where, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu.h" // llk1_ref.h, params.h: formats, TILES, BLOCKS, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
// Dest holds integers in their own format; floats as the kernel's Dest float.
constexpr DataFormat acc_format = in_format == DataFormat::Int32                   ? DataFormat::Int32
                                  : llk::kernel_dest_format == DataFormat::Float32 ? DataFormat::Float32
                                                                                   : DataFormat::Float16_b;

inline constexpr auto& src_spec               = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec               = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec               = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr std::uint32_t tile_dest_rows = 64; // one 32x32 tile in Dest rows of 16 datums
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto a = llk::copy(llk::Tensor<src_spec>(params.buffer_A[b * TILES]), llk::reserve_back<AccRing>());
        const auto t = llk::copy(llk::Tensor<src_spec>(params.buffer_B[b * TILES]), llk::reserve_back<AccRing>());
        const auto f = llk::copy(llk::Tensor<src_spec>(params.buffer_C[b * TILES]), llk::reserve_back<AccRing>());
        const auto y = llk::vec_where(a, t, f);
        llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b * TILES]));
        llk::release(t);
        llk::release(f);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_B[b * TILES + t], TILES + t);
        }
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_C[b * TILES + t], 2 * TILES + t);
        }
        llk1_ref::copy_done();
#if LLK2_TEST_IMPL == 0
        llk1_ref::where_init();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::where<llk1_ref::sfpu_format>(t, TILES + t, 2 * TILES + t, t);
        }
#else
        const std::uint32_t base = llk1_ref::section_row(b);
        llk::vec_where(
            llk::Tensor<acc_spec>(base), llk::Tensor<acc_spec>(base + TILES * tile_dest_rows), llk::Tensor<acc_spec>(base + 2 * TILES * tile_dest_rows));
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
