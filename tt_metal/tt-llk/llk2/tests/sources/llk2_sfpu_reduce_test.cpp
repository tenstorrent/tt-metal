// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-REDUCE: copy L1 -> Dest, llk::vec_reduce<vec_modifiers{.reduce_kind, .reduce_dim}>(acc) reduces each
// 32x32 tile in place (Col: column results in row 0; Row: row results in column 0; other datums unspecified), pack.
// BLOCKS blocks of TILES tiles. KIND: 0 Sum, 1 Max, 2 Min. DIM: 0 Row, 1 Col.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile, sfpu_reduce_init<pool, fmt>() + sfpu_reduce<pool, fmt, dim>(idst, 1, 1)
//                     per tile (reduce_helpers_compute.inl, the SFPU intra-tile finalize Qwen's reduce.cpp reaches)
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy, llk::vec_reduce on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::vec_reduce, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu_special.h" // llk1_ref.h, params.h: formats, TILES, BLOCKS, KIND, DIM, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr DataFormat l1_format    = static_cast<DataFormat>(UNPACK_A_IN);
constexpr ckernel::PoolType pool  = KIND == 0 ? ckernel::PoolType::SUM : KIND == 1 ? ckernel::PoolType::MAX : ckernel::PoolType::MIN;
constexpr ckernel::ReduceDim rdim = DIM == 0 ? ckernel::ReduceDim::REDUCE_ROW : ckernel::ReduceDim::REDUCE_COL;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr bool in_is_int        = l1_format == DataFormat::Int32 || l1_format == DataFormat::UInt32 || l1_format == DataFormat::UInt16;
constexpr DataFormat acc_format = in_is_int ? l1_format : llk::kernel_dest_format;

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, l1_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::vec_modifiers mods {
    .reduce_kind = KIND == 0   ? llk::ReduceKind::Sum
                   : KIND == 1 ? llk::ReduceKind::Max
                               : llk::ReduceKind::Min,
    .reduce_dim  = DIM == 0 ? llk::ReduceDim::Row : llk::ReduceDim::Col};
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x = llk::Tensor<src_spec>(params.buffer_A[b * TILES]);
        const auto y = llk::vec_reduce<mods>(llk::copy(x, llk::reserve_back<AccRing>()));
        llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b * TILES]));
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
#ifdef LLK_TRISC_MATH
        _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();
#endif
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::reduce_init<pool, l1_format>();
            llk1_ref::reduce<pool, l1_format, rdim>(t);
        }
#else
        llk::vec_reduce<mods>(llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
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
