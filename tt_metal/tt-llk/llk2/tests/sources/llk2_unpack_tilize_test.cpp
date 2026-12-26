// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-UNPACK-TILIZE (D-01): llk::copy(row-major src view [32, 32 BLOCK], acc [32, 32 BLOCK]), then pack. One kernel body
// for all three threads. The input is row-major [32 R, 32 FULL]; each tile row goes through Dest in FULL / BLOCK
// blocks of BLOCK tiles (LLK1 tilize_block of a block of a wider row: tilize_init's ct = FULL is the row stride).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: tilize_init(FULL) + unpack tilize per tile (math datacopy and pack in Blackhole's
//                     PackMode::Tilize, as unpack_tilize_test.cpp), tile_regs_*, pack_tile, tilize_uninit
//   LLK2_TEST_IMPL 1  hybrid: llk::copy of the row-major block into the LLK1 Dest section; LLK1 Dest sync and pack in
//                     the default mode (the contract's acc is a canonical tiled Dest tensor)
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_fpu.h" // params.h: formats, R, FULL, BLOCK, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static_assert(FULL % BLOCK == 0, "FULL must be a multiple of BLOCK");
constexpr std::uint32_t BLOCKS_PER_ROW = FULL / BLOCK;

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) ? in_format
                                  : llk::kernel_dest_format == DataFormat::Float32                                                       ? DataFormat::Float32
                                                                                   : DataFormat::Float16_b;
constexpr std::uint32_t T       = llk::default_tile_dim;

inline constexpr auto& src_spec = llk::l1_row_major_spec<R * T, FULL * T, in_format>;
inline constexpr auto& acc_spec = llk::dst_spec<T, BLOCK * T, acc_format>;
inline constexpr auto& out_spec = llk::l1_spec<T, BLOCK * T, out_format>;

/// Block k of tile row r of the row-major input: rows keep the full width's stride (CONTRACT.md OP-UNPACK-TILIZE).
template <class S>
inline auto src_block(const S& src, std::uint32_t r, std::uint32_t k)
{
    return llk::narrow<llk::Cols, BLOCK>(llk::narrow<llk::Rows, 1>(src, r), k * BLOCK);
}

// R-082 (copy_op's slots are (src, acc)); copy plans Layout::RowMajor from the strides.
static_assert(llk::resolved<llk::copy_op, src_spec, acc_spec, llk::copy_modifiers {}>.plan.in0.writes == static_cast<DataFormat>(UNPACK_A_OUT));
static_assert(llk::resolved<llk::copy_op, src_spec, acc_spec, llk::copy_modifiers {}>.plan.in0.layout == llk::Layout::RowMajor);
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing  = llk::DestRing<acc_spec>;
    const auto src = llk::Tensor<src_spec>(params.buffer_A[0]);
    for (std::uint32_t r = 0; r < R; ++r)
    {
        for (std::uint32_t k = 0; k < BLOCKS_PER_ROW; ++k)
        {
            const auto out = llk::Tensor<out_spec>(params.buffer_Res[r * FULL + k * BLOCK]);
            const auto y   = llk::copy(src_block(src, r, k), llk::reserve_back<AccRing>());
            llk::pack(y, out);
            llk::release(y);
        }
    }
#else
    llk1_ref::hw_configure_tilize<LLK2_TEST_IMPL == 0>(tile_out, FULL);
#if LLK2_TEST_IMPL == 0
    llk1_ref::tilize_init(FULL);
#else
    const auto src = llk::Tensor<src_spec>(params.buffer_A[0]);
#endif
    std::uint32_t n = 0;
    for (std::uint32_t r = 0; r < R; ++r)
    {
        for (std::uint32_t k = 0; k < BLOCKS_PER_ROW; ++k, ++n)
        {
            llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
            // The row-major tile row r starts FULL tiles' worth of datums after row r-1 (buffer_A's tile size).
            for (std::uint32_t t = 0; t < BLOCK; ++t)
            {
                llk1_ref::tilize_tile(params.buffer_A[r * FULL], k * BLOCK + t, t);
            }
#else
            llk::copy(src_block(src, r, k), llk::Tensor<acc_spec>(llk1_ref::section_row(n)));
#endif
            llk1_ref::tile_regs_commit();
            llk1_ref::tile_regs_wait();
            for (std::uint32_t t = 0; t < BLOCK; ++t)
            {
                llk1_ref::pack_tile(t, params.buffer_Res[r * FULL + k * BLOCK + t]);
            }
            llk1_ref::tile_regs_release();
        }
    }
#if LLK2_TEST_IMPL == 0
    llk1_ref::tilize_uninit();
#endif
    (void)n;
#endif
    (void)tile_out;
}
