// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-COPY: llk::copy<copy_modifiers{.transpose}>(src, acc), L1 -> Dest, then pack. One kernel body for all three
// threads. BLOCKS blocks of TILES tiles (one tile row of TILES tiles each) go through Dest one block at a time.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_init/copy_tile (transpose_wh_init/transpose_wh_tile), tile_regs_*, pack_tile
//   LLK2_TEST_IMPL 1  hybrid: llk::copy into the LLK1 Dest section (dst_tensor at the section's first row); LLK1
//                     Dest sync and pack around it
//   LLK2_TEST_IMPL 2  LLK 2.0 only: Tensors, llk::copy, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref.h" // params.h: formats, TILES, BLOCKS, TRANSPOSE, LLK2_TEST_IMPL

// ckernel_globals.h declares these extern.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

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

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::copy_modifiers mods {.transpose = TRANSPOSE};

// R-082: the Resolver picks the register / pack formats the harness picked for the same test.
static_assert(llk::resolved<llk::copy_op, src_spec, acc_spec, mods>.config.result.format == acc_format);
static_assert(llk::resolved<llk::pack_op, acc_spec, out_spec, llk::pack_modifiers {}>.plan.pack.in_format == static_cast<DataFormat>(PACK_IN));
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_in  = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x   = llk::Tensor<src_spec>(params.buffer_A[b * TILES]);
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[b * TILES]);
        const auto y   = llk::copy<mods>(x, llk::reserve_back<AccRing>());
        llk::pack(y, out);
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    llk1_ref::copy_init<TRANSPOSE>();
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
#if LLK2_TEST_IMPL == 0
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
#else
        const auto x = llk::Tensor<src_spec>(params.buffer_A[b * TILES]);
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
#endif
    (void)tile_in;
    (void)tile_out;
}
