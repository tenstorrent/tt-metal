// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-COPY-DEST-TRANSPOSE: copy L1 -> Dest, then llk::copy<copy_modifiers{.transpose = true}>(acc, acc) transposes
// every 32x32 tile of the Dest tensor in place, pack. BLOCKS blocks of TILES tiles (one tile row each).
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile, transpose_dest_init<is_32bit> + transpose_dest<is_32bit>(t) (unpack
//                     marks SrcB valid per tile), pack_tile; is_32bit = the Dest is 32-bit
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy, llk::copy<.transpose>(acc, acc) on the LLK1 Dest section, LLK1 sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::copy<.transpose>(acc, acc), Dest ring, llk::pack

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

constexpr DataFormat in_format  = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr DataFormat acc_format = (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) ? in_format
                                  : llk::kernel_dest_format == DataFormat::Float32                                                       ? DataFormat::Float32
                                                                                   : DataFormat::Float16_b;

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::copy_modifiers transpose {.transpose = true};
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x = llk::copy(llk::Tensor<src_spec>(params.buffer_A[b * TILES]), llk::reserve_back<AccRing>());
        const auto y = llk::copy<transpose>(x, x);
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
#if LLK2_TEST_IMPL == 0
        llk1_ref::transpose_dest_init<is_fp32_dest_acc_en>();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::transpose_dest<is_fp32_dest_acc_en>(t);
        }
#else
        const auto acc = llk::Tensor<acc_spec>(llk1_ref::section_row(b));
        llk::copy<transpose>(acc, acc);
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
