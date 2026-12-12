// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// OP-SFPU-TYPECAST: copy L1 (format IN) -> Dest, llk::vec_typecast<vec_modifiers{.to = OUT}>(acc) in place, pack to
// L1 (format OUT). BLOCKS blocks of TILES tiles (one tile row each), one block per Dest section.
//
//   LLK2_TEST_IMPL 0  LLK 1.0 only: copy_tile, typecast_tile_init<IN, OUT>() + typecast_tile<IN, OUT>(idst), pack_tile
//                     (tt-metal eltwise_typecast.cpp through ckl::Typecast<IN, OUT>)
//   LLK2_TEST_IMPL 1  hybrid: LLK1 copy, llk::vec_typecast on the LLK1 Dest section, LLK1 Dest sync and pack
//   LLK2_TEST_IMPL 2  LLK 2.0 only: llk::copy, llk::vec_typecast, Dest ring, llk::pack

#include <cstdint>

#include "llk1_ref_sfpu_special.h" // llk1_ref.h, params.h: formats, TILES, BLOCKS, LLK2_TEST_IMPL

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr std::uint32_t IN_DTYPE  = static_cast<std::uint32_t>(UNPACK_A_IN);
constexpr std::uint32_t OUT_DTYPE = static_cast<std::uint32_t>(PACK_OUT);

#if LLK2_TEST_IMPL != 0
#define LLK2_DEST_FP32     is_fp32_dest_acc_en
#define LLK2_MATH_FIDELITY 0
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"
#include "compute_api/vec.h"

constexpr DataFormat in_format  = static_cast<DataFormat>(IN_DTYPE);
constexpr DataFormat out_format = static_cast<DataFormat>(OUT_DTYPE);
constexpr bool in_is_int        = in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16;
// The format copy writes to Dest (CONTRACT.md OP-COPY): an integer stays itself, a float is the kernel's Dest format.
constexpr DataFormat acc_format = in_is_int ? in_format : llk::kernel_dest_format;

inline constexpr auto& src_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, in_format>;
inline constexpr auto& out_spec = llk::l1_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<llk::default_tile_dim, TILES * llk::default_tile_dim, acc_format>;
inline constexpr llk::vec_modifiers mods {.to = out_format};
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
    const std::uint32_t tile_out = params.TILE_SIZE_PACK;
#if LLK2_TEST_IMPL == 2
    using AccRing = llk::DestRing<acc_spec>;
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        const auto x = llk::Tensor<src_spec>(params.buffer_A[b * TILES]);
        const auto y = llk::vec_typecast<mods>(llk::copy(x, llk::reserve_back<AccRing>()));
        llk::pack(y, llk::Tensor<out_spec>(params.buffer_Res[b * TILES]));
        llk::release(y);
    }
#else
    llk1_ref::hw_configure(tile_out);
    for (std::uint32_t b = 0; b < BLOCKS; ++b)
    {
        llk1_ref::tile_regs_acquire();
        llk1_ref::copy_init_metal();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::copy_tile(params.buffer_A[b * TILES + t], t);
        }
#ifdef LLK_TRISC_MATH
        _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();
#endif
#if LLK2_TEST_IMPL == 0
        llk1_ref::typecast_init<IN_DTYPE, OUT_DTYPE>();
        for (std::uint32_t t = 0; t < TILES; ++t)
        {
            llk1_ref::typecast<IN_DTYPE, OUT_DTYPE>(t);
        }
#else
        llk::vec_typecast<mods>(llk::Tensor<acc_spec>(llk1_ref::section_row(b)));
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
