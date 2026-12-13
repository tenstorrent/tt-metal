// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: llk::copy<.tilize> on Tensors, one kernel body for all three threads (llk2.ext.tilize,
// llk2.ext.tilize32). The input is one tile row stored row-major (32 rows of TILES_X * 32 datums); the output is its
// tiles. Float16_b goes through SrcA and is packed as is; Float32 from a buffer that unpacks to Dest, with a 32-bit
// Dest, goes straight to Dest with its rows interleaved and is packed with pack<.interleaved_rows>; Float16_b may
// do the same through SrcA (INTERLEAVED). Done SECTIONS
// times, each into the next Dest section and to its own copy of the output.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"

// ckernel_globals.h declares these extern; unp_cfg_context is the unpack context unpack.h flips.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#define LLK2_DEST_FP32 is_fp32_dest_acc_en
#include "compute_api/copy.h"
#include "compute_api/dest.h"
#include "compute_api/pack.h"

constexpr DataFormat src_format = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t td      = llk::default_tile_dim;

inline constexpr auto& src_spec = llk::l1_spec<td, TILES_X * td, llk::L1Format {.format = src_format, .unpack_to_dest = unpack_to_dest}>;
inline constexpr auto& out_spec = llk::l1_spec<td, TILES_X * td, out_format>;
inline constexpr auto& acc_spec = llk::dst_spec<td, TILES_X * td, llk::kernel_dest_format>;

// INTERLEAVED: copy leaves the rows interleaved and pack writes them in face order (required straight to Dest).
constexpr llk::copy_modifiers tilize {.tilize = true, .interleaved_rows = INTERLEAVED};
inline constexpr const llk::Plan& plan = llk::resolved<llk::copy_op, src_spec, src_spec, tilize>.plan;
static_assert((plan.in0.to == llk::Where::Dest) == unpack_to_dest, "straight to Dest exactly when the buffer unpacks to Dest");
constexpr llk::pack_modifiers pack_mods {.interleaved_rows = INTERLEAVED};

void run_kernel(RUNTIME_PARAMETERS params)
{
    using AccRing  = llk::DestRing<acc_spec>;
    const auto src = llk::Tensor<src_spec>(params.buffer_A[0]);
    for (std::uint32_t round = 0; round < SECTIONS; round++)
    {
        const auto out = llk::Tensor<out_spec>(params.buffer_Res[round * TILES_X]);
        const auto y   = llk::copy<tilize>(src, llk::reserve_back<AccRing>());
        llk::pack<pack_mods>(y, out);
        llk::release(y);
    }
}
