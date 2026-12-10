// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: a pack whose configuration differs from the one before it, issued while that earlier pack is
// still running. pack_configure (llk_lib/pack.h) starts with its one wait for the packer: nothing it writes (formats,
// ReLU, the MOP, the address counters) and nothing execute writes behind it (the Dest offset, the L1 address) may
// reach the packer before the earlier pack's PACRs are done. This kernel gives the packer a long pack to be busy with
// (TILES Float32 tiles out of a 32-bit Dest, the most bytes a datum) and changes the configuration right behind it.
// Without the wait the earlier pack's tail is written with the later pack's format, ReLU, Dest row or L1 address.
//
// Every round copies x into a Dest tensor y of TILES tiles (one tile row) and packs it SLOTS times, pack s to slot s
// of the round (TILES Float32 tiles each, at tile TILES * (SLOTS * round + s) of the output). The rounds alternate the
// Dest ring's two sections. SEQ:
//   0  formats: Float32, Float16_b, Float32, Float16_b (a Float16_b pack fills the first half of its slot).
//   1  ReLU: off, on, off, on.
//   2  tile count: y, tile 3 of y, y, tile 0 of y (the configuration-cache path that reprograms only the MOP).
// ONLY == all_packs issues every pack. ONLY == s issues pack s alone in every round: the host's reference for slot s.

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

constexpr DataFormat x_format     = static_cast<DataFormat>(UNPACK_A_IN);
constexpr DataFormat out_format   = static_cast<DataFormat>(PACK_OUT);
constexpr std::uint32_t tile      = llk::default_tile_dim;
constexpr std::uint32_t all_packs = 0xffffffff;

inline constexpr auto& x_spec   = llk::l1_spec<tile, TILES * tile, x_format>;
inline constexpr auto& acc_spec = llk::dst_spec<tile, TILES * tile, llk::kernel_dest_format>;

constexpr llk::pack_modifiers relu {.relu = true};

/// Whether this launch issues pack s.
constexpr bool issued(std::uint32_t s)
{
    return ONLY == all_packs || ONLY == s;
}

/// A round's packs of y; slot(s) is the byte address of slot s. A template, so that only SEQ's branch is instantiated.
/// l1_tensor, not Tensor<spec>: inside a template body the SFPI compiler refuses a reference spec as a template argument.
template <std::uint32_t Seq, class Y, class Slot>
inline __attribute__((always_inline)) void packs(const Y& y, const Slot& slot)
{
    const auto out  = [&](std::uint32_t s) { return llk::l1_tensor<tile, TILES * tile, out_format>(slot(s)); };
    const auto half = [&](std::uint32_t s) { return llk::l1_tensor<tile, TILES * tile, DataFormat::Float16_b>(slot(s)); };
    const auto one  = [&](std::uint32_t s) { return llk::l1_tensor<tile, tile, out_format>(slot(s)); };
    if constexpr (Seq == 0)
    {
        if constexpr (issued(0))
        {
            llk::pack(y, out(0));
        }
        if constexpr (issued(1))
        {
            llk::pack(y, half(1));
        }
        if constexpr (issued(2))
        {
            llk::pack(y, out(2));
        }
        if constexpr (issued(3))
        {
            llk::pack(y, half(3));
        }
    }
    else if constexpr (Seq == 1)
    {
        if constexpr (issued(0))
        {
            llk::pack(y, out(0));
        }
        if constexpr (issued(1))
        {
            llk::pack<relu>(y, out(1));
        }
        if constexpr (issued(2))
        {
            llk::pack(y, out(2));
        }
        if constexpr (issued(3))
        {
            llk::pack<relu>(y, out(3));
        }
    }
    else
    {
        if constexpr (issued(0))
        {
            llk::pack(y, out(0));
        }
        if constexpr (issued(1))
        {
            llk::pack(llk::tile(y, TILES - 1), one(1));
        }
        if constexpr (issued(2))
        {
            llk::pack(y, out(2));
        }
        if constexpr (issued(3))
        {
            llk::pack(llk::tile(y, 0), one(3));
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    using AccRing = llk::DestRing<acc_spec>;
    const auto x  = llk::Tensor<x_spec>(params.buffer_A[0]);
    for (std::uint32_t round = 0; round < ROUNDS; round++)
    {
        const auto slot = [&](std::uint32_t s) { return params.buffer_Res[TILES * (SLOTS * round + s)]; };
        const auto y    = llk::copy(x, llk::reserve_back<AccRing>());
        packs<SEQ>(y, slot);
        llk::release(y);
    }
}
