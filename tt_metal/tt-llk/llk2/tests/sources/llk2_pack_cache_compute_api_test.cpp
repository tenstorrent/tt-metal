// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Compute API test: back-to-back packs of one Dest tensor whose Plans differ in a single field, so that a pack that
// wrongly reused the packer's configuration (llk_lib/pack.h, pack_configure_once) writes what the previous pack's
// configuration says. Based on the opt.pack verifier's adversarial kernel (evidence/opt.pack/verify/adv/kernels/
// pack_cache_adv.cpp).
//
// Every round copies x into a Dest tensor y of 2 tiles (one tile row) and packs it into SLOTS slots of 2 tiles each in
// the output, round r's slot s at tile 2 * (SLOTS * r + s). The rounds alternate the Dest ring's two sections. SEQ:
//   0  formats: OUT, OTHER, OUT, OTHER, with OUT = PACK_OUT and OTHER the 8-bit integer format of the other signedness
//      (Int8 <-> UInt8: one format_id, configured differently: Read_unsigned). Both are 1 byte a datum with no
//      exponent section, so OTHER fits an OUT slot and the host compares the bytes.
//   1  ReLU: on, off, on, on (the last one a reuse of the same Plan).
//   2  L1 accumulation: slot 1 off (y), slot 0 off then on (2y), slot 1 off again (y; a stale On would give 2y).
//   3  repeat: the same Plan four times (every pack but a round's first follows a pack of the same Plan): a hit
//      does not reset the packers' address counters (llk_lib/pack.h, "The address counters on a hit"), so a
//      counter an execute left moved shows as a slot that differs from the first. PACK_OUT Float16_b / Float32 packs
//      in the block form, Bfp8_b in the per-tile form.
//   4  dest row GPR: the pack thread first sets the GPR execute writes the Dest row through to 0xffff0000 and forgets
//      the packer's configuration (what other pack-thread code that writes it must do), then the same Plan four
//      times. execute writes only the GPR's low half; configure (the miss) writes the high half 0
//      (llk_lib/pack.h, pack_configure_dest_row_high), so every slot is still x.
//   5  tile counts: the same configuration at alternating tile counts, y (2 tiles) and one tile of y, so every pack
//      but the round's first takes the other-tile-count path (pack_configure_tile_count_outlined: the block form
//      rewrites only the MOP's outer loop count, the per-tile form nothing). The kernel's first pack is the one-tile
//      one, so a MOP left at its count would cut every later 2-tile pack short. Slot 0 tile 0: y's tile 1; slot 1:
//      y; slot 2 tile 0: y's tile 0; slot 3: y. PACK_OUT Float16_b / Float32: block form; Bfp8_b: per-tile form.
//   6  tiny repeat: the same tiny Plan four times: y (2 Dest tiles) packed to two 1x32 L1 tiles (row 0 of each Dest
//      tile) per slot. As 3, a hit does not reset the address counters, so a tiny execute that leaves one moved (the
//      tiny form steps Z, one Dest face at a time) shows as a slot that differs from the first.
//   7  tile count: 1 tile (tile 0 of y), 2 tiles, 1 tile, 2 tiles: Plans that differ only in the tile count. A
//      configure cache that ignored the tile count would run the 2-tile pack with the 1-tile MOP of the kernel's
//      first pack (tile 1 of the 2-tile slots never written). The 1-tile pack comes first: the other order would
//      only write a 1-tile slot's unused second tile.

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
constexpr DataFormat other_format = out_format == DataFormat::UInt8 ? DataFormat::Int8 : DataFormat::UInt8;
constexpr std::uint32_t tile      = llk::default_tile_dim;
constexpr std::uint32_t tiles     = 2;

inline constexpr auto& x_spec     = llk::l1_spec<tile, tiles * tile, x_format>;
inline constexpr auto& acc_spec   = llk::dst_spec<tile, tiles * tile, llk::kernel_dest_format>;
constexpr std::uint32_t tiny_rows = 1; // SEQ 6: 1x32 L1 tiles

constexpr llk::pack_modifiers relu {.relu = true};
constexpr llk::pack_modifiers added {.l1_acc = llk::Toggle::On};

/// Round's packs of y; slot(s) is the byte address of slot s. A template, so that only SEQ's branch is instantiated
/// (L1 accumulation and the integer formats do not go together). l1_tensor, not Tensor<spec>: inside a template body
/// the SFPI compiler refuses a reference spec as a template argument.
template <std::uint32_t Seq, class Y, class Slot>
inline __attribute__((always_inline)) void packs(const Y& y, const Slot& slot)
{
    const auto out = [&](std::uint32_t s) { return llk::l1_tensor<tile, tiles * tile, out_format>(slot(s)); };
    if constexpr (Seq == 0)
    {
        llk::pack(y, out(0));
        llk::pack(y, llk::l1_tensor<tile, tiles * tile, other_format>(slot(1)));
        llk::pack(y, out(2));
        llk::pack(y, llk::l1_tensor<tile, tiles * tile, other_format>(slot(3)));
    }
    else if constexpr (Seq == 1)
    {
        llk::pack<relu>(y, out(0));
        llk::pack(y, out(1));
        llk::pack<relu>(y, out(2));
        llk::pack<relu>(y, out(3));
    }
    else if constexpr (Seq == 5)
    {
        const auto one = [&](std::uint32_t s) { return llk::l1_tensor<tile, tile, out_format>(slot(s)); };
        llk::pack(llk::tile(y, 1), one(0));
        llk::pack(y, out(1));
        llk::pack(llk::tile(y, 0), one(2));
        llk::pack(y, out(3));
    }
    else if constexpr (Seq == 6)
    {
        for (std::uint32_t s = 0; s < SLOTS; s++)
        {
            llk::pack(y, llk::l1_tensor<tiny_rows, tiles * tile, out_format, tiny_rows, tile>(slot(s)));
        }
    }
    else if constexpr (Seq == 7)
    {
        for (std::uint32_t s = 0; s < SLOTS; s += 2)
        {
            llk::pack(llk::tile(y, 0), llk::l1_tensor<tile, tile, out_format>(slot(s)));
            llk::pack(y, out(s + 1));
        }
    }
    else if constexpr (Seq == 3 || Seq == 4)
    {
        if constexpr (Seq == 4 && llk::runs_on<llk::Thread::Pack>)
        {
            hal::scalar::set<0xffff0000u>(hal::gpr<llk::platform::gpr_map::pack::scratch0>());
            llk::llk_lib::pack_forget_configuration();
        }
        for (std::uint32_t s = 0; s < SLOTS; s++)
        {
            llk::pack(y, out(s));
        }
    }
    else
    {
        llk::pack(y, out(1));
        llk::pack(y, out(0));
        llk::pack<added>(y, out(0));
        llk::pack(y, out(1));
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
    using AccRing = llk::DestRing<acc_spec>;
    const auto x  = llk::Tensor<x_spec>(params.buffer_A[0]);
    for (std::uint32_t round = 0; round < ROUNDS; round++)
    {
        const auto slot = [&](std::uint32_t s) { return params.buffer_Res[tiles * (SLOTS * round + s)]; };
        const auto y    = llk::copy(x, llk::reserve_back<AccRing>());
        packs<SEQ>(y, slot);
        llk::release(y);
    }
}
