// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_ops.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "experimental/llk_custom_mm_common.h"
#include "experimental/llk_unpack_custom_mm_common.h"
#include "hal/cfg.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/scalar.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib
{

// Tile descriptor write through a GPR; the recorded NOP after it covers the WRCFG latency.
template <std::uint32_t Gpr>
inline __attribute__((always_inline)) void compressed_custom_mm_write_tile_descriptor()
{
    namespace cfg          = hal::cfg;
    constexpr auto TileDsc = cfg::Thcon[cfg::Reg0].TileDescriptor;
    cfg::write<cfg::Access::TensixCfgUnit, TileDsc.InDataFormat, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Deferred>(hal::gpr<Gpr>());
}

inline __attribute__((always_inline)) void compressed_custom_mm_clr_srca_stall()
{
    hal::unpack::Unpacker0.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
}

// One format's recorded sequence: CLR_SRC stall, tile descriptor, NOP, UNPACR SrcA, CFGSHIFTMASK (scratch_sel), NOP,
// the two SrcB faces.
template <std::uint32_t Gpr, hal::cfg::ScratchSec Scratch>
inline __attribute__((always_inline)) void compressed_custom_mm_record_format()
{
    compressed_custom_mm_clr_srca_stall();
    compressed_custom_mm_write_tile_descriptor<Gpr>();
    hal::nop::thread();
    hal::run(custom_mm_unpack_a);
    hal::cfg::add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S0, Scratch, hal::cfg::WrcfgCompletion::Wait>();
    hal::run(custom_mm_unpack_b_face0);
    hal::run(custom_mm_unpack_b_face1);
}

} // namespace hal_lib

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32]
// in1 tile shape: [32, 32]
// rt_dim: 1
// ct_dim: any integer from 1 to 64, as long as the ct_dim output tiles fit in the DEST sync region
//         (custom_mm_tile_rows of the CustomMmDestLayout each); nothing else bounds it
// kt_dim: any integer of 1 or more; above CUSTOM_MM_MAX_KT_PER_WALK it is unpacked as several SrcB face walks
// fidelity: LoFi only
// throttle: not supported

inline void _llk_unpack_AB_compressed_custom_mm_mop_config_()
{
    hal::replay::record<hal::replay::BufferRange {0 /*start*/, 25 /*count*/}>(
        []
        {
            // Bfp8
            hal_lib::compressed_custom_mm_record_format<p_gpr_unpack::PERF_UNPACK_NUM_TILES_3, hal::cfg::ScratchSec::S0>();
            // Bfp4
            hal_lib::compressed_custom_mm_record_format<p_gpr_unpack::PERF_UNPACK_NUM_TILES_2, hal::cfg::ScratchSec::S1>();
            // Bfp2
            hal_lib::compressed_custom_mm_record_format<p_gpr_unpack::PERF_UNPACK_NUM_TILES_1, hal::cfg::ScratchSec::S2>();
            hal_lib::compressed_custom_mm_clr_srca_stall();
        });
}

/**
 * @brief Configure the unpack thread for a compressed custom_mm block matmul, whose weight tiles each carry their own
 *        BFP format.
 *
 * Records the per-format unpack sequences into the replay buffer, sets the unpacker X ends, and loads the per-format
 * SrcA tile-size increments (SCRATCH_SEC0-2) and tile descriptors (GPRs PERF_UNPACK_NUM_TILES_1-3) the execute uses.
 *
 * @tparam transpose: Transpose the SrcA read, values = <true/false>
 * @tparam clear_src: Zero both SrcB banks once here, values = <true/false>. Power only. No default: it must match the
 *                    clear_src of the math init, which gives back the first cleared bank.
 * @param unpB_face_r_dim: Activation rows per face, 1, 2, 4 or 8. Sets unpacker 1's X end.
 * @note Call this before @ref _llk_unpack_AB_compressed_custom_mm_ or
 *       @ref _llk_unpack_AB_compressed_custom_mm_walks_, and again after any other op has run, in particular one
 *       that writes SrcB, SCRATCH_SEC0-2 or those GPRs (a custom_mm execute rewrites SCRATCH_SEC0/1): the execute
 *       relies on all of them and sets none.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_init_.
 */
template <bool transpose, bool clear_src>
inline void _llk_unpack_AB_compressed_custom_mm_init_(const std::uint32_t unpB_face_r_dim)
{
    namespace hcfg = hal::cfg;
    namespace adc  = hal::counters::adc;

    // Within-face transpose on or off: one RMWCIB with a compile-time value.
    hcfg::write<hcfg::Access::TensixCfgUnit, hcfg::Thcon[hcfg::Reg2].Haloize_mode, hcfg::Sec::S0, (transpose ? 1u : 0u)>();

    constexpr std::uint32_t unpA_x_end = TILE_NUM_FACES * FACE_R_DIM * FACE_C_DIM - 1;
    const std::uint32_t unpB_x_end     = unpB_face_r_dim * FACE_C_DIM - 1;
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>()>();
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());

    _llk_unpack_AB_compressed_custom_mm_mop_config_();

    if constexpr (clear_src)
    {
        // Zero both SrcB banks: only unpB_face_r_dim rows per face are unpacked, so the FPU multiplies zeros in the
        // rest (power only). One bank at a time: the first clear hands its bank to math, whose init gives it back,
        // and the second clear waits for that and zeroes the other bank.
        hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
        hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
    }

    hal_lib::custom_mm_reset_unpack_counters();

    // These are RISC-V stores, so they can overtake unpacks still queued from the previous op (e.g. a
    // tilize whose CFGSHIFTMASK reads SCRATCH_SEC0); wait for its contexts to retire first.
    hal_lib::wait_for_next_context(1);

    hcfg::write<hcfg::Access::MMIO, hcfg::Scratch::val, hcfg::Sec::S0>(68);
    hcfg::write<hcfg::Access::MMIO, hcfg::Scratch::val, hcfg::Sec::S1>(36);
    hcfg::write<hcfg::Access::MMIO, hcfg::Scratch::val, hcfg::Sec::S2>(20);
    hal::scalar::set<hal::scalar::Access::MMIO>(hal::gpr<p_gpr_unpack::PERF_UNPACK_NUM_TILES_3>(), 0x10 | static_cast<std::uint32_t>(DataFormat::Bfp8_b));
    hal::scalar::set<hal::scalar::Access::MMIO>(hal::gpr<p_gpr_unpack::PERF_UNPACK_NUM_TILES_2>(), 0x10 | static_cast<std::uint32_t>(DataFormat::Bfp4_b));
    hal::scalar::set<hal::scalar::Access::MMIO>(hal::gpr<p_gpr_unpack::PERF_UNPACK_NUM_TILES_1>(), 0x10 | static_cast<std::uint32_t>(DataFormat::Bfp2_b));
}

constexpr hal::Operation get_replay_insn_for_combo(const std::uint8_t combo)
{
    std::uint8_t prev = combo & 0b11;
    std::uint8_t curr = (combo >> 3) & 0b11;

    bool use_b         = (combo >> 2) & 0b1;
    bool need_reconfig = prev != curr;
    bool need_stall    = need_reconfig && (prev == 1 || curr == 1);

    std::uint32_t start_idx    = curr == 3 ? 0 : curr == 2 ? 8 : 16;
    std::uint32_t start_offset = 3;
    std::uint32_t replay_len   = 3;

    if (use_b)
    {
        replay_len += 2;
    }
    if (need_reconfig)
    {
        start_offset -= 2;
        replay_len += 2;
    }
    if (need_stall)
    {
        start_offset -= 1;
        replay_len += 1;
    }

    if (curr == 0)
    {
        if (use_b)
        {
            return hal::replay::get_operation(hal::replay::BufferRange {22 /*start*/, need_stall ? 3u : 2u});
        }
        else
        {
            return need_stall ? hal::replay::get_operation(hal::replay::BufferRange {24 /*start*/, 1 /*count*/}) : hal::nop::thread_operation();
        }
    }

    return hal::replay::get_operation(hal::replay::BufferRange {start_idx + start_offset, replay_len});
}

// Replay instruction per metadata combo: a tile's use_b and format bits above the previous tile's 2-bit format.
// inline: its own .rodata section, as a function-local static gets; in the shared .rodata, layout shifts the cycles
inline constexpr hal::Operation COMPRESSED_CUSTOM_MM_FMTABLE[32] = {
    get_replay_insn_for_combo(0b000'00), // 0b000'00 zero to zero
    get_replay_insn_for_combo(0b000'01), // 0b000'01 bfp2 to zero
    get_replay_insn_for_combo(0b000'10), // 0b000'10 bfp4 to zero
    get_replay_insn_for_combo(0b000'11), // 0b000'11 bfp8 to zero

    get_replay_insn_for_combo(0b001'00), // 0b001'00 zero to zero with b
    get_replay_insn_for_combo(0b001'01), // 0b001'01 bfp2 to zero with b
    get_replay_insn_for_combo(0b001'10), // 0b001'10 bfp4 to zero with b
    get_replay_insn_for_combo(0b001'11), // 0b001'11 bfp8 to zero with b

    get_replay_insn_for_combo(0b010'00), // 0b010'00 zero to bfp2
    get_replay_insn_for_combo(0b010'01), // 0b010'01 bfp2 to bfp2
    get_replay_insn_for_combo(0b010'10), // 0b010'10 bfp4 to bfp2
    get_replay_insn_for_combo(0b010'11), // 0b010'11 bfp8 to bfp2

    get_replay_insn_for_combo(0b011'00), // 0b011'00 zero to bfp2 with b
    get_replay_insn_for_combo(0b011'01), // 0b011'01 bfp2 to bfp2 with b
    get_replay_insn_for_combo(0b011'10), // 0b011'10 bfp4 to bfp2 with b
    get_replay_insn_for_combo(0b011'11), // 0b011'11 bfp8 to bfp2 with b

    get_replay_insn_for_combo(0b100'00), // 0b100'00 zero to bfp4
    get_replay_insn_for_combo(0b100'01), // 0b100'01 bfp2 to bfp4
    get_replay_insn_for_combo(0b100'10), // 0b100'10 bfp4 to bfp4
    get_replay_insn_for_combo(0b100'11), // 0b100'11 bfp8 to bfp4

    get_replay_insn_for_combo(0b101'00), // 0b101'00 zero to bfp4 with b
    get_replay_insn_for_combo(0b101'01), // 0b101'01 bfp2 to bfp4 with b
    get_replay_insn_for_combo(0b101'10), // 0b101'10 bfp4 to bfp4 with b
    get_replay_insn_for_combo(0b101'11), // 0b101'11 bfp8 to bfp4 with b

    get_replay_insn_for_combo(0b110'00), // 0b110'00 zero to bfp8
    get_replay_insn_for_combo(0b110'01), // 0b110'01 bfp2 to bfp8
    get_replay_insn_for_combo(0b110'10), // 0b110'10 bfp4 to bfp8
    get_replay_insn_for_combo(0b110'11), // 0b110'11 bfp8 to bfp8

    get_replay_insn_for_combo(0b111'00), // 0b111'00 zero to bfp8 with b
    get_replay_insn_for_combo(0b111'01), // 0b111'01 bfp2 to bfp8 with b
    get_replay_insn_for_combo(0b111'10), // 0b111'10 bfp4 to bfp8 with b
    get_replay_insn_for_combo(0b111'11), // 0b111'11 bfp8 to bfp8 with b
};

// COMPRESSED_CUSTOM_MM_FMTABLE index: a tile's 3 bits above the previous tile's 2-bit format
constexpr std::uint32_t COMPRESSED_CUSTOM_MM_META_COMBO_MASK = 0b11111;

// Largest kt_dim _llk_unpack_AB_compressed_custom_mm_ takes; _llk_unpack_AB_compressed_custom_mm_walks_ takes over above
constexpr std::uint32_t COMPRESSED_CUSTOM_MM_MAX_KT_ONE_WALK = 254;

/**
 * @brief Unpack a kt_dim x ct_dim block of compressed weight tiles into SrcA and the matching activation tiles into
 *        SrcB, switching the SrcA format per tile as the metadata says.
 *
 * Runs one SrcB face walk and takes at most COMPRESSED_CUSTOM_MM_MAX_KT_ONE_WALK k-tiles;
 * @ref _llk_unpack_AB_compressed_custom_mm_walks_ takes any kt_dim.
 *
 * @param base_address_a: L1 address of the compressed weight stream (SrcA), in the 16-byte-word encoding of
 *                        L1_ADDRESS(). Tiles are packed back to back at their own format's size; zero tiles take no
 *                        space.
 * @param base_address_b: L1 address of the activations (SrcB), in the same encoding.
 * @param base_address_meta: Byte address of the per-tile metadata, read by the RISC-V (so not L1_ADDRESS()). Each
 *                           word holds 10 tiles: the previous tile's format in bits 1:0, then per tile a use_b bit
 *                           and a 2-bit format (0 zero, 1 bfp2, 2 bfp4, 3 bfp8). use_b unpacks the next activation
 *                           tile and is set once in each k-tile's ct_dim tiles, on the first.
 * @param kt_dim: Inner dimension in tiles, 1 to COMPRESSED_CUSTOM_MM_MAX_KT_ONE_WALK.
 * @param ct_dim: Output width in tiles, 1 to 64; DEST capacity bounds it, see @ref _llk_math_compressed_custom_mm_.
 * @note Call @ref _llk_unpack_AB_compressed_custom_mm_init_ first.
 * @note Every call ends on the to/from-bfp2 format stall, so the next call's metadata can start from the
 *       previous-format sentinel (0) without encoding one.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_.
 */
inline void _llk_unpack_AB_compressed_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1)
{
    LLK_ASSERT(
        kt_dim >= 1 && kt_dim <= COMPRESSED_CUSTOM_MM_MAX_KT_ONE_WALK, "compressed custom_mm: kt_dim must be 1 to 254; larger needs the SrcB walk split");

    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;

    const hal::cfg::StateBank bank = hal::cfg::state_bank();
    const std::uint32_t address_a  = base_address_a;
    const std::uint32_t address_b  = base_address_b;
    const std::uint32_t full_iters = (kt_dim * ct_dim) / 10;
    const std::uint32_t rem_iters  = (kt_dim * ct_dim) % 10;
    const std::uint32_t* meta_ptr  = reinterpret_cast<const std::uint32_t*>(base_address_meta);

    hal_lib::wait_for_next_context(1);
    hal_lib::reset_config_context();

    bank.write<hcfg::Unpacker[0].Cntx[0].Base, hcfg::Sec::S0>(address_a);
    bank.write<hcfg::Unpacker[1].Cntx[0].Base, hcfg::Sec::S0>(address_b);

    // semaphore_post(semaphore::UNPACK_SYNC): MMIO
    sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

    sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

    for (std::uint32_t i = 0; i < full_iters; ++i)
    {
        std::uint32_t meta = meta_ptr[i];

        std::uint32_t idx0 = (meta >> 0) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx1 = (meta >> 3) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx2 = (meta >> 6) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx3 = (meta >> 9) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx4 = (meta >> 12) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx5 = (meta >> 15) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx6 = (meta >> 18) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx7 = (meta >> 21) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx8 = (meta >> 24) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        std::uint32_t idx9 = (meta >> 27) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;

        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx0]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx1]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx2]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx3]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx4]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx5]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx6]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx7]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx8]);
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx9]);
    }
    std::uint32_t meta = meta_ptr[full_iters];
    for (std::uint32_t i = 0; i < rem_iters; ++i)
    {
        std::uint32_t idx0 = (meta >> 0) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
        hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx0]);
        meta >>= 3;
    }

    sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

    // The to/from bfp2 stall is encoded per tile only within a call; the first tile's prev format is a
    // metadata sentinel, not the last format of the previous call, so always end on the stall. It only has
    // to precede the next call's unpacks, so it goes after the SEMGET to keep it out of the context handshake.
    hal_lib::compressed_custom_mm_clr_srca_stall();

    hal_lib::wait_for_next_context(1);
    hal_lib::reset_config_context();

    hal_lib::custom_mm_reset_unpack_counters();
}

/**
 * @brief Unpack a kt_dim x ct_dim block like @ref _llk_unpack_AB_compressed_custom_mm_, for any kt_dim.
 *
 * Up to COMPRESSED_CUSTOM_MM_MAX_KT_ONE_WALK k-tiles it runs that function. Above, it splits kt_dim into
 * ceil(kt_dim / CUSTOM_MM_MAX_KT_PER_WALK) SrcB face walks whose lengths differ by at most one, like
 * @ref _llk_unpack_AB_custom_mm_run_. Each walk sets the SrcB base, waits for its UNPACRs to issue and resets the
 * counters. The SrcA base and the metadata stream carry over, so a walk can start partway through a metadata word.
 *
 * @param base_address_a: L1 address of the compressed weight stream (SrcA), as for
 *                        @ref _llk_unpack_AB_compressed_custom_mm_.
 * @param base_address_b: L1 address of the activations (SrcB), in the same encoding.
 * @param base_address_meta: Byte address of the per-tile metadata, laid out as for
 *                           @ref _llk_unpack_AB_compressed_custom_mm_.
 * @param tile_size_b: L1 stride between activation k-tiles, in 16-byte words: the dense stride the counters step,
 *                     two in0 faces (4 * face_r_dim words for 16-bit in0). It places the walks after the first, so
 *                     it has no effect up to CUSTOM_MM_MAX_KT_PER_WALK k-tiles.
 * @param kt_dim: Inner dimension in tiles, 1 or more.
 * @param ct_dim: Output width in tiles, 1 to 64; DEST capacity bounds it, see @ref _llk_math_compressed_custom_mm_.
 * @note Call @ref _llk_unpack_AB_compressed_custom_mm_init_ first.
 * @note Every call ends on the to/from-bfp2 format stall, like @ref _llk_unpack_AB_compressed_custom_mm_.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_.
 */
inline void _llk_unpack_AB_compressed_custom_mm_walks_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t base_address_meta,
    const std::uint32_t tile_size_b,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim)
{
    // The single-walk function needs none of the split bookkeeping below; a compile-time kt_dim folds this choice away
    if (kt_dim <= COMPRESSED_CUSTOM_MM_MAX_KT_ONE_WALK)
    {
        _llk_unpack_AB_compressed_custom_mm_(base_address_a, base_address_b, base_address_meta, kt_dim, ct_dim);
        return;
    }

    constexpr std::uint32_t tiles_per_meta_word = 10;
    constexpr std::uint32_t meta_bits_per_tile  = 3;

    // Issue the unpacks of num_tiles consecutive tiles of one metadata word; the first tile is in the low bits of meta
    const auto issue_tiles = [](std::uint32_t meta, const std::uint32_t num_tiles)
    {
        for (std::uint32_t i = 0; i < num_tiles; ++i)
        {
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[meta & COMPRESSED_CUSTOM_MM_META_COMBO_MASK]);
            meta >>= meta_bits_per_tile;
        }
    };

    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;

    const hal::cfg::StateBank bank = hal::cfg::state_bank();

    // The metadata stream carries across walks: meta_ptr is the word of the next tile and meta_slot its slot in it
    const std::uint32_t* meta_ptr = reinterpret_cast<const std::uint32_t*>(base_address_meta);
    std::uint32_t meta_slot       = 0;

    // Split kt_dim into near-equal walks; the first kt_dim % num_walks take one extra k-tile
    const std::uint32_t num_walks  = (kt_dim + CUSTOM_MM_MAX_KT_PER_WALK - 1) / CUSTOM_MM_MAX_KT_PER_WALK;
    const std::uint32_t base_kt    = kt_dim / num_walks;
    const std::uint32_t long_walks = kt_dim % num_walks;

    hal_lib::wait_for_next_context(1);
    hal_lib::reset_config_context();

    // Program the SrcA base once; CFGSHIFTMASK advances it across all walks
    bank.write<hcfg::Unpacker[0].Cntx[0].Base, hcfg::Sec::S0>(base_address_a);

    std::uint32_t walk_kt = 0;
    std::uint32_t walk    = 0;
    for (std::uint32_t walk_start = 0; walk_start < kt_dim; walk_start += walk_kt, walk++)
    {
        walk_kt = base_kt + (walk < long_walks ? 1 : 0);

        // Program the SrcB base for this walk; the counters advance it within the walk
        bank.write<hcfg::Unpacker[1].Cntx[0].Base, hcfg::Sec::S0>(base_address_b + walk_start * tile_size_b);

        // semaphore_post(semaphore::UNPACK_SYNC): MMIO
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        std::uint32_t tiles_left = walk_kt * ct_dim;

        // Finish the metadata word the previous walk stopped in
        if (meta_slot != 0)
        {
            const std::uint32_t slots_left = tiles_per_meta_word - meta_slot;
            const std::uint32_t num_tiles  = tiles_left < slots_left ? tiles_left : slots_left;
            issue_tiles(*meta_ptr >> (meta_slot * meta_bits_per_tile), num_tiles);
            tiles_left -= num_tiles;
            meta_slot += num_tiles;
            if (meta_slot == tiles_per_meta_word)
            {
                meta_slot = 0;
                ++meta_ptr;
            }
        }

        // Whole metadata words
        for (; tiles_left >= tiles_per_meta_word; tiles_left -= tiles_per_meta_word, ++meta_ptr)
        {
            const std::uint32_t meta = *meta_ptr;

            const std::uint32_t idx0 = (meta >> 0) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx1 = (meta >> 3) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx2 = (meta >> 6) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx3 = (meta >> 9) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx4 = (meta >> 12) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx5 = (meta >> 15) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx6 = (meta >> 18) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx7 = (meta >> 21) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx8 = (meta >> 24) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;
            const std::uint32_t idx9 = (meta >> 27) & COMPRESSED_CUSTOM_MM_META_COMBO_MASK;

            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx0]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx1]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx2]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx3]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx4]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx5]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx6]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx7]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx8]);
            hal::run(COMPRESSED_CUSTOM_MM_FMTABLE[idx9]);
        }

        // Start of the metadata word this walk stops in. Any tiles left here start a word: the block above only
        // leaves meta_slot nonzero when it ran out of tiles.
        if (tiles_left != 0)
        {
            issue_tiles(*meta_ptr, tiles_left);
            meta_slot = tiles_left;
        }

        // Wait until every UNPACR of this walk has issued
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        if (walk_start + walk_kt == kt_dim)
        {
            // The to/from bfp2 stall is encoded per tile only within a call; the first tile's prev format is a
            // metadata sentinel, not the last format of the previous call, so always end on the stall. It only has
            // to precede the next call's unpacks, so it goes after the SEMGET to keep it out of the context
            // handshake. Walks of one call need none between them: the metadata carries the format across.
            hal_lib::compressed_custom_mm_clr_srca_stall();
        }

        // Wait for all contexts to be free
        hal_lib::wait_for_next_context(1);
        hal_lib::reset_config_context();

        // Reset counters at the end of each walk
        hal_lib::custom_mm_reset_unpack_counters();
    }
}
