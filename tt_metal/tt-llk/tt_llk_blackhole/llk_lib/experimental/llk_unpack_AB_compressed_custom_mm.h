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

// A whole [32, 32] activation tile into SrcB rows 0 to 63 with one transfer, set dvalid. CH0 Y += 2 and CH0 Z += 2
// step L1 over its four faces to the next tile. SrcB is written from row 0 every time, so no CH1 counter moves.
inline constexpr hal::Operation compressed_custom_mm_unpack_b_full_tile = hal::unpack::Unpacker1.operation().transfer(hal::unpack::Transfer {
    .increments = {.channel0 = {.y = 2, .z = 2}},
    .context    = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff    = hal::unpack::SrcHandoff::FlipAndSetDataValid,
});

// The SrcB unpack of one activation tile. Two replay slots for either tile type, so the offsets that
// get_replay_insn_for_combo computes hold for both: a [32, 32] tile pads its single transfer with a NOP.
template <bool FullIn0>
inline __attribute__((always_inline)) void compressed_custom_mm_unpack_b()
{
    if constexpr (FullIn0)
    {
        hal::run(compressed_custom_mm_unpack_b_full_tile);
        hal::nop::thread();
    }
    else
    {
        hal::run(custom_mm_unpack_b_face0);
        hal::run(custom_mm_unpack_b_face1);
    }
}

// One format's recorded sequence: CLR_SRC stall, tile descriptor, NOP, UNPACR SrcA, CFGSHIFTMASK (scratch_sel), NOP,
// the SrcB unpack of the activation tile.
template <std::uint32_t Gpr, hal::cfg::ScratchSec Scratch, bool FullIn0>
inline __attribute__((always_inline)) void compressed_custom_mm_record_format()
{
    compressed_custom_mm_clr_srca_stall();
    compressed_custom_mm_write_tile_descriptor<Gpr>();
    hal::nop::thread();
    hal::run(custom_mm_unpack_a);
    hal::cfg::add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S0, Scratch, hal::cfg::WrcfgCompletion::Wait>();
    compressed_custom_mm_unpack_b<FullIn0>();
}

} // namespace hal_lib

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32], or [32, 32] with full_in0
// in1 tile shape: [32, 32]
// rt_dim: any integer of 1 or more, as long as the rt_dim * ct_dim output tiles fit in the DEST sync region
// ct_dim: any integer from 1 to 64, with the same DEST bound (custom_mm_tile_rows of the CustomMmDestLayout per
//         output tile); nothing else bounds it
// kt_dim: even number from 2 to 254 (inclusive); one SrcB face walk covers at most 255 k-tiles. With full_in0 from 2
//         to COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM
// fidelity: LoFi only
// throttle: not supported
//
// in0 is [rt_dim, kt_dim] tiles in row-major order and the output [rt_dim, ct_dim] tiles. The block is done one in0
// tile-row at a time: every row is a pass over the whole weight stream, so an in0 tile is unpacked once and a weight
// tile rt_dim times. A [32, 32] in0 tile puts 32 activation rows behind one weight unpack, four times what a short
// tile reaches, so prefer it to rows of short tiles.
// The execute with rt_dim takes the L1 distance between the tile-rows from its caller. A caller that splits K over
// several calls passes a part of every row per call, and the rows stay a whole row apart.

// Most k-tiles one SrcB base address covers with [32, 32] in0 tiles: every tile steps the 8-bit Y and Z counters of
// the L1 face walk by two, so tile 127 is the last that starts in range.
constexpr std::uint32_t COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM = 128;

/**
 * @brief Record the unpack sequence of every weight format, each ending on the SrcB unpack of one activation tile.
 *
 * @tparam full_in0: The activation (SrcB) tiles are [32, 32], values = <true/false>.
 */
template <bool full_in0>
inline void _llk_unpack_AB_compressed_custom_mm_mop_config_()
{
    hal::replay::record<hal::replay::BufferRange {0 /*start*/, 25 /*count*/}>(
        []
        {
            // Bfp8
            hal_lib::compressed_custom_mm_record_format<p_gpr_unpack::PERF_UNPACK_NUM_TILES_3, hal::cfg::ScratchSec::S0, full_in0>();
            // Bfp4
            hal_lib::compressed_custom_mm_record_format<p_gpr_unpack::PERF_UNPACK_NUM_TILES_2, hal::cfg::ScratchSec::S1, full_in0>();
            // Bfp2
            hal_lib::compressed_custom_mm_record_format<p_gpr_unpack::PERF_UNPACK_NUM_TILES_1, hal::cfg::ScratchSec::S2, full_in0>();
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
 * @tparam transpose: Transpose the SrcA read, values = <true/false>. Not with full_in0, as in the math init.
 * @tparam clear_src: Zero both SrcB banks once here, values = <true/false>. Power only. No default: it must match the
 *                    clear_src of the math init, which gives back the first cleared bank.
 * @tparam full_in0: The activation (SrcB) tiles are [32, 32], values = <true/false>; false is [{1, 2, 4, 8}, 32].
 *                   Must match the execute and both math calls.
 * @param unpB_face_r_dim: Activation rows per face: 1, 2, 4 or 8, and with full_in0 always FACE_R_DIM. Sets
 *                         unpacker 1's X end.
 * @note Call this before @ref _llk_unpack_AB_compressed_custom_mm_, and again after any other op has run, in
 *       particular one that writes SrcB, SCRATCH_SEC0-2 or those GPRs (a custom_mm execute rewrites SCRATCH_SEC0/1):
 *       the execute relies on all of them and sets none.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_init_.
 */
template <bool transpose, bool clear_src, bool full_in0 = false>
inline void _llk_unpack_AB_compressed_custom_mm_init_(const std::uint32_t unpB_face_r_dim)
{
    namespace hcfg = hal::cfg;
    namespace adc  = hal::counters::adc;

    // The math walk of a [32, 32] in0 tile takes the in1 faces as they are stored, see the math init.
    static_assert(!full_in0 || !transpose, "compressed custom_mm: a [32, 32] in0 tile has no transpose");
    if constexpr (full_in0)
    {
        LLK_ASSERT(unpB_face_r_dim == FACE_R_DIM, "compressed custom_mm: a [32, 32] in0 tile has 16-row faces");
    }
    else
    {
        // The walk of a short in0 tile takes two faces per tile and multiplies at most 8 rows of each. A taller face
        // would give a wrong result without a hang.
        LLK_ASSERT(
            unpB_face_r_dim == 1 || unpB_face_r_dim == 2 || unpB_face_r_dim == 4 || unpB_face_r_dim == 8,
            "compressed custom_mm: a short in0 tile has 1, 2, 4 or 8 rows per face, a [32, 32] in0 tile needs full_in0");
    }

    // Within-face transpose on or off: one RMWCIB with a compile-time value.
    hcfg::write<hcfg::Access::TensixCfgUnit, hcfg::Thcon[hcfg::Reg2].Haloize_mode, hcfg::Sec::S0, (transpose ? 1u : 0u)>();

    constexpr std::uint32_t unpA_x_end = TILE_NUM_FACES * FACE_R_DIM * FACE_C_DIM - 1;
    // A short in0 tile is unpacked one face per transfer, a [32, 32] one whole.
    constexpr std::uint32_t unpB_faces_per_transfer = full_in0 ? TILE_NUM_FACES : 1;
    const std::uint32_t unpB_x_end                  = unpB_faces_per_transfer * unpB_face_r_dim * FACE_C_DIM - 1;
    adc::set<adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>()>();
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());

    _llk_unpack_AB_compressed_custom_mm_mop_config_<full_in0>();

    if constexpr (clear_src)
    {
        // Zero both SrcB banks: only unpB_face_r_dim rows per face are unpacked, so the FPU multiplies zeros in the
        // rest (power only; a [32, 32] in0 tile writes every row). One bank at a time: the first clear hands its bank
        // to math, whose init gives it back, and the second clear waits for that and zeroes the other bank.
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

/**
 * @brief Unpack a kt_dim x ct_dim block of compressed weight tiles into SrcA and the matching activation tiles into
 *        SrcB, switching the SrcA format per tile as the metadata says.
 *
 * @tparam full_in0: Must match the init.
 * @param base_address_a: L1 address of the compressed weight stream (SrcA), in the 16-byte-word encoding of
 *                        L1_ADDRESS(). Tiles are packed back to back at their own format's size; zero tiles take no
 *                        space.
 * @param base_address_b: L1 address of the activations (SrcB), in the same encoding.
 * @param base_address_meta: Byte address of the per-tile metadata, read by the RISC-V (so not L1_ADDRESS()). Each
 *                           word holds 10 tiles: the previous tile's format in bits 1:0, then per tile a use_b bit
 *                           and a 2-bit format (0 zero, 1 bfp2, 2 bfp4, 3 bfp8).
 * @param kt_dim: Inner dimension in tiles, an even number from 2 to 254, and to
 *                COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM with full_in0.
 * @param ct_dim: Output width in tiles, 1 to 64; DEST capacity bounds it, see @ref _llk_math_compressed_custom_mm_.
 * @note Call @ref _llk_unpack_AB_compressed_custom_mm_init_ first.
 * @note Every call ends on the to/from-bfp2 format stall, so the next call's metadata can start from the
 *       previous-format sentinel (0) without encoding one.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_.
 */
template <bool full_in0 = false>
inline void _llk_unpack_AB_compressed_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim = 1)
{
    static constexpr hal::Operation FMTABLE[32] = {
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

    LLK_ASSERT(kt_dim <= 254, "compressed custom_mm: kt_dim above 254 needs the SrcB walk split");
    if constexpr (full_in0)
    {
        LLK_ASSERT(kt_dim <= COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM, "compressed custom_mm: more [32, 32] in0 k-tiles than one SrcB walk covers");
    }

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

        std::uint32_t idx0 = (meta >> 0) & 0b11111;
        std::uint32_t idx1 = (meta >> 3) & 0b11111;
        std::uint32_t idx2 = (meta >> 6) & 0b11111;
        std::uint32_t idx3 = (meta >> 9) & 0b11111;
        std::uint32_t idx4 = (meta >> 12) & 0b11111;
        std::uint32_t idx5 = (meta >> 15) & 0b11111;
        std::uint32_t idx6 = (meta >> 18) & 0b11111;
        std::uint32_t idx7 = (meta >> 21) & 0b11111;
        std::uint32_t idx8 = (meta >> 24) & 0b11111;
        std::uint32_t idx9 = (meta >> 27) & 0b11111;

        hal::run(FMTABLE[idx0]);
        hal::run(FMTABLE[idx1]);
        hal::run(FMTABLE[idx2]);
        hal::run(FMTABLE[idx3]);
        hal::run(FMTABLE[idx4]);
        hal::run(FMTABLE[idx5]);
        hal::run(FMTABLE[idx6]);
        hal::run(FMTABLE[idx7]);
        hal::run(FMTABLE[idx8]);
        hal::run(FMTABLE[idx9]);
    }
    std::uint32_t meta = meta_ptr[full_iters];
    for (std::uint32_t i = 0; i < rem_iters; ++i)
    {
        std::uint32_t idx0 = (meta >> 0) & 0b11111;
        hal::run(FMTABLE[idx0]);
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
 * @brief Unpack an rt_dim x kt_dim block of activation tiles into SrcB and, once per activation tile-row, the
 *        kt_dim x ct_dim block of compressed weight tiles into SrcA: one call of the one-row overload per row.
 *
 * Every row is a pass over the whole weight block and its metadata, and takes its SrcB base from the first tile of
 * the row, so the SrcB face walk does not grow with rt_dim.
 *
 * @tparam full_in0: Must match the init.
 * @param base_address_a: L1 address of the compressed weight stream (SrcA), in the 16-byte-word encoding of
 *                        L1_ADDRESS(). Every row reads it from the start.
 * @param base_address_b: L1 address of the first activation tile (SrcB) of the first row, in the same encoding. The
 *                        kt_dim tiles of a row are back to back.
 * @param base_address_meta: Byte address of the per-tile metadata of the weight block, in the layout the one-row
 *                           overload takes. Every row reads it from the start.
 * @param kt_dim: Inner dimension in tiles, an even number from 2 to 254, and to
 *                COMPRESSED_CUSTOM_MM_FULL_IN0_MAX_KT_DIM with full_in0.
 * @param ct_dim: Output width in tiles, 1 to 64; DEST capacity bounds rt_dim * ct_dim, see
 *                @ref _llk_math_compressed_custom_mm_.
 * @param rt_dim: Activation tile-rows, 1 or more.
 * @param row_stride_b: L1 distance from one activation tile-row to the next, in 16-byte words: row r starts at
 *                      base_address_b + r * row_stride_b. For activations stored in row-major (r, k) order it is the
 *                      size of a whole row. That is kt_dim tiles when this call takes whole rows, and more when the
 *                      caller splits K over several calls and this call takes kt_dim tiles of every row.
 * @note Call @ref _llk_unpack_AB_compressed_custom_mm_init_ first.
 * @note On the math thread, pair with @ref _llk_math_compressed_custom_mm_ with the same rt_dim.
 */
template <bool full_in0 = false>
inline void _llk_unpack_AB_compressed_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t base_address_meta,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t row_stride_b)
{
    LLK_ASSERT(rt_dim >= 1, "compressed custom_mm: rt_dim must be at least 1");
    for (std::uint32_t r = 0; r < rt_dim; ++r)
    {
        _llk_unpack_AB_compressed_custom_mm_<full_in0>(base_address_a, base_address_b + r * row_stride_b /*base_address_b*/, base_address_meta, kt_dim, ct_dim);
    }
}
