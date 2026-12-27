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
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "hal/unpack.h"
#include "llk_assert.h"
#include "llk_unpack_common.h"

using namespace ckernel;
using namespace ckernel::unpacker;

namespace hal_lib
{

// Second SrcB face for custom_mm, CH0 Y += 1 and no CH1 increment (the k-tile ends in a CH1 Z reset), set dvalid.
inline constexpr hal::Operation custom_mm_unpack_b_face1_no_wrap = hal::unpack::Unpacker1.operation().transfer(hal::unpack::Transfer {
    .increments = {.channel0 = {.y = 1}},
    .context    = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff    = hal::unpack::SrcHandoff::FlipAndSetDataValid,
});

// A whole [32, 32] in0 tile into SrcB rows 0 to 63, no counter increments, set dvalid.
inline constexpr hal::Operation custom_mm_unpack_b_full = hal::unpack::Unpacker1.operation().transfer(hal::unpack::Transfer {
    .context = hal::unpack::Context::explicit_context(0 /*configuration_context*/, 0 /*address_counter_context*/),
    .handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid,
});

} // namespace hal_lib

// CUSTOM_MM
// Custom version of matmul that performs a full matrix multiplication more optimally but has the following limitations:
// in0 tile shape: [{1, 2, 4, 8}, 32]
// in1 tile shape: [32, 32] or [32, 16] ([16, 32] with transpose), giving [{1, 2, 4, 8}, 32] or [{1, 2, 4, 8}, 16] output tiles
// rt_dim: 1
// ct_dim: any integer from 1 to 34 (DEST capacity also bounds it, see llk_custom_mm_common.h)
// kt_dim: any integer of 1 or more
// fidelity: LoFi only
// throttle: not supported
//
// With full_in0 the unpack half alone takes [32, 32] in0 tiles and any rt_dim, one in0 tile-row after the other, each over all
// k-tiles. Its math half is _llk_math_matmul_ with rt_dim 1 and k_steps = kt_dim, once an in0 tile-row; that one walks
// the fidelity phases and throttles, so neither limit above applies.

template <bool full_in0 = false>
inline void _llk_unpack_AB_custom_mm_iter_insns(const bool post1)
{
    if constexpr (full_in0)
    {
        // Five instructions, as the sequence below, so the replay layout is the same. SrcB steps by its base address: the
        // face counters would not reach the next tile of a bfp format, whose exponents sit in front of its faces.
        hal::run(hal_lib::custom_mm_unpack_a);      // Also set dvalid
        hal::run(hal_lib::custom_mm_unpack_b_full); // Also set dvalid
        hal::cfg::add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S0, hal::cfg::ScratchSec::S0>();
        hal::cfg::add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S1, hal::cfg::ScratchSec::S2, hal::cfg::WrcfgCompletion::Wait>();
        return;
    }
    // Unpack SrcA (in1, full tile, uses CFGSHIFTMASK to manipulate L1 addr and keeps SrcA addr fixed at 0)
    hal::run(hal_lib::custom_mm_unpack_a); // Also set dvalid

    // Unpack SrcB (in0, one instruction per face, uses counters to manipulate addresses for both L1 and SrcB)
    // Counters of interest are CH0 Y and Z (both with a stride of a single face in L1
    // (datum_size * 16 * face_r_dim) and CH1 Z with a stride of a face in SrcB (16 rows)
    // Each unpack instruction moves to the next face in L1, split among the Y and Z counters.
    // The L1 face index is (Y & 0xff) + (Z & 0xff), so one base address covers CUSTOM_MM_MAX_KT_PER_WALK k-tiles.
    // For SrcB the first unpack lands at row 0 and the second at row 16; CH1 Z is then reset to 0
    // explicitly (at the end of this block) so no SrcB row past 63 is ever addressed.
    hal::run(hal_lib::custom_mm_unpack_b_face0);
    if (!post1)
    {
        // Unpack second face of SrcB before CFGSHIFTMASK in post0 tuning
        hal::run(hal_lib::custom_mm_unpack_b_face1_no_wrap); // Also set dvalid
    }

    // Increment UnpA L1 address
    // Base_address += SCRATCH_SEC0_val
    hal::cfg::add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S0, hal::cfg::ScratchSec::S0>();
    if (post1)
    {
        // Unpack second face of SrcB after CFGSHIFTMASK in post1 tuning
        hal::run(hal_lib::custom_mm_unpack_b_face1_no_wrap); // Also set dvalid;
    }
    // Rewind the SrcB row counter (CH1 Z) to row 0 for the next k-tile. In post0 this also fills the slot after
    // CFGSHIFTMASK (a 2 cycle instruction) before the next SrcA unpack, which reads the address it updates.
    namespace adc = hal::counters::adc;
    adc::set<adc::AddrCounter {.channel1 = {.z = 0}}.for_clients<adc::Client::Unpacker1>()>();
}

// TT_MOP has a 7-bit loop count.
constexpr std::uint32_t CUSTOM_MM_MAX_MOP_ITERATIONS = 128;

template <bool full_in0 = false>
inline void _llk_unpack_AB_custom_mm_mop_config_(const std::uint32_t ct_dim, const bool post1)
{
    LLK_ASSERT(ct_dim >= 1 && ct_dim <= CUSTOM_MM_MAX_CT_DIM, "custom_mm: ct_dim must be 1 to 34");

    hal::replay::record<hal::replay::BufferRange {0 /*start*/, 32 /*count*/}>(
        [post1]
        {
            // Full unpack (both SrcA and SrcB)
            _llk_unpack_AB_custom_mm_iter_insns<full_in0>(post1);

            // Loop 8 times to fill up the replay buffer
            for (std::uint32_t i = 0; i < 8; i++)
            {
                // Reuse unpack (unpacks only SrcA, SrcB is reused across width dim)
                hal::run(hal_lib::custom_mm_unpack_a); // Also set dvalid
                hal::cfg::
                    add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S0, hal::cfg::ScratchSec::S0, hal::cfg::WrcfgCompletion::Wait>();
            }

            // Reuse unpack (unpacks only SrcA, SrcB is reused across width dim)
            hal::run(hal_lib::custom_mm_unpack_a); // Also set dvalid
            // This last iteration uses inner_increment instead of block_increment
            hal::cfg::add_scratch<hal::cfg::Thcon[hal::cfg::Reg3].Base_address, hal::cfg::Sec::S0, hal::cfg::ScratchSec::S1, hal::cfg::WrcfgCompletion::Wait>();
        });

    // Each mop iteration covers one kt_dim loop: the ct_dim output tiles of one k-tile, all sharing its SrcB tile.
    // To usefully issue up to 128 mop iterations we're limited to only using 0s in zmask
    // (not using SKIP_A/B instructions) since iterations beyond 32 always use 0s for zmask
    //
    // Replay buffer layout (always 32 instructions):
    // post0: [0-4]: full unpack (ends in the SrcB row reset), [5-28]: 8 reuse blocks (3 insns each), [29-31]: final reuse w/ inner_increment
    // post1: same layout; its full unpack only orders CFGSHIFTMASK before the second SrcB unpack
    // Where:
    //   - full unpack = SrcA + SrcB + address increment (new k-tile)
    //   - reuse = SrcA only + address increment (same k-tile, next c-tile)
    //   - final reuse = uses inner_increment to jump to next k-row instead of block_increment
    //
    // Sequence per mop iteration: [full, reuse x (ct_dim - 2), final reuse], or [full] for ct_dim == 1
    // (block_increment == inner_increment then, so no final reuse is needed).
    //
    // The ct_dim - 1 reuses split over the template slots, each slot a replay range:
    //   the first slot starts at the buffer beginning and holds the full unpack plus some reuses,
    //   the last slot counts backwards from the buffer end so it always ends in the final reuse,
    //   any slots between replay reuse blocks from the start of the reuse range, since all reuses but the last
    //   are the same instructions.
    // Every slot the template issues must replay something, so the configuration follows the reuse count:
    //   ct_dim == 1:       A0 = full                                       (no reuse for a B slot)
    //   ct_dim 2 to 3:     A0 = full + a reuses, B = d reuses              (too few reuses for A1..A3)
    //   ct_dim 4 to 34:    A0 = full + a reuses, A1 = b, A2 = c, A3 = d    (a, b, c <= 8, d <= 9)
    // The reuses split evenly; the remainder goes to A3, A2 and A1 before A0, which already holds the full unpack,
    // so A1..A3 get a reuse each from ct_dim 4 on.
    const std::uint32_t reuses = ct_dim - 1;
    const auto replay_insn     = [](const std::uint32_t start, const std::uint32_t count)
    { return hal::replay::get_operation(hal::replay::BufferRange {start, count}); };
    const auto full_and                 = [replay_insn](const std::uint32_t n) { return replay_insn(0, 2 + (1 + n) * 3); };
    const auto final_reuses             = [replay_insn](const std::uint32_t n) { return replay_insn(32 - n * 3, n * 3); };
    constexpr std::uint32_t reuse_start = 5;

    std::uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, b = 0;
    bool use_b = false, use_halo = false;
    if (reuses == 0)
    {
        a0 = full_and(0);
    }
    else if (reuses < 3)
    {
        use_b = true;
        a0    = full_and(reuses >> 1);
        b     = final_reuses(reuses - (reuses >> 1));
    }
    else
    {
        use_halo                 = true;
        const std::uint32_t base = reuses >> 2;
        const std::uint32_t rem  = reuses & 3;
        a0                       = full_and(base);
        a1                       = replay_insn(reuse_start, (base + (rem > 2 ? 1 : 0)) * 3);
        a2                       = replay_insn(reuse_start, (base + (rem > 1 ? 1 : 0)) * 3);
        a3                       = final_reuses(base + (rem > 0 ? 1 : 0));
    }

    // The template shape sets the halo and SrcB flags; the words the expander does not read for that shape (A1-3
    // without halo, B and skip B without B) stay unwritten. The skip words hold 0: zmask is always 0, so they are never
    // issued.
    if (use_halo)
    {
        hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(a0, a1, a2, a3), hal::mop::otherwise(0 /*skip A*/)));
    }
    else if (use_b)
    {
        hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(a0, b), hal::mop::otherwise(0 /*skip A*/, 0 /*skip B*/)));
    }
    else
    {
        hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(a0), hal::mop::otherwise(0 /*skip A*/)));
    }
    hal::mop::Runner<hal::mop::MopTemplate::Template0>::configure_mask_high<0>();
}

/**
 * @brief Configure the unpack thread for a custom_mm block matmul.
 *
 * Sets the unpacker X ends, records the MOP and replay buffer the execute runs, and resets the counters.
 *
 * @tparam transpose: Transpose the SrcA read, values = <true/false>
 * @tparam clear_src: Zero both SrcB banks once here, values = <true/false>. Power only. No default: it must match the
 *                    clear_src of the math init, which gives back the first cleared bank.
 * @tparam full_in0: Activation tiles are [32, 32] instead of [{1, 2, 4, 8}, 32], values = <true/false>; not with clear_src
 * @param unpB_face_r_dim: Activation rows per face, 1, 2, 4 or 8 (16 with full_in0). Sets unpacker 1's X end.
 * @param unpA_dst_format: Unpack destination format of the weights (SrcA); Bfp4_b selects a tuned sequence.
 * @param ct_dim: Output width in tiles, 1 to 34.
 * @param unpA_num_faces: Faces in a weight tile: 4 for [32, 32], 2 for [32, 16] ([16, 32] with transpose). Sets
 *                        unpacker 0's X end.
 * @note Call this before @ref _llk_unpack_AB_custom_mm_, and again after any other op has run, in particular one
 *       that writes SrcB: the execute does not reprogram the MOP, and the SrcB clear happens only here.
 * @note On the math thread, pair with @ref _llk_math_custom_mm_init_, giving it the same face count; with full_in0,
 *       with @ref _llk_math_matmul_init_ for rt_dim 1.
 */
template <bool transpose, bool clear_src, bool full_in0 = false>
inline void _llk_unpack_AB_custom_mm_init_(
    const std::uint32_t unpB_face_r_dim,
    const std::uint32_t unpA_dst_format,
    const std::uint32_t ct_dim         = 1,
    const std::uint32_t unpA_num_faces = TILE_NUM_FACES)
{
    static_assert(!(full_in0 && clear_src), "custom_mm: full in0 tiles fill SrcB, there is nothing to clear");
    LLK_ASSERT(custom_mm_legal_in1_num_faces(unpA_num_faces), "custom_mm: in1 must have 4 faces, or 2 for a [32, 16] tile");
    LLK_ASSERT(!full_in0 || unpB_face_r_dim == FACE_R_DIM, "custom_mm: full_in0 needs [32, 32] in0 tiles");
    namespace cfg = hal::cfg;
    namespace adc = hal::counters::adc;
    // Within-face transpose on or off: one RMWCIB with a compile-time value.
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg2].Haloize_mode, cfg::Sec::S0, (transpose ? 1u : 0u)>();

    // UnpA unpacks full tiles, of 4 faces or 2 for a [32, 16] tile
    const std::uint32_t unpA_x_end = unpA_num_faces * FACE_R_DIM * FACE_C_DIM - 1;
    // UnpB unpacks [{1, 2, 4, 8}, 32] tiles which only have top two faces and only a single face per instruction
    // so a single instruction only unpacks unpB_face_r_dim rows
    // (full_in0: one instruction for the whole tile)
    const std::uint32_t unpB_x_end = (full_in0 ? TILE_NUM_FACES : 1) * unpB_face_r_dim * FACE_C_DIM - 1;
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpA_x_end}}.for_clients<adc::Client::Unpacker0>());
    adc::set(adc::AddrCounter {.channel0 = {.x = 0}, .channel1 = {.x = unpB_x_end}}.for_clients<adc::Client::Unpacker1>());

    // This is a profiling guided heuristic that slightly tunes the instruction sequence
    // More details under tt-metal#38518
    const bool post1 = unpA_dst_format == to_underlying(DataFormat::Bfp4_b);

    _llk_unpack_AB_custom_mm_mop_config_<full_in0>(ct_dim, post1);

    if constexpr (clear_src)
    {
        // Zero both SrcB banks: only unpB_face_r_dim rows per face are unpacked, so the FPU multiplies zeros in the
        // rest (power only). One bank at a time: the first clear hands its bank to math, whose init gives it back,
        // and the second clear waits for that and zeroes the other bank.
        hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::FlipAndSetDataValid}>();
        hal::unpack::Unpacker1.clear<hal::unpack::Clear {.handoff = hal::unpack::SrcHandoff::Keep}>();
    }

    // Reset counters here since reset in the execute API is at the end
    hal_lib::custom_mm_reset_unpack_counters();
}

// Most k-tiles one SrcB base address covers: k-tile k reads faces k and k + 1 of an 8-bit Y + 8-bit Z face index,
// which reaches face 255 + 255 = 510, so k-tile 255 would need face 511 and alias.
constexpr std::uint32_t CUSTOM_MM_MAX_KT_PER_WALK = 255;

/**
 * @brief Issue the SrcA/SrcB unpack of a kt_dim x ct_dim block with the MOP that @ref _llk_unpack_AB_custom_mm_init_
 *        recorded. Shared by @ref _llk_unpack_AB_custom_mm_ and @ref _llk_unpack_AB_sdpa_custom_mm_.
 *
 * Splits kt_dim into ceil(kt_dim / CUSTOM_MM_MAX_KT_PER_WALK) SrcB face walks whose lengths differ by at most one.
 * Each walk sets the SrcB base, waits for its UNPACRs to issue and resets the counters. The SrcA base carries over.
 *
 * @tparam full_in0: As at the init; SrcB then steps by its base address and tile_size_b (SCRATCH_SEC2), not the counters
 * @param bank: Cfg state bank of the unpack thread, through which the SrcA/SrcB base addresses and SCRATCH_SEC0/1 are written.
 * @param address_a: L1 address of the first weight tile (SrcA), in 16-byte words.
 * @param address_b: L1 address of the first activation tile (SrcB), in 16-byte words.
 * @param tile_size_b: L1 stride between activation k-tiles, in 16-byte words. Above CUSTOM_MM_MAX_KT_PER_WALK k-tiles
 *                     it must equal the dense stride the counters step, two in0 faces (4 * face_r_dim words for
 *                     16-bit in0), since later walks are placed with it.
 * @param block_increment: SrcA address step to the next tile of a k-row, in 16-byte words.
 * @param inner_increment: SrcA address step from the last tile of a k-row to the next k-row, in 16-byte words.
 * @param kt_dim: Inner dimension in tiles, 1 or more.
 */
template <bool full_in0 = false>
inline void _llk_unpack_AB_custom_mm_run_(
    const hal::cfg::StateBank bank,
    std::uint32_t address_a,
    const std::uint32_t address_b,
    const std::uint32_t tile_size_b,
    const std::uint32_t block_increment,
    const std::uint32_t inner_increment,
    const std::uint32_t kt_dim)
{
    LLK_ASSERT(kt_dim >= 1, "custom_mm: kt_dim must be at least 1");
    namespace hcfg = hal::cfg;
    namespace sync = hal::sync;

    // Program the SrcA base once; CFGSHIFTMASK advances it across all walks
    bank.write<hcfg::Unpacker[0].Cntx[0].Base, hcfg::Sec::S0>(address_a);
    // Setup CFGSHIFTMASK increments
    // block_increment moves to next tile in tile_row
    bank.write<hcfg::Scratch::val, hcfg::Sec::S0>(block_increment);
    // inner_increment moves to next tile_row (next inner_dim)
    bank.write<hcfg::Scratch::val, hcfg::Sec::S1>(inner_increment);
    if constexpr (full_in0)
    {
        // step to the next activation tile
        bank.write<hcfg::Scratch::val, hcfg::Sec::S2>(tile_size_b);
    }

    // Split kt_dim into near-equal walks; the first kt_dim % num_walks take one extra k-tile
    const std::uint32_t num_walks  = (kt_dim + CUSTOM_MM_MAX_KT_PER_WALK - 1) / CUSTOM_MM_MAX_KT_PER_WALK;
    const std::uint32_t base_kt    = kt_dim / num_walks;
    const std::uint32_t long_walks = kt_dim % num_walks;
    std::uint32_t walk_kt          = 0;
    std::uint32_t walk             = 0;
    for (std::uint32_t walk_start = 0; walk_start < kt_dim; walk_start += walk_kt, walk++)
    {
        walk_kt = base_kt + (walk < long_walks ? 1 : 0);

        // Program the SrcB base for this walk; the counters advance it within the walk
        bank.write<hcfg::Unpacker[1].Cntx[0].Base, hcfg::Sec::S0>(address_b + walk_start * tile_size_b);

        // semaphore_post(semaphore::UNPACK_SYNC): MMIO
        sync::semaphore::post<sync::Access::MMIO, hal_lib::UNPACK_SYNC_SEM>();

        sync::wait::stall<sync::StallTarget::Unpack, sync::StallCondition::RiscvAccessProcessed>();

        // One mop iteration per kt_dim loop, at most CUSTOM_MM_MAX_MOP_ITERATIONS per TT_MOP
        for (std::uint32_t kt_done = 0; kt_done < walk_kt; kt_done += CUSTOM_MM_MAX_MOP_ITERATIONS)
        {
            const std::uint32_t kt_left    = walk_kt - kt_done;
            const std::uint32_t iterations = kt_left < CUSTOM_MM_MAX_MOP_ITERATIONS ? kt_left : CUSTOM_MM_MAX_MOP_ITERATIONS;
            // Zmask 0, whose high half init wrote with MOP_CFG
            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run_with_runtime_count<0 /*mask*/, hal::mop::MaskHigh::Preset>(iterations);
        }

        // Wait until every UNPACR of this walk has issued
        sync::semaphore::get<hal_lib::UNPACK_SYNC_SEM>();

        // Wait for all contexts to be free
        hal_lib::wait_for_next_context(1);
        hal_lib::reset_config_context();

        // Reset counters at the end of each walk
        hal_lib::custom_mm_reset_unpack_counters();
    }
}

/**
 * @brief Unpack a kt_dim x ct_dim block of weight tiles into SrcA and the matching activation tiles into SrcB.
 *
 * @tparam read_transposed: Walk the weight tiles column by column (ct_dim tiles with a stride of kt_dim, then the
 *                          next tile) instead of row by row, values = <true/false>
 * @tparam full_in0: As at the init, values = <true/false>
 * @param base_address_a: L1 address of the weights (SrcA), in the 16-byte-word encoding of L1_ADDRESS().
 * @param base_address_b: L1 address of the activations (SrcB), in the same encoding.
 * @param tile_index_a: First weight tile to read.
 * @param tile_index_b: First activation tile to read.
 * @param tile_size_a: Weight tile size, in 16-byte words.
 * @param tile_size_b: L1 stride between activation k-tiles, in 16-byte words; above CUSTOM_MM_MAX_KT_PER_WALK k-tiles
 *                     the dense two-face in0 stride, see @ref _llk_unpack_AB_custom_mm_run_.
 * @param kt_dim: Inner dimension in tiles, 1 or more.
 * @param ct_dim: Output width in tiles; must match the init, whose MOP bakes it in.
 * @param rt_dim: Activation tile-rows (kt_dim tiles each, one after the other); 1 unless full_in0.
 * @note Call @ref _llk_unpack_AB_custom_mm_init_ first.
 * @note full_in0 rewrites SCRATCH_SEC2, which pack_untilize's init sets on the pack thread: do not mix the two in a kernel.
 * @note On the math thread, pair with @ref _llk_math_custom_mm_; with full_in0, with one @ref _llk_math_matmul_ of
 *       rt_dim 1 and k_steps = kt_dim per activation tile-row.
 */
template <bool read_transposed = false, bool full_in0 = false>
inline void _llk_unpack_AB_custom_mm_(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim = 1)
{
    LLK_ASSERT(full_in0 || rt_dim == 1, "custom_mm: rt_dim must be 1 unless full_in0");
    const hal::cfg::StateBank bank      = hal::cfg::state_bank();
    const std::uint32_t block_increment = read_transposed ? kt_dim * tile_size_a : tile_size_a;
    const std::uint32_t inner_increment = read_transposed ? -(((ct_dim - 1) * kt_dim) - 1) * tile_size_a : tile_size_a;

    const std::uint32_t address_a = base_address_a + tile_size_a * tile_index_a;
    const std::uint32_t address_b = base_address_b + tile_size_b * tile_index_b;

    // Wait for all contexts to be free
    hal_lib::wait_for_next_context(1);
    hal_lib::reset_config_context();

    // One pass over the weights per activation tile-row (each ends with all contexts free again)
    _llk_unpack_AB_custom_mm_run_<full_in0>(bank, address_a, address_b, tile_size_b, block_increment, inner_increment, kt_dim);
    if constexpr (full_in0)
    {
        for (std::uint32_t r = 1; r < rt_dim; r++)
        {
            _llk_unpack_AB_custom_mm_run_<full_in0>(
                bank, address_a, address_b + r * kt_dim * tile_size_b, tile_size_b, block_increment, inner_increment, kt_dim);
        }
    }
}
