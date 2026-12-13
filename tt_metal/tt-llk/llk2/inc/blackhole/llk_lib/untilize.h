// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, Blackhole: untilize (llk-regen extension llk2.ext.untilize), the math thread's and the pack thread's part
// of a Compute API untilize; the unpackers' part is unpack.h, with the Plan of a plain copy (resolver/copy.h). Written
// in HAL calls (tt_llk_blackhole/llk_lib/hal/), and in pack.h's and math_common.h's helpers. The shape of an op:
// llk_lib/thread.h. Two ops in one file, because the Dest layout between them is the op: neither half is useful alone.
//
//   untilize_params                     one struct for both threads: the tile count (2, 3 or 4) and the formats
//   untilize_params_from(Plan, Pack)    from the copy Plan the unpackers run and the pack part of the Plan
//   untilize_math_configure<P>()        Dest mode, ALU formats and the Src zero flag (math_common.h), Dest address
//                                       remapping (once per launch), the address modifier that holds, the counters
//   untilize_math_execute<P>(dest_row)  every tile from its SrcA bank to its places in the untilize layout
//   untilize_pack_configure<P>()        once the packer is idle, programs it completely: formats and the other words
//                                       of a plain pack (pack.h, steps 2 to 6), the Dest strides of the layout, the two
//                                       address modifiers, the MOP of one 16-row phase, the counters
//   untilize_pack_execute<P>(dest_row, l1_address)
//                                       the two phases: the top 16 rows of every tile, then the bottom 16, as one
//                                       row-major stream of 32 rows of P.tiles * 32 datums
//   untilize_math<On, P>(dest_row), untilize_pack_configure_entry<On, P>(), untilize_pack_execute_entry<On, P>(...)
//                                       the per-thread entries; each configure runs only when its thread's unit holds
//                                       another configuration (the record of math_common.h, pack.h)
//
// The layout (LLK 1.0's fast untilize, llk_math_fast_untilize.h / llk_pack_fast_untilize.h, tt-metal#42048, #42049).
// One tile row of 2..4 tiles, rows of 16 datums, from the Dest tensor's first row R:
//
//   R +   0 + 32 t:  tile t face 2      R + 128 + 32 t:  tile t face 0
//   R +  16 + 32 t:  tile t face 3      R + 144 + 32 t:  tile t face 1
//
// The packer reads it in strided mode (DST_ACCESS_STRIDED_MODE), all four read interfaces, 16 Dest rows apart, so one
// PACR takes Dest rows D, D + 16, D + 32, D + 48: one face row of two consecutive tiles, both faces, = 64 datums of
// an output row. With the Dest offset at R + 128 (phase 1) the Y counter walks the 16 rows of faces 0 and 1 (output
// rows 0..15); at R (phase 2) those of faces 2 and 3 (output rows 16..31). Tiles 2 and 3 are the Z counter's second
// block (Z stride 64 rows): each output row is one PACR per two tiles, the second with two interfaces for 3 tiles. The
// stream stays open between the phases (Last only on the very last PACR), so the 32 rows go out back to back from the
// L1 address: the row-major block, its rows P.tiles * 32 datums long. The strided mode needs Dest address remapping
// (DEST_ACCESS_CFG remap_addrs), which math turns on (and, as 1.0, never off: swizzle_32b with it).
//
// Math. The unpackers hand math one whole tile per SrcA bank (a plain copy's unpack: faces 0..3 in SrcA rows 0..63);
// math moves each face, eight rows per MOVA2D, to its place above, then flips SrcA back. 1.0 unpacks face by face and
// moves each from SrcA rows 0..15; the datums are the same and so are the moves. The Src zero flag is the operand rule
// (src_zero_flag_disabled: 0 for BF16), as 1.0's fast untilize leaves hw_configure's value: MOVA2D then flushes SrcA
// datums whose exponent field is 0 (denormals, -0.0 -> +0.0), as 1.0 does. Not copy's flag (copy.h, copy_src_zero_flag).
//
// Departures from the shape (llk_lib/thread.h), and why:
//   - math's configure turns Dest address remapping on only on the first untilize of a launch (untilize_remap_on): the
//     write must wait until no other Dest section is being packed (1.0's _llk_math_reconfig_remap_ waits for the
//     same), which is a wait on the Dest ring, not on a unit. Once on, nothing in LLK 2.0 turns it off.
//   - pack's execute rewrites one MOP word before each phase (the Last bit of the final PACR: off, then on); configure
//     programs it on, so the MOP is configure's again when execute returns, as the record needs. 1.0 reprograms the
//     MOP for every block.
//
// Ported from: llk_unpack_fast_untilize.h, llk_math_fast_untilize.h, llk_pack_fast_untilize.h (Blackhole,
// experimental), the contiguous path (the chunk is the whole row: 2, 3 or 4 tiles).
//
// Not HAL: LLK_ASSERT (llk_assert.h).

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/move.h"
#include "hal/mop.h"
#include "hal/pack.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "llk_assert.h"
#include "llk_lib/math_common.h"
#include "llk_lib/pack.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"

namespace llk::llk_lib
{

namespace cfg = hal::cfg;
using hal::sync::SemaphoreCondition;
using hal::sync::StallCondition;
using hal::sync::StallTarget;

// ---- parameters -----------------------------------------------------------------------------------------------------

/// Parameters of one untilize, both threads.
struct untilize_params
{
    std::uint32_t tiles;     ///< tiles of the one tile row: 2, 3 or 4
    DataFormat src_a_format; ///< the format in SrcA (math's MOVA2Ds read it)
    pack_params pack;        ///< the packer's formats and geometry, untilize set (its configuration key: pack.h)
    std::uint32_t sections;  ///< sections of the kernel's Dest ring (the remap's wait)
};

/// The Plan of the copy the unpackers run and the pack part of the Plan, as untilize parameters.
constexpr untilize_params untilize_params_from(const Plan& copy_plan, const PackPlan& pack, std::uint32_t sections)
{
    const std::uint32_t tiles = copy_plan.work.tile_rows * copy_plan.work.tile_cols;
    return {
        .tiles        = tiles,
        .src_a_format = copy_plan.math.format,
        .pack =
            {
                .in_format  = pack.in_format,
                .out_format = pack.writes,
                .dest_fp32  = pack.dest_fp32,
                .face_r_dim = pack.face_r_dim,
                .num_faces  = pack.num_faces,
                .tiles      = tiles,
                .tile_words = pack.tile_bytes / l1_word_bytes,
                .relu       = false,
                .l1_acc     = Toggle::Off,
                .untilize   = true,
                .sum_tiles  = false,
            },
        .sections = sections,
    };
}

// ---- the layout -----------------------------------------------------------------------------------------------------

inline constexpr std::uint32_t untilize_min_tiles = 2; ///< one PACR takes two tiles' face rows
inline constexpr std::uint32_t untilize_max_tiles = 4; ///< two Z blocks of two tiles
/// Rows from one tile's faces to the next tile's in the layout: two faces.
inline constexpr std::uint32_t untilize_tile_rows = 2 * max_face_rows;
/// Rows of one Z block (two tiles' worth): the Z stride.
inline constexpr std::uint32_t untilize_block_rows = untilize_max_tiles * max_face_rows;
/// Rows from the bottom faces (2, 3) to the top faces (0, 1) of the same tile: the second phase's Dest offset is the
/// tensor's first row, the first phase's is this much further on.
inline constexpr std::uint32_t untilize_top_faces_row = 2 * untilize_block_rows;
/// Dest rows the layout spans from the tensor's first row: what its Dest tensor must hold.
inline constexpr std::uint32_t untilize_dest_rows = 2 * untilize_top_faces_row;

/// The layout row, from the tensor's first row, of face f of tile t (see the file comment).
constexpr std::uint32_t untilize_face_row(std::uint32_t t, std::uint32_t f)
{
    return (f < faces_per_face_row ? untilize_top_faces_row : 0) + t * untilize_tile_rows + (f % faces_per_face_row) * max_face_rows;
}

static_assert(untilize_face_row(0, 0) == 128 && untilize_face_row(0, 1) == 144 && untilize_face_row(0, 2) == 0 && untilize_face_row(0, 3) == 16,
              "the layout of 1.0's fast untilize (llk_math_fast_untilize.h): faces 0 and 1 at 128 + 32 t, faces 2 and 3 at 32 t");
static_assert(untilize_face_row(3, 1) + max_face_rows <= untilize_dest_rows, "the layout spans untilize_dest_rows");

// ---- math -----------------------------------------------------------------------------------------------------------

/// Math thread, this kernel launch: Dest address remapping is on (untilize_math_configure turned it on). In .bss: off
/// (unknown) at every launch.
inline bool untilize_remap_on = false;

/// One configuration of the math thread per tile count and SrcA format: the tag math_programmed_for points at.
template <std::uint32_t Tiles, DataFormat SrcA>
inline char untilize_math_tag = 0;

/// Dest address remapping on (DEST_ACCESS_CFG remap_addrs, with swizzle_32b as 1.0's _llk_math_reconfig_remap_), the
/// first time in a launch: after math's own Dest writes, and after the packer has given back every Dest section but
/// the one math holds now (a second section in use is being packed, through the old mapping).
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_math_remap_once()
{
    if (!untilize_remap_on)
    {
        hal::sync::wait::stall<StallTarget::Config, StallCondition::MathIdle | StallCondition::SfpuIdle>();
        if constexpr (P.sections > 1)
        {
            hal::sync::wait::semaphore<StallTarget::Config, SemaphoreCondition::WhileMaximum, dest_ring_sync>();
        }
        cfg::write<cfg::Access::TensixCfgUnit>(cfg::set<cfg::DestAccessCfg::swizzle_32b, cfg::Sec::S0, 1>(), cfg::set<cfg::DestAccessCfg::remap_addrs, cfg::Sec::S0, 1>());
        untilize_remap_on = true;
    }
}

/// Programs the math thread for P: Dest mode, ALU formats and the Src zero flag (the operand rule), the slot that holds
/// every counter (each MOVA2D names its rows), the counters at 0.
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_math_configure()
{
    static_assert(!P.pack.dest_fp32, "untilize: a 16-bit Dest (1.0's MOVA2D path); not ported: a 32-bit Dest (ELWADD + zero SrcB)");
    configure_math_formats<false, P.src_a_format, P.src_a_format>();
    set_hold_addr_mod();
    reset_math_counters();
}

/// Face F of the tile in the current SrcA bank (rows 16 F..) to its layout rows for tile T, from the math Dest offset:
/// two MOVA2Ds of eight rows, each naming its rows (the slot holds the counters).
template <std::uint32_t T, std::uint32_t F>
inline __attribute__((always_inline)) void untilize_move_face()
{
    constexpr std::uint32_t src = F * max_face_rows;
    constexpr std::uint32_t dst = untilize_face_row(T, F);
    hal::move::run<hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
        .source_row = src, .destination_row = dst, .address_mode = addr_mod_hold, .number_of_rows = hal::move::rows::Eight}>();
    hal::move::run<hal::move::Transfer<hal::move::SrcA, hal::move::Dst> {
        .source_row = src + rows_per_fpu_op, .destination_row = dst + rows_per_fpu_op, .address_mode = addr_mod_hold, .number_of_rows = hal::move::rows::Eight}>();
}

/// Tile T: its four faces from the SrcA bank (each MOVA2D waits for the bank), then the bank back to the unpacker.
template <std::uint32_t T>
inline __attribute__((always_inline)) void untilize_move_tile()
{
    using namespace hal::counters::rwc;
    untilize_move_face<T, 0>();
    untilize_move_face<T, 1>();
    untilize_move_face<T, 2>();
    untilize_move_face<T, 3>();
    set<MathCounter {.src_a = Set(0), .dest = Set(0), .flip = Src::A}>();
}

/// Every tile of P into the layout of the Dest tensor at dest_row (absolute).
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_math_execute(std::uint32_t dest_row)
{
    set_math_dest_row(dest_row);
    untilize_move_tile<0>();
    untilize_move_tile<1>();
    if constexpr (P.tiles >= 3)
    {
        untilize_move_tile<2>();
    }
    if constexpr (P.tiles >= 4)
    {
        untilize_move_tile<3>();
    }
}

/// The math thread's part: remap on (first call of a launch), configure unless math holds P's configuration already,
/// then every tile into the layout at dest_row. execute leaves the counters at 0 and writes no configuration, so the
/// record stays true behind it.
template <Thread On, untilize_params P>
inline __attribute__((always_inline)) void untilize_math(std::uint32_t dest_row)
{
    static_assert(On == Thread::Math, "the FPU is driven from the math thread");
    static_assert(P.tiles >= untilize_min_tiles && P.tiles <= untilize_max_tiles, "untilize takes one tile row of 2, 3 or 4 tiles");
    if constexpr (runs_on<On>)
    {
        untilize_math_remap_once<P>();
        if (math_programmed_for != &untilize_math_tag<P.tiles, P.src_a_format>)
        {
            untilize_math_configure<P>();
            math_programmed_for = &untilize_math_tag<P.tiles, P.src_a_format>;
        }
        untilize_math_execute<P>(dest_row);
    }
}

// ---- pack -----------------------------------------------------------------------------------------------------------

// The packer address modifier slots the PACRs name (pack.h's slot numbers, other values: the record tells them apart).
inline constexpr std::uint8_t untilize_next_block = 0; ///< Z on by one: the next two tiles of the same row
inline constexpr std::uint8_t untilize_next_row   = 1; ///< Y on by one, Z back to 0: the next row's first two tiles

/// The read interfaces of the PACR of a row's last Z block: all four, or two for the third tile alone.
constexpr std::uint8_t untilize_last_block_interfaces(const untilize_params& params)
{
    return params.tiles == 3 ? 0b0011 : pack_all_read_interfaces;
}

/// One strided PACR (four Dest rows 16 apart per interface set), then address modifier slot addr_mod.
constexpr std::uint32_t untilize_pacr(std::uint8_t addr_mod, std::uint8_t interfaces, hal::pack::TileBoundary boundary)
{
    return hal::pack::DataTransfer {
        .address_modifier = addr_mod, .interfaces = interfaces, .dest_access = hal::pack::DestAccess::Strided, .boundary = boundary}
        .get_operation();
}

/// The MOP of one phase: 16 rows (outer loop), one PACR per two tiles (inner loop: one iteration of one or two ops).
/// The final PACR has Last when `last` is set: phase 2's closes the stream.
constexpr auto untilize_phase_mop(const untilize_params& params, hal::pack::TileBoundary last)
{
    const std::uint8_t tail = untilize_last_block_interfaces(params);
    const std::uint32_t last_op = untilize_pacr(untilize_next_row, tail, last);
    if (params.tiles == 2)
    {
        return hal::mop::loop(max_face_rows, hal::mop::loop(1, untilize_pacr(untilize_next_row, pack_all_read_interfaces, hal::pack::TileBoundary::NotLast)))
            .patch(hal::mop::last_outer, last_op);
    }
    return hal::mop::loop(
               max_face_rows,
               hal::mop::loop(
                   1,
                   untilize_pacr(untilize_next_block, pack_all_read_interfaces, hal::pack::TileBoundary::NotLast),
                   untilize_pacr(untilize_next_row, tail, hal::pack::TileBoundary::NotLast)))
        .patch(hal::mop::last_outer, last_op);
}

/// Configure, the Dest-side strides of the layout, in bytes of the input format: Y one Dest row, Z one block (64 rows),
/// W the phases' distance (W stays 0; written as 1.0 writes it). X steps through the counter itself (Xstride 0).
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_pack_configure_strides()
{
    using cfg::PackerReg;
    constexpr std::uint32_t y_stride = face_cols * pack_datum_bytes(P.pack);
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Xstride, cfg::Sec::S0, 0>(),
        cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Ystride, cfg::Sec::S0, y_stride>());
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Zstride, cfg::Sec::S0, untilize_block_rows * y_stride>(),
        cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Wstride, cfg::Sec::S0, untilize_top_faces_row * y_stride>());
}

/// Programs the packer for P, completely, without configure's wait (untilize_pack_configure_once issues it).
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_pack_configure()
{
    static_assert(P.pack.num_faces == faces_per_full_tile && P.pack.face_r_dim == max_face_rows, "untilize: 32x32 tiles");
    static_assert(datum_bits(P.pack.out_format) >= 16, "untilize writes rows: not to a block float or 8-bit format");
    untilize_pack_configure_strides<P>();              // 1. the Dest strides of the layout
    pack_configure_dest_format_and_relu<P.pack>();     // 2. Dstacc, no ReLU (the words shared with math)
    pack_configure_dest_read<P.pack>();                // 3. how the packer reads Dest
    pack_configure_packer_words<P.pack>();             // 4. packer 0's config: formats, no compression
    pack_configure_l1_acc<P.pack>();                   // 5. no L1 accumulation
    pack_configure_edge_mask();                        // 6. edge masking off
    pack_set_addr_mod<untilize_next_block, pack_counter_step {.incr = 0, .clr = 0}, pack_counter_step {.incr = 1, .clr = 0}>();
    pack_set_addr_mod<untilize_next_row, pack_counter_step {.incr = 1, .clr = 0}, pack_counter_step {.incr = 0, .clr = 1}>(); // 7.
    hal::mop::program(untilize_phase_mop(P, hal::pack::TileBoundary::Last)); // 8. phase 2's MOP, as every execute leaves it
    pack_configure_counters();                         // 9. channel 0 at 0, channel 1 X at a row's last datum
    pack_configure_dest_row_high();                    // 10. the high half of the Dest row GPR
}

/// configure's wait for the packer, then untilize_pack_configure<P> unless the packer holds P's configuration (the
/// record of pack.h: P.pack's key, untilize set, so a plain pack and an untilize never take each other's).
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_pack_configure_once()
{
    constexpr std::uint64_t key = pack_config_key(P.pack);
    hal::sync::wait::stall<StallTarget::Config | StallTarget::Tdma, StallCondition::PackerIdle>();
    if (pack_programmed_tag != &pack_config_tag<key>)
    {
        untilize_pack_configure<P>();
        pack_programmed_for = key;
        pack_programmed_tag = &pack_config_tag<key>;
    }
}

/// The Dest offset to dest_row (absolute) for the next PACRs: through the GPR, behind the scalar unit, one WRCFG with
/// its NOP. In order behind the previous phase's PACRs, which sampled the old offset at issue (1.0 switches phases so).
inline __attribute__((always_inline)) void untilize_pack_dest_row(std::uint32_t dest_row)
{
    pack_set_dest_row(dest_row);
}

/// Channel 0's Y and Z (the row in a phase, the Z block) back to 0.
inline __attribute__((always_inline)) void untilize_pack_rewind()
{
    using namespace hal::counters::adc;
    hal::counters::set<AddrCounter {.channel0 = {.x = 0, .y = 0, .z = 0, .w = 0}}.for_clients<Client::Packers>()>();
}

/// The two phases of the Dest tensor at dest_row (absolute) to the L1 tensor at byte address l1_address, 32 rows of
/// P.tiles * 32 datums. Call it right behind untilize_pack_configure_once<P> (the packer is idle).
template <untilize_params P>
inline __attribute__((always_inline)) void untilize_pack_execute(std::uint32_t dest_row, std::uint32_t l1_address)
{
    const std::uint32_t first = platform::l1::word_address(l1_address); // 16-byte words, one before the data
    LLK_ASSERT(platform::l1::is_valid_word_address(first) && platform::l1::is_valid_word_address(first + P.tiles * P.pack.tile_words), "untilize: the output is outside L1");
    LLK_ASSERT(dest_row + untilize_dest_rows < (1u << cfg::DestTargetRegCfgPack::Offset.width), "untilize: Dest row does not fit the packer's Dest offset");

    // The L1 address once: the stream stays open over both phases.
    hal::scalar::set(hal::gpr<platform::gpr_map::pack::output_address>(), pack_l1_dest_addr(first));
    hal::sync::wait::stall<StallTarget::Config, StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Wait>(
        hal::gpr<platform::gpr_map::pack::output_address>());

    // Phase 1: faces 0 and 1 of every tile, output rows 0..15, the stream left open. The counters are at 0
    // (configure, or the last execute). The MOP's final PACR loses its Last here and gets it back for phase 2, both
    // writes in front of a run, as 1.0 does: a write behind phase 2 would hold the pack thread (the MOP expander's
    // sync) until phase 2 is nearly issued, and with it the push of the block's pages.
    hal::mop::update(hal::mop::last_outer, untilize_pacr(untilize_next_row, untilize_last_block_interfaces(P), hal::pack::TileBoundary::NotLast));
    untilize_pack_dest_row(dest_row + untilize_top_faces_row);
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();

    // Phase 2: faces 2 and 3, output rows 16..31; its final PACR closes the stream. The MOP is configure's again.
    hal::mop::update(hal::mop::last_outer, untilize_pacr(untilize_next_row, untilize_last_block_interfaces(P), hal::pack::TileBoundary::Last));
    untilize_pack_dest_row(dest_row);
    untilize_pack_rewind();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
    untilize_pack_rewind(); // the counters as configure leaves them
}

/// The pack thread's configure part: reads no tensor, so the Compute API issues it before the hand-off from math.
template <Thread On, untilize_params P>
inline __attribute__((always_inline)) void untilize_pack_configure_entry()
{
    static_assert(On == Thread::Pack, "the packer is driven from the pack thread");
    if constexpr (runs_on<On>)
    {
        untilize_pack_configure_once<P>();
    }
}

/// The pack thread's execute part, after untilize_pack_configure_entry<On, P> and the hand-offs.
template <Thread On, untilize_params P>
inline __attribute__((always_inline)) void untilize_pack_execute_entry(std::uint32_t dest_row, std::uint32_t l1_address)
{
    static_assert(On == Thread::Pack, "the packer is driven from the pack thread");
    if constexpr (runs_on<On>)
    {
        untilize_pack_execute<P>(dest_row, l1_address);
    }
}

} // namespace llk::llk_lib
