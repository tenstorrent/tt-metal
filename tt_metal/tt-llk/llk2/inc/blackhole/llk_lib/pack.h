// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, pack thread, pack on Blackhole: Dest tiles to L1, 32x32 tiles in the default (tilized) layout. Written only
// in HAL calls (tt_llk_blackhole/llk_lib/hal/), except where noted.
//
//   pack_params                    one struct; pack_configure and pack_execute take the same one
//   pack_params_from(Plan)         fills it from the Resolver's Plan
//   pack_configure<P>()            once the packer is idle, programs it completely: the Dest row stride, input and
//                                  output formats, Dest read mode, ReLU, L1 accumulation (off for Toggle::Runtime),
//                                  exponent threshold, edge mask, the two address modifiers, the MOP of one run
//                                  (per-tile form: one tile; block form: every tile; sum form: every tile but the
//                                  first) and the address counters
//   pack_execute<P>(dest_row, l1_address, tiles, l1_acc)
//                                  packs every tile of the Dest tensor at dest_row: tile i of Dest to tile i in L1;
//                                  with sum_tiles, every tile to the one tile at l1_address, the second one on with
//                                  L1 accumulation. tiles is their count: a ct (P.tiles) or, for a size known
//                                  only at run time, an rt of at most that (resolver/work_counts.h): the block form
//                                  and the sum form then program the MOP here, with the count, instead of in
//                                  configure. l1_acc is the run-time value of a Toggle::Runtime l1_acc
//   pack<On, Plan>(counts, dest_row, l1_address, l1_acc)
//                                  the per-thread call the Compute API makes: configures (pack_configure_once: not
//                                  again when the packer is still programmed for the same parameters) and executes,
//                                  only when this build is for thread On (the pack thread). counts (WorkCounts) is the
//                                  run-time side of the Plan's Work. The Compute API calls its two halves,
//                                  pack_configure_entry<On, Plan>() and pack_execute_entry<On, Plan>(counts, ...),
//                                  with the tensors' hand-off between them
//
// The caller takes the source and the L1 tensor over for the packer before execute (llk_lib/sync.h), as for every
// op, so no PACR is issued while the unit that wrote the source still works on it. Configure reads neither tensor and
// the Compute API issues it before the hand-off (pack_configure_entry), so that a first pack's configure overlaps
// math's first tile instead of following it.
//
// Departures from the shape (llk_lib/thread.h), and why:
//   - execute writes one config bit, Pack_L1_Acc, in two cases, both while the packer is idle. With Toggle::Runtime
//     the kernel chooses L1 accumulation per call, so the value is a run-time argument, which only execute takes:
//     configure writes the bit off and execute turns it on when asked. With sum_tiles the bit changes between the
//     first tile and the rest, inside the call's work.
//   - with a run-time tile count, the block and the sum form program the MOP in execute, not in configure: the MOP's
//     outer loop count is the tile count, which only execute is given. configure<P> and execute<P> decide this from
//     the same P (pack_runtime_mop); execute checks that its count's type agrees.
//
// How one tile is packed. The packer reads Dest through four read interfaces, one Dest row (16 datums) each, so one
// PACR moves 4 rows. Where it reads (tt-isa-documentation, WormholeB0/.../Packers/InputAddressGenerator.md) is
//   Dest row = Offset (DEST_TARGET_REG_CFG_PACK) + (Y * Ystride + Z * Zstride + W * Wstride) / bytes per datum / 16
// with the X, Y, Z, W address counters of channel 0 and the strides in bytes of the input format. Only Y is used: it
// counts Dest rows from the tensor's first row, through the faces of a tile and on through the tiles (a tensor's
// tiles follow each other in Dest), and Ystride is one row. Z and W stay 0, so their strides are not written. A tile
// is 16 PACRs of 4 rows; pack_next_rows moves Y on by 4, and the PACR that ends a run clears Y (pack_run_end) and
// closes the output (Last = 1 flushes it to L1). The MOP's inner loop is one tile, its outer loop the tiles of a run.
// In the per-tile form execute sets, before each tile, Y to the tile's first row and the L1 output address
// (L1_Dest_addr) to the tile's place. The packer writes the output linearly from there (OutputAddressGenerator.md),
// so the L1 tensor must be dense.
//
// The three forms. execute packs in one of three ways, chosen at compile time (pack_execute_per_tile, _block, _sum):
//
//               L1 address written   Last on                  Y set by execute   MOP's outer loop
//   per-tile    per tile             every tile's last PACR   per tile           1 tile
//   block       once                 the run's final PACR     no: it runs on     every tile
//   sum_tiles   once (one L1 tile)   every tile's last PACR   no: it runs on     every tile but the first
//
//   execute issues, after the Dest row:
//   per-tile    for each tile: Y, the address, a wait for it, one MOP run
//   block       the address, one MOP run
//   sum_tiles   the address, the first tile's PACRs, the Pack_L1_Acc switch, one MOP run
//
// The per-tile form is the one described above; the other two:
//
// Block form (pack_in_blocks). The packer takes its output address from L1_Dest_addr only at the first PACR after a
// Last and writes linearly from there, and a dense L1 tensor in a format without a per-tile exponent section is its
// tiles' datums one after another. So configure programs the MOP's outer loop over every tile (Y runs on from tile to
// tile, the only Last is on the final PACR) and execute writes the Dest offset and the first tile's address once and
// issues one MOP run. Block float L1 formats keep the per-tile form (pack_in_blocks has the reason).
//
// sum_tiles (every Dest tile into one L1 tile): the L1 address does not step. It is written once, for the first tile:
// a tile's closing PACR (Last) makes the packer take its output address from L1_Dest_addr again at the next PACR
// (OutputAddressGenerator.md, NeedsNewAddress), and the L1 side's counters never move, so every tile starts at the
// same place. The first tile goes out as configure set Pack_L1_Acc; before the second, execute waits for the packer
// and turns Pack_L1_Acc on (the addition is done at L1's port, datum by datum: Packers/Accumulation.md), so the L1
// tile ends as tile 0 + ... + tile n-1 in the L1 format (plus what it held, when the first tile accumulated too).
// On the Dest side nothing is set per tile: Y runs on through the rows of all the tiles, and every tile's last PACR
// has Last. The first tile's PACRs are issued one by one (as fast as a MOP expands them) and the MOP holds one run
// over all the other tiles, so the switch of Pack_L1_Acc sits between the two and the MOP is programmed once.
//
// Untilize (llk2.ext.untilize): a fourth form, for a copy<.untilize> result: strided PACRs that read four Dest rows 16
// apart, one L1 address for the whole row, two MOP runs (faces 0/1, then 2/3) of which only the second closes the
// output; execute patches the MOP's last PACR before each. See "untilize" below. Ported from llk_pack_fast_untilize.h
// (the contiguous path: the row is the whole chunk).
//
// Tiny tiles (llk2.ext.tiny_tiles): 1x32 L1 tiles from 32x32 Dest tiles, the tile's row 0 (resolver/pack.h). A
// tile is then two PACRs with one read interface each (one Dest row): face 0's row, then face 1's 16 Dest rows
// further on. Y's address modifier step is 4 bits (at most 15 rows), so the face step is Z's, as tt-llk's pack of a
// partial face does: the Dest-side Z stride is one 16-row face, the first PACR moves Z on by one, the second (Last)
// clears Y and Z. Always the per-tile form: execute sets Y to each Dest tile's first row (a Dest tile is 64 rows
// whatever the L1 tile).
//
// Interleaved rows (pack_modifiers::interleaved_rows, llk2.ext.tilize32): the Dest tiles are as copy<.tilize> straight
// to Dest leaves them, face 0's row r at Dest row 2r of the tile, face 1's at 2r + 1, faces 2 and 3 the same from row
// 32. A PACR's read interface i reads Dest row Y + i, so a PACR with interfaces 0 and 2 (pack_even_rows) reads two
// consecutive rows of an even face and one with interfaces 1 and 3 (pack_odd_rows) two of an odd face, and writes
// them one after the other. Per face pair: Y to the pair's first Dest row, eight even-face PACRs (Y on by 4 each), Y
// back to the first row, eight odd-face PACRs. This is LLK 1.0's PackMode::Tilize (llk_pack.h: the same masks and
// steps; it moves to the second face pair through Z, here execute sets Y). Per tile as the per-tile form: the tile's L1
// address, then its 32 PACRs, the last one closing it (Last). execute issues every PACR itself: there is no MOP (a
// face pair needs two different PACRs eight times each, which one MOP loop cannot hold without the replay buffer).
//
// configure assumes nothing about what ran before; the entry skips it only when this kernel launch's pack thread
// knows the packer still holds exactly P's configuration ("configure only when the packer holds another
// configuration", below). Every register is written through the Tensix config unit
// (RMWCIB, SETC16) after a STALLWAIT for the packer to go idle, so a pack still in flight keeps its config, and the
// byte-masked RMWCIB never touches another thread's bits in a shared word (ALU_FORMAT_SPEC, STACC_RELU, THCON REG1).
//
// Shared config words and waits (the tests named keep it checked):
//   - pack_configure writes, besides the packer's own registers, ALU_FORMAT_SPEC_REG Dstacc_val / Dstacc_override,
//     ALU_FORMAT_SPEC_REG2 Dstacc and STACC_RELU ApplyRelu after a wait for the packer only, while the math thread's
//     next op may run on the FPU or SFPU. That is enough: only the packer reads them. In tt-isa-documentation the
//     three fields occur only on the packer's pages (Packers/ReLU.md, Packers/FormatConversion.md, PACR.md); no
//     Matrix Unit or Vector Unit instruction's model names them, and on Blackhole REG2 Dstacc has no effect at all
//     (ReLU.md: the intermediate format is the packer's In_data_format; it is written as 1.0's configure_pack
//     writes it). The bytes they share with FPU / SFPU fields are written by RMWCIB with pack's bits as the mask,
//     atomic per byte (RMWCIB.md). tests: test_llk2_pack_shared_config.
//   - Pack_L1_Acc is never written while the packer works. The ISA does not say when a PACR samples the bit
//     (PACR.md: some fields "at an unspecified point during the lifetime of a PACR"), and 1.0 waits
//     (reconfigure_packer_l1_acc). The device takes it per PACR at issue (measured PACR by PACR,
//     test_llk2_pack_l1_acc_latch), but that is a measurement on one board, so the waits must stay, also through a
//     compiler that tracks Tensix state and deletes waits it finds to hold nothing. Two things keep them there
//     (do not change one without looking at a pack thread's ELF built with such a compiler):
//       1. One wait for the packer per pack: pack_configure's. pack_execute's wait in front of the Dest offset
//          waits for the scalar unit only. With a second packer-idle wait behind it, such a compiler deletes
//          configure's whenever the only write left of a configure is the Pack_L1_Acc word, and the word is then
//          written one instruction behind the previous pack's MOP. pack_configure_once issues configure's wait
//          itself, in front of its hit test; the miss path's configure (pack_configure_outlined<Q, false>, the
//          tile-count path) then issues none, so every pack still has exactly one.
//       2. The sum form's switch waits with the packer held too (Config | Pack): a wait that holds only config
//          writes is deleted when PACRs are the last thing issued.
//
// Ported from: _llk_pack_hw_configure_ / configure_pack, _llk_pack_init_, _llk_pack_mop_config_ and _llk_pack_
// (llk_pack.h, cpack_common.h); sum_tiles from SDPA 1.0's pack_tile<true>(dst_index++, sum_cb, row) under
// llk_pack_reconfig_l1_acc.
//
// Not HAL: LLK_ASSERT (llk_assert.h).

#pragma once

#include <cstdint>
#include <utility>

#include "hal/cfg.h"
#include "hal/mop.h"
#include "hal/pack.h"
#include "hal/sync.h"
#include "hal/tensix_counters.h"
#include "llk_assert.h"
#include "llk_lib/formats.h"
#include "llk_lib/outline.h"
#include "llk_lib/platform/format.h"
#include "llk_lib/platform/gpr_map.h"
#include "llk_lib/platform/l1.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/work_counts.h"

// hal/scalar.h has an LLK_ASSERT inside a constexpr function, which C++17 flags under ENABLE_LLK_ASSERT.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wc++20-extensions"
#include "hal/scalar.h"
#include "llk_lib/platform/limits.h"
#pragma GCC diagnostic pop

namespace llk::llk_lib
{

namespace cfg = hal::cfg;
using hal::sync::StallCondition;
using hal::sync::StallTarget;

// ---- parameters -----------------------------------------------------------------------------------------------------

/// Parameters of one pack: Dest to L1, every tile. configure and execute take the same struct.
struct pack_params
{
    DataFormat in_format;     ///< the packer's input format (In_data_format), from the Resolver
    DataFormat out_format;    ///< the format in L1
    bool dest_fp32;           ///< Dest holds 32-bit datums: the packer reads 32 bits per datum
    std::uint32_t face_r_dim; ///< rows per face of an L1 tile (Dest tiles are 32x32: 16, or 1 for a tiny L1 tile)
    std::uint32_t num_faces;  ///< faces per L1 tile
    std::uint32_t tiles;      ///< tiles to pack
    std::uint32_t tile_words; ///< one tile in L1, in L1 words: the L1 address step from tile to tile
    bool relu;                ///< negatives to 0 on the way out
    Toggle l1_acc;            ///< add into L1 instead of overwriting it; Runtime: from execute's argument
    bool untilize;            ///< write rows instead of tiles (llk2.ext.untilize)
    bool sum_tiles;           ///< every tile to the one L1 tile at the address (no address step); l1_acc is then the
                              ///< first tile's, and the rest accumulate
    bool runtime_tiles = false; ///< tiles is an upper bound: execute takes the count (resolver/work_counts.h)
    bool untilize_tiles = false; ///< untilize of ordinary Dest tiles (1.0's pack_untilize), not of a copy<.untilize> layout
    bool interleaved_rows = false; ///< Dest rows as copy<.tilize> straight to Dest leaves them: see "Interleaved rows"
};

/// The pack part of a Plan as pack parameters.
constexpr pack_params pack_params_from(const Plan& plan)
{
    return {
        .in_format     = plan.pack.in_format,
        .out_format    = plan.pack.writes,
        .dest_fp32     = plan.pack.dest_fp32,
        .face_r_dim    = plan.pack.face_r_dim,
        .num_faces     = plan.pack.num_faces,
        .tiles         = plan.work.tile_rows * plan.work.tile_cols,
        .tile_words    = plan.pack.tile_bytes / l1_word_bytes,
        .relu          = plan.pack.relu,
        .l1_acc        = plan.pack.l1_acc,
        .untilize      = plan.pack.untilize,
        .sum_tiles     = plan.pack.sum_tiles,
        .runtime_tiles = plan.work.rows_from != CountSource::Fixed || plan.work.cols_from != CountSource::Fixed,
        .untilize_tiles = plan.pack.untilize_tiles,
        .interleaved_rows = plan.pack.interleaved_rows,
    };
}

// ---- constants and helpers ------------------------------------------------------------------------------------------

inline constexpr std::uint32_t pack_rows_per_pacr      = 4;        ///< one PACR with all four Dest read interfaces reads 4 Dest rows
inline constexpr std::uint8_t pack_all_read_interfaces = 0;        ///< PACR interface mask 0: all four read interfaces
inline constexpr std::uint32_t pack_zero_relu          = 1;        ///< STACC_RELU ApplyRelu mode 1: negatives to 0 (Packers/ReLU.md)
inline constexpr std::uint32_t pack_no_relu            = 0;        ///< STACC_RELU ApplyRelu mode 0: values pass unchanged
inline constexpr std::uint32_t pack_all_datums_mask    = 0xffff;   ///< PCK_EDGE_OFFSET mask with every datum of a face row kept
inline constexpr std::uint32_t pack_no_downsampling    = 0;        ///< Downsample_mask 0 keeps every datum (Packers/Downsampling.md)
inline constexpr std::uint32_t pack_one_read_per_plane = 1;        ///< pack_reads_per_xy_plane outside reduce (_llk_pack_reduce_mask_clear_)
inline constexpr std::uint32_t pack_packer0_addr_flag  = 1u << 31; ///< L1_Dest_addr bit 31 on packer 0: the other packers' addresses are offsets
                                                                   ///< from it (OutputAddressGenerator.md); set as program_packer_destination does
inline constexpr std::uint32_t pack_fp32_exp_bias = 127;           ///< exponent bias of the 8-bit-exponent (B) formats
inline constexpr std::uint32_t pack_bfp_a_min_exp = 14;            ///< minus the smallest normal exponent of the 5-bit-exponent (A) formats: 1 - bias 15
/// Exponent threshold for FP32 Dest to a BFP-A (5-bit exponent) L1 format: datums whose 8-bit exponent is below
/// pack_fp32_exp_bias - pack_bfp_a_min_exp (113) are not representable in A and become 0 (reconfigure_exp_threshold).
inline constexpr std::uint32_t pack_bfp_a_exp_threshold = pack_fp32_exp_bias - pack_bfp_a_min_exp;

// The packer address modifier slots the PACRs name.
inline constexpr std::uint8_t pack_next_rows = 0; ///< Y on by pack_rows_per_pacr
inline constexpr std::uint8_t pack_run_end   = 1; ///< Y (and Z) back to 0: the run is done
inline constexpr std::uint8_t pack_next_face = 2; ///< tiny tiles: Z on by one (the next 16-row Dest face)

inline constexpr std::uint8_t pack_one_read_interface = 0b0001; ///< PACR interface mask: interface 0 alone, one Dest row (tiny tiles)
inline constexpr std::uint8_t pack_even_rows = 0b0101; ///< PACR interface mask: interfaces 0 and 2, Dest rows Y and Y + 2 (interleaved rows: an even face)
inline constexpr std::uint8_t pack_odd_rows  = 0b1010; ///< PACR interface mask: interfaces 1 and 3, Dest rows Y + 1 and Y + 3 (an odd face)
inline constexpr std::uint32_t pack_interleaved_half_rows      = 2 * max_face_rows; ///< interleaved rows: Dest rows of faces 0 and 1 (or 2 and 3)
inline constexpr std::uint32_t pack_interleaved_pacrs_per_face = max_face_rows / 2; ///< interleaved rows: two face rows per PACR
/// Dest rows of one Dest tile: Dest tiles are 32x32 for every pack (resolver/pack.h).
inline constexpr std::uint32_t pack_dest_rows_per_tile = faces_per_full_tile * max_face_rows;

/// The L1 tile is tiny (1x32): see the file comment.
constexpr bool pack_tiny(const pack_params& params)
{
    return params.face_r_dim < max_face_rows;
}

/// The input format the packer is told: FP8 (E4M3) output goes through the gasket's FP16, so the packer takes FP16
/// (set_packer_config).
constexpr std::uint32_t pack_in_data_format(const pack_params& params)
{
    return params.out_format == DataFormat::Fp8_e4m3 ? format_id(DataFormat::Float16) : format_id(params.in_format);
}

/// Bytes per datum of the packer's input format; the Dest strides count bytes of this size (InputAddressGenerator.md).
constexpr std::uint32_t pack_datum_bytes(const pack_params& params)
{
    return platform::format::datum_bytes(params.in_format);
}

/// Whether params' tiles go out as one block: one L1 address and one MOP run for all of them. Only for
/// L1 formats whose tile is nothing but its datums, so that consecutive tiles are consecutive data, and of those the
/// ones with 16- or 32-bit datums: Float32, Int32, Float16, Float16_b, UInt16. For them the packer has one output
/// stream (OutputAddressGenerator.md).
/// The rest keep one address and one Last per tile:
///   - block floats (Bfp8, Bfp4, Bfp2, A or B): a tile starts with its exponent section, which the packer writes
///     through a second stream. That stream starts at the address the first PACR samples, the data stream
///     Exp_section_size words after it, and both run linearly: in one block over several tiles the exponents of tile
///     1 would land on the mantissas of tile 0.
///   - Int8, UInt8: a tile is only its datums (Exp_section_size is 0), so by the same model a block would be right,
///     but they go through the address generator's branch for formats under 16 bits, as the block floats do, and no
///     test packs to them yet.
constexpr bool pack_in_blocks(const pack_params& params)
{
    // A sum pack (sum_tiles) sends every tile to the SAME L1 tile: each tile needs its own Last, so the per-tile form.
    // A tiny tile's two PACRs move Z, which only the per-tile form brings back with a Y set per tile.
    // Interleaved rows: PACR by PACR, per tile (pack_execute_interleaved).
    return datum_bits(params.out_format) >= 16 && !params.sum_tiles && !pack_tiny(params) && !params.untilize && !params.interleaved_rows;
}

/// PACRs that pack one tile: pack_rows_per_pacr rows each.
constexpr std::uint32_t pack_pacrs_per_tile(const pack_params& params)
{
    return pack_tiny(params) ? params.num_faces : params.num_faces * params.face_r_dim / pack_rows_per_pacr; // tiny: one row per face
}

/// Tiles one MOP run packs, the MOP's outer loop count: all of them in block form; all but the first in the sum form
/// (execute issues the first tile's PACRs itself; 0: no MOP); 1 in the per-tile form. Y counts the rows of a run's
/// tiles (13 bits: 127 full tiles) and platform::mop_max_loop_count is higher still; Dest holds 16 tiles.
constexpr std::uint32_t pack_run_tiles(const pack_params& params)
{
    // Interleaved rows: no MOP (execute issues the PACRs, pack_execute_interleaved).
    return params.interleaved_rows ? 0 : pack_in_blocks(params) || params.untilize ? params.tiles : params.sum_tiles ? params.tiles - 1 : 1;
}

// ---- configure ------------------------------------------------------------------------------------------------------

/// How the packer's Dest-side Y counter (Dest rows) or Z counter (Dest faces, tiny tiles) moves after a PACR.
struct pack_counter_step
{
    std::uint32_t incr; ///< added to the counter
    std::uint32_t clr;  ///< 1: the counter to 0
};

/// Programs packer address modifier SlotNumber (the number a PACR names it by): Y of the Dest side moves, nothing else does. Z of the Dest side stays 0,
/// and the L1 side never moves: the output address comes from L1_Dest_addr and the packer's write pointer.
template <std::uint8_t SlotNumber, pack_counter_step Y, pack_counter_step Z = pack_counter_step {.incr = 0, .clr = 0}>
inline __attribute__((always_inline)) void pack_set_addr_mod()
{
    using cfg::AddrMod;
    static_assert(SlotNumber < 8, "there are 8 address modifier slots");
    constexpr cfg::Sec Slot = static_cast<cfg::Sec>(SlotNumber); // the HAL names the slot's config section
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<AddrMod[cfg::Src][cfg::Y].Incr, Slot, Y.incr>(),
        cfg::set<AddrMod[cfg::Src][cfg::Y].CR, Slot, 0>(), // no carriage return
        cfg::set<AddrMod[cfg::Src][cfg::Y].Clear, Slot, Y.clr>(),
        cfg::set<AddrMod[cfg::Dest][cfg::Y].Incr, Slot, 0>(),
        cfg::set<AddrMod[cfg::Dest][cfg::Y].CR, Slot, 0>(),
        cfg::set<AddrMod[cfg::Dest][cfg::Y].Clear, Slot, 0>(),
        cfg::set<AddrMod[cfg::Src][cfg::Z].Incr, Slot, Z.incr>(),
        cfg::set<AddrMod[cfg::Src][cfg::Z].Clear, Slot, Z.clr>(),
        cfg::set<AddrMod[cfg::Dest][cfg::Z].Incr, Slot, 0>(),
        cfg::set<AddrMod[cfg::Dest][cfg::Z].Clear, Slot, 0>());
}

/// Every 2-bit entry of TILE_ROW_SET_MAPPING_0 to 0 (every face row on edge mask set 0): the whole word, one WRCFG
/// from the zero GPR. Not as immediate field writes: those are RMWCIBs, a read-modify-write of the word, and ttsim
/// does not model reading it (GAPS.md G2). The word holds nothing but the 16 entries, so the whole-word write is exact.
inline constexpr const cfg::Field& pack_row_set_mapping_anchor = cfg::TileRowSetMapping[0][0];
static_assert(pack_row_set_mapping_anchor.shamt(cfg::Sec::S0) == 0, "the anchor is the field at bit 0 of TILE_ROW_SET_MAPPING_0");
static_assert(
    cfg::TileRowSetMapping[0][cfg::detail::TileSetMappingEntryCount - 1].addr32(cfg::Sec::S0) == pack_row_set_mapping_anchor.addr32(cfg::Sec::S0),
    "all entries of mapping 0 are in one word");
inline __attribute__((always_inline)) void pack_clear_row_set_mapping()
{
    cfg::write<cfg::Access::TensixCfgUnit, pack_row_set_mapping_anchor, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Wait>(
        hal::gpr<platform::gpr_map::pack::zero>());
}

/// One PACR of a tile: all four read interfaces, then the counters move by address modifier slot addr_mod; boundary
/// Last closes the output (the tile, or in block form the run).
constexpr hal::pack::DataTransfer pack_transfer(std::uint8_t addr_mod, hal::pack::TileBoundary boundary, std::uint8_t interfaces = pack_all_read_interfaces)
{
    return {.address_modifier = addr_mod, .interfaces = interfaces, .boundary = boundary};
}

/// The same PACR as an instruction word, for the MOP.
constexpr std::uint32_t pack_pacr(std::uint8_t addr_mod, hal::pack::TileBoundary boundary, std::uint8_t interfaces = pack_all_read_interfaces)
{
    return pack_transfer(addr_mod, boundary, interfaces).get_operation();
}

/// L1_Dest_addr's value for an output that starts at L1 word word_address (16-byte words).
constexpr std::uint32_t pack_l1_dest_addr(std::uint32_t word_address)
{
    return pack_packer0_addr_flag | word_address;
}

/// Packer 0's config word with Pack_L1_Acc (THCON SEC0 REG1, third word), every field a constant: downsampling off,
/// L1 accumulation L1Acc, and the exponent threshold and 4-bit-exponent FP8 fields of P's formats.
template <pack_params P, std::uint32_t L1Acc>
inline __attribute__((always_inline)) void pack_write_l1_acc_word()
{
    using r1                     = cfg::ThconReg1Fields;
    constexpr bool fp8_e4m3      = P.out_format == DataFormat::Fp8_e4m3;
    constexpr bool exp_threshold = P.dest_fp32 && platform::format::is_block_float_5bit_exponent(P.out_format);
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<r1::Downsample_mask, cfg::Sec::S0, pack_no_downsampling>(),
        cfg::set<r1::Downsample_rate, cfg::Sec::S0, 0>(), // as configure_pack: config zeroed
        cfg::set<r1::Pack_L1_Acc, cfg::Sec::S0, L1Acc>(),
        cfg::set<r1::Exp_threshold_en, cfg::Sec::S0, exp_threshold ? 1u : 0u>(),
        cfg::set<r1::Pac_LF8_4b_exp, cfg::Sec::S0, fp8_e4m3 ? 1u : 0u>(),
        cfg::set<r1::Exp_threshold, cfg::Sec::S0, exp_threshold ? pack_bfp_a_exp_threshold : 0u>());
}

// ---- untilize (extension llk2.ext.untilize) --------------------------------------------------------------------------
//
// The Dest layout copy<.untilize> writes (llk_lib/copy.h), rows from the tensor's first row, one Dest row = one face
// row of 16 datums: faces 0 and 1 of tile t at 128 + 32 t (face 0's 16 rows, then face 1's), faces 2 and 3 at 32 t.
// With the Dest remap on (copy<.untilize> turns it on) a strided PACR (DestAccess::Strided) with all four read
// interfaces reads four rows 16 apart, Dest rows R, R + 16, R + 32, R + 48: for a pair offset of 128 and R = 128 + y
// that is row y of t0.F0, t0.F1, t1.F0, t1.F1, 64 datums of output row y, and with Z one block on (Zstride: 64 rows)
// those of tiles 2 and 3. So a row of the output is one PACR (2 tiles) or two (3 or 4 tiles; with 3 the second reads
// two interfaces, tile 2's 32 datums), and the packer writes them one after another into L1: 32 rows of 32 x tiles
// datums, the bytes of LLK 1.0's fast_untilize (llk_pack_fast_untilize.h, its contiguous path).
//
//   address modifiers   pack_untilize_next_block (Z on by one: the next block of two tiles), pack_untilize_next_row
//                       (Y on by one row, Z back to 0)
//   MOP                 16 rows: per row the one or two PACRs; the last PACR of the run is the phase's own
//   execute             L1_Dest_addr once; then two phases of 16 rows, faces 0/1 (Dest offset + 128) and faces 2/3
//                       (+ 0). The first phase's last PACR leaves the output open (no Last) so the second goes on
//                       where it stopped; the second's closes it. Before each phase execute patches that one MOP word.
// The Dest offsets and the order are LLK 1.0's (llk_fast_untilize_common.h): whichever way the remap maps the rows,
// math and pack name the same ones as 1.0.

inline constexpr std::uint8_t pack_untilize_next_block = 0; ///< untilize: Z on by one (the next two tiles)
inline constexpr std::uint8_t pack_untilize_next_row   = 1; ///< untilize: Y on by one row, Z to 0
inline constexpr std::uint32_t pack_untilize_rows      = max_face_rows;      ///< rows of one phase: a face's
inline constexpr std::uint32_t pack_untilize_first_pair_offset = 128;        ///< Dest offset of faces 0 and 1 (copy_untilize_first_pair_row)
inline constexpr std::uint32_t pack_untilize_block_rows = 4 * max_face_rows; ///< Dest rows of one block: two tiles' face pairs
inline constexpr std::uint8_t pack_two_read_interfaces  = 0b0011;            ///< PACR interface mask: interfaces 0 and 1

/// A strided untilize PACR.
constexpr std::uint32_t pack_untilize_pacr(std::uint8_t addr_mod, std::uint8_t interfaces, hal::pack::TileBoundary boundary)
{
    return hal::pack::DataTransfer {
        .address_modifier = addr_mod, .interfaces = interfaces, .dest_access = hal::pack::DestAccess::Strided, .boundary = boundary}
        .get_operation();
}

/// The read interfaces of a row's last PACR: the second block's two tiles (all four), or with 3 tiles its one (two).
constexpr std::uint8_t pack_untilize_tail_interfaces(std::uint32_t tiles)
{
    return tiles == 3 ? pack_two_read_interfaces : pack_all_read_interfaces;
}

/// The run's last PACR: the second phase's closes the output (Last), the first's does not.
constexpr std::uint32_t pack_untilize_last_pacr(std::uint32_t tiles, bool last)
{
    return pack_untilize_pacr(
        pack_untilize_next_row, pack_untilize_tail_interfaces(tiles), last ? hal::pack::TileBoundary::Last : hal::pack::TileBoundary::NotLast);
}

// The tiles form (pack_params::untilize_tiles: ordinary Dest tiles, 1.0's pack_untilize; resolver/pack.h). Tile t of
// the row at Dest rows 64 t .. (its faces 0..3 at 16 rows each). A strided PACR with read interfaces 0 and 1 from row
// 64 t + y reads row y of t.F0 and t.F1 (rows 16 apart), 32 datums of output row y; from 64 t + 32 + y the start
// row's own interface is 2, so the same mask reads t.F2 and t.F3 (PACR.md: the mask is shifted by it), row y + 16.
// The same strides and address modifiers as above, with Z stepping one tile (Zstride: 64 rows, pack_untilize_block_rows):
//   MOP                 16 rows: per row one PACR per tile, Z on by one (pack_untilize_next_block), the row's last
//                       one Y on by one and Z back to 0 (pack_untilize_next_row); the run's last PACR is the phase's own
//   execute             L1_Dest_addr once; then two phases of 16 rows, faces 0/1 (Dest offset + 0) and faces 2/3
//                       (+ 32), the first left open (no Last), the second closed, as above.
// 1.0 (llk_pack_untilize.h) walks the tiles with W and closes every output row with its own Last and a new L1 address
// (row pitch full_ct_dim); with the window the whole row (block_ct_dim = full_ct_dim) the rows follow each other in
// L1, so one open output gives the same bytes.
inline constexpr std::uint32_t pack_untilize_tiles_second_offset = 2 * max_face_rows; ///< Dest offset of faces 2 and 3 of every tile

/// The run's last PACR of the tiles form: the second phase's closes the output (Last), the first's does not.
constexpr std::uint32_t pack_untilize_tiles_last_pacr(bool last)
{
    return pack_untilize_pacr(pack_untilize_next_row, pack_two_read_interfaces, last ? hal::pack::TileBoundary::Last : hal::pack::TileBoundary::NotLast);
}

/// The MOP of one phase of the tiles form, tiles (1..8) a row, as the second phase runs it.
constexpr auto pack_untilize_tiles_run_mop(std::uint32_t tiles)
{
    const auto row = hal::mop::loop(tiles, pack_untilize_pacr(pack_untilize_next_block, pack_two_read_interfaces, hal::pack::TileBoundary::NotLast));
    return hal::mop::loop(pack_untilize_rows, row)
        .patch(hal::mop::last_inner, pack_untilize_pacr(pack_untilize_next_row, pack_two_read_interfaces, hal::pack::TileBoundary::NotLast))
        .patch(hal::mop::last_outer, pack_untilize_tiles_last_pacr(true));
}

/// The MOP of one phase of tiles (2..4) tiles, as the second phase runs it (configure leaves it so; execute patches
/// the last PACR before each phase).
constexpr auto pack_untilize_run_mop(std::uint32_t tiles)
{
    const auto row = tiles == 2 ? hal::mop::loop(1, pack_untilize_pacr(pack_untilize_next_row, pack_all_read_interfaces, hal::pack::TileBoundary::NotLast))
                                : hal::mop::loop(
                                      1,
                                      pack_untilize_pacr(pack_untilize_next_block, pack_all_read_interfaces, hal::pack::TileBoundary::NotLast),
                                      pack_untilize_pacr(pack_untilize_next_row, pack_untilize_tail_interfaces(tiles), hal::pack::TileBoundary::NotLast));
    return hal::mop::loop(pack_untilize_rows, row).patch(hal::mop::last_outer, pack_untilize_last_pacr(tiles, true));
}

/// Whether the MOP's outer loop count is a run-time value: a run-time tile count in the block or the sum form (the
/// per-tile form's run is one tile whatever the count). configure then leaves the MOP to execute, which programs it
/// with the count: once per call, as configure does for a compile-time count.
constexpr bool pack_runtime_mop(const pack_params& params)
{
    return params.runtime_tiles && (pack_in_blocks(params) || params.sum_tiles);
}

/// The MOP of one run of run_tiles tiles of P. Inner loop: the PACRs of a tile; outer loop: the tiles of the run.
/// Every PACR moves Y on by its rows (the tiles follow each other in Dest), the run's final one clears Y and closes
/// the output (Last). In the sum form every tile's last PACR has Last: each tile goes to the same L1 tile.
constexpr auto pack_run_mop(const pack_params& params, const std::uint32_t run_tiles)
{
    if (params.untilize)
    {
        return params.untilize_tiles ? pack_untilize_tiles_run_mop(run_tiles) : pack_untilize_run_mop(run_tiles);
    }
    // A tiny tile: one PACR of one Dest row per face, the face step through Z (file comment).
    const bool tiny                  = pack_tiny(params);
    const std::uint8_t interfaces    = tiny ? pack_one_read_interface : pack_all_read_interfaces;
    const std::uint32_t next_rows_op = pack_pacr(tiny ? pack_next_face : pack_next_rows, hal::pack::TileBoundary::NotLast, interfaces);
    constexpr std::uint32_t tile_end_op = pack_pacr(pack_next_rows, hal::pack::TileBoundary::Last);
    const std::uint32_t run_end_op      = pack_pacr(pack_run_end, hal::pack::TileBoundary::Last, interfaces);
    const auto run_mop = hal::mop::loop(run_tiles, hal::mop::loop(pack_pacrs_per_tile(params), next_rows_op)).patch(hal::mop::last_outer, run_end_op);
    // The last PACR of every tile but the run's last is the inner loop's own op (next_rows_op) unless the tiles are
    // summed. A run of one tile issues no such PACR, and the HAL refuses a patch that is never issued.
    return params.sum_tiles && run_tiles != 1 ? run_mop.patch(hal::mop::last_inner, tile_end_op) : run_mop;
}

/// MOP template 1 for a run of run_tiles tiles, a run-time count (pack_runtime_mop): execute programs it, where the
/// count is known.
template <pack_params P>
inline __attribute__((always_inline)) void pack_program_runtime_mop(const std::uint32_t run_tiles)
{
    hal::mop::program(pack_run_mop(P, run_tiles));
}

/// MOP template 1 for P, a compile-time count: one run of pack_run_tiles(P) tiles (a sum of one tile programs no
/// MOP). With a run-time count configure leaves the MOP to execute (pack_program_runtime_mop).
template <pack_params P>
inline __attribute__((always_inline)) void pack_program_mop()
{
    static_assert(pack_run_tiles(P) <= platform::mop_max_loop_count, "a run's tiles must fit the MOP's outer loop count");
    if constexpr (pack_run_tiles(P) != 0 && !pack_runtime_mop(P))
    {
        constexpr auto run_mop = pack_run_mop(P, pack_run_tiles(P));
        hal::mop::program(run_mop);
    }
}

/// Configure, the Dest-side Y stride, in bytes of the input format: one Dest row. X steps through the counter itself
/// (Xstride 0). No other stride is written, because the counter it multiplies stays 0 for the whole op, whatever the
/// register holds: configure sets every counter to 0 (pack_configure_counters), and the address modifiers move only
/// the Dest side's Y (pack_set_addr_mod). That is the Dest side's Z and W, and the L1 side (register set 1), whose
/// strides multiply channel 1's Y, Z and W (OutputAddressGenerator.md: there is no X term).
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_dest_stride()
{
    using cfg::PackerReg;
    constexpr std::uint32_t y_stride = face_cols * pack_datum_bytes(P);
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Xstride, cfg::Sec::S0, 0>(),
        cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Ystride, cfg::Sec::S0, y_stride>());
    // untilize moves Z by a block of two tiles' face pairs (pack_untilize_run_mop); W stays 0 (1.0 writes two blocks).
    if constexpr (P.untilize)
    {
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Zstride, cfg::Sec::S0, pack_untilize_block_rows * y_stride>(),
            cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Wstride, cfg::Sec::S0, 2 * pack_untilize_block_rows * y_stride>());
    }
    // A tiny tile's PACRs move Z, one 16-row face of Dest (file comment, "Tiny tiles"): its stride too.
    if constexpr (pack_tiny(P))
    {
        cfg::write<cfg::Access::TensixCfgUnit>(
            cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Zstride, cfg::Sec::S0, max_face_rows * y_stride>(),
            cfg::set<cfg::Packer[0].AddrCtrl[PackerReg::Reg0].Wstride, cfg::Sec::S0, 0>());
    }
}

/// Configure, the Dest format the gasket and ReLU see (Dstacc, no override), and ReLU itself. ReluThreshold is not
/// written: only the threshold modes (ApplyRelu 2, 3) read it (ReLU.md), and this op sets mode 0 or 1. These are the
/// words shared with the math thread ("Shared config words and waits" in the file comment).
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_dest_format_and_relu()
{
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::AluFormatSpecReg::Dstacc_val, cfg::Sec::S0, 0>(),
        cfg::set<cfg::AluFormatSpecReg::Dstacc_override, cfg::Sec::S0, 0>(),
        cfg::set<cfg::AluFormatSpecReg2::Dstacc, cfg::Sec::S0, pack_in_data_format(P)>(), // FP16 for FP8 (E4M3) output, as the packer's
        cfg::set<cfg::StaccRelu::ApplyRelu, cfg::Sec::S0, P.relu ? pack_zero_relu : pack_no_relu>());
}

/// Configure, how the packer reads Dest: 32-bit datums with a 32-bit Dest or a 32-bit input format; 8-bit integers;
/// unsigned for UINT8 output; mantissa rounded to 10 bits where the conversion needs it (set_packer_config).
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_dest_read()
{
    constexpr bool fp8_e4m3  = P.out_format == DataFormat::Fp8_e4m3;
    constexpr bool read_32b  = is_32bit_format(P.in_format) || P.dest_fp32;
    constexpr bool read_int8 = !read_32b && (P.in_format == DataFormat::Int8 || P.in_format == DataFormat::UInt8);
    constexpr bool round_10b = (P.dest_fp32 && P.in_format == DataFormat::Float16) || (!platform::format::has_5bit_exponent(P.in_format) && fp8_e4m3);
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::PckDestRdCtrl::Read_32b_data, cfg::Sec::S0, read_32b ? 1u : 0u>(),
        cfg::set<cfg::PckDestRdCtrl::Read_unsigned, cfg::Sec::S0, P.out_format == DataFormat::UInt8 ? 1u : 0u>(),
        cfg::set<cfg::PckDestRdCtrl::Read_int8, cfg::Sec::S0, read_int8 ? 1u : 0u>(),
        cfg::set<cfg::PckDestRdCtrl::Round_10b_mant, cfg::Sec::S0, round_10b ? 1u : 0u>());
}

/// Configure, packer 0's config (THCON SEC0 REG1), every field but L1_Dest_addr (execute's), Unp_LF8_4b_exp (the
/// unpacker's) and the word with Pack_L1_Acc (pack_configure_l1_acc). The exponent section: one exponent block per
/// face for block formats; none for FP8 and INT8.
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_packer_words()
{
    using r1                           = cfg::ThconReg1Fields;
    constexpr std::uint32_t in_format  = pack_in_data_format(P);
    constexpr std::uint32_t out_format = format_id(P.out_format);
    constexpr bool no_exponents        = out_format == format_id(DataFormat::Lf8) || out_format == format_id(DataFormat::Int8);
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<r1::Row_start_section_size, cfg::Sec::S0, 0>(), // no row-start section: no compression
        cfg::set<r1::Exp_section_size, cfg::Sec::S0, no_exponents ? 0u : P.num_faces>());
    // The fields below without a comment are 0, as configure_pack (cpack_common.h) leaves them: it zeroes the whole
    // config before setting the formats and section sizes.
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<r1::Disable_zero_compress, cfg::Sec::S0, 1>(),   // plain tiles, no zero compression
        cfg::set<r1::Add_l1_dest_addr_offset, cfg::Sec::S0, 0>(), // the address is L1_Dest_addr alone
        cfg::set<r1::Disable_pack_zero_flags, cfg::Sec::S0, 0>(),
        cfg::set<r1::ovrd_default_throttle_mode, cfg::Sec::S0, 0>(),
        cfg::set<r1::Out_data_format, cfg::Sec::S0, out_format>(),
        cfg::set<r1::In_data_format, cfg::Sec::S0, in_format>(),
        cfg::set<r1::Dis_shared_exp_assembler, cfg::Sec::S0, 0>(),
        cfg::set<r1::Auto_set_last_pacr_intf_sel, cfg::Sec::S0, 0>(),
        cfg::set<r1::Enable_out_fifo, cfg::Sec::S0, 0>(),
        cfg::set<r1::Sub_l1_tile_header_size, cfg::Sec::S0, 0>(), // 0: nothing to subtract; platform::l1::word_address already points one word before the data
        cfg::set<r1::Source_interface_selection, cfg::Sec::S0, 0>(), // read Dest, not L1
        cfg::set<r1::pack_start_intf_pos, cfg::Sec::S0, 0>(),
        cfg::set<r1::All_pack_disable_zero_compress_ovrd, cfg::Sec::S0, 0>(),
        cfg::set<r1::Add_tile_header_size, cfg::Sec::S0, 0>(),
        cfg::set<r1::pack_dis_y_pos_start_offset, cfg::Sec::S0, 0>(),
        cfg::set<r1::L1_source_addr, cfg::Sec::S0, 0>());
}

/// Configure, the word that holds Pack_L1_Acc: the bit on for Toggle::On and off otherwise. A Toggle::Runtime l1_acc
/// is execute's to turn on (pack_set_runtime_l1_acc).
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_l1_acc()
{
    pack_write_l1_acc_word<P, P.l1_acc == Toggle::On ? 1u : 0u>();
}

/// Configure, edge masking off: one read per XY plane, every datum kept, every row on mask 0
/// (_llk_pack_reduce_mask_clear_). The other PACK_COUNTERS fields are 0, as configure_pack writes them (the whole
/// word 0, then pack_reads_per_xy_plane = 1): no automatic last-PACR generation.
inline __attribute__((always_inline)) void pack_configure_edge_mask()
{
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::PackCounters::pack_per_xy_plane, cfg::Sec::S0, 0>(),
        cfg::set<cfg::PackCounters::pack_reads_per_xy_plane, cfg::Sec::S0, pack_one_read_per_plane>(),
        cfg::set<cfg::PackCounters::pack_xys_per_tile, cfg::Sec::S0, 0>(),
        cfg::set<cfg::PackCounters::pack_yz_transposed, cfg::Sec::S0, 0>(),
        cfg::set<cfg::PackCounters::auto_ctxt_inc_xys_cnt, cfg::Sec::S0, 0>());
    cfg::write<cfg::Access::TensixCfgUnit>(
        cfg::set<cfg::PckEdgeOffsetSec0::mask, cfg::Sec::S0, pack_all_datums_mask>(),
        cfg::set<cfg::PckEdgeMode::mode, cfg::Sec::S0, 0>(),
        cfg::set<cfg::PckEdgeTileRowSetSelect::select, cfg::Sec::S0, 0>());
    // Every 2-bit entry of TILE_ROW_SET_MAPPING_0 to 0, whole, from the zero GPR (pack_clear_row_set_mapping). Immediate
    // field writes would let a state-tracking compiler know the value without knowing GPR 0, but ttsim cannot run them
    // (GAPS.md G2).
    pack_clear_row_set_mapping();
}

/// Configure, the address modifiers the PACRs name: two, and for tiny tiles the face step, with Z cleared at the end.
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_addr_mods()
{
    if constexpr (P.untilize)
    {
        pack_set_addr_mod<pack_untilize_next_block, pack_counter_step {.incr = 0, .clr = 0}, pack_counter_step {.incr = 1, .clr = 0}>();
        pack_set_addr_mod<pack_untilize_next_row, pack_counter_step {.incr = 1, .clr = 0}, pack_counter_step {.incr = 0, .clr = 1}>();
        return;
    }
    pack_set_addr_mod<pack_next_rows, pack_counter_step {.incr = pack_rows_per_pacr, .clr = 0}>();
    if constexpr (pack_tiny(P))
    {
        pack_set_addr_mod<pack_run_end, pack_counter_step {.incr = 0, .clr = 1}, pack_counter_step {.incr = 0, .clr = 1}>();
        pack_set_addr_mod<pack_next_face, pack_counter_step {.incr = 0, .clr = 0}, pack_counter_step {.incr = 1, .clr = 0}>();
    }
    else
    {
        pack_set_addr_mod<pack_run_end, pack_counter_step {.incr = 0, .clr = 1}>();
    }
}

/// Configure, the address counters to 0, except channel 1's X: the last datum of a row, so each read interface takes
/// one 16-datum row (InputNumDatums = channel 1 X - channel 0 X + 1).
inline __attribute__((always_inline)) void pack_configure_counters()
{
    using namespace hal::counters::adc;
    hal::counters::set<
        AddrCounter {.channel0 = {.x = 0, .y = 0, .z = 0, .w = 0}, .channel1 = {.x = face_cols - 1, .y = 0, .z = 0, .w = 0}}.for_clients<Client::Packers>()>();
}

/// Configure, the high half of the GPR execute writes the Dest row through (pack_set_dest_row_gpr): 0, so that execute
/// writes only the low half. Only execute writes that GPR on the pack thread, and only its low half, so it stays 0
/// for every execute behind this configure, a hit's included (the record, pack_programmed_for, is only true behind a
/// configure in this launch).
inline __attribute__((always_inline)) void pack_configure_dest_row_high()
{
    hal::scalar::set_high<0>(hal::gpr<platform::gpr_map::pack::scratch0>());
}

/// Programs the packer for P, completely. Waits for earlier packs to finish first. The body is the order of what is
/// issued.
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure()
{
    static_assert(
        (P.num_faces == faces_per_full_tile && P.face_r_dim == max_face_rows) ||
            (P.num_faces == faces_per_face_row && P.face_r_dim == 1 && !P.sum_tiles && P.l1_acc == Toggle::Off),
        "32x32 tiles, or 1x32 L1 tiles without L1 accumulation, for now: the MOP and strides assume them");

    // Nothing below may change while an earlier pack still runs: hold config writes and address counter updates
    // until the packer is idle. This is the pack's one wait for the packer (execute relies on it). A plain STALLWAIT,
    // not a platform::stall_scope: a state-tracking compiler that is told the scope may delete the wait whenever it
    // finds the writes behind it not to need it, which by its model is always for the packer's own words (file comment).
    hal::sync::wait::stall<StallTarget::Config | StallTarget::Tdma, StallCondition::PackerIdle>();

    pack_configure_dest_stride<P>();          // 1. the Dest-side Y stride: one Dest row
    pack_configure_dest_format_and_relu<P>(); // 2. Dstacc and ReLU (the words shared with math)
    pack_configure_dest_read<P>();            // 3. how the packer reads Dest: width, sign, rounding
    pack_configure_packer_words<P>();         // 4. packer 0's config: formats, exponent section, no compression
    pack_configure_l1_acc<P>();               // 5. the word with Pack_L1_Acc
    pack_configure_edge_mask();               // 6. edge masking off
    pack_configure_addr_mods<P>();            // 7. the two address modifiers the PACRs name
    pack_program_mop<P>();                    // 8. the MOP of one run; MopCfg is written by RISC-V stores behind a
                                              //    wait for the MOP expander (hal::mop::program)
    pack_configure_counters();                // 9. the address counters
    pack_configure_dest_row_high();           // 10. the high half of execute's Dest row GPR
}

// ---- configure out of line (llk_lib/outline.h) ------------------------------------------------------------------------
//
// pack_configure<P> reads P's tile count in one place only: the MOP's outer loop (step 8, pack_run_tiles). The
// out-of-line configure takes that count as an argument and is templated on P with tiles 1, so the packs of one
// configuration at different tile counts share one body. It issues what pack_configure<P> issues, in the same order:
// the MOP words are the same pack_run_mop(P, run tiles), built from the argument.

/// P as the out-of-line configure reads it: every field but the tile count (1).
constexpr pack_params pack_configure_params(const pack_params& params)
{
    pack_params p = params;
    p.tiles       = 1;
    return p;
}

/// Step 8 with the run's tile count as an argument: pack_program_mop<P> for a P of Q's configuration and
/// pack_run_tiles(P) == run_tiles.
template <pack_params Q>
inline __attribute__((always_inline)) void pack_program_mop_for(const std::uint32_t run_tiles)
{
    if constexpr (!pack_runtime_mop(Q))
    {
        if (run_tiles != 0)
        {
            hal::mop::program(pack_run_mop(Q, run_tiles));
        }
    }
}

/// pack_configure<P> out of line, for Q = pack_configure_params(P) and run_tiles = pack_run_tiles(P). Wait false: the
/// caller has just issued configure's wait for the packer (pack_configure_once), with nothing issued since.
template <pack_params Q, bool Wait = true>
LLK2_OUTLINE void pack_configure_outlined(const std::uint32_t run_tiles)
{
    static_assert(
        (Q.num_faces == faces_per_full_tile && Q.face_r_dim == max_face_rows) ||
            (Q.num_faces == faces_per_face_row && Q.face_r_dim == 1 && !Q.sum_tiles && Q.l1_acc == Toggle::Off),
        "32x32 tiles, or 1x32 L1 tiles without L1 accumulation, for now: the MOP and strides assume them");
    if constexpr (Wait)
    {
        hal::sync::wait::stall<StallTarget::Config | StallTarget::Tdma, StallCondition::PackerIdle>(); // pack_configure's one wait
    }
    pack_configure_dest_stride<Q>();          // 1.
    pack_configure_dest_format_and_relu<Q>(); // 2.
    pack_configure_dest_read<Q>();            // 3.
    pack_configure_packer_words<Q>();         // 4.
    pack_configure_l1_acc<Q>();               // 5.
    pack_configure_edge_mask();               // 6.
    pack_configure_addr_mods<Q>();            // 7.
    pack_program_mop_for<Q>(run_tiles);       // 8.
    pack_configure_counters();                // 9.
    pack_configure_dest_row_high();           // 10. the high half of execute's Dest row GPR
}

/// Whether two MOPs of Q's configuration that differ in their run's tile count differ in nothing else: the per-tile
/// form's run is one tile whatever the count (the MOPs are equal), and the block form's run differs only in the outer
/// loop count. The sum form's patches depend on the count (pack_run_mop), so it reprograms the MOP.
constexpr bool pack_mop_differs_in_outer_count_only(const pack_params& params)
{
    return !params.sum_tiles && !params.untilize && !pack_runtime_mop(params); // untilize: the tile count changes the MOP's PACRs
}

/// The words of two MOPs of P, at tile counts a and b, but the outer loop count are equal (the check of
/// pack_mop_differs_in_outer_count_only).
constexpr bool pack_mops_equal_but_outer_count(const pack_params& params, const std::uint32_t a, const std::uint32_t b)
{
    pack_params pa = params, pb = params;
    pa.tiles = a;
    pb.tiles = b;
    const auto ma = pack_run_mop(pa, pack_run_tiles(pa));
    const auto mb = pack_run_mop(pb, pack_run_tiles(pb));
    return ma.inner_count == mb.inner_count && ma.start_op == mb.start_op && ma.end_op == mb.end_op && ma.second_end_op == mb.second_end_op &&
           ma.op == mb.op && ma.alternate_op == mb.alternate_op && ma.last_outer_op == mb.last_outer_op && ma.last_inner_op == mb.last_inner_op &&
           (pack_in_blocks(params) || ma.outer_count == mb.outer_count);
}

/// The cache's other-tile-count path out of line, right behind pack_configure_once's wait for the packer: the packer
/// holds Q's configuration at another tile count. Only the MOP can differ: in the per-tile form it does not (one tile
/// a run), in the block form only its outer loop count does, so that one MopCfg word is rewritten
/// (hal::mop::update, behind the MOP expander's sync, as hal::mop::program). The address counters and the high half
/// of the Dest-row GPR are as configure left them: what was executed since is Q's own execute ("The address counters
/// on a hit", pack_configure_dest_row_high). The sum form reprograms its MOP, the counters and the GPR, as configure.
template <pack_params Q>
LLK2_OUTLINE void pack_configure_tile_count_outlined(const std::uint32_t run_tiles)
{
    // No wait: its only caller, pack_configure_miss, runs right behind pack_configure_once's wait for the packer.
    if constexpr (Q.interleaved_rows)
    {
        // No MOP: nothing depends on the tile count.
    }
    else if constexpr (pack_mop_differs_in_outer_count_only(Q))
    {
        static_assert(pack_mops_equal_but_outer_count(Q, 1, 2) && pack_mops_equal_but_outer_count(Q, 2, platform::mop_max_loop_count),
                      "a tile count changes only the block form's MOP outer loop count");
        if constexpr (pack_in_blocks(Q))
        {
            hal::mop::update(hal::mop::outer_count, run_tiles);
        }
    }
    else
    {
        pack_program_mop_for<Q>(run_tiles);
        pack_configure_counters();
        pack_configure_dest_row_high();
    }
}

/// pack_configure<P>, out of line (shared by every tile count of P's configuration).
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_shared()
{
    static_assert(pack_run_tiles(P) <= platform::mop_max_loop_count, "a run's tiles must fit the MOP's outer loop count");
    static_assert(pack_runtime_mop(pack_configure_params(P)) == pack_runtime_mop(P) && pack_tiny(pack_configure_params(P)) == pack_tiny(P),
                  "pack_configure_params keeps what step 8 reads but the tile count");
    pack_configure_outlined<pack_configure_params(P)>(pack_run_tiles(P));
}

/// Whether execute changes Pack_L1_Acc after configure set it: a sum_tiles pack whose first tile does not (or may
/// not) accumulate turns it on for the rest.
constexpr bool pack_sum_switches_l1_acc(const pack_params& params)
{
    return params.sum_tiles && params.l1_acc != Toggle::On && params.tiles > 1;
}

// ---- configure only when the packer holds another configuration -----------------------------------------------------
//
// configure writes only constants of P (every run-time value, the Dest row and the L1 address, is execute's), and
// for most P execute changes none of what configure wrote. So a pack right behind a pack with the same P finds the
// packer exactly as configure would leave it, and configure would only repeat ~30 config writes, two SETC16 and the
// MOP's programming between the Dest hand-off and the first PACR, on the pack thread's critical path when packs come
// back to back (a single-buffered output). The pack thread therefore keeps, per kernel launch, the key of the P the
// packer is programmed for (pack_programmed_for), and pack_configure_once<P> runs configure only when it differs.
// The hit test. It compares one 32-bit word, the address of the key's tag (pack_config_tag<key>,
// pack_programmed_tag), with a constant, and a hit only branches over the miss's call. On back-to-back packs every
// RISC-V instruction between the wait for output space and the first PACR is on the critical path: the 64-bit
// compare, its stack reload and an out-of-line hit block (wait, then a jump back) cost ~15 cycles a pack on silicon
// (evidence/opt.pack_launch). The hit is deliberately not marked likely: that moves every miss's call out of line,
// which costs kernels whose packs alternate configurations (ql2 hub). The 64-bit key stays the record (the
// tile-count path compares it without the tile count); the tag is only its stand-in.
//
// What makes the record true:
//   - It lives in the pack thread's .bss: 0 (nothing known) at every kernel launch (do_crt0 / do_crt1 zero it, as
//     semaphores.h relies on), so the first pack of every launch configures, whatever an earlier kernel left behind.
//   - Only this file writes the registers configure writes on the pack thread (the packer's THCON words, the packer
//     address modifiers, PCK_EDGE / PACK_COUNTERS, the pack thread's MOP, the packers' address counters). The
//     shared words (ALU_FORMAT_SPEC Dstacc, STACC_RELU) are written byte-masked by the other threads, never in pack's
//     bits (file comment). Any new pack-thread code that writes one of them must call pack_forget_configuration().
//   - P is reusable (pack_config_reusable) only when execute leaves configure's state as it found it: not with a
//     Toggle::Runtime l1_acc or a sum that switches Pack_L1_Acc (execute writes the bit), and not with a run-time MOP
//     (execute programs the MOP with its count). Those configure on every call and leave the record at 0.
//   - The key holds every field of P that configure reads (pack_config_key), the formats as raw DataFormat values;
//     two P with the same key program the packer identically. Its structured binding names every member of
//     pack_params, so a new field does not compile until it is keyed or named as ignored.
// A hit keeps configure's packer-idle STALLWAIT (execute relies on it: the WRCFGs of the Dest offset and the L1
// address must not overtake an earlier pack's PACRs) and skips the rest, the address counter reset included: the
// packers' address counters are already where configure sets them ("The address counters on a hit", below).
// The tile count is configure's only through the MOP (pack_program_mop: the run's outer loop count, pack_run_tiles).
// So a P that differs from the programmed one only in its tile count (pack_config_key_but_tiles: a 4-tile round and
// a single tail tile of one tensor) takes the hit path plus pack_program_mop<P>, step 8 of configure, in configure's
// place in the order (behind the wait, before the counter reset).

/// Whether a pack with P leaves the packer as pack_configure<P> programmed it (see above).
constexpr bool pack_config_reusable(const pack_params& params)
{
    return params.l1_acc != Toggle::Runtime && !pack_sum_switches_l1_acc(params) && !pack_runtime_mop(params);
}

/// pack_programmed_for's "nothing known" value: no key is 0 (pack_config_key sets bit 63).
inline constexpr std::uint64_t pack_unknown_configuration = 0;

/// The configuration key of P: every field of pack_params but tile_words (only execute reads it), one byte each, in
/// one 64-bit word with bit 63 set (never 0). Two P have the same key only if they have the same values in every
/// field configure reads, so the formats go in as their raw DataFormat values: format_id() keeps only the low 4 bits,
/// under which Int8 and UInt8 (and Lf8 / Fp8_e4m3, Int32 / UInt32) are one value, and configure tells them apart
/// (Read_unsigned, the FP8 path).
/// Every member is named in the structured binding below: a field added to (or removed from) pack_params does not
/// compile here until it is either added to the key or named as ignored, whatever the struct's padding.
constexpr std::uint64_t pack_config_key(const pack_params& params)
{
    const auto& [in_format, out_format, dest_fp32, face_r_dim, num_faces, tiles, tile_words, relu, l1_acc, untilize, sum_tiles, runtime_tiles, untilize_tiles,
                 interleaved_rows] = params;
    static_cast<void>(tile_words); // execute's: the L1 address step
    const auto byte = [](std::uint64_t value, unsigned slot) { return value << (8 * slot); };
    return (1ull << 63) | byte(static_cast<std::uint8_t>(in_format), 0) | byte(static_cast<std::uint8_t>(out_format), 1) | byte(tiles, 2) |
           byte(face_r_dim, 3) | byte(num_faces, 4) | byte(static_cast<std::uint8_t>(l1_acc), 5) |
           byte(static_cast<std::uint64_t>(dest_fp32) | static_cast<std::uint64_t>(relu) << 1 | static_cast<std::uint64_t>(untilize) << 2 |
                    static_cast<std::uint64_t>(sum_tiles) << 3 | static_cast<std::uint64_t>(runtime_tiles) << 4 |
                    static_cast<std::uint64_t>(untilize_tiles) << 5 | static_cast<std::uint64_t>(interleaved_rows) << 6,
                6);
}

/// A pack_config_key without its tile count (byte 2): the key of everything configure programs but the MOP.
constexpr std::uint64_t pack_key_but_tiles(std::uint64_t key)
{
    return key & ~(0xffull << 16);
}

/// pack_config_key without the tile count.
constexpr std::uint64_t pack_config_key_but_tiles(const pack_params& params)
{
    return pack_key_but_tiles(pack_config_key(params));
}
namespace pack_key_check
{
inline constexpr pack_params base {.in_format = DataFormat::Int8, .out_format = DataFormat::Int8, .face_r_dim = 16, .num_faces = 4, .tiles = 4, .tile_words = 64};
/// base with one member changed through the callable.
template <class Change>
constexpr pack_params changed(Change change)
{
    pack_params p = base;
    change(p);
    return p;
}
/// Whether the change moves the key of everything but the MOP (the tile-count-only path must not take it).
template <class Change>
constexpr bool but_tiles_changes(Change change)
{
    return pack_config_key_but_tiles(changed(change)) != pack_config_key_but_tiles(base);
}
static_assert(!but_tiles_changes([](pack_params& p) { p.tiles = 1; }) && pack_config_key(changed([](pack_params& p) { p.tiles = 1; })) != pack_config_key(base),
              "pack_config_key_but_tiles: the tile count is masked, and only it");
static_assert(but_tiles_changes([](pack_params& p) { p.in_format = DataFormat::UInt8; }), "pack_config_key_but_tiles: in_format (Int8 / UInt8)");
static_assert(but_tiles_changes([](pack_params& p) { p.out_format = DataFormat::UInt8; }), "pack_config_key_but_tiles: out_format (Int8 / UInt8)");
static_assert(but_tiles_changes([](pack_params& p) { p.dest_fp32 = true; }), "pack_config_key_but_tiles: dest_fp32");
static_assert(but_tiles_changes([](pack_params& p) { p.face_r_dim = 1; }), "pack_config_key_but_tiles: face_r_dim");
static_assert(but_tiles_changes([](pack_params& p) { p.num_faces = 2; }), "pack_config_key_but_tiles: num_faces");
static_assert(but_tiles_changes([](pack_params& p) { p.relu = true; }), "pack_config_key_but_tiles: relu");
static_assert(but_tiles_changes([](pack_params& p) { p.l1_acc = Toggle::On; }), "pack_config_key_but_tiles: l1_acc");
static_assert(but_tiles_changes([](pack_params& p) { p.untilize = true; }), "pack_config_key_but_tiles: untilize");
static_assert(but_tiles_changes([](pack_params& p) { p.sum_tiles = true; }), "pack_config_key_but_tiles: sum_tiles");
static_assert(but_tiles_changes([](pack_params& p) { p.runtime_tiles = true; }), "pack_config_key_but_tiles: runtime_tiles");
static_assert(but_tiles_changes([](pack_params& p) { p.untilize_tiles = true; }), "pack_config_key_but_tiles: untilize_tiles");
static_assert(but_tiles_changes([](pack_params& p) { p.interleaved_rows = true; }), "pack_config_key_but_tiles: interleaved_rows");
} // namespace pack_key_check

/// Whether every field of P fits its byte of pack_config_key (the formats and l1_acc are one-byte types).
constexpr bool pack_config_key_fits(const pack_params& params)
{
    static_assert(sizeof(DataFormat) == 1 && sizeof(Toggle) == 1, "pack_config_key: a format or the Toggle no longer fits one byte");
    return params.tiles < 256 && params.face_r_dim < 256 && params.num_faces < 256;
}

/// Pack thread, this kernel launch: the key of the P the packer is programmed for, or pack_unknown_configuration.
/// In .bss: unknown at every launch.
inline std::uint64_t pack_programmed_for = pack_unknown_configuration;

/// One per configuration key, for the hit test: the address of pack_config_tag<key> stands for key in one 32-bit word
/// (opt.matmul's tag pattern: non-const, so the linker never merges two of them; distinct keys are distinct template
/// arguments, so distinct objects with distinct addresses).
template <std::uint64_t Key>
inline char pack_config_tag = 0;

/// Pack thread, this kernel launch: &pack_config_tag<pack_programmed_for>, or nullptr when that is
/// pack_unknown_configuration. Kept with pack_programmed_for; the hit test reads only this word. In .bss.
inline const char* pack_programmed_tag = nullptr;

namespace pack_key_check
{
// The tag stands for the key: one object per key value (a template argument), distinct objects for distinct keys.
inline constexpr std::uint64_t key_base        = pack_config_key(base);
inline constexpr std::uint64_t key_uint8       = pack_config_key(changed([](pack_params& p) { p.in_format = DataFormat::UInt8; }));
inline constexpr std::uint64_t key_one_tile    = pack_config_key(changed([](pack_params& p) { p.tiles = 1; }));
static_assert(&pack_config_tag<key_base> != &pack_config_tag<key_uint8>, "pack_config_tag: distinct keys, distinct tags (Int8 / UInt8)");
static_assert(&pack_config_tag<key_base> != &pack_config_tag<key_one_tile>, "pack_config_tag: distinct keys, distinct tags (tile count)");
} // namespace pack_key_check

/// For pack-thread code that writes a register pack_configure writes: the next pack configures again.
inline __attribute__((always_inline)) void pack_forget_configuration()
{
    pack_programmed_for = pack_unknown_configuration;
    pack_programmed_tag = nullptr;
}

/// pack_configure_once's miss for a reusable P (Q = pack_configure_params(P), key = pack_config_key(P), run_tiles =
/// pack_run_tiles(P)), out of line, right behind pack_configure_once's wait for the packer: when the packer holds Q's
/// configuration at another tile count, configure's MOP (step 8) and its counter reset; otherwise all of configure but
/// its wait. Then the record is key.
template <pack_params Q>
LLK2_OUTLINE void pack_configure_miss(const std::uint64_t key, const std::uint32_t run_tiles)
{
    if (pack_programmed_for != pack_unknown_configuration && pack_config_key_but_tiles(Q) == pack_key_but_tiles(pack_programmed_for))
    {
        pack_configure_tile_count_outlined<Q>(run_tiles);
    }
    else
    {
        pack_configure_outlined<Q, false>(run_tiles); // pack_configure_once waited for the packer
    }
    pack_programmed_for = key;
}

// The address counters on a hit. configure sets them to channel 0 all 0, channel 1
// X = face_cols - 1 and the rest 0 (pack_configure_counters). Every execute leaves them so, whatever the form:
//   - Only pack.h writes the packers' counters on the pack thread (configure, execute: Y per tile in the per-tile
//     form, W = 0 in the block form), and a PACR moves them only through its address modifier (PACR.md, AddrMod),
//     which configure programs to move channel 0's Y (and Z, tiny tiles) alone (pack_configure_addr_mods).
//   - Every MOP run ends with pack_run_end, which clears Y and Z (pack_run_mop; the sum form's first tile ends its
//     one-tile run with pack_run_end too). So when execute returns, channel 0's Y and Z are 0, X and W are what
//     configure or execute set (0), and channel 1 was never moved.
// The per-tile and the block form already rely on this between the tiles of one call (execute sets only Y per tile,
// and the block form only W). A hit follows an execute of the same P (any other P configures and moves the record,
// pack_configure_miss), so it finds the counters exactly as configure would leave them, and a counter reset there
// would only add three SETADCs to every pack's critical path (evidence/opt.pack_launch). New pack-thread code that
// moves a packer counter otherwise must call pack_forget_configuration(), as for any other register configure writes.
/// pack_configure<P>, or, when the packer is already programmed for P, only configure's wait for the packer (the
/// comments above).
template <pack_params P>
inline __attribute__((always_inline)) void pack_configure_once()
{
    if constexpr (pack_config_reusable(P))
    {
        static_assert(pack_config_key_fits(P), "pack_config_key: a field does not fit its byte");
        constexpr std::uint64_t key = pack_config_key(P);
        // configure's one wait for the packer, on a hit and a miss alike, before the hit test: a hit is then the
        // branch over the miss's call, with no out-of-line block to jump to and back from (see "The hit test",
        // above). The miss's configure does not wait again (pack_configure_miss). No counter reset on a hit ("The
        // address counters on a hit").
        hal::sync::wait::stall<StallTarget::Config | StallTarget::Tdma, StallCondition::PackerIdle>();
        if (pack_programmed_tag != &pack_config_tag<key>)
        {
            static_assert(pack_run_tiles(P) <= platform::mop_max_loop_count, "a run's tiles must fit the MOP's outer loop count");
            static_assert(pack_runtime_mop(pack_configure_params(P)) == pack_runtime_mop(P) && pack_tiny(pack_configure_params(P)) == pack_tiny(P),
                          "pack_configure_params keeps what step 8 reads but the tile count");
            static_assert(pack_config_key_but_tiles(pack_configure_params(P)) == pack_config_key_but_tiles(P), "pack_configure_params changes only the tile count");
            pack_configure_miss<pack_configure_params(P)>(key, pack_run_tiles(P)); // another tile count only, or everything
            pack_programmed_tag = &pack_config_tag<key>; // with pack_programmed_for = key; set here, so the compiler knows it
        }
    }
    else
    {
        pack_configure_shared<P>();
        pack_forget_configuration(); // execute changes what configure wrote
    }
}

// ---- execute --------------------------------------------------------------------------------------------------------

/// A Toggle::Runtime l1_acc: turns Pack_L1_Acc on when l1_acc is set (configure wrote it off). The packer is idle:
/// configure waited for it and nothing has been issued to it since. The bit is written as a constant, which a compiler
/// that tracks Tensix state can follow (a computed value would be a run-time instruction word).
template <pack_params P>
inline __attribute__((always_inline)) void pack_set_runtime_l1_acc(bool l1_acc)
{
    if constexpr (P.l1_acc == Toggle::Runtime)
    {
        if (l1_acc)
        {
            cfg::write<cfg::Access::TensixCfgUnit, cfg::ThconReg1Fields::Pack_L1_Acc, cfg::Sec::S0, 1>();
        }
    }
}

/// Points the packer's Dest read at Dest row dest_row, for the sum and the per-tile form: the GPR, the wait for it,
/// one WRCFG. Earlier packs read the old offset: configure waited for them (the packer is idle here; no second wait
/// for it, see the file comment). The wait is for the GPR.
/// The register is written whole from a GPR (Offset in the low bits, ZOffset 0): a byte-wise RMWCIB would read it
/// back first, which ttsim does not support for this register.
/// The Dest row into the GPR the Dest offset is written from: the low half only. configure wrote the high half 0
/// (pack_configure_dest_row_high), and dest_row < 2^16 (pack_execute's LLK_ASSERT: the Offset field is narrower).
inline __attribute__((always_inline)) void pack_set_dest_row_gpr(std::uint32_t dest_row)
{
    static_assert(cfg::DestTargetRegCfgPack::Offset.width <= 16, "the Dest row fits the GPR's low half");
    hal::scalar::set_low(hal::gpr<platform::gpr_map::pack::scratch0>(), dest_row);
}

inline __attribute__((always_inline)) void pack_set_dest_row(std::uint32_t dest_row)
{
    pack_set_dest_row_gpr(dest_row);
    hal::sync::wait::stall<StallTarget::Config, StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgPack::Offset, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Wait>(
        hal::gpr<platform::gpr_map::pack::scratch0>());
}

/// Block form: the Dest row and the first tile's L1 address once, then one MOP run over every tile. first_tile is the
/// L1 address in 16-byte words.
template <pack_params P, class Tiles>
inline __attribute__((always_inline)) void pack_execute_block(std::uint32_t dest_row, std::uint32_t first_tile, const Tiles& tiles)
{
    using namespace hal::counters::adc;
    // The two run-time words, the Dest offset and the L1 address, go through GPRs: two SETDMAREG halves each, then
    // one WRCFG of the whole word (program_packer_destination; a byte-wise RMWCIB needs four run-time words for the
    // address, and reads the Dest offset register back, which ttsim does not support). Offset is the low field of
    // its word and ZOffset stays 0; L1_Dest_addr is a whole word.
    pack_set_dest_row_gpr(dest_row);
    LLK_ASSERT(platform::l1::is_valid_word_address(first_tile + (wrapper::value(tiles) - 1) * P.tile_words), "the packed block ends outside L1");
    hal::scalar::set(hal::gpr<platform::gpr_map::pack::output_address>(), pack_l1_dest_addr(first_tile));

    // One STALLWAIT for the WRCFGs: until the scalar unit has written the GPRs. The packer is idle: configure waited
    // for it and issued nothing to it (earlier packs read the old Dest offset at every PACR). No second wait for
    // the packer here: see the file comment.
    hal::sync::wait::stall<StallTarget::Config, StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::DestTargetRegCfgPack::Offset, cfg::Sec::S0>(hal::gpr<platform::gpr_map::pack::scratch0>());
    // WrcfgCompletion::Wait: a NOP, then the SETADC below, keep the first PACR clear of the WRCFG.
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Wait>(
        hal::gpr<platform::gpr_map::pack::output_address>());

    // Y is 0: configure cleared it, and so does every run's closing PACR (pack_run_end). This SETADC (W is 0
    // already) is the second instruction between the WRCFG and the first PACR.
    hal::counters::set<AddrCounter {.channel0 = {.w = 0}}.for_clients<Client::Packers>()>();

    // One MOP run over every tile. A run-time count: the MOP is programmed here, with it (the MOP instruction
    // itself stays a constant word).
    if constexpr (wrapper::is_rt_v<Tiles>)
    {
        pack_program_runtime_mop<P>(wrapper::value(tiles));
    }
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

/// Sum form: every tile to the one L1 tile at first_tile (16-byte words). The first tile PACR by PACR, the switch of
/// Pack_L1_Acc, then one MOP run over the other tiles.
template <pack_params P, class Tiles>
inline __attribute__((always_inline)) void pack_execute_sum(std::uint32_t dest_row, std::uint32_t first_tile, const Tiles& tiles)
{
    pack_set_dest_row(dest_row);

    // The address once, for every tile: a tile's closing PACR (Last) makes the next PACR take its output address
    // from L1_Dest_addr again, and the L1 side's counters never move. The STALLWAIT keeps the PACRs from starting
    // before the address lands.
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0>(pack_l1_dest_addr(first_tile));
    hal::sync::wait::stall<StallTarget::Pack, StallCondition::ConfigUnitIdle>();
    // The first tile, PACR by PACR: Y runs through its rows (and on through the rows of the tiles behind it).
    // Issued directly, so the MOP can hold the run over the other tiles and is programmed once.
#pragma GCC unroll 16
    for (std::uint32_t i = 0; i + 1 < pack_pacrs_per_tile(P); i++)
    {
        hal::pack::run<pack_transfer(pack_next_rows, hal::pack::TileBoundary::NotLast)>();
    }
    // The first tile's last PACR. A single tile (a compile-time count of one, or a run-time count that is one)
    // ends the run with it: Y back to 0.
    if (wrapper::value(tiles) == 1)
    {
        hal::pack::run<pack_transfer(pack_run_end, hal::pack::TileBoundary::Last)>();
    }
    else
    {
        hal::pack::run<pack_transfer(pack_next_rows, hal::pack::TileBoundary::Last)>();
        if constexpr (pack_sum_switches_l1_acc(P))
        {
            // The first tile went out as configure set Pack_L1_Acc; the rest add. The bit changes only once the
            // packer has finished the first tile, as reconfigure_packer_l1_acc (cpack_common.h) waits. The wait
            // holds the packer too, so that it survives a state-tracking compiler (file comment).
            hal::sync::wait::stall<StallTarget::Config | StallTarget::Pack, StallCondition::PackerIdle>();
            cfg::write<cfg::Access::TensixCfgUnit, cfg::ThconReg1Fields::Pack_L1_Acc, cfg::Sec::S0, 1>();
            hal::sync::wait::stall<StallTarget::Pack, StallCondition::ConfigUnitIdle>();
        }
        // A run-time count: the MOP over the other tiles is programmed here, for them.
        if constexpr (wrapper::is_rt_v<Tiles>)
        {
            pack_program_runtime_mop<P>(wrapper::value(tiles) - 1);
        }
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run(); // every other tile; its final PACR clears Y
    }
}

/// Per-tile form: tile i of Dest to tile i of L1 from first_tile (16-byte words): Y, the L1 address and one MOP run
/// per tile.
template <pack_params P, class Tiles>
inline __attribute__((always_inline)) void pack_execute_per_tile(std::uint32_t dest_row, std::uint32_t first_tile, const Tiles& tiles)
{
    using namespace hal::counters::adc;
    pack_set_dest_row(dest_row);

    for (std::uint32_t tile = 0; tile < wrapper::value(tiles); tile++)
    {
        const std::uint32_t tile_address = first_tile + tile * P.tile_words;
        LLK_ASSERT(platform::l1::is_valid_word_address(tile_address), "pack address is outside L1");
        // Y to the Dest tile's first row; the tile's first PACR samples the L1 address (in-order behind the last
        // tile's PACRs, as _llk_pack_ relies on). The STALLWAIT keeps the PACRs from starting before the address lands.
        hal::counters::set(AddrCounter {.channel0 = {.y = tile * pack_dest_rows_per_tile}}.for_clients<Client::Packers>());
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0>(pack_l1_dest_addr(tile_address));
        hal::sync::wait::stall<StallTarget::Pack, StallCondition::ConfigUnitIdle>();
        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        // Y is back at 0 (pack_run_end); the L1 side's counters never moved.
    }
}

/// Interleaved rows: tile i of Dest to tile i of L1 from first_tile (16-byte words), face by face, PACR by PACR. See
/// "Interleaved rows" in the file comment.
template <pack_params P, class Tiles>
inline __attribute__((always_inline)) void pack_execute_interleaved(std::uint32_t dest_row, std::uint32_t first_tile, const Tiles& tiles)
{
    using namespace hal::counters::adc;
    pack_set_dest_row(dest_row);
    for (std::uint32_t tile = 0; tile < wrapper::value(tiles); tile++)
    {
        const std::uint32_t tile_address = first_tile + tile * P.tile_words;
        LLK_ASSERT(platform::l1::is_valid_word_address(tile_address), "pack address is outside L1");
        // The tile's first PACR samples the L1 address (in-order behind the last tile's PACRs, as in the per-tile form).
        cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0>(pack_l1_dest_addr(tile_address));
        hal::sync::wait::stall<StallTarget::Pack, StallCondition::ConfigUnitIdle>();
#pragma GCC unroll 2
        for (std::uint32_t half = 0; half < faces_per_face_row; half++)
        {
            // Faces 2 half and 2 half + 1, both from the half's first Dest row: the even rows, then the odd ones.
            const std::uint32_t half_row = tile * pack_dest_rows_per_tile + half * pack_interleaved_half_rows;
            hal::counters::set(AddrCounter {.channel0 = {.y = half_row}}.for_clients<Client::Packers>());
#pragma GCC unroll 8
            for (std::uint32_t i = 0; i + 1 < pack_interleaved_pacrs_per_face; i++)
            {
                hal::pack::run<pack_transfer(pack_next_rows, hal::pack::TileBoundary::NotLast, pack_even_rows)>();
            }
            hal::pack::run<pack_transfer(pack_run_end, hal::pack::TileBoundary::NotLast, pack_even_rows)>(); // Y back to the half's first row: 0, and
            hal::counters::set(AddrCounter {.channel0 = {.y = half_row}}.for_clients<Client::Packers>());   // then the half's first row again
#pragma GCC unroll 8
            for (std::uint32_t i = 0; i + 1 < pack_interleaved_pacrs_per_face; i++)
            {
                hal::pack::run<pack_transfer(pack_next_rows, hal::pack::TileBoundary::NotLast, pack_odd_rows)>();
            }
            // The tile's last PACR closes it (Last). Every face ends with Y back to 0 (pack_run_end), so the counters
            // are as configure left them when execute returns ("The address counters on a hit").
            if (half + 1 < faces_per_face_row)
            {
                hal::pack::run<pack_transfer(pack_run_end, hal::pack::TileBoundary::NotLast, pack_odd_rows)>();
            }
            else
            {
                hal::pack::run<pack_transfer(pack_run_end, hal::pack::TileBoundary::Last, pack_odd_rows)>();
            }
        }
    }
}

/// Packs every tile of the Dest tensor at Dest row dest_row (absolute) to the L1 tensor at byte address l1_address,
/// tile i of Dest (row-major) to tile i of L1. With P.sum_tiles, every tile to the one tile at l1_address: the first
/// as configure set L1 accumulation, the rest added into it. tiles is the tile count: a ct (P.tiles), or an
/// rt of 1..P.tiles. With a run-time count the block and the sum form program the MOP here
/// (pack_program_runtime_mop), where the count is known; configure then leaves it alone (pack_runtime_mop).
/// l1_acc is read only when P.l1_acc is Toggle::Runtime.
/// Call it directly behind pack_configure<P>: the packer is idle then, and execute does not wait for it again.
/// untilize, one phase: the MOP's last PACR with or without Last, the Dest offset at the phase's face pair, the Dest-side
/// counters to 0, one MOP run (file comment at pack_untilize_run_mop). The output address is not touched: the first
/// phase's PACRs leave the output open, so the second goes on where it stopped.
template <pack_params P, std::uint32_t PairOffset, bool Last>
inline __attribute__((always_inline)) void pack_untilize_phase(std::uint32_t dest_row)
{
    using namespace hal::counters::adc;
    hal::mop::update(hal::mop::last_outer(P.untilize_tiles ? pack_untilize_tiles_last_pacr(Last) : pack_untilize_last_pacr(P.tiles, Last)));
    pack_set_dest_row(dest_row + PairOffset);
    hal::counters::set<AddrCounter {.channel0 = {.x = 0, .y = 0, .z = 0}, .channel1 = {.z = 0}}.for_clients<Client::Packers>()>();
    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
}

/// untilize: src's tile row to dst as 32 row-major rows. The output address once, then faces 0/1 and faces 2/3.
template <pack_params P>
inline __attribute__((always_inline)) void pack_execute_untilize(std::uint32_t dest_row, std::uint32_t first_tile)
{
    static_assert(P.untilize && !P.runtime_tiles && (P.untilize_tiles ? P.tiles >= 1 && P.tiles <= 8 : P.tiles >= 2 && P.tiles <= 4),
                  "untilize: 2..4 tiles (copy<.untilize> layout) or 1..8 (Dest tiles), a compile-time count");
    LLK_ASSERT(platform::l1::is_valid_word_address(first_tile + (P.tiles - 1) * P.tile_words), "the untilized row ends outside L1");
    hal::scalar::set(hal::gpr<platform::gpr_map::pack::output_address>(), pack_l1_dest_addr(first_tile));
    hal::sync::wait::stall<StallTarget::Config, StallCondition::ScalarIdle>();
    cfg::write<cfg::Access::TensixCfgUnit, cfg::Thcon[cfg::Reg1].L1_Dest_addr, cfg::Sec::S0, cfg::GprTransferSize::Bits32, cfg::WrcfgCompletion::Wait>(
        hal::gpr<platform::gpr_map::pack::output_address>());
    if constexpr (P.untilize_tiles)
    {
        pack_untilize_phase<P, 0, false>(dest_row);                                // faces 0 and 1: output rows 0..15, left open
        pack_untilize_phase<P, pack_untilize_tiles_second_offset, true>(dest_row); // faces 2 and 3: rows 16..31, closed
    }
    else
    {
        pack_untilize_phase<P, pack_untilize_first_pair_offset, false>(dest_row); // faces 0 and 1: output rows 0..15, left open
        pack_untilize_phase<P, 0, true>(dest_row);                                // faces 2 and 3: rows 16..31, closed
    }
}

template <pack_params P, class Tiles, ctrt<Tiles, std::uint32_t> = 0>
inline __attribute__((always_inline)) void pack_execute(std::uint32_t dest_row, std::uint32_t l1_address, const Tiles& tiles, bool l1_acc = false)
{
    if constexpr (wrapper::is_rt_v<Tiles>)
    {
        LLK_ASSERT(wrapper::value(tiles) >= 1 && wrapper::value(tiles) <= P.tiles, "a run-time tile count is outside 1..its bound");
    }
    static_assert(wrapper::is_rt_v<Tiles> == P.runtime_tiles, "pack_configure<P> and pack_execute<P> must agree on whether the tile count is a run-time value");
    static_assert(cfg::DestTargetRegCfgPack::Offset.shamt(cfg::Sec::S0) == 0, "Offset is the low field of the word");
    const std::uint32_t first_tile = platform::l1::word_address(l1_address); // 16-byte words, one before the data (the tile header slot)
    LLK_ASSERT(dest_row < (1u << cfg::DestTargetRegCfgPack::Offset.width), "Dest row does not fit the packer's Dest offset");
    LLK_ASSERT(platform::l1::is_valid_word_address(first_tile), "pack address is outside L1");
    pack_set_runtime_l1_acc<P>(l1_acc);
    if constexpr (P.untilize)
    {
        pack_execute_untilize<P>(dest_row, first_tile); // one address, two phases of 16 rows
    }
    else if constexpr (pack_in_blocks(P))
    {
        pack_execute_block<P>(dest_row, first_tile, tiles); // one address, one MOP run for every tile
    }
    else if constexpr (P.sum_tiles)
    {
        pack_execute_sum<P>(dest_row, first_tile, tiles); // one L1 tile: tile 0 by hand, the L1-acc switch, the MOP
    }
    else if constexpr (P.interleaved_rows)
    {
        pack_execute_interleaved<P>(dest_row, first_tile, tiles); // the address per tile, PACR by PACR
    }
    else
    {
        pack_execute_per_tile<P>(dest_row, first_tile, tiles); // Y, the address and one MOP run per tile
    }
}

// ---- per-thread entry -----------------------------------------------------------------------------------------------

/// The pack thread's configure part of a Compute API pack: pack_configure_once for the Plan's parameters. It reads
/// no tensor (configure writes only constants of P, file comment) and waits for the packer itself, so the Compute
/// API issues it before it takes the source and the L1 tensor over (compute_api/pack.h): the packer is then
/// programmed while the pack thread would otherwise wait for math to hand the Dest tensor over, which takes a first
/// pack's full configure off the kernel's critical path. What it writes besides the packer's own registers are the
/// words shared with math, which the file comment ("Shared config words and waits") shows may be written while math
/// works.
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void pack_configure_entry()
{
    static_assert(On == Thread::Pack, "the packer is driven from the pack thread");
    if constexpr (runs_on<On>)
    {
        pack_configure_once<pack_params_from(Pl)>(); // configure, unless the packer is already programmed for params
    }
}

/// The pack thread's execute part of a Compute API pack of the Dest tensor at Dest row dest_row to the L1 tensor at
/// byte address l1_address, after pack_configure_entry<On, Pl>. l1_acc is read only when the Plan's l1_acc is
/// Toggle::Runtime. counts is the run-time side of the Plan's Work (an empty object when every count is compile time).
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void pack_execute_entry(const WorkCounts<Pl.work>& counts, std::uint32_t dest_row, std::uint32_t l1_address, bool l1_acc = false)
{
    static_assert(On == Thread::Pack, "the packer is driven from the pack thread");
    constexpr pack_params params = pack_params_from(Pl);
    if constexpr (runs_on<On>)
    {
        pack_execute<params>(dest_row, l1_address, plan_count<WorkCount::Tiles, Pl.work.tile_rows * Pl.work.tile_cols>(counts), l1_acc);
    }
}

/// The pack thread's part of a Compute API pack of the Dest tensor at Dest row dest_row to the L1 tensor at byte
/// address l1_address: configure, then execute (pack_configure_entry, pack_execute_entry). l1_acc is read only when
/// the Plan's l1_acc is Toggle::Runtime. counts is the run-time side of the Plan's Work (an empty object when every
/// count is compile time).
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void pack(const WorkCounts<Pl.work>& counts, std::uint32_t dest_row, std::uint32_t l1_address, bool l1_acc = false)
{
    pack_configure_entry<On, Pl>();
    pack_execute_entry<On, Pl>(counts, dest_row, l1_address, l1_acc);
}

} // namespace llk::llk_lib
