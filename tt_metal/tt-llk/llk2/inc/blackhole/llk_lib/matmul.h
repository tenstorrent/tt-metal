// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib, math thread, matmul on Blackhole. Written only in HAL calls (tt_llk_blackhole/llk_lib/hal/). The FPU's
// part of a Compute API matmul; the unpackers' part is unpack.h. The shape of an op: llk_lib/thread.h.
//
//   matmul_params                one struct; matmul_configure and matmul_execute take the same one
//   matmul_params_from(Plan)     fills it from the Resolver's Plan
//   matmul_configure<P>()        Dest mode and ALU formats, the address modifiers, the replay of one tile's MVMULs
//                                (no MOP: execute plays the replay once per fidelity phase, math_common.h)
//   matmul_execute<P>(dest_row, k_steps, streamed)
//                                every K step: every output tile, from Dest row dest_row, gets in0's tile k (SrcB)
//                                times in1's tile k (SrcA) added to it in Dest. The two counts are a ct, or an rt for
//                                a K or an N known only at run time (resolver/work_counts.h)
//   matmul<On, Plan>(counts, dest_row)
//                                the per-thread call the Compute API makes: configures (matmul_configure_once: not
//                                again when the math thread still holds the same configuration) and executes, only
//                                when this build is for thread On (the math thread). counts (WorkCounts) is the
//                                run-time side of the Plan's Work
//
// How one tile is computed. An MVMUL multiplies 8 rows of SrcB (8 x 16 datums of an in0 face) by a 16 x 16 SrcA
// face (in1) and adds the 8 x 16 product into 8 rows of Dest. A 32x32 output tile has 4 faces of 16 rows, and
// each needs two products along K (in0's two K faces times in1's), so a tile is 16 MVMULs. They run from a replay
// buffer; between them, the address modifiers (ADDR_MODs) move the SrcA, SrcB and Dest row counters:
//   matmul_next_rows      SrcB and Dest on by one MVMUL (8 rows): the second half of a face
//   matmul_next_in1_face  SrcA on by one face; SrcB back to the start of its face; Dest on: the next output face
//   matmul_next_in0_face  SrcA back; SrcB on by two faces; Dest on: the bottom output faces
//   matmul_second_k_half  SrcA and SrcB to their second K face; Dest back to the tile's start: accumulate the other half
//   matmul_tile_end       the tile's last MVMUL: SrcA and SrcB back to 0, Dest (and its CR, which holds the tile's
//                         first row) on to the run's next output tile, the fidelity phase to 0
//   matmul_phase_end      HiFi only, the last MVMUL of a fidelity phase that is not the tile's last: SrcA and SrcB
//                         back to 0, Dest back to the tile's first row, the fidelity phase on by one
// With HiFi, the 16 MVMULs run once per fidelity phase. The tile's last MVMUL also releases the streamed Src bank;
// after the last tile of a reused one, the reused bank is released.
//
// A tiny in0 (one row of 1x32 tiles, resolver/matmul.h): the unpacker put in0's two one-row faces in SrcB rows 0 and
// 16 of a cleared bank (llk_lib/unpack.h), so an MVMUL's 8 SrcB rows are in0's row and 7 zero rows. A tile is then 4
// MVMULs, as tt-llk's partial-face matmul (in0 16x32, partial_face): in0 face 0 (SrcB row 0) times in1 faces 0 and 1
// into output faces 0 and 1 (Dest rows 0 and 16 of the tile), then in0 face 1 (SrcB row 16) times in1 faces 2 and 3
// into the same two. The output tile is a full 32x32 Dest tile, whose row 0 holds the product. Two slots change:
//   matmul_next_in1_face  SrcA on by one face; SrcB stays; Dest on by one face (16 rows): output face 1
//   matmul_second_k_half  SrcA on by one face (to in1's face 2); SrcB on to row 16 (in0 face 1); Dest back to its CR
// and the tile ends as a full tile does (matmul_tile_end, matmul_phase_end).
//
// Transposed in1 (matmul_modifiers::transpose_in1): each in1 tile t is used as its transpose. The unpacker has
// already transposed inside each face (Haloize_mode, unpack.h), so SrcA holds faces f0', f1', f2', f3' (' = face
// transposed) in rows 0, 16, 32, 48. t's transpose is the 2 x 2 face grid f0', f2' / f1', f3': its face 1 is f2' and
// its face 2 is f1'. Math swaps the two by exchanging SrcA's two steps: matmul_next_in1_face moves SrcA a face row
// (32 rows: f0' -> f2', f1' -> f3') instead of a face, matmul_second_k_half a face (CR to row 16: f1') instead of a face
// row. The MVMUL sequence is unchanged.
//
// Ported from: llk_math_matmul.h (matmul_configure_addrmod, with its transpose values: ADDR_MOD_1 srca += 32,
// ADDR_MOD_4 srca += 16 through CR; the no-MOP form of SDPA 1.0's matmul_block_no_mop).
//
// Not HAL: nothing.

#pragma once

#include <cstdint>

#include "hal/cfg.h"
#include "hal/fpu.h"
#include "hal/replay.h"
#include "hal/tensix_counters.h"
#include "llk_lib/math_common.h"
#include "llk_lib/outline.h"
#include "llk_lib/thread.h"
#include "resolver/plan.h"
#include "resolver/work_counts.h"

namespace llk::llk_lib
{

namespace cfg = hal::cfg;

// ---- parameters -----------------------------------------------------------------------------------------------------

/// Parameters of matmul on the math thread. configure and execute take the same struct.
struct matmul_params
{
    std::uint32_t face_r_dim;    ///< rows per face of in1 and of the output tile in Dest (a full 32x32 tile)
    std::uint32_t num_faces;     ///< faces per tile of in1 and of the output tile in Dest
    std::uint32_t in0_face_r_dim; ///< rows per face of in0: face_r_dim, or 1 for a tiny in0 (one row of 1x32 tiles)
    bool transpose;              ///< in1 tiles transposed: the unpacker transposed inside each face, math reads faces 1 and 2 swapped
    bool reuse_in0;              ///< in0 (SrcB) is held while in1 streams; from the Resolver's unpack walk
    std::uint32_t tile_rows;     ///< output tiles along y
    std::uint32_t tile_cols;     ///< output tiles along x
    std::uint32_t k_tiles;       ///< K tiles
    std::uint32_t math_fidelity; ///< ckernel::MathFidelity value: 0 LoFi, 2..4 HiFi2..4 (= fidelity phases)
    bool dest_fp32;              ///< 32-bit Dest mode
    DataFormat src_a_format;     ///< the format in SrcA (in1)
    DataFormat src_b_format;     ///< the format in SrcB (in0)
};

/// The Plan of a matmul as math parameters.
constexpr matmul_params matmul_params_from(const Plan& plan)
{
    return {
        .face_r_dim    = plan.in1.face_r_dim,
        .num_faces     = plan.in1.num_faces,
        .in0_face_r_dim = plan.in0.face_r_dim,
        .transpose     = plan.math.transpose_faces,
        .reuse_in0     = plan.walk.held == Where::SrcB,
        .tile_rows     = plan.work.tile_rows,
        .tile_cols     = plan.work.tile_cols,
        .k_tiles       = plan.work.k_tiles,
        .math_fidelity = plan.math.math_fidelity,
        .dest_fp32     = plan.math.dest_fp32,
        .src_a_format  = plan.in1.writes,
        .src_b_format  = plan.in0.writes,
    };
}

// ---- constants and helpers ------------------------------------------------------------------------------------------

// The address modifier slots the MVMULs name. The Dest walk: Dest's CR register holds the tile's first row.
// matmul_tile_end ends the tile; matmul_phase_end ends a fidelity phase that is not the tile's last (HiFi only).
inline constexpr std::uint8_t matmul_next_rows     = 0; ///< SrcB and Dest on by one MVMUL
inline constexpr std::uint8_t matmul_next_in1_face = 1; ///< SrcA on by one face, SrcB back to its CR, Dest on
inline constexpr std::uint8_t matmul_next_in0_face = 2; ///< SrcA back to its CR, SrcB one face row down, Dest on
inline constexpr std::uint8_t matmul_tile_end      = 3; ///< SrcA and SrcB to 0, Dest and its CR on to the run's next output tile, the fidelity phase to 0
inline constexpr std::uint8_t matmul_second_k_half = 4; ///< SrcA and SrcB to their second K face, Dest back to its CR
inline constexpr std::uint8_t matmul_phase_end     = 5; ///< SrcA and SrcB to 0, Dest back to its CR, the fidelity phase on (HiFi)

/// Fidelity phases one tile's MVMULs run: the kernel's fidelity (LoFi: one).
constexpr std::uint32_t matmul_phases(const matmul_params& params)
{
    return params.math_fidelity != 0 ? params.math_fidelity : 1;
}

/// in0 is tiny (one row of 1x32 tiles): see the file comment.
constexpr bool matmul_tiny_in0(const matmul_params& params)
{
    return params.in0_face_r_dim < max_face_rows;
}

/// MVMULs of one output tile: 16 (4 output faces x 2 MVMULs of 8 rows x 2 K halves), or 4 with a tiny in0 (2 output
/// faces x 2 K halves, one MVMUL each).
constexpr std::uint32_t matmul_mvmuls_per_tile(const matmul_params& params)
{
    return matmul_tiny_in0(params) ? 4 : 16;
}

/// The replay slots of one tile of P.
template <matmul_params P>
inline constexpr hal::replay::BufferRange matmul_tile_replay {matmul_replay_start, matmul_mvmuls_per_tile(P)};

/// The tile's MVMULs but the last: the last fidelity phase plays these, then the MVMUL that ends the tile.
template <matmul_params P>
inline constexpr hal::replay::BufferRange matmul_tile_replay_but_last {matmul_replay_start, matmul_mvmuls_per_tile(P) - 1};

/// Dest rows from one output tile of a run to the next: output tiles are row-major, a run streams along a row when
/// in0 is held and down a column when in1 is.
constexpr std::uint32_t matmul_walk_rows(const matmul_params& params)
{
    return (params.reuse_in0 ? 1 : params.tile_cols) * dest_rows_per_tile(params);
}

/// One MVMUL, then the counters move by address modifier slot AddrMod; Release optionally hands a Src bank back.
template <std::uint8_t AddrMod, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline __attribute__((always_inline)) void matmul_mvmul()
{
    hal::fpu::run<hal::fpu::MatrixMultiply {.address_modifier = AddrMod, .release = Release}>();
}

// ---- configure ------------------------------------------------------------------------------------------------------

/// Programs the math thread for P: Dest mode and ALU formats (math_common.h), the address modifiers, the replay of
/// one tile.
template <matmul_params P>
inline __attribute__((always_inline)) void matmul_configure()
{
    using namespace hal::counters::rwc;
    static_assert(
        P.num_faces == faces_per_full_tile && P.face_r_dim == max_face_rows, "32x32 tiles only, for now: the address modifiers below assume four 16-row faces");
    static_assert(P.in0_face_r_dim == max_face_rows || P.in0_face_r_dim == 1, "in0: 32x32 tiles, or 1x32 tiles (tiny)");
    static_assert(!matmul_tiny_in0(P) || (P.reuse_in0 && P.tile_rows == 1 && !P.transpose), "a tiny in0 is one held tile row, without transpose");
    constexpr bool hifi = P.math_fidelity != 0;
    constexpr bool tiny = matmul_tiny_in0(P);

    configure_math_formats<P.dest_fp32, P.src_a_format, P.src_b_format>();

    // Address modifiers (counter_step and how the counters move: math_common.h; a step with .cr set moves the
    // counter's CR register and puts the counter on it). SrcA and SrcB counters are 6 bits
    // (tt-isa-documentation, RWCs.md), so they wrap every 64 rows: one tile's 4 faces of 16 rows. Faces sit in Src
    // row-major: face f starts at row f * face_rows.
    // in1 (SrcA) is K x N: its faces 0, 1 are the first K half, 2, 3 the second (transposed: 0, 2 and 1, 3).
    // in0 (SrcB) is M x K: its faces 0, 2 are the first K half, 1, 3 the second.
    constexpr std::uint32_t face_rows          = P.face_r_dim;
    constexpr std::uint32_t one_face           = face_rows;                      // SrcA: face 0 -> 1, the next output face column
    constexpr std::uint32_t one_face_row       = faces_per_face_row * face_rows; // SrcB: face 0 -> 2, the bottom output faces; SrcA: CR 0 -> face 2
    constexpr std::uint32_t one_face_row_and_1 = one_face_row + face_rows;       // SrcB: CR at face 2 (row 32) + 48 = row 80, wraps to 16: face 1
    // SrcA's two face steps; a transposed in1 swaps them (faces 1 and 2 trade places).
    constexpr counter_step in1_next_face {.incr = P.transpose ? one_face_row : one_face};            // to the next output face column's in1 face
    constexpr counter_step in1_second_half {.incr = P.transpose ? one_face : one_face_row, .cr = 1}; // CR to in1's second K half
    constexpr counter_step one_face_on {.incr = one_face};                                            // tiny in0: SrcA, SrcB and Dest one face on
    constexpr counter_step in0_next_face_row {.incr = one_face_row, .cr = 1};
    constexpr counter_step in0_second_half {.incr = one_face_row_and_1, .cr = 1};
    constexpr counter_step down_one_mvmul {.incr = rows_per_fpu_op};
    constexpr counter_step dest_next_tile {.incr = matmul_walk_rows(P), .cr = 1};
    static_assert(matmul_walk_rows(P) <= max_dest_counter_step, "the Dest step to the run's next output tile does not fit an address modifier");
    constexpr std::uint32_t next_fidelity_phase = hifi ? 1u : 0u;
    // matmul_next_rows: SrcB and Dest on by one MVMUL, to the second half of the faces
    set_addr_mod<matmul_next_rows, counter_stay, down_one_mvmul, down_one_mvmul>();
    if constexpr (tiny)
    {
        // matmul_next_in1_face: SrcA to in1's next face; SrcB stays on in0's face; Dest on to output face 1 (16 rows)
        set_addr_mod<matmul_next_in1_face, one_face_on, counter_stay, one_face_on>();
        // matmul_second_k_half: SrcA to in1 face 2; SrcB to in0 face 1 (row 16); Dest back to the tile's first row
        set_addr_mod<matmul_second_k_half, one_face_on, one_face_on, counter_to_cr>();
    }
    else
    {
        // matmul_next_in1_face: SrcA to in1's next face; SrcB back to the start of its face; Dest on to the next output face
        set_addr_mod<matmul_next_in1_face, in1_next_face, counter_to_cr, down_one_mvmul>();
        // matmul_next_in0_face: SrcA back to its CR face; SrcB (and its CR) one face row down; Dest on to the bottom output faces
        set_addr_mod<matmul_next_in0_face, counter_to_cr, in0_next_face_row, down_one_mvmul>();
        // matmul_second_k_half: SrcA to in1 face 2 (transposed: Src face 1), SrcB to in0 face 1 (both through CR); Dest back to the tile's first row
        set_addr_mod<matmul_second_k_half, in1_second_half, in0_second_half, counter_to_cr>();
    }
    // matmul_phase_end: SrcA and SrcB to 0, Dest back to the tile's first row (its CR), and the next fidelity phase
    set_addr_mod<matmul_phase_end, counter_clear, counter_clear, counter_to_cr, next_fidelity_phase>();
    // matmul_tile_end: SrcA and SrcB to 0, Dest's CR (and Dest) on to the run's next output tile, the fidelity phase to 0
    set_addr_mod<matmul_tile_end, counter_clear, counter_clear, dest_next_tile, 0 /*FidelityIncr*/, 1 /*FidelityClear*/>();
    constexpr std::uint8_t last_recorded = hifi ? matmul_phase_end : matmul_tile_end; // HiFi: execute issues the tile's last MVMUL itself

    // One tile: 16 MVMULs. With LoFi the last one also releases the streamed Src bank; with HiFi that waits for the
    // last phase's last MVMUL, issued by execute.
    constexpr auto release_streamed = hifi ? hal::fpu::SourceRelease::None : (P.reuse_in0 ? hal::fpu::SourceRelease::SrcA : hal::fpu::SourceRelease::SrcB);
    constexpr std::uint32_t k_halves_per_tile = faces_per_face_row; // in0's two K faces (in1's two K face rows)
    constexpr std::uint32_t mvmuls_per_tile   = P.num_faces * (P.face_r_dim / rows_per_fpu_op) * k_halves_per_tile;
    if constexpr (tiny)
    {
        // A tiny in0: in0 face 0 times in1 faces 0, 1, then in0 face 1 times in1 faces 2, 3 (file comment).
        static_assert(matmul_tile_replay<P>.count == faces_per_face_row * k_halves_per_tile, "the replay below records 4 MVMULs: 2 output faces x 2 K halves");
        hal::replay::record<matmul_tile_replay<P>>(
            []
            {
                matmul_mvmul<matmul_next_in1_face>();
                matmul_mvmul<matmul_second_k_half>();
                matmul_mvmul<matmul_next_in1_face>();
                matmul_mvmul<last_recorded, release_streamed>();
            });
    }
    else
    {
        static_assert(mvmuls_per_tile == matmul_tile_replay<P>.count, "the replay below records 16 MVMULs: 4 output faces x 2 MVMULs of 8 rows x 2 K halves");
        hal::replay::record<matmul_tile_replay<P>>(
            []
            {
                // First K half: output faces 0, 1 (top), then 2, 3 (bottom), two MVMULs (16 rows) each.
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_next_in1_face>();
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_next_in0_face>();
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_next_in1_face>();
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_second_k_half>();
                // Second K half, accumulated onto the same four faces.
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_next_in1_face>();
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_next_in0_face>();
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<matmul_next_in1_face>();
                matmul_mvmul<matmul_next_rows>();
                matmul_mvmul<last_recorded, release_streamed>();
            });
    }

    reset_math_counters();
}

// ---- configure only when the math thread holds another configuration ------------------------------------------------
//
// matmul_configure writes only constants of P, and matmul_execute changes none of them (it moves the row counters,
// which configure's reset_math_counters puts back, and the math Dest offset, which execute sets itself). So
// matmul_configure_once<P> skips the configure when the math thread is still programmed for P's configuration by an
// earlier matmul of this kernel launch, and then only resets the row counters. Every matmul P is reusable: nothing
// in execute writes what configure wrote. The record and who forgets it: math_common.h ("Configure only when the math
// thread holds another configuration").
//
// The key is a matmul_configuration: every field of matmul_params that configure reads, each at its full width
// (formats as the DataFormat itself, counts as uint32). It is a template argument, and the record holds the address
// of the tag object matmul_configured_tag<C> of that argument: two configurations have one tag only if they are the
// same template argument, i.e. equal in every member. No truncation, no hash.
// matmul_configuration_of names every member of matmul_params in a structured binding: a field added to or removed
// from matmul_params does not compile there until it is keyed or named as ignored. The per-field static_asserts
// below check, by member name, that each keyed field changes the key and each ignored one does not, so reordering
// two members of one type cannot silently move a key slot onto an ignored field.

/// The part of matmul_params that matmul_configure reads. Two P with equal configurations program the math thread
/// identically.
struct matmul_configuration
{
    std::uint32_t face_r_dim;
    std::uint32_t num_faces;
    std::uint32_t in0_face_r_dim;
    bool transpose;
    bool reuse_in0;
    std::uint32_t tile_cols; ///< the Dest step to the next output tile (matmul_walk_rows) when in1 is held
    std::uint32_t math_fidelity;
    bool dest_fp32;
    DataFormat src_a_format;
    DataFormat src_b_format;
};

/// P's configuration. Every member of matmul_params is named here (see above).
constexpr matmul_configuration matmul_configuration_of(const matmul_params& params)
{
    const auto& [face_r_dim, num_faces, in0_face_r_dim, transpose, reuse_in0, tile_rows, tile_cols, k_tiles, math_fidelity, dest_fp32, src_a_format, src_b_format] =
        params;
    static_cast<void>(tile_rows); // configure: only a static_assert (a tiny in0 is one tile row); execute's loop count
    static_cast<void>(k_tiles);   // execute's: the K steps
    return {
        .face_r_dim     = face_r_dim,
        .num_faces      = num_faces,
        .in0_face_r_dim = in0_face_r_dim,
        .transpose      = transpose,
        .reuse_in0      = reuse_in0,
        .tile_cols      = tile_cols,
        .math_fidelity  = math_fidelity,
        .dest_fp32      = dest_fp32,
        .src_a_format   = src_a_format,
        .src_b_format   = src_b_format,
    };
}

/// Whether two configurations are the same (every member).
constexpr bool matmul_same_configuration(const matmul_configuration& a, const matmul_configuration& b)
{
    return a.face_r_dim == b.face_r_dim && a.num_faces == b.num_faces && a.in0_face_r_dim == b.in0_face_r_dim && a.transpose == b.transpose &&
           a.reuse_in0 == b.reuse_in0 && a.tile_cols == b.tile_cols && a.math_fidelity == b.math_fidelity && a.dest_fp32 == b.dest_fp32 &&
           a.src_a_format == b.src_a_format && a.src_b_format == b.src_b_format;
}

namespace matmul_key_check
{
inline constexpr matmul_params base {
    .face_r_dim     = 16,
    .num_faces      = 4,
    .in0_face_r_dim = 16,
    .transpose      = false,
    .reuse_in0      = true,
    .tile_rows      = 1,
    .tile_cols      = 2,
    .k_tiles        = 3,
    .math_fidelity  = 4,
    .dest_fp32      = true,
    .src_a_format   = DataFormat::Int8,
    .src_b_format   = DataFormat::Int8,
};
/// base with one member changed through the callable.
template <class Change>
constexpr matmul_params changed(Change change)
{
    matmul_params p = base;
    change(p);
    return p;
}
constexpr bool key_changes(const matmul_params& p)
{
    return !matmul_same_configuration(matmul_configuration_of(base), matmul_configuration_of(p));
}
// Each field configure reads changes the key; Int8 / UInt8 and Lf8 / Fp8_e4m3 (one low nibble) are distinct.
static_assert(key_changes(changed([](matmul_params& p) { p.face_r_dim = 1; })), "matmul key: face_r_dim");
static_assert(key_changes(changed([](matmul_params& p) { p.num_faces = 2; })), "matmul key: num_faces");
static_assert(key_changes(changed([](matmul_params& p) { p.in0_face_r_dim = 1; })), "matmul key: in0_face_r_dim");
static_assert(key_changes(changed([](matmul_params& p) { p.transpose = true; })), "matmul key: transpose");
static_assert(key_changes(changed([](matmul_params& p) { p.reuse_in0 = false; })), "matmul key: reuse_in0");
static_assert(key_changes(changed([](matmul_params& p) { p.tile_cols = 3; })), "matmul key: tile_cols");
static_assert(key_changes(changed([](matmul_params& p) { p.math_fidelity = 0; })), "matmul key: math_fidelity");
static_assert(key_changes(changed([](matmul_params& p) { p.dest_fp32 = false; })), "matmul key: dest_fp32");
static_assert(key_changes(changed([](matmul_params& p) { p.src_a_format = DataFormat::UInt8; })), "matmul key: src_a_format (Int8 / UInt8)");
static_assert(key_changes(changed([](matmul_params& p) { p.src_b_format = DataFormat::UInt8; })), "matmul key: src_b_format (Int8 / UInt8)");
static_assert(
    !matmul_same_configuration(
        matmul_configuration_of(changed([](matmul_params& p) { p.src_a_format = DataFormat::Lf8; })),
        matmul_configuration_of(changed([](matmul_params& p) { p.src_a_format = DataFormat::Fp8_e4m3; }))),
    "matmul key: Lf8 / Fp8_e4m3");
// The fields only execute reads do not.
static_assert(!key_changes(changed([](matmul_params& p) { p.tile_rows = 5; })), "matmul key: tile_rows is execute's");
static_assert(!key_changes(changed([](matmul_params& p) { p.k_tiles = 7; })), "matmul key: k_tiles is execute's");
} // namespace matmul_key_check

/// The tag of configuration C: math_programmed_for holds its address. A variable (not const), so no two tags share
/// storage.
template <matmul_configuration C>
inline char matmul_configured_tag = 0;

/// matmul_configure<P>, or, when the math thread is already programmed for P's configuration, only the row counter
/// reset configure ends with (see above).
/// P as matmul_configure reads it (llk_lib/outline.h): execute's counts (tile rows, K tiles) 1, and the tile columns 1
/// when in0 is held, where configure reads them only through matmul_walk_rows (the Dest step to the next output tile,
/// one tile when in0 is held). The matmuls of one configuration at different block widths share one body; the cache
/// key (matmul_configuration_of) is P's, unchanged.
constexpr matmul_params matmul_configure_params(const matmul_params& params)
{
    matmul_params p = params;
    p.tile_rows     = 1;
    p.k_tiles       = 1;
    p.tile_cols     = params.reuse_in0 ? 1 : params.tile_cols;
    return p;
}

/// configured (= matmul_configure_params(params)) has params' configuration but for the tile columns of a held in0, and the
/// same Dest step to the next output tile, the one place configure reads the tile columns.
constexpr bool matmul_configure_keeps(const matmul_params& params, const matmul_params& configured)
{
    matmul_configuration key       = matmul_configuration_of(params);
    const matmul_configuration got = matmul_configuration_of(configured);
    key.tile_cols                  = got.tile_cols;
    return matmul_same_configuration(key, got) && matmul_walk_rows(configured) == matmul_walk_rows(params) &&
           (params.reuse_in0 || configured.tile_cols == params.tile_cols);
}

/// matmul_configure<P> out of line, for P = matmul_configure_params of the call's parameters.
template <matmul_params P>
LLK2_OUTLINE void matmul_configure_outlined()
{
    matmul_configure<P>();
}

template <matmul_params P>
inline __attribute__((always_inline)) void matmul_configure_once()
{
    constexpr matmul_configuration key = matmul_configuration_of(P);
    const void* const tag              = &matmul_configured_tag<key>;
    if (math_programmed_for == tag)
    {
        reset_math_counters();
        return;
    }
    constexpr matmul_params configured = matmul_configure_params(P);
    static_assert(matmul_configure_keeps(P, configured), "matmul_configure_params keeps every value configure reads");
    static_assert(!matmul_tiny_in0(P) || (P.reuse_in0 && P.tile_rows == 1 && !P.transpose), "a tiny in0 is one held tile row, without transpose");
    matmul_configure_outlined<configured>(); // forgets the record first (configure_math_formats, set_addr_mod)
    math_programmed_for = tag;
}

// ---- execute --------------------------------------------------------------------------------------------------------

/// One K step into the tile_rows x tile_cols output tiles starting at dest_row (an absolute Dest row: the Dest tensor's
/// address). Walks the tiles in the order the unpack walk delivers them: for each held (reused) tile, every streamed
/// one. streamed: the streamed tiles of a run, P's (tile_cols with in0 held, else tile_rows) or a run-time count of at
/// most that.
template <matmul_params P, class Streamed>
inline __attribute__((always_inline)) void matmul_k_step(std::uint32_t dest_row, const Streamed& streamed)
{
    using namespace hal::counters::rwc;
    constexpr std::uint32_t reused_tiles = P.reuse_in0 ? P.tile_rows : P.tile_cols;
    // The reused bank back to the unpacker, after its last streamed tile: with every counter to 0, or with Dest left
    // where the walk below has it.
    constexpr auto release_reused =
        MathCounter {.src_a = Set(0), .src_b = Set(0), .dest = Set(0), .flip = P.reuse_in0 ? Src::B : Src::A, .clear_fidelity = true};
    constexpr auto release_reused_keep_dest = MathCounter {.src_a = Set(0), .src_b = Set(0), .flip = P.reuse_in0 ? Src::B : Src::A, .clear_fidelity = true};
    constexpr auto release_streamed         = P.reuse_in0 ? hal::fpu::SourceRelease::SrcA : hal::fpu::SourceRelease::SrcB;

    // The Dest row counter walks the output tiles: its CR register is the tile's first row, counted from the math Dest
    // offset, and the tile's last MVMUL moves it on (matmul_tile_end). With in0 held the runs follow each other in Dest
    // (row-major), so the offset is written once and the counter walks the whole K step; with in1 held a run goes down
    // a column, and each run starts from the offset of its column's first tile.
    if constexpr (P.reuse_in0)
    {
        set_math_dest_tile<P>(dest_row, 0);
    }
    for (std::uint32_t reused_tile = 0; reused_tile < reused_tiles; reused_tile++)
    {
        if constexpr (!P.reuse_in0)
        {
            set_math_dest_tile<P>(dest_row, reused_tile);
        }
        for (std::uint32_t streamed_tile = 0; streamed_tile < wrapper::value(streamed); streamed_tile++)
        {
            if constexpr (P.math_fidelity != 0)
            {
                // Every phase but the last from the replay; the last one's final MVMUL ends the tile instead of the
                // phase and hands the streamed bank back.
#pragma GCC unroll 4
                for (std::uint32_t phase = 0; phase + 1 < matmul_phases(P); phase++)
                {
                    hal::replay::run<matmul_tile_replay<P>>();
                }
                hal::replay::run<matmul_tile_replay_but_last<P>>();
                matmul_mvmul<matmul_tile_end, release_streamed>();
            }
            else
            {
                hal::replay::run<matmul_tile_replay<P>>(); // its last MVMUL is the tile's last
            }
        }
        // The reused tile is done: release its bank. After the K step's last run Dest and its CR go back to 0.
        if (P.reuse_in0 && reused_tile != reused_tiles - 1)
        {
            set<release_reused_keep_dest>();
        }
        else
        {
            set<release_reused>();
        }
    }
}

/// Every K step, each accumulating into the same output tiles in Dest from dest_row (absolute). k_steps is their
/// count: a ct (P.k_tiles) or, for a K known only at run time, an rt of at most that (resolver/work_counts.h).
/// streamed: the streamed tiles of each run, the same way (a run-time number of output tile columns).
template <matmul_params P, class Steps, class Streamed, ctrt<Steps, std::uint32_t> = 0, ctrt<Streamed, std::uint32_t> = 0>
inline __attribute__((always_inline)) void matmul_execute(std::uint32_t dest_row, const Steps& k_steps, const Streamed& streamed)
{
    if constexpr (wrapper::is_rt_v<Steps>)
    {
        LLK_ASSERT(wrapper::value(k_steps) >= 1 && wrapper::value(k_steps) <= P.k_tiles, "a run-time K is outside 1..its bound");
    }
    if constexpr (wrapper::is_rt_v<Streamed>)
    {
        LLK_ASSERT(
            wrapper::value(streamed) >= 1 && wrapper::value(streamed) <= (P.reuse_in0 ? P.tile_cols : P.tile_rows),
            "a run-time number of streamed tiles is outside 1..its bound");
    }
    for (std::uint32_t k = 0; k < wrapper::value(k_steps); k++)
    {
        matmul_k_step<P>(dest_row, streamed);
    }
}

// ---- per-thread entry -----------------------------------------------------------------------------------------------

/// The math thread's part of a Compute API matmul: configure, then every K step into Dest from dest_row. counts is
/// the run-time side of the Plan's Work (an empty object when every count is compile time).
template <Thread On, Plan Pl>
inline __attribute__((always_inline)) void matmul(const WorkCounts<Pl.work>& counts, std::uint32_t dest_row)
{
    static_assert(On == Thread::Math, "the FPU is driven from the math thread");
    // matmul_execute takes the runs of a K step as P's number. The Resolver gives a run-time N only with one in0 tile
    // row, which makes in0 the held operand and its one tile the run.
    static_assert(
        !wrapper::is_rt_v<decltype(plan_count<Pl.walk.runs_of, Pl.walk.runs>(counts))>, "matmul: the held tiles of a K step are a compile-time count");
    constexpr matmul_params params = matmul_params_from(Pl);
    if constexpr (runs_on<On>)
    {
        matmul_configure_once<params>(); // configure, unless the math thread is already programmed for params
        // The K steps, and the streamed tiles of a run: the unpack walk's steps and tiles_per_run.
        matmul_execute<params>(dest_row, plan_count<Pl.walk.steps_of, Pl.walk.steps>(counts), plan_count<Pl.walk.tiles_of, Pl.walk.tiles_per_run>(counts));
    }
}

} // namespace llk::llk_lib
