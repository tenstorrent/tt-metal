// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add compute (add_block): NEO t of C adds this cluster's tiles t, t+C, ... (its own slice of every STRIDED
// ring), so this is the single-threaded kernel over the NEO's share. One block = one call of
// compute_kernel_lib::add (FPU Add, srcA = a, srcB = b, no broadcast) over block_tiles of the share; the
// helper owns init, reconfig, the DEST section and every ring handshake. The sum is packed straight from the
// 32-bit DEST into cb_out_tiles (one rounding, at pack).
//
// Knobs: block_tiles (RT; by default the whole share, so one block), sync_tiles (CT; tiles per handshake
// and per DEST group: PerTile at 1, PerBlockSize above, where the chain clamps the group to DEST).
//
// ADD_BROADCAST (regime broadcast_resident_operand, add_broadcast.hpp): one helper call per block of the walk, over
// the NEO's part of it, grid(rows, chunk_tiles / C). Operand roles (CT a_role / b_role): a FULL operand is streamed
// as above; a ROW operand's block slice (chunk_tiles / C tiles) is waited for upfront, indexed by column
// (InputTileMapping::Row) and popped at the block's end; a SCALAR operand's tile likewise (InputTileMapping::Scalar);
// a COL operand's tile is streamed one per tile-row and reused across it (PerTile + InputTileMapping::Col). With a
// FULL a: compute_kernel_lib::add, FPU Add with srcB = b broadcast by b's role (BroadcastDim Row / Col / Scalar, or
// None for over_leading, where only leading dims differ).
//
// ADD_SFPU (float32 operands; the host sets it from the operands' dtype): the sum must be the exact float32 one
// and the FPU source registers hold 19 bits (tf32), so the add runs on the vector unit in the 32-bit
// DEST instead: both rings are unpacked straight to DEST (UnpackToDest, set per ring on the host), a tile of a
// into D0 and of b into D1, D0 = D0 + D1 (AddBinary, the SFPU add, exact in float32), packed from D0. Same rings,
// same handshakes, same blocks; only the add element differs. Under a broadcast the D1 tile is b's tile of its role
// and the add is AddRowBroadcast / AddColBroadcast (add_sfpu_broadcast.hpp); a SCALAR b is first spread over a
// zeroed D2 by a row broadcast, then added to D0 by a column broadcast of D2 (each step exact: 0 + x = x, the sign
// of a zero sum is free).
// DataFormatReconfig::Disabled on every operand: the chain's reconfig asserts on a ring read with UnpackToDest,
// and the formats never change inside the kernel (compute_kernel_hw_startup programs
// them once: a and b float32, out the result's dtype).
//
// ADD_WIDE_SUM (a float32 result from bfloat16 or MX operands; the host sets it from the operands' and the
// result's dtypes): the FPU add into the 32-bit DEST drops low bits of the aligned smaller operand, and the result
// must be the exact float32 sum, so the sum is formed in DEST on the vector unit on every regime: the operands' tiles
// copied to D0 / D1 by the default unpack (exact: bfloat16 values fit srcA and the 32-bit DEST), then the add of the
// regime (AddBinary, the broadcast adds, the scalar spread), exact in float32. The same elements as the
// fused-activation path; DataFormatReconfig as on the FPU path (no UnpackToDest ring).
//
// A COL a beside a ROW b (over_hw, each operand the smaller in one dimension): the FPU broadcasts srcB only, so for
// every dtype the tile is built in DEST on the vector unit: a's column tile into D0 and b's row tile into D1 (the
// default unpack for bfloat16, exact in the 32-bit DEST), D2 = 0, D2 += row 0 of D1, D2 += column 0 of D0, pack D2.
//
// ADD_B_NUMBER (regime number_operand, b a Python number; on the stream split or in place): cb_b_tiles holds one tile
// per NEO, the number at element [0][0], built by reader_b. The NEO's share is one block (the host guarantees every
// NEO a tile), and the number tile is held for it (WaitPolicy::Upfront / PopPolicy::AtEnd, InputTileMapping::Scalar):
// FPU Add with BroadcastDim::Scalar; for float32 the vector unit's scalar spread of the broadcast regime (D2 = 0,
// D2 += row 0 of the number tile, D0 += column 0 of D2: exact).
// With ADD_NUMBER_EDGE (an MX result beside a number, W % 32 != 0 or an odd H % 32; add_number_edge.hpp)
// the padding of an edge tile must stay 0 before the MX encode: cb_b_tiles holds three tiles per NEO (the number, a row
// tile, a column tile), held for the whole share (caller-managed wait / pop: the chains read them
// WaitPolicy::None / PopPolicy::None at TileAddressing::Offset), and the NEO walks its tiles in runs of one edge kind,
// one chain per run: interior the Scalar broadcast, W edge a Row broadcast of the row tile, H edge a Col broadcast of
// the column tile (FPU; on the vector unit in DEST where the add is there), the corner a + row(row tile) * (col(column
// tile) != 0) in DEST.
//
// Fused activations (the host sets ADD_ACTS_SUM / ADD_ACTS_A / ADD_ACTS_B,
// lists of activation ids, from the three activation lists: add_activations.hpp). One RELU on the sum is the
// packer's clamp (PackRelu::Zero on every output spec): no extra pass. Any other list on the sum is one vector-unit
// chain element per activation on the packed DEST slot, between the add (FPU or vector unit) and the pack. A list on
// the operand bound to tensor parameter "a" / "b" (the host swaps the lists with the operands under a broadcast)
// moves the add into DEST on the vector unit: a tile of a into D0 and of b into D1, the activations on the slot of
// each activated operand, then the add of the regime (AddBinary, or the broadcast adds above) and the pack. A list on
// a number b is applied on the host to the number itself (it is a parameter, not a tensor). Where the add is
// AddBinary's (no broadcast, or over_leading) and the operand lists are RELUs alone, the RELUs and the add are one
// element, add_relu::ReluAdd: one SFPU init per DEST group instead of three.
//
// A list on a resident b (ADD_B_ACT_ROWS, regime broadcast_resident_operand, bfloat16): b's list runs
// once per resident slice, not once per use. Per block, a pre-pass copies b's tiles of the block (a ROW slice, a
// SCALAR tile, or a group of at most ADD_B_ACT_ROWS COL tiles, one per tile-row) through the list into cb_b_act, a
// ring this kernel both produces and consumes, and the add reads cb_b_act with b's role, without b's list. With a FULL
// a and no list on a, the add is then the FPU broadcast again. pack_init at each switch of the pack target (the chain
// re-aims the format, not the target), and the pack RELU of the sum cleared before the pre-pass
// (the chain configures the clamp only in a chain that uses it).

// ADD_TILIZE (regime row_major_tilize; add_tilize.hpp): one operand X is row-major beside a
// tile one. cb_X_rows holds one entry per unit (a chunk of one tile-row, tz_cw tiles wide: 32 rows of tz_cw*32
// elements); the NEO's share is whole units (num_tiles counts tz_cw tiles per unit), a block block_tiles / tz_cw of
// them. Per block: compute_kernel_lib::tilize turns each unit's entry into its tz_cw tiles in cb_X_tiles, a ring this
// kernel both produces and consumes (one entry in, tz_cw tiles out: the helper's paged-input form with one page per
// unit), then pack_init re-aims the packer at cb_out_tiles (the tilize aimed it at cb_X_tiles) and the add chain of the
// stream path runs over the block's tiles unchanged, reading X's tiles from cb_X_tiles. float32 rows unpack to DEST
// like the other rings (UnpackToDest is kernel-wide here, so the tilize is the exact tilize-to-DEST one) and the tilize
// reconfigures the packer only (the chain's operand reconfig is off on those rings).
//
// Two row-major operands with a column operand (W == 1 beside a wider result: ADD_TILIZE_A and
// ADD_TILIZE_B, ADD_COL_A / ADD_COL_B). Each operand is tilized per block, the column operand's one tile per unit
// (column 0 valid) added with a column broadcast on the vector unit, and the result is row-major (ADD_UNTILIZE): the
// chain packs the block's sums into cb_out_tiles, a ring this kernel both produces and consumes, and untilize_units()
// turns each unit's cw tiles into one cb_out_rows entry. Two row-major operands without a column operand, or one
// beside a number, take none of this: the readers gather the rows into pseudo-tiles (add_tilize.hpp, Slots) and this
// kernel runs the stream / number path unchanged.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/basic.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/core/optional.hpp"
#if defined(ADD_NUMBER_EDGE)
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp"
#endif
#include "add_activations.hpp"
#include "add_lean_stream.hpp"
#if defined(ADD_BROADCAST)
#include "add_broadcast.hpp"
#endif
#if defined(ADD_BROADCAST) || defined(ADD_B_NUMBER) || defined(ADD_COL_A) || defined(ADD_COL_B)
#include "add_sfpu_broadcast.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"
#endif
#if defined(ADD_B_NUMBER) && defined(ADD_NUMBER_EDGE)
#include <type_traits>
#include "add_number_edge.hpp"
#endif
#if defined(ADD_TILIZE)
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#endif
#if defined(ADD_UNTILIZE)
#include "api/compute/pack_untilize.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"
#endif

namespace ckl = compute_kernel_lib;

// Fused activations (see above): one RELU on the sum the packer's clamp, any other list on the sum vector-unit
// elements before the pack (SumActs); on an operand vector-unit elements on its DEST slot (ActsA on D0, ActsB on D1).
using ActsSum = add_act::List<ADD_ACTS_SUM>;
using ActsA = add_act::List<ADD_ACTS_A>;
using ActsB = add_act::List<ADD_ACTS_B>;
constexpr auto pack_relu = ActsSum::is_relu ? ckl::PackRelu::Zero : ckl::PackRelu::Disabled;
using SumActs = std::conditional_t<ActsSum::is_relu, add_act::List<>, ActsSum>;
// the sum in DEST on the vector unit for a float32 result from narrower operands (see above)
#if defined(ADD_WIDE_SUM)
constexpr bool wide_sum = true;
#else
constexpr bool wide_sum = false;
#endif
#if defined(ADD_B_ACT_ROWS)
constexpr bool b_pre_act = true;  // b's list on its resident tiles, once per block (see above)
#else
constexpr bool b_pre_act = false;
#endif
// b's list where the add's chain applies it: none when the pre-pass did
using ActsBMain = std::conditional_t<b_pre_act, add_act::List<>, ActsB>;
constexpr bool operand_acts = ActsA::size + ActsBMain::size > 0;
// operand lists of RELUs alone: the fused add_relu::ReluAdd where the add is AddBinary's
constexpr bool relu_a = ActsA::is_relu, relu_b = ActsBMain::is_relu;
constexpr bool operand_relus_only = (ActsA::size == 0 || relu_a) && (ActsBMain::size == 0 || relu_b);

#if defined(ADD_TILIZE)
// tilize_block of regime row_major_tilize: n units, one cb_X_rows entry each (the helper's paged-input form, one page
// per unit), into cw tiles each of cb_X_tiles; the init and uninit once per block.
template <uint32_t cw, uint32_t rows_id, uint32_t tiles_id, class Rows, class Tiles>
inline void tilize_units(Rows& rows, Tiles& tiles, uint32_t n) {
    using namespace ckl::tilize_config;
#if defined(ADD_SFPU)
    constexpr auto rc = ReconfigureRegisterDatatypeMode::PackReconfigure;  // UnpackToDest rings (see above)
#else
    constexpr auto rc = ReconfigureRegisterDatatypeMode::UnpackAndPackReconfigure;
#endif
    if (n == 1) {
        ckl::tilize<cw, rows_id, tiles_id, InitUninitMode::InitAndUninit, WaitMode::WaitBlock, rc>(rows, tiles, 1, 1u);
        return;
    }
    ckl::tilize<cw, rows_id, tiles_id, InitUninitMode::InitOnly, WaitMode::WaitBlock, rc>(rows, tiles, 1, 1u);
    for (uint32_t i = 1; i + 1 < n; ++i) {
        ckl::tilize<cw, rows_id, tiles_id, InitUninitMode::Neither, WaitMode::WaitBlock, rc>(rows, tiles, 1, 1u);
    }
    ckl::tilize<cw, rows_id, tiles_id, InitUninitMode::UninitOnly, WaitMode::WaitBlock, rc>(rows, tiles, 1, 1u);
}
#endif

#if defined(ADD_UNTILIZE)
// untilize_block of a row-major result: n units of cw tiles of cb_out_tiles (the sum, which this kernel
// packs and consumes) into one cb_out_rows entry each, 32 rows of cw*32 elements.
//
// Raw pack_untilize, not compute_kernel_lib::untilize. The helper reserves and pushes block_width_tiles tile-sized
// output entries per tile-row ("NOTE: Asymmetric DFB page support (total_input_pages) exists only in the tilize
// helper"), and Quasar's pack untilize writes a block's rows contiguously from the output cursor's entry
// (llk_pack_untilize: base = wr_entry_idx * the entry's L1 rows). On a STRIDED ring with C > 1 NEOs a NEO's
// tile-sized entries are C slots apart in L1 (slot t, t + C, ...), so cw of them are not one contiguous block and the
// rows would land in other NEOs' slots. The output entry must be the whole unit, one entry per unit: the form the
// helper does not express (its tilize twin does, the paged-input form tilize_units() uses). What would close it: an
// asymmetric output-page form of untilize(), one entry per block. This mirrors the helper's dispatch otherwise: one
// pack_untilize_block per sub-block of the DEST limit's largest divisor of cw (its block-based path), the init and
// uninit once per call, the register reconfig of its default mode (pack only where cb_out_tiles is unpacked to DEST:
// a float32 sum, ADD_OUT_TILES_TO_DEST).
constexpr uint32_t untilize_sub_block(uint32_t cw) {
    for (uint32_t w = ckl::DEST_AUTO_LIMIT < cw ? ckl::DEST_AUTO_LIMIT : cw; w > 1; --w) {
        if (cw % w == 0) {
            return w;
        }
    }
    return 1;
}

template <uint32_t cw, uint32_t tiles_id, uint32_t rows_id, class Tiles, class Rows>
inline void untilize_units(Tiles& tiles, Rows& rows, uint32_t n) {
    constexpr uint32_t sub = untilize_sub_block(cw);
#if !defined(ADD_OUT_TILES_TO_DEST)
    reconfig_data_format_srca(tiles_id);  // a ring unpacked to DEST takes no source-register format
#endif
    pack_reconfig_data_format(rows_id);
    pack_untilize_init<sub, cw>(tiles_id, rows_id);
    for (uint32_t u = 0; u < n; ++u) {
        rows.reserve_back(1);
        for (uint32_t b = 0; b < cw / sub; ++b) {
            tiles.wait_front(sub);
            pack_untilize_block<sub, cw>(tiles_id, 1, rows_id, b);
            tiles.pop_front(sub);
        }
        rows.push_back(1);
    }
    pack_untilize_uninit(rows_id);
}
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t sync_tiles = get_arg(args::sync_tiles);

#if defined(TRISC_UNPACK) && (defined(ADD_REV_A) || defined(ADD_REV_B))
    // The reversed operand rings: the host declares this kernel the PRODUCER of the ring
    // (the pack thread's firmware resets and sizes its tile counters and publishes them, at the NEO's start) and the
    // reader the consumer (its firmware does no tile-counter work); the data still flows reader -> NEO. The ring's
    // per-thread mask then names the pack thread only: this unpack thread enables its own ops on it (waits, pops, its
    // exit drain) before any DataflowBuffer of it is made. The host reverses the rings only where the lean writer
    // applies (C = W): alone they are slower. Bypasses the library's role gate of unpack ops.
    {
        const uint32_t me = 1u << ckernel::csr_read<ckernel::CSR::TRISC_ID>();
#if defined(ADD_REV_A)
        get_local_dfb_interface(dfb::cb_a_tiles).tensix_trisc_mask |= me;
#endif
#if defined(ADD_REV_B)
        get_local_dfb_interface(dfb::cb_b_tiles).tensix_trisc_mask |= me;
#endif
    }
#endif
    DataflowBuffer cb_a_tiles(dfb::cb_a_tiles);
    DataflowBuffer cb_b_tiles(dfb::cb_b_tiles);
    DataflowBuffer cb_out_tiles(dfb::cb_out_tiles);
    compute_kernel_hw_startup(dfb::cb_a_tiles, dfb::cb_b_tiles, dfb::cb_out_tiles);

    // One handshake quantum, the same for the three rings: per tile (always the front tile) or per group
    // of sync_tiles (indexed inside the group).
    constexpr bool per_tile = sync_tiles == 1;
    constexpr auto wait = per_tile ? ckl::WaitPolicy::PerTile : ckl::WaitPolicy::PerBlockSize;
    constexpr auto pop = per_tile ? ckl::PopPolicy::PerTile : ckl::PopPolicy::PerBlockSize;
    constexpr auto mapping = per_tile ? ckl::InputTileMapping::Scalar : ckl::InputTileMapping::Block;
    constexpr auto reserve = per_tile ? ckl::ReservePolicy::PerTile : ckl::ReservePolicy::PerBlockSize;
    constexpr auto push = per_tile ? ckl::PushPolicy::PerTile : ckl::PushPolicy::PerBlockSize;

    // cb_out_tiles' spec: the handshake policies and reconfig of the regime, the pack RELU of the call
    constexpr auto output_of = [](ckl::ReservePolicy r, ckl::PushPolicy p, ckl::DataFormatReconfig rc) {
        return ckl::output(
            dfb::cb_out_tiles,
            r,
            p,
            rc,
            ckl::TileAddressing::Direct,
            ckl::DestAccumulation::Disabled,
            ckl::L1Accumulation::Disabled,
            pack_relu);
    };

#if defined(ADD_BROADCAST)
    constexpr uint32_t a_role = get_arg(args::a_role);
    // b_role is how b's tiles are held and indexed; b_add how the add broadcasts them. They differ for a FULL b held
    // across images (RESIDENT_IMAGES): held like a ROW slice (Upfront / AtEnd, indexed by column), added tile for tile.
    constexpr uint32_t b_role = get_arg(args::b_role);
    constexpr uint32_t b_add = add_broadcast::RESIDENT_IMAGES ? uint32_t{add_broadcast::FULL} : b_role;
    // On the vector unit in DEST: float32 operands (exact), and a COL operand beside a ROW one for every dtype (the
    // FPU broadcasts srcB only). Every other pair is one FPU add with srcB broadcast.
#if defined(ADD_SFPU)
    constexpr bool in_dest = true;
    constexpr auto rc = ckl::DataFormatReconfig::Disabled;  // UnpackToDest rings (see above)
#else
    constexpr bool in_dest = a_role != add_broadcast::FULL || operand_acts || wide_sum;
    constexpr auto rc = ckl::DataFormatReconfig::Enabled;
#endif
    // How a NEO reads an operand of each role over its grid(rows, chunk_tiles / C) of a block: a FULL operand
    // streamed with the block's handshake quantum; a ROW slice (chunk_tiles / C tiles) and a SCALAR tile held for
    // the block; a COL tile streamed, one per tile-row, reused across the row.
    constexpr auto spec_of = [](auto cb, uint32_t role) {
        switch (role) {
            case add_broadcast::ROW:
                return ckl::input(cb, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Row, rc);
            case add_broadcast::COL:
                return ckl::input(
                    cb, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, ckl::InputTileMapping::Col, rc);
            case add_broadcast::SCALAR:
                return ckl::input(
                    cb, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Scalar, rc);
            default: return ckl::input(cb, wait, pop, mapping, rc);
        }
    };
#if defined(ADD_B_ACT_ROWS)
    static_assert(ActsB::size > 0 && b_role != add_broadcast::FULL, "add: cb_b_act without a list on a resident b");
#if defined(ADD_SFPU)
    static_assert(!b_pre_act, "add: cb_b_act is a bfloat16-path ring (float32 rings unpack to DEST)");
#endif
    DataflowBuffer cb_b_act(dfb::cb_b_act);
    auto& cb_b_main = cb_b_act;  // the add reads b activated
    constexpr auto b_main_id = dfb::cb_b_act;
    // the pre-pass: b's raw tiles one at a time, through b's list, into cb_b_act one at a time
    constexpr auto b_raw = ckl::input(dfb::cb_b_tiles, ckl::WaitPolicy::PerTile, ckl::PopPolicy::PerTile, rc);
    constexpr auto b_act_out = ckl::output(dfb::cb_b_act, ckl::ReservePolicy::PerTile, ckl::PushPolicy::PerTile, rc);
    // tile-rows per pre-pass: a COL b has a tile per tile-row, so at most ADD_B_ACT_ROWS of them at once (the ring's
    // capacity); a ROW slice or a SCALAR tile serves every row of the block
    constexpr uint32_t b_act_rows = b_role == add_broadcast::COL ? uint32_t{ADD_B_ACT_ROWS} : UINT32_MAX;
#else
    auto& cb_b_main = cb_b_tiles;
    constexpr auto b_main_id = dfb::cb_b_tiles;
    constexpr uint32_t b_act_rows = UINT32_MAX;
#endif
    constexpr auto a_in = spec_of(dfb::cb_a_tiles, a_role);
    constexpr auto b_in = spec_of(b_main_id, b_role);
    constexpr auto out_spec = output_of(reserve, push, rc);
    constexpr ckl::BroadcastDim fpu_bcast = b_add == add_broadcast::ROW      ? ckl::BroadcastDim::Row
                                            : b_add == add_broadcast::COL    ? ckl::BroadcastDim::Col
                                            : b_add == add_broadcast::SCALAR ? ckl::BroadcastDim::Scalar
                                                                             : ckl::BroadcastDim::None;
    const uint32_t chunk_tiles = get_arg(args::chunk_tiles);
    const uint32_t my_cols = chunk_tiles / C;  // this NEO's columns of every row: t, t+C, ...
    add_broadcast::for_each_block(
        get_arg(args::start_unit),
        get_arg(args::num_units),
        get_arg(args::Ht),
        get_arg(args::n_chunks),
        chunk_tiles,
        ADD_RES_ROWS(),
        [&](const add_broadcast::Block& blk) {
            for (uint32_t r0 = 0; r0 < blk.rows; r0 += b_act_rows) {
                const uint32_t rows = blk.rows - r0 < b_act_rows ? blk.rows - r0 : b_act_rows;
#if defined(ADD_B_ACT_ROWS)
                // act_b on the block's resident b tiles, once
                if constexpr (pack_relu != ckl::PackRelu::Disabled) {
                    pack_relu_config(ReluConfig::none());
                }
                pack_init(dfb::cb_b_act);
                const uint32_t b_tiles = b_role == add_broadcast::ROW   ? my_cols
                                         : b_role == add_broadcast::COL ? rows
                                                                        : 1u;
                add_act::chain(
                    ckl::IterationShape::tiles(b_tiles),
                    ckl::CopyTile<b_raw, ckl::Dst::D0>{cb_b_tiles},
                    ActsB::on<ckl::Dst::D0>{},
                    ckl::PackTile<b_act_out>{cb_b_act});
                pack_init(dfb::cb_out_tiles);
#endif
                // add_block
                const auto shape = ckl::IterationShape::grid(rows, my_cols).block_size(sync_tiles);
                if constexpr (!in_dest) {
                    add_act::chain(
                        shape,
                        ckl::BinaryFpu<ckl::BinaryFpuOp::Add, a_in, ckl::input(b_in, fpu_bcast), ckl::Dst::D0>{
                            cb_a_tiles, cb_b_main},
                        SumActs::on<ckl::Dst::D0>{},
                        ckl::PackTile<out_spec>{cb_out_tiles});
                } else {
                    // a into D0, b into D1, then the add of b's role into D0 (or, for COL + ROW, into a zeroed D2)
                    using LoadA = ckl::CopyTile<a_in, ckl::Dst::D0>;
                    using LoadB = ckl::CopyTile<b_in, ckl::Dst::D1>;
                    if constexpr (a_role == add_broadcast::COL) {
                        // D2 = 0, D2 += row 0 of b (every row), D2 += column 0 of a (every column)
                        add_act::chain(
                            shape,
                            LoadA{cb_a_tiles},
                            LoadB{cb_b_main},
                            ActsA::on<ckl::Dst::D0>{},
                            ActsBMain::on<ckl::Dst::D1>{},
                            ckl::FillScalar<ckl::Dst::D2>{0.0f},
                            add_sfpu::AddRowBroadcast<ckl::Dst::D2, ckl::Dst::D1>{},
                            add_sfpu::AddColBroadcast<ckl::Dst::D2, ckl::Dst::D0>{},
                            SumActs::on<ckl::Dst::D2>{},
                            ckl::PackTile<out_spec, ckl::Dst::D2>{cb_out_tiles});
                    } else if constexpr (b_add == add_broadcast::SCALAR) {
                        // D2 = 0, D2 += row 0 of b (so column 0 of D2 is b[0][0]), D0 += column 0 of D2
                        add_act::chain(
                            shape,
                            LoadA{cb_a_tiles},
                            LoadB{cb_b_main},
                            ActsA::on<ckl::Dst::D0>{},
                            ActsBMain::on<ckl::Dst::D1>{},
                            ckl::FillScalar<ckl::Dst::D2>{0.0f},
                            add_sfpu::AddRowBroadcast<ckl::Dst::D2, ckl::Dst::D1>{},
                            add_sfpu::AddColBroadcast<ckl::Dst::D0, ckl::Dst::D2>{},
                            SumActs::on<ckl::Dst::D0>{},
                            ckl::PackTile<out_spec>{cb_out_tiles});
                    } else if constexpr (b_add == add_broadcast::ROW) {
                        add_act::chain(
                            shape,
                            LoadA{cb_a_tiles},
                            LoadB{cb_b_main},
                            ActsA::on<ckl::Dst::D0>{},
                            ActsBMain::on<ckl::Dst::D1>{},
                            add_sfpu::AddRowBroadcast<>{},
                            SumActs::on<ckl::Dst::D0>{},
                            ckl::PackTile<out_spec>{cb_out_tiles});
                    } else if constexpr (b_add == add_broadcast::COL) {
                        add_act::chain(
                            shape,
                            LoadA{cb_a_tiles},
                            LoadB{cb_b_main},
                            ActsA::on<ckl::Dst::D0>{},
                            ActsBMain::on<ckl::Dst::D1>{},
                            add_sfpu::AddColBroadcast<>{},
                            SumActs::on<ckl::Dst::D0>{},
                            ckl::PackTile<out_spec>{cb_out_tiles});
                    } else if constexpr (operand_relus_only) {
                        add_act::chain(
                            shape,
                            LoadA{cb_a_tiles},
                            LoadB{cb_b_main},
                            add_relu::ReluAdd<relu_a, relu_b>{},
                            SumActs::on<ckl::Dst::D0>{},
                            ckl::PackTile<out_spec>{cb_out_tiles});
                    } else {
                        add_act::chain(
                            shape,
                            LoadA{cb_a_tiles},
                            LoadB{cb_b_main},
                            ActsA::on<ckl::Dst::D0>{},
                            ActsBMain::on<ckl::Dst::D1>{},
                            ckl::AddBinary<>{},
                            SumActs::on<ckl::Dst::D0>{},
                            ckl::PackTile<out_spec>{cb_out_tiles});
                    }
                }
            }
        });
#else
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t block_tiles = get_arg(args::block_tiles);
    const uint32_t t = get_my_thread_id();
    const uint32_t my_tiles = num_tiles / C + (t < num_tiles % C ? 1u : 0u);
#if defined(ADD_B_NUMBER) && defined(ADD_NUMBER_EDGE)
    // An MX result beside a number, a shape with an edge (see above): the NEO's share in runs of one
    // edge kind, each one chain over the run; the b tiles are held for the whole share (caller-managed).
    {
#if defined(ADD_SFPU)
        constexpr auto rc = ckl::DataFormatReconfig::Disabled;  // UnpackToDest rings (see above)
        constexpr bool in_dest = true;
#else
        constexpr auto rc = ckl::DataFormatReconfig::Enabled;
        constexpr bool in_dest = ActsA::size > 0 || wide_sum;
#endif
        constexpr auto a_in = ckl::input(dfb::cb_a_tiles, wait, pop, mapping, rc);
        constexpr auto b_at = ckl::input(
            dfb::cb_b_tiles,
            ckl::WaitPolicy::None,
            ckl::PopPolicy::None,
            ckl::InputTileMapping::Scalar,
            rc,
            ckl::TileAddressing::Offset);
        constexpr auto out_spec = output_of(reserve, push, rc);
        using LoadA = ckl::CopyTile<a_in, ckl::Dst::D0>;
        using LoadB = ckl::CopyTile<b_at, ckl::Dst::D1>;
        const uint32_t b_tiles = get_arg(args::edge_b_tiles);
        cb_b_tiles.wait_front(b_tiles);
        const add_edge::Walk walk{
            get_arg(args::pg_base),
            get_arg(args::pg_span),
            get_arg(args::pg_span_step),
            get_arg(args::pg_col_step),
            get_arg(args::edge_Wt),
            get_arg(args::edge_Ht),
            get_arg(args::edge_wr) < add_edge::TILE,
            get_arg(args::edge_hr) < add_edge::TILE};
        walk.for_each_run(t, C, my_tiles, [&](uint32_t kind, uint32_t n) {
            const auto shape = ckl::IterationShape::tiles(n).block_size(sync_tiles);
            if (kind == add_edge::CORNER) {
                // b = n in the valid rows and columns, built in DEST: D2 = row 0 of the row tile over every row,
                // D1 = (column 0 of the column tile over every column) != 0, D2 *= D1; then D0 = a (+ its list),
                // D0 += D2. (A number 0: D2 = 0 already.)
                add_act::chain(
                    shape,
                    LoadB{cb_b_tiles, add_edge::ROW_TILE},
                    ckl::FillScalar<ckl::Dst::D2>{0.0f},
                    add_sfpu::AddRowBroadcast<ckl::Dst::D2, ckl::Dst::D1>{},
                    ckl::CopyTile<b_at, ckl::Dst::D3>{cb_b_tiles, add_edge::COL_TILE},
                    ckl::FillScalar<ckl::Dst::D1>{0.0f},
                    add_sfpu::AddColBroadcast<ckl::Dst::D1, ckl::Dst::D3>{},
                    ckl::Nez<ckl::Dst::D1>{},
                    ckl::MulBinary<ckl::Dst::D2, ckl::Dst::D1, ckl::Dst::D2>{},
                    LoadA{cb_a_tiles},
                    ActsA::on<ckl::Dst::D0>{},
                    ckl::AddBinary<ckl::Dst::D0, ckl::Dst::D2, ckl::Dst::D0>{},
                    SumActs::on<ckl::Dst::D0>{},
                    ckl::PackTile<out_spec>{cb_out_tiles});
            } else if constexpr (in_dest) {
                if (kind == add_edge::W_EDGE) {  // D0 += row 0 of the row tile
                    add_act::chain(
                        shape,
                        LoadA{cb_a_tiles},
                        ActsA::on<ckl::Dst::D0>{},
                        LoadB{cb_b_tiles, add_edge::ROW_TILE},
                        add_sfpu::AddRowBroadcast<ckl::Dst::D0, ckl::Dst::D1>{},
                        SumActs::on<ckl::Dst::D0>{},
                        ckl::PackTile<out_spec>{cb_out_tiles});
                } else if (kind == add_edge::H_EDGE) {  // D0 += column 0 of the column tile
                    add_act::chain(
                        shape,
                        LoadA{cb_a_tiles},
                        ActsA::on<ckl::Dst::D0>{},
                        LoadB{cb_b_tiles, add_edge::COL_TILE},
                        add_sfpu::AddColBroadcast<ckl::Dst::D0, ckl::Dst::D1>{},
                        SumActs::on<ckl::Dst::D0>{},
                        ckl::PackTile<out_spec>{cb_out_tiles});
                } else {  // the scalar spread of the interior path
                    add_act::chain(
                        shape,
                        LoadA{cb_a_tiles},
                        ActsA::on<ckl::Dst::D0>{},
                        LoadB{cb_b_tiles, add_edge::SCALAR_TILE},
                        ckl::FillScalar<ckl::Dst::D2>{0.0f},
                        add_sfpu::AddRowBroadcast<ckl::Dst::D2, ckl::Dst::D1>{},
                        add_sfpu::AddColBroadcast<ckl::Dst::D0, ckl::Dst::D2>{},
                        SumActs::on<ckl::Dst::D0>{},
                        ckl::PackTile<out_spec>{cb_out_tiles});
                }
            } else {
                // one FPU add, srcB broadcast by the kind: the row tile (Row), the column tile (Col), the number (Scalar)
                auto fpu = [&](auto bcast_c, uint32_t b_tile) {
                    constexpr ckl::BroadcastDim bcast = decltype(bcast_c)::value;
                    add_act::chain(
                        shape,
                        ckl::BinaryFpu<ckl::BinaryFpuOp::Add, a_in, ckl::input(b_at, bcast), ckl::Dst::D0>{
                            cb_a_tiles, cb_b_tiles, 0u, b_tile},
                        SumActs::on<ckl::Dst::D0>{},
                        ckl::PackTile<out_spec>{cb_out_tiles});
                };
                if (kind == add_edge::W_EDGE) {
                    fpu(std::integral_constant<ckl::BroadcastDim, ckl::BroadcastDim::Row>{}, add_edge::ROW_TILE);
                } else if (kind == add_edge::H_EDGE) {
                    fpu(std::integral_constant<ckl::BroadcastDim, ckl::BroadcastDim::Col>{}, add_edge::COL_TILE);
                } else {
                    fpu(std::integral_constant<ckl::BroadcastDim, ckl::BroadcastDim::Scalar>{}, add_edge::SCALAR_TILE);
                }
            }
        });
        cb_b_tiles.pop_front(b_tiles);
    }
    constexpr bool edge_walk = true;  // the edge walk took the whole share
#else
    constexpr bool edge_walk = false;
#endif
#if defined(ADD_TILIZE)
    constexpr uint32_t tz_cw = get_arg(args::tz_cw);
    // a column operand (ADD_COL_A / ADD_COL_B: W == 1 beside a wider result) is one tile per unit
#if defined(ADD_COL_A)
    constexpr uint32_t a_cw = 1;
#else
    constexpr uint32_t a_cw = tz_cw;
#endif
#if defined(ADD_COL_B)
    constexpr uint32_t b_cw = 1;
#else
    constexpr uint32_t b_cw = tz_cw;
#endif
#if defined(ADD_TILIZE_A)
    DataflowBuffer cb_a_rows(dfb::cb_a_rows);
#endif
#if defined(ADD_TILIZE_B)
    DataflowBuffer cb_b_rows(dfb::cb_b_rows);
#endif
#endif
#if defined(ADD_UNTILIZE)
    DataflowBuffer cb_out_rows(dfb::cb_out_rows);
#endif
    for (uint32_t done = edge_walk ? my_tiles : 0u; done < my_tiles; done += block_tiles) {
        const uint32_t n = my_tiles - done < block_tiles ? my_tiles - done : block_tiles;
        [[maybe_unused]] const auto shape = ckl::IterationShape::tiles(n).block_size(sync_tiles);
#if defined(ADD_TILIZE)
        // tilize_block: the block's units of each row-major operand into its tile ring, then the packer back on
        // cb_out_tiles for the add
#if defined(ADD_TILIZE_A)
        tilize_units<a_cw, dfb::cb_a_rows, dfb::cb_a_tiles>(cb_a_rows, cb_a_tiles, n / tz_cw);
#endif
#if defined(ADD_TILIZE_B)
        tilize_units<b_cw, dfb::cb_b_rows, dfb::cb_b_tiles>(cb_b_rows, cb_b_tiles, n / tz_cw);
#endif
        pack_reconfig_data_format(dfb::cb_out_tiles);
        pack_init(dfb::cb_out_tiles);
#endif
#if defined(ADD_B_NUMBER)
        // add_block against the number tile, held for the block
#if defined(ADD_SFPU)
        constexpr auto rc = ckl::DataFormatReconfig::Disabled;  // UnpackToDest rings (see above)
#else
        constexpr auto rc = ckl::DataFormatReconfig::Enabled;
#endif
        constexpr auto a_in = ckl::input(dfb::cb_a_tiles, wait, pop, mapping, rc);
        constexpr auto b_in = ckl::input(
            dfb::cb_b_tiles, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Scalar, rc);
        constexpr auto out_spec = output_of(reserve, push, rc);
#if defined(ADD_SFPU)
        constexpr bool in_dest = true;
#else
        constexpr bool in_dest = ActsA::size > 0 || wide_sum;
#endif
        if constexpr (in_dest) {
            add_act::chain(
                shape,
                ckl::CopyTile<a_in, ckl::Dst::D0>{cb_a_tiles},
                ActsA::on<ckl::Dst::D0>{},
                ckl::CopyTile<b_in, ckl::Dst::D1>{cb_b_tiles},
                ckl::FillScalar<ckl::Dst::D2>{0.0f},
                add_sfpu::AddRowBroadcast<ckl::Dst::D2, ckl::Dst::D1>{},
                add_sfpu::AddColBroadcast<ckl::Dst::D0, ckl::Dst::D2>{},
                SumActs::on<ckl::Dst::D0>{},
                ckl::PackTile<out_spec>{cb_out_tiles});
        } else {
            add_act::chain(
                shape,
                ckl::BinaryFpu<ckl::BinaryFpuOp::Add, a_in, ckl::input(b_in, ckl::BroadcastDim::Scalar), ckl::Dst::D0>{
                    cb_a_tiles, cb_b_tiles},
                SumActs::on<ckl::Dst::D0>{},
                ckl::PackTile<out_spec>{cb_out_tiles});
        }
#else
#if defined(ADD_SFPU)
        constexpr bool sfpu = true;
        constexpr auto rc = ckl::DataFormatReconfig::Disabled;  // UnpackToDest rings (see above)
#else
        constexpr bool sfpu = false;
        constexpr auto rc = ckl::DataFormatReconfig::Enabled;
#endif
        constexpr auto a_in = ckl::input(dfb::cb_a_tiles, wait, pop, mapping, rc);
        constexpr auto b_in = ckl::input(dfb::cb_b_tiles, wait, pop, mapping, rc);
        constexpr auto out_spec = output_of(reserve, push, rc);
#if defined(ADD_COL_A) || defined(ADD_COL_B)
        // A column operand: its one tile per unit (column 0 valid) held for the unit's tz_cw tiles of
        // the other operand, and added on the vector unit in DEST: the full operand into D0, the column tile into D1,
        // each with its own list, D0 += column 0 of D1 over every column (the FPU broadcasts srcB only, and the column
        // operand may be a; on the vector unit every dtype and DEST width alike). One chain per unit.
        static_assert(sync_tiles == 1 || tz_cw % sync_tiles == 0, "add: a DEST group straddles a unit");
#if defined(ADD_COL_A)
        constexpr auto full_in = b_in;
        constexpr auto col_in =
            ckl::input(dfb::cb_a_tiles, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Scalar, rc);
        auto& cb_full = cb_b_tiles;
        auto& cb_col = cb_a_tiles;
        using ActsFull = ActsBMain;
        using ActsCol = ActsA;
#else
        constexpr auto full_in = a_in;
        constexpr auto col_in =
            ckl::input(dfb::cb_b_tiles, ckl::WaitPolicy::Upfront, ckl::PopPolicy::AtEnd, ckl::InputTileMapping::Scalar, rc);
        auto& cb_full = cb_a_tiles;
        auto& cb_col = cb_b_tiles;
        using ActsFull = ActsA;
        using ActsCol = ActsBMain;
#endif
        for (uint32_t u = 0; u < n / tz_cw; ++u) {
            add_act::chain(
                ckl::IterationShape::tiles(tz_cw).block_size(sync_tiles),
                ckl::CopyTile<full_in, ckl::Dst::D0>{cb_full},
                ActsFull::on<ckl::Dst::D0>{},
                ckl::CopyTile<col_in, ckl::Dst::D1>{cb_col},
                ActsCol::on<ckl::Dst::D1>{},
                add_sfpu::AddColBroadcast<ckl::Dst::D0, ckl::Dst::D1>{},
                SumActs::on<ckl::Dst::D0>{},
                ckl::PackTile<out_spec>{cb_out_tiles});
        }
#else
        using LoadA = ckl::CopyTile<a_in, ckl::Dst::D0>;
        using LoadB = ckl::CopyTile<b_in, ckl::Dst::D1>;
        if constexpr (operand_acts && operand_relus_only) {
            // a into D0, b into D1, then RELU on the activated slots and D0 += D1 on the vector unit, one element
            // (one SFPU init per DEST group: add_relu::ReluAdd)
            add_act::chain(
                shape,
                LoadA{cb_a_tiles},
                LoadB{cb_b_tiles},
                add_relu::ReluAdd<relu_a, relu_b>{},
                SumActs::on<ckl::Dst::D0>{},
                ckl::PackTile<out_spec>{cb_out_tiles});
        } else if constexpr (operand_acts || sfpu || wide_sum) {
            // a into D0, b into D1, each operand's activations on its slot, then D0 += D1 on the vector unit
            add_act::chain(
                shape,
                LoadA{cb_a_tiles},
                LoadB{cb_b_tiles},
                ActsA::on<ckl::Dst::D0>{},
                ActsBMain::on<ckl::Dst::D1>{},
                ckl::AddBinary<>{},
                SumActs::on<ckl::Dst::D0>{},
                ckl::PackTile<out_spec>{cb_out_tiles});
        } else if constexpr (SumActs::size == 0) {
            // the plain FPU add (at most the packer's RELU on the sum): add_lean_stream.hpp, the chain's sections
            // without its RISC-blocking ring wait on the unpack thread
#if defined(ADD_VALID_FACES)
            // the valid faces of every entry only (H <= 16: rows 16-31 are padding): a DEST group holds 4 / F times
            // the full tiles
#if defined(ADD_FACE_ROWS)
            // a face of r < 16 rows takes 8 rows of DEST (tiny_face_stride) when r <= 8
            constexpr uint32_t face_dest_rows = ADD_FACE_ROWS < 8 ? 8 : ADD_FACE_ROWS;
#else
            constexpr uint32_t face_dest_rows = 16;
#endif
            add_lean::add_faces<
                dfb::cb_a_tiles,
                dfb::cb_b_tiles,
                dfb::cb_out_tiles,
                ckl::DEST_AUTO_LIMIT * 64 / (ADD_VALID_FACES * face_dest_rows)>(
                cb_a_tiles, cb_b_tiles, cb_out_tiles, n, sync_tiles, pack_relu != ckl::PackRelu::Disabled);
#else
            add_lean::add_plain<dfb::cb_a_tiles, dfb::cb_b_tiles, dfb::cb_out_tiles, ckl::DEST_AUTO_LIMIT>(
                cb_a_tiles, cb_b_tiles, cb_out_tiles, n, sync_tiles, pack_relu != ckl::PackRelu::Disabled);
#endif
        } else {
            add_act::chain(
                shape,
                ckl::BinaryFpu<ckl::BinaryFpuOp::Add, a_in, b_in, ckl::Dst::D0>{cb_a_tiles, cb_b_tiles},
                SumActs::on<ckl::Dst::D0>{},
                ckl::PackTile<out_spec>{cb_out_tiles});
        }
#endif
#endif
#if defined(ADD_UNTILIZE)
        // untilize_block: the block's sums, unit by unit, into cb_out_rows (the writer scatters the rows)
        untilize_units<tz_cw, dfb::cb_out_tiles, dfb::cb_out_rows>(cb_out_tiles, cb_out_rows, n / tz_cw);
#endif
    }
#endif
}
