// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_sort compute kernel (op_design.md, Block schedule): a stable bitonic sort of the 32 lines of every tile row
// (one line per DEST column after an in-DEST 32-bit transpose), keys and positions as raw Int32 words.
//
//   slab_sort     (LINE_TILES_PADDED == 2): per tile row, one DEST residency:
//                 copy -> canonicalize -> transpose_in -> local sort 64 (global dir) -> transpose_out -> restore ->
//                 pack
//   resident_sort (4 <= LINE_TILES_PADDED <= 64): per block of BLOCK_TILE_ROWS tile rows:
//                 keys_block   : per slab: canonicalize, transpose_in, local sort 64 (alternating) -> work area (a)
//                 network_block: num_passes passes over the work area, ping-pong a <-> b (aliased CBs)
//                 emit_block   : per output slab: final in-slab merge, transpose_out, restore -> output CBs
//   topk (IS_TOPK): the output line is the first OUT_N = k ranks (OUT_LINE_TILES tiles, columns >= k of the last one
//                 zeroed after restore):
//                 slab_sort (LINE_TILES_PADDED == 2) unchanged but for the emitted tiles;
//                 topk_tournament (k <= 64, LINE_TILES_PADDED >= 4): keys_block, then log2(SLABS_PER_LINE) levels of
//                   tournament_cross_pass (slab pairs: tile-for-tile compare-exchange, the winning 64 kept as a
//                   bitonic run in the lower slab) + tournament_merge_pass (in-slab merge of every winner; the last
//                   level's merge is emit_block's), then emit_block on slab 0;
//                 topk_via_sort (k > 64): resident_sort, emit_block on the first OUT_SLABS_PER_LINE slabs only.
//   topk_select (k <= 8, Refinement 3; Perf 2: half tile rows): one SyncFull DEST residency per HALF tile row (16
//                 lines), the line through DEST in chunks of <= 4 DEST tiles (two x tiles' halves each), an unstable
//                 in-register top-8 network on raw x words merging into a running top 8 kept in DEST
//                 (aten_sort_sfpu.h, select_chunk_half / select_finish_half); see topk_select below.
//   dim kinds (Refinement 5; DIM_KIND, op_design.md down_columns / across_tiles): a work unit ("tile row" below) is a
//                 tile row (last dim), a tile column (second_last: its 32 columns are the lines, already down the
//                 network's columns: every transpose dropped, positions = rows from the lane) or a tile-position set
//                 (outer: each of a tile's 1024 elements is its own line across the unit's whole tiles; the network
//                 keeps only its cross-tile compare-exchanges: the slab's "local sort" / "in-slab merge" are the tile
//                 pair's compare-exchange, directions applied by which tile receives the max). Lanes past the matrix's
//                 last column (garbage lines) are zeroed after restore.
//   long_line_sort (IS_LONG, Refinement 2): see below. long_line_topk (IS_LONG and LONG_TOPK, k <= 64, Refinement 4):
//                 per dense slab of the core's slice, canonicalize + one 64-sort of every column in the global order
//                 (32 sorted column runs, no transposes); the reader merges them into the slice's first k.
//
// Raw-LLK justification (op_design.md, "Helpers considered and rejected"): no kernel_lib helper sorts or merges
// (ls ttnn/cpp/ttnn/kernel_lib: no sort/topk helper); the topk.h primitives are the lowest layer carrying 32-bit
// values with 32-bit indices. The slab residency must hold 4 tiles from 2 CBs through canonicalize -> 4 transposes
// -> the topk network -> 4 packs to 2 CBs inside ONE tile_regs window, and pack out of order into the work area;
// eltwise_chain owns the dst-sync window per call and has no transpose_dest / topk element, so copy_tile /
// pack_tile / tile_regs_* are used directly. transpose_tile would route float32 keys through the 19-bit srcA
// (13 mantissa bits lost); transpose_dest<32-bit> keeps them in DEST. The paired-tile canonicalize / restore are
// op-local SFPI (aten_sort_sfpu.h).
//
// Init discipline (op_design.md Key Risks #1): transpose_dest and the topk network share math replay-buffer slots
// 16..31, and transpose_dest reprograms the math MOP + ADDR_MOD_0..3 used by the datacopy. So: copy_init before
// every copy group that follows a transpose, transpose_dest_init before every transpose group, topk_tile_init before
// every network call that follows a transpose. Inside a network pass (no transposes) each init runs once per pass.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/topk.h"
#include "api/compute/transpose_dest.h"

#include "aten_sort_args.hpp"
#include "aten_sort_common.h"
#include "aten_sort_sfpu.h"
#include "aten_sort_net.h"
#include "aten_sort_perf_zones.h"
#if defined(ARCH_BLACKHOLE)
#include "aten_sort_dense_canon.h"  // Perf 2: the TTI canonicalize of full dense tiles (Blackhole: SFPSHFT mode 5)
#endif

using namespace ckernel;

namespace {

// ---- compile-time arguments (program descriptor, single source for every knob) ----
constexpr uint32_t LINE_N = get_compile_time_arg_val(0);             // n = x.shape[d]
constexpr uint32_t TENSOR_LINE_TILES = get_compile_time_arg_val(1);  // ceil(n / 32)
constexpr uint32_t LINE_TILES_PADDED = get_compile_time_arg_val(2);  // max(2, next_pow2(TENSOR_LINE_TILES))
constexpr uint32_t LOG2_LINE = get_compile_time_arg_val(3);          // L = log2(32 * LINE_TILES_PADDED)
constexpr uint32_t BLOCK_TILE_ROWS = get_compile_time_arg_val(4);    // tile rows resident per block
constexpr bool DESCENDING = get_compile_time_arg_val(5) != 0;        // global order
constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(6);
constexpr uint32_t cb_pos_base = get_compile_time_arg_val(7);  // 1 resident tile: element (r, c) = c
constexpr uint32_t cb_work_keys_a = get_compile_time_arg_val(8);
constexpr uint32_t cb_work_keys_b = get_compile_time_arg_val(9);
constexpr uint32_t cb_work_pos_a = get_compile_time_arg_val(10);
constexpr uint32_t cb_work_pos_b = get_compile_time_arg_val(11);
constexpr uint32_t cb_values_out = get_compile_time_arg_val(12);
constexpr uint32_t cb_indices_out = get_compile_time_arg_val(13);
constexpr uint32_t SLAB_TILES = get_compile_time_arg_val(14);  // CB push / pop quantum (host single source)
constexpr uint32_t OUT_N = get_compile_time_arg_val(15);       // output line length: n (sort) or k (topk)
constexpr bool IS_TOPK = get_compile_time_arg_val(16) != 0;
// long_line_sort (Refinement 2); zeros on the short regimes.
constexpr bool IS_LONG = get_compile_time_arg_val(17) != 0;
constexpr uint32_t LONG_T_A = get_compile_time_arg_val(18);  // dense slice block tiles (phase A)
constexpr uint32_t LONG_T_S = get_compile_time_arg_val(19);  // sample block tiles (sample sorters)
constexpr uint32_t WORK_CAP = get_compile_time_arg_val(20);  // long work-area capacity (its push / pop quantum)
constexpr uint32_t LAND_CAP = get_compile_time_arg_val(21);  // bucket landing / output capacity (phase C)
constexpr uint32_t cb_run_keys = get_compile_time_arg_val(22);
constexpr uint32_t cb_run_pos = get_compile_time_arg_val(23);
constexpr uint32_t cb_land_keys = get_compile_time_arg_val(24);
constexpr uint32_t cb_land_pos = get_compile_time_arg_val(25);
constexpr uint32_t cb_samp_keys = get_compile_time_arg_val(26);
constexpr uint32_t cb_samp_pos = get_compile_time_arg_val(27);
constexpr uint32_t cb_samp_sorted_keys = get_compile_time_arg_val(28);
constexpr uint32_t cb_samp_sorted_pos = get_compile_time_arg_val(29);
constexpr uint32_t cb_ctrl = get_compile_time_arg_val(30);
constexpr uint32_t cb_sentinel = get_compile_time_arg_val(31);
// topk_select (Refinement 3): k <= 8, one SyncFull DEST residency per tile row, the line in chunks of SEL_CHUNK_TILES.
constexpr bool TOPK_SELECT = get_compile_time_arg_val(32) != 0;
constexpr uint32_t SEL_CHUNK_TILES = get_compile_time_arg_val(33);  // cb_x_tiles quantum (host single source)
// long_line_topk (Refinement 4): the long path's per-core select instead of long_line_sort.
constexpr bool LONG_TOPK = get_compile_time_arg_val(34) != 0;
// dim kind (Refinement 5): 0 last, 1 second_last (down_columns), 2 outer (across_tiles); host DIM_KINDS.
constexpr uint32_t DIM_KIND = get_compile_time_arg_val(35);
constexpr uint32_t MATRIX_TILE_COLS = get_compile_time_arg_val(36);  // tile columns of a matrix (x.shape[-1] / 32)
constexpr uint32_t LAST_TILE_COLS = get_compile_time_arg_val(37);    // valid columns of a matrix's last tile column
constexpr bool DIM_LAST = DIM_KIND == 0;
constexpr bool DIM_DOWN = DIM_KIND == 1;
constexpr bool DIM_ACROSS = DIM_KIND == 2;
static_assert(DIM_KIND <= 2 && (DIM_LAST || !IS_LONG), "long_line_sort / long_line_topk run along the last dim only");
// long_merge_split (Refinement 5b): a long line down a column / across tiles, its padded line split into contiguous
// ranges of LINE_TILES_PADDED tiles over a group of cores (this core: line tiles [tile_base, + LINE_TILES_PADDED),
// runtime arg 3); LOG2_LINE is the WHOLE line's network, whose steps at a tile distance >= LINE_TILES_PADDED pair
// this core's range with a partner's: an exchange (the reader lands the partner's range in cb_split_land_*).
constexpr bool SPLIT = get_compile_time_arg_val(38) != 0;
constexpr uint32_t cb_split_land_keys = get_compile_time_arg_val(39);
constexpr uint32_t cb_split_land_pos = get_compile_time_arg_val(40);
constexpr uint32_t cb_split_sync = get_compile_time_arg_val(41);  // 1 token per exchange: work area final
// long_merge_split topk: tiles of the candidate run each core keeps (a power of 2 >= the output tiles, <= the range;
// 0: the full merge-split sort, its first k ranks emitted)
constexpr uint32_t SPLIT_TOPK_TILES = get_compile_time_arg_val(42);
// x's dtype (Refinement 7, aten_sort_common.h KIND_*): the keys are the same canonical words for all three, only
// canonicalize's input word and restore's output word change.
constexpr uint32_t VALUE_KIND = get_compile_time_arg_val(43);
// IO16 (bfloat16 on the whole-tile paths): cb_x_tiles and cb_values_out are UInt16 CBs (2048-B pages). x unpacks raw
// into the low half of the 32-bit DEST word (through srcA: an unpack-to-DEST is 32-bit only) and canonicalize widens
// it; restore stores the value's high half in the layout the UInt16 pack reads (HI16). Every other CB is Int32, so srcA
// is reconfigured around the x copies and the packer around the value packs; outside those the config is Int32.
constexpr bool IO16 = get_compile_time_arg_val(44) != 0;
constexpr bool INT_KEYS = VALUE_KIND == aten_sort::KIND_INT32;
static_assert(VALUE_KIND <= aten_sort::KIND_INT32 && (!IO16 || VALUE_KIND == aten_sort::KIND_BFLOAT16), "x dtype");
// what an x word in DEST holds (aten_sort_sfpu.h X_*): the long paths' dense tiles are float32 words for bfloat16 too
// (their readers widen x's rows)
constexpr uint32_t X_KIND =
    INT_KEYS ? aten_sort_sfpu::X_INT32 : (IO16 ? aten_sort_sfpu::X_RAW16 : aten_sort_sfpu::X_FLOAT);
// an Int32 CB present in every program: the srcA / pack reconfig anchor of the IO16 build
constexpr uint32_t cb_word = cb_indices_out;
static_assert(!SPLIT || (!DIM_LAST && !IS_LONG && !TOPK_SELECT && BLOCK_TILE_ROWS == 1), "long_merge_split");
// topk_select's unstable network orders raw words: int32 keys take the stable tournament (host sort_geometry)
static_assert(!TOPK_SELECT || !INT_KEYS, "topk_select: float32 / bfloat16 only");
static_assert(!IO16 || !IS_LONG, "the long paths' dense tiles and output blocks are 32-bit");

// ---- derived quantities ----
constexpr uint32_t SLABS_PER_LINE = LINE_TILES_PADDED / SLAB_TILES;
// tiles holding no position >= n (across: one position per tile, so every line tile is full)
constexpr uint32_t FULL_LINE_TILES = DIM_ACROSS ? LINE_N : LINE_N / aten_sort::TILE_DIM;
constexpr bool LINE_HAS_PARTIAL_TILE = FULL_LINE_TILES != TENSOR_LINE_TILES;
// output tiles per line (across: one per output rank)
constexpr uint32_t OUT_LINE_TILES = DIM_ACROSS ? OUT_N : (OUT_N + aten_sort::TILE_DIM - 1) / aten_sort::TILE_DIM;
constexpr uint32_t OUT_SLABS_PER_LINE = (OUT_LINE_TILES + SLAB_TILES - 1) / SLAB_TILES;  // slabs holding output tiles
// topk: columns [OUT_N % 32, 32) of the last output tile hold real (unselected) elements -> zeroed after restore.
// sort: the only such columns are positions >= n, which restore's sentinel path already zeroes. Last dim only: down
// a column the ranks >= k are rows (the writer zeroes them), across tiles every output tile is a whole rank.
constexpr uint32_t ZERO_COL0 = (IS_TOPK && DIM_LAST) ? OUT_N % aten_sort::TILE_DIM : 0;
// second_last / outer: lanes (columns) >= LAST_TILE_COLS of a matrix's last tile column are garbage lines (x's tile
// padding, sorted like lines), zeroed after restore.
constexpr bool ZERO_GARBAGE_LANES = !DIM_LAST && LAST_TILE_COLS < aten_sort::TILE_DIM;
constexpr uint32_t GARBAGE_COL0 = ZERO_GARBAGE_LANES ? LAST_TILE_COLS : 0;
constexpr uint32_t ZERO_COL_SLOT = (OUT_LINE_TILES - 1) % SLAB_TILES;  // slab slot of the last output tile
constexpr uint32_t BLOCK_TILES = BLOCK_TILE_ROWS * LINE_TILES_PADDED;  // work-area quantum (= its capacity)
constexpr uint32_t SLAB_LOG2 = 6;                                      // 64 positions per slab column
constexpr uint32_t TILE_LOG2 = 5;                                      // 32 positions per tile column
constexpr TopkTieOrder TIE_ORDER = topk_tie_order_from_global_direction(DESCENDING);
#ifdef TRISC_MATH
// aten_sort_net.h (Perf 1): the comparator-stable network on canonical pairs in the global order, and the long topk's
// unstable network on raw keys (always descending: an ascending topk flipped the signs in its raw canonicalize).
using SortNet = aten_sort_net::Net</*STABLE=*/true, DESCENDING, TIE_ORDER == TopkTieOrder::Descending>;
using RawNet = aten_sort_net::Net</*STABLE=*/false, /*NET_DESC=*/true, false>;
#endif
// one SFPU pass of aten_sort_net.h on the slab in DEST (the math thread's params wrapper sets the slab's DEST base)
#define NET_PASS(fn, ...) \
    MATH((_llk_math_eltwise_unary_sfpu_params_(fn, DST_KEY0, VectorMode::RC_custom, ##__VA_ARGS__)))
// topk_tournament: a slab is one 64-run per column (the topk merge cap, topk.h: k <= 64), so k <= 64 selects by
// tournament over slab runs; a longer k takes the full sort (topk_via_sort).
constexpr uint32_t TOPK_RUN = SLAB_TILES * aten_sort::TILE_DIM;
// (a column network: across tiles a topk is the full sort's first k tiles; long_merge_split: the sort's first k ranks)
constexpr bool TOPK_TOURNAMENT =
    IS_TOPK && OUT_N <= TOPK_RUN && LINE_TILES_PADDED > SLAB_TILES && !DIM_ACROSS && !SPLIT;
// across_tiles carries NaN payloads in the position word above a 24-bit low field (aten_sort_common.h), which leaves
// 6 bits for the position: short lines only. long_merge_split's across lines use the 2 p + negzero position word of
// the other walks (a NaN restores to CANON_NAN, the writer refetches it).
constexpr bool ACROSS_NAN_PAYLOAD = DIM_ACROSS && !SPLIT;
constexpr bool EMIT_REVERSED = SPLIT && DIM_ACROSS && !DESCENDING;  // the writer's NaN walk order (emit_block)

// long_merge_split: this core's first line tile (0 on every other regime, a compile-time 0 there).
uint32_t split_tile_base = 0;
ALWI uint32_t tile_base() {
    if constexpr (SPLIT) {
        return split_tile_base;
    } else {
        return 0;
    }
}
ALWI uint32_t slab_base() { return tile_base() / SLAB_TILES; }
static_assert(!IS_TOPK || (OUT_N >= 1 && OUT_N <= LINE_N), "topk: 1 <= k <= n");
static_assert(!TOPK_TOURNAMENT || OUT_SLABS_PER_LINE == 1, "the tournament's winner is one slab");

// DEST slots of one slab (ckernel_sfpu_topk.h: position tiles at +2 tiles).
constexpr uint32_t DST_KEY0 = 0;
constexpr uint32_t DST_KEY1 = 1;
constexpr uint32_t DST_POS0 = 2;
constexpr uint32_t DST_POS1 = 3;
constexpr uint32_t DST_SLAB_TILES = 4;
// cross_merge leaves the max (total order) in slot 0: the tournament keeps it for a descending order (the k largest),
// the min in slot 1 for an ascending one (the k smallest).
constexpr uint32_t DST_WIN_KEY = DESCENDING ? DST_KEY0 : DST_KEY1;
constexpr uint32_t DST_WIN_POS = DST_WIN_KEY + SLAB_TILES;
// across: an emitted slab's lower output tile (rank 2 s) is the min of the pair for an ascending order (slot 1)
constexpr uint32_t DST_OUT_FIRST = (DIM_ACROSS && !DESCENDING) ? DST_KEY1 : DST_KEY0;
constexpr uint32_t DST_OUT_SECOND = DST_KEY0 + DST_KEY1 - DST_OUT_FIRST;
// Mechanism cap: the topk network's slab is 2 key tiles with their positions 2 tiles above (ckernel_sfpu_topk.h,
// dst_indices_offset); the host's SLAB_TILES must be that slab.
static_assert(SLAB_TILES == DST_POS0 && 2 * SLAB_TILES == DST_SLAB_TILES, "SLAB_TILES must be the topk network slab");

// topk.h network parameters.
constexpr int LOCAL_SORT_END_PHASE = 5;      // phases 0..5: a full 64-element sort of every slab column
constexpr int IN_SLAB_MERGE_PHASE = 5;       // phase 5 alone ...
constexpr int IN_SLAB_MERGE_START_STEP = 6;  // ... steps 6..1 (distances 32..1): merge a bitonic 64-run
constexpr int IN_SLAB_MERGE_END_STEP = 4;

constexpr int idir_of(bool ascending) { return ascending ? 1 : 0; }  // topk.h: 0 == decreasing, 1 == increasing
constexpr int GLOBAL_IDIR = idir_of(!DESCENDING);

// A run of the bitonic network is ascending in the global order when its selecting bit is 0; every direction
// flips for a descending global order.
ALWI bool run_ascending(uint32_t selecting_bit) { return (selecting_bit == 0) != DESCENDING; }

// ---- slab building blocks (all inside one tile_regs window) ----
// Kernel-text budget (long_line_sort only): the long build runs three block sorts per round and its binaries share the
// 70 KB kernel-config ring, so its slab copies, packs and network calls go through ONE out-of-line instance each
// (inline unpack-to-DEST copies per site were the largest share of the unpack thread). The short regimes keep the
// inline forms (measured: out-of-line cost the 64-tile lines ~1.5% device time).
ALWI void copy_slab_inline(uint32_t cb_keys, uint32_t cb_pos, uint32_t tile0, uint32_t tile1) {
    copy_tile(cb_keys, tile0, DST_KEY0);
    copy_tile(cb_keys, tile1, DST_KEY1);
    copy_tile(cb_pos, tile0, DST_POS0);
    copy_tile(cb_pos, tile1, DST_POS1);
}
__attribute__((noinline)) void copy_slab_outline(uint32_t cb_keys, uint32_t cb_pos, uint32_t tile0, uint32_t tile1) {
    copy_slab_inline(cb_keys, cb_pos, tile0, tile1);
}
// Key tiles tile0, tile1 of cb_keys and their position tiles of cb_pos into DEST slots 0..3 (copy_init already done).
ALWI void copy_slab(uint32_t cb_keys, uint32_t cb_pos, uint32_t tile0, uint32_t tile1) {
    if constexpr (IS_LONG) {
        copy_slab_outline(cb_keys, cb_pos, tile0, tile1);
    } else {
        copy_slab_inline(cb_keys, cb_pos, tile0, tile1);
    }
}

ALWI void load_slab(uint32_t cb_keys, uint32_t cb_pos, uint32_t tile0, uint32_t tile1) {
    copy_init(cb_keys);
    copy_slab(cb_keys, cb_pos, tile0, tile1);
}

// IO16: srcA to the UInt16 x CB for its copies and back to Int32 after them.
ALWI void x_srca_begin() {
    if constexpr (IO16) {
        reconfig_data_format_srca(cb_word, cb_x_tiles);
    }
}
ALWI void x_srca_end() {
    if constexpr (IO16) {
        reconfig_data_format_srca(cb_x_tiles, cb_word);
    }
}

// Fresh slab of x: 2 x tiles from cb_x_tiles, the position base tile into both position slots (last dim; the other
// dims' canonicalize writes the position slots itself).
ALWI void load_x_slab() {
    x_srca_begin();
    copy_init(cb_x_tiles);
    copy_tile(cb_x_tiles, 0, DST_KEY0);
    copy_tile(cb_x_tiles, 1, DST_KEY1);
    x_srca_end();
    if constexpr (DIM_LAST) {
        if constexpr (IO16) {
            copy_init(cb_pos_base);  // the Int32 unpack-to-DEST copy (copy_init(cb_x_tiles) set up the srcA path)
        }
        copy_tile(cb_pos_base, 0, DST_POS0);
        copy_tile(cb_pos_base, 0, DST_POS1);
    }
}

// Canonicalize the key tile in DEST slot dst, line tile t: a real tile (every position < n), the partial last tile
// of a line ending mid-tile (per-element sentinel test), or a tile past the line (sentinel fill).
ALWI void canonicalize_tile(uint32_t dst, uint32_t t) {
    const uint32_t tile_pos2 = 2 * aten_sort::TILE_DIM * t;
    if constexpr (DIM_ACROSS) {
        if (t < TENSOR_LINE_TILES) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::canonicalize_across_tile_face<DESCENDING, ACROSS_NAN_PAYLOAD, X_KIND>,
                dst,
                VectorMode::RC,
                ACROSS_NAN_PAYLOAD ? t << aten_sort::ACROSS_POS_SHIFT : 2 * t)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::sentinel_tile_face<DESCENDING>, dst, VectorMode::RC)));
        }
        return;
    }
    if constexpr (DIM_DOWN) {
        if (t < FULL_LINE_TILES) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::canonicalize_rows_tile<LINE_N, DESCENDING, false, X_KIND>,
                dst,
                VectorMode::RC_custom,
                tile_pos2)));
        } else if (t < TENSOR_LINE_TILES) {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::canonicalize_rows_tile<LINE_N, DESCENDING, true, X_KIND>,
                dst,
                VectorMode::RC_custom,
                tile_pos2)));
        } else {
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::sentinel_tile_face<DESCENDING>, dst, VectorMode::RC)));
        }
        return;
    }
    if (t < FULL_LINE_TILES) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_sort_sfpu::canonicalize_tile_face<LINE_N, DESCENDING, false, X_KIND>,
            dst,
            VectorMode::RC,
            tile_pos2)));
    } else if (t < TENSOR_LINE_TILES) {
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_sort_sfpu::canonicalize_tile_face<LINE_N, DESCENDING, true, X_KIND>, dst, VectorMode::RC, tile_pos2)));
    } else {
        MATH((
            _llk_math_eltwise_unary_sfpu_params_(aten_sort_sfpu::sentinel_tile_face<DESCENDING>, dst, VectorMode::RC)));
    }
}

// first_tile: the line tile index t of slot 0 (positions 32 t + c); slot 1 holds line tile t + 1.
ALWI void canonicalize_slab(uint32_t first_tile) {
    MATH((SFPU_UNARY_INIT(unused)));
    canonicalize_tile(DST_KEY0, first_tile);
    canonicalize_tile(DST_KEY1, first_tile + 1);
}

ALWI void restore_slab() {
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_sort_sfpu::restore_slab_face<DESCENDING, LINE_HAS_PARTIAL_TILE, ACROSS_NAN_PAYLOAD, INT_KEYS, IO16>,
        DST_KEY0,
        VectorMode::RC)));
}

// transpose_dest pairs an unpack-thread srcB dummy-valid with every math-thread transpose: keep it inline (an
// out-of-line copy measured wrong results on the resident network, Refinement 2 bring-up).
ALWI void transpose_slab() {
    transpose_dest_init</*is_32bit=*/true, /*transpose_of_faces=*/true>();
    for (uint32_t i = 0; i < DST_SLAB_TILES; ++i) {
        transpose_dest</*is_32bit=*/true, /*transpose_of_faces=*/true>(i);
    }
}

// transpose_in / transpose_out of the short regimes: only the last dim's lines lie along tile rows. second_last drops
// the transposes but keeps their transpose_dest_init, which re-records the FPU half of the math replay buffer (slots
// 16..31, where the topk network records its per-step load / store sequences). Measured without it (Refinement 5): an
// emitted slab's final in-slab merge that follows the previous slab's restore loses its steps 4..1 and stores garbage
// into rows 0..3 (every emitted slab but the first); re-recording slots 16..31 at that point (with anything) fixes it,
// an SFPU drain or the CLR_DVALID reset alone does not. outer runs no topk LLK network (cross_merge only): no-op.
ALWI void line_transpose_slab() {
    if constexpr (DIM_LAST) {
        transpose_slab();
    } else if constexpr (DIM_DOWN) {
        transpose_dest_init</*is_32bit=*/true, /*transpose_of_faces=*/true>();
    }
}

// The comparator-stable topk network on the slab in DEST (topk.h: phases i_start_phase..i_end_phase; one phase with
// steps i_start_step..i_end_step when they are equal); out of line on the long build (kernel-text budget, above).
ALWI void network_inline(int idir, int i_end_phase, int i_start_phase, int i_end_step, int i_start_step) {
    topk_local_sort</*stable_sort=*/true, DST_ACCUM_MODE, /*fused=*/false, /*rank_stamped=*/false, TIE_ORDER>(
        DST_KEY0, idir, i_end_phase, i_start_phase, i_end_step, i_start_step);
}
__attribute__((noinline)) void network_outline(
    int idir, int i_end_phase, int i_start_phase, int i_end_step, int i_start_step) {
    network_inline(idir, i_end_phase, i_start_phase, i_end_step, i_start_step);
}
ALWI void network_call(int idir, int i_end_phase, int i_start_phase, int i_end_step, int i_start_step) {
    if constexpr (IS_LONG) {
        network_outline(idir, i_end_phase, i_start_phase, i_end_step, i_start_step);
    } else {
        network_inline(idir, i_end_phase, i_start_phase, i_end_step, i_start_step);
    }
}

// The 64-sort of every column of the slab in DEST, run direction idir, and the in-slab merge (steps 6..1: every
// column's bitonic 64-run sorted in direction idir): aten_sort_net.h's compile-time-addressed passes with the SFPLE tie
// test (Perf 1; was topk_local_sort phases 0..5 / phase 5 steps 6..1 — the same comparator-stable total order, so the
// same output bit for bit). Index tracking must be on (topk_tile_init since the last other SFPU init).
ALWI void local_sort_slab(int idir) { NET_PASS(SortNet::column_sort, idir != GLOBAL_IDIR); }

ALWI void in_slab_merge(int idir) { NET_PASS(SortNet::merge_in_column, aten_sort_net::DIR_NONE, idir != GLOBAL_IDIR); }

// Cross-slab compare-exchange of the slab in DEST: the max (total order) to slot 0. Op-local immediate-addressed
// form of topk_merge(m_iter = 0, k = 32) with the same LLK comparator (aten_sort_sfpu.h, cross_merge_face).
ALWI void cross_merge() {
    MATH((_llk_math_eltwise_unary_sfpu_params_(aten_sort_sfpu::cross_merge_face<TIE_ORDER>, DST_KEY0, VectorMode::RC)));
}

// topk: zero columns >= k of the last output tile (slot ZERO_COL_SLOT of the restored slab in DEST), when this slab
// holds it. Compiled out for sort and for k a multiple of 32.
ALWI void zero_unselected_columns(uint32_t out_slab) {
    if constexpr (ZERO_COL0 != 0) {
        if (out_slab + 1 == OUT_SLABS_PER_LINE) {
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::zero_columns_tile<ZERO_COL0>, DST_KEY0 + ZERO_COL_SLOT, VectorMode::RC_custom)));
        }
    }
}

// second_last / outer: unit g lies in a matrix's last tile column iff g % MATRIX_TILE_COLS is its last (tile columns
// are the fastest unit index on both walks; host sort_geometry).
ALWI bool has_garbage_lanes(uint32_t unit) {
    return ZERO_GARBAGE_LANES && unit % MATRIX_TILE_COLS == MATRIX_TILE_COLS - 1;
}

// Zero the garbage lanes of the restored slab in DEST (both value tiles and their index tiles) on such a unit.
ALWI void zero_garbage_lanes(uint32_t unit) {
    if constexpr (ZERO_GARBAGE_LANES) {
        if (has_garbage_lanes(unit)) {
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::zero_columns_tile<GARBAGE_COL0>, DST_KEY0, VectorMode::RC_custom)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::zero_columns_tile<GARBAGE_COL0>, DST_KEY1, VectorMode::RC_custom)));
        }
    }
}

// The slab's first network stage after canonicalize, for a run of direction idir: the 64-element local sort of every
// column (last / second_last), or (outer) the tile pair's compare-exchange — the max to slot 0, the run's direction
// applied by pack_slab_run. Then a merge stage of a bitonic slab: the in-slab merge (steps 6..1) or the same pair
// compare-exchange. Both need topk_tile_init() since the last non-topk SFPU init.
ALWI void first_slab_stage(int idir) {
    if constexpr (DIM_ACROSS) {
        cross_merge();
    } else {
        local_sort_slab(idir);
    }
}

ALWI void merge_slab_stage(int idir) {
    if constexpr (DIM_ACROSS) {
        cross_merge();
    } else {
        in_slab_merge(idir);
    }
}

// IO16: the packer to the UInt16 values CB for the value packs and back to Int32 after them.
ALWI void values_pack_begin() {
    if constexpr (IO16) {
        pack_reconfig_data_format(cb_word, cb_values_out);
    }
}
ALWI void values_pack_end() {
    if constexpr (IO16) {
        pack_reconfig_data_format(cb_values_out, cb_word);
    }
}

// Push output slab out_slab (SLAB_TILES pages on each output CB, the writer's quantum); only its output tiles
// (t < OUT_LINE_TILES) are packed — the writer never reads the other page.
ALWI void pack_output_slab(uint32_t out_slab) {
    cb_reserve_back(cb_values_out, SLAB_TILES);
    cb_reserve_back(cb_indices_out, SLAB_TILES);
    const bool second = SLAB_TILES * out_slab + 1 < OUT_LINE_TILES;
    tile_regs_wait();
    values_pack_begin();
    pack_tile</*out_of_order_output=*/true>(DST_OUT_FIRST, cb_values_out, 0);
    if (second) {
        pack_tile</*out_of_order_output=*/true>(DST_OUT_SECOND, cb_values_out, 1);
    }
    values_pack_end();
    pack_tile</*out_of_order_output=*/true>(DST_OUT_FIRST + SLAB_TILES, cb_indices_out, 0);
    if (second) {
        pack_tile</*out_of_order_output=*/true>(DST_OUT_SECOND + SLAB_TILES, cb_indices_out, 1);
    }
    tile_regs_release();
    cb_push_back(cb_values_out, SLAB_TILES);
    cb_push_back(cb_indices_out, SLAB_TILES);
}

// Pack slot0/slot1 keys and positions to (out_tile0, out_tile1) of the reserved region of the two CBs.
ALWI void pack_slab_inline(uint32_t cb_keys, uint32_t cb_pos, uint32_t out_tile0, uint32_t out_tile1) {
    pack_tile</*out_of_order_output=*/true>(DST_KEY0, cb_keys, out_tile0);
    pack_tile</*out_of_order_output=*/true>(DST_KEY1, cb_keys, out_tile1);
    pack_tile</*out_of_order_output=*/true>(DST_POS0, cb_pos, out_tile0);
    pack_tile</*out_of_order_output=*/true>(DST_POS1, cb_pos, out_tile1);
}
__attribute__((noinline)) void pack_slab_outline(
    uint32_t cb_keys, uint32_t cb_pos, uint32_t out_tile0, uint32_t out_tile1) {
    pack_slab_inline(cb_keys, cb_pos, out_tile0, out_tile1);
}
ALWI void pack_slab(uint32_t cb_keys, uint32_t cb_pos, uint32_t out_tile0, uint32_t out_tile1) {
    if constexpr (IS_LONG) {
        pack_slab_outline(cb_keys, cb_pos, out_tile0, out_tile1);
    } else {
        pack_slab_inline(cb_keys, cb_pos, out_tile0, out_tile1);
    }
}

// Pack a slab whose stage ran in direction `ascending` to tiles (tile0, tile0 + 1) of the two CBs: in place, except
// across tiles, where an ascending run puts the max (slot 0) in the upper tile.
ALWI void pack_slab_run(uint32_t cb_keys, uint32_t cb_pos, uint32_t tile0, bool ascending) {
    if (DIM_ACROSS && ascending) {
        pack_slab(cb_keys, cb_pos, tile0 + 1, tile0);
    } else {
        pack_slab(cb_keys, cb_pos, tile0, tile0 + 1);
    }
}

// ---- slab_sort: one tile row = one slab = one DEST residency ----
void slab_sort(uint32_t core_tile_rows, uint32_t first_unit) {
    MaybeDeviceZoneScope("C-slab");  // every tile row of this core, one residency each
    for (uint32_t g = 0; g < core_tile_rows; ++g) {
        cb_wait_front(cb_x_tiles, SLAB_TILES);
        tile_regs_acquire();
        load_x_slab();
        canonicalize_slab(0);
        line_transpose_slab();
        topk_tile_init();
        first_slab_stage(GLOBAL_IDIR);
        line_transpose_slab();
        restore_slab();
        zero_unselected_columns(0);
        zero_garbage_lanes(first_unit + g);
        tile_regs_commit();
        cb_pop_front(cb_x_tiles, SLAB_TILES);
        pack_output_slab(0);
    }
}

// ---- resident_sort ----
struct WorkArea {
    uint32_t keys;
    uint32_t pos;
};

// Geometry of a resident block on the work area: line_tiles (power of 2 >= 4) tiles per line (one column-line per
// lane), log2_line = log2(32 * line_tiles), quantum = the work area's push / pop count (its capacity). The short
// regimes pass their compile-time constants; long_line_sort passes the runtime block size of its block sorts.
// dir_base: the line tile index of the block's tile 0 in the run-direction formulas (long_merge_split: this core's
// first line tile; a uniform-direction merge: UNIFORM_* below); 0 everywhere else.
struct Geometry {
    uint32_t line_tiles;
    uint32_t log2_line;
    uint32_t quantum;
    uint32_t dir_base;
};

// keys_block: canonicalize + transpose + local sort every slab of the block into work area (a).
void keys_block(uint32_t block_rows) {
    cb_reserve_back(cb_work_keys_a, BLOCK_TILES);
    cb_reserve_back(cb_work_pos_a, BLOCK_TILES);
    for (uint32_t b = 0; b < block_rows; ++b) {
        for (uint32_t s = 0; s < SLABS_PER_LINE; ++s) {
            cb_wait_front(cb_x_tiles, SLAB_TILES);
            tile_regs_acquire();
            load_x_slab();
            canonicalize_slab(tile_base() + SLAB_TILES * s);
            line_transpose_slab();
            topk_tile_init();
            // Phase 6 input: slab s ascending iff bit 0 of s is 0 (a bitonic 128-run per slab pair; across tiles a
            // bitonic 4-run of tiles). long_merge_split: s counts the whole line's slabs (this core's from slab_base).
            const bool ascending = run_ascending((slab_base() + s) & 1);
            first_slab_stage(idir_of(ascending));
            tile_regs_commit();
            cb_pop_front(cb_x_tiles, SLAB_TILES);

            const uint32_t base = b * LINE_TILES_PADDED + SLAB_TILES * s;
            tile_regs_wait();
            pack_slab_run(cb_work_keys_a, cb_work_pos_a, base, ascending);
            tile_regs_release();
        }
    }
    cb_push_back(cb_work_keys_a, BLOCK_TILES);
    cb_push_back(cb_work_pos_a, BLOCK_TILES);
}

ALWI void pass_begin(const WorkArea& src, const WorkArea& dst, uint32_t quantum) {
    cb_wait_front(src.keys, quantum);
    cb_wait_front(src.pos, quantum);
    cb_reserve_back(dst.keys, quantum);
    cb_reserve_back(dst.pos, quantum);
}

ALWI void pass_end(WorkArea& src, WorkArea& dst, uint32_t quantum) {
    cb_push_back(dst.keys, quantum);
    cb_push_back(dst.pos, quantum);
    cb_pop_front(src.keys, quantum);
    cb_pop_front(src.pos, quantum);
    const WorkArea tmp = src;
    src = dst;
    dst = tmp;
}

// One cross-slab pass of phase P at tile distance D: pairs (t, t + D) with bit log2(D) of t clear; the run holding t
// is ascending iff bit (P - 4) of t is 0, realized by packing slot 0 (the max) to the upper or lower tile. P =
// log2_line (one past the line's last phase) makes every run ascending in the global order: the uniform-direction
// merge.
void cross_slab_pass(
    const Geometry& geo, uint32_t block_rows, uint32_t phase, uint32_t dist, WorkArea& src, WorkArea& dst) {
    pass_begin(src, dst, geo.quantum);
    copy_init(src.keys);
    topk_tile_init();
    const uint32_t run_bit = phase - (TILE_LOG2 - 1);  // bit (P+1) of q = 32t + r  ->  bit (P-4) of t
    for (uint32_t b = 0; b < block_rows; ++b) {
        const uint32_t row_base = b * geo.line_tiles;
        for (uint32_t t = 0; t < geo.line_tiles; ++t) {
            if (t & dist) {
                continue;
            }
            const uint32_t lo_tile = row_base + t;
            const uint32_t hi_tile = lo_tile + dist;
            tile_regs_acquire();
            copy_slab(src.keys, src.pos, lo_tile, hi_tile);
            cross_merge();
            tile_regs_commit();
            const bool ascending = run_ascending(((geo.dir_base + t) >> run_bit) & 1);
            tile_regs_wait();
            pack_slab(dst.keys, dst.pos, ascending ? hi_tile : lo_tile, ascending ? lo_tile : hi_tile);
            tile_regs_release();
        }
    }
    pass_end(src, dst, geo.quantum);
}

// One in-slab merge pass of phase P: slab s merges its bitonic 64-runs, ascending iff bit (P - 5) of s is 0.
void in_slab_pass(const Geometry& geo, uint32_t block_rows, uint32_t phase, WorkArea& src, WorkArea& dst) {
    pass_begin(src, dst, geo.quantum);
    copy_init(src.keys);
    topk_tile_init();
    const uint32_t run_bit = phase - TILE_LOG2;  // bit (P+1) of q  ->  bit (P-5) of s
    const uint32_t slabs_per_line = geo.line_tiles / SLAB_TILES;
    for (uint32_t b = 0; b < block_rows; ++b) {
        for (uint32_t s = 0; s < slabs_per_line; ++s) {
            const uint32_t tile0 = b * geo.line_tiles + SLAB_TILES * s;
            const bool ascending = run_ascending(((geo.dir_base / SLAB_TILES + s) >> run_bit) & 1);
            tile_regs_acquire();
            copy_slab(src.keys, src.pos, tile0, tile0 + 1);
            merge_slab_stage(idir_of(ascending));
            tile_regs_commit();
            tile_regs_wait();
            pack_slab_run(dst.keys, dst.pos, tile0, ascending);
            tile_regs_release();
        }
    }
    pass_end(src, dst, geo.quantum);
}

// ---- long_merge_split (Refinement 5b): cross-core steps ----
// Compare-exchange of this core's tiles [0, tiles) with the partner's tiles the reader landed in cb_split_land_*
// (pages [0, tiles) of a push of the whole range), keeping DEST slot `keep` (cross_merge: the max in slot 0).
void landed_exchange(const Geometry& geo, uint32_t tiles, uint32_t keep, WorkArea& src, WorkArea& dst) {
    const uint32_t range_tiles = geo.quantum;
    cb_wait_front(cb_split_land_keys, range_tiles);
    cb_wait_front(cb_split_land_pos, range_tiles);
    pass_begin(src, dst, geo.quantum);
    copy_init(src.keys);
    topk_tile_init();
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        copy_tile(src.keys, t, DST_KEY0);
        copy_tile(cb_split_land_keys, t, DST_KEY1);
        copy_tile(src.pos, t, DST_POS0);
        copy_tile(cb_split_land_pos, t, DST_POS1);
        cross_merge();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile</*out_of_order_output=*/true>(keep, dst.keys, t);
        pack_tile</*out_of_order_output=*/true>(keep + SLAB_TILES, dst.pos, t);
        tile_regs_release();
    }
    pass_end(src, dst, geo.quantum);
    cb_pop_front(cb_split_land_keys, range_tiles);
    cb_pop_front(cb_split_land_pos, range_tiles);
}

// This core's work area is final for a cross-core step: one token to the reader (the packer publishes it only after
// every earlier pack has landed), which then lets the partner pull it.
ALWI void publish_work_area() {
    cb_reserve_back(cb_split_sync, 1);
    cb_push_back(cb_split_sync, 1);
}

// One cross-core step of the whole line's network (phase P, tile distance D >= this core's range): tile t of this
// core's range pairs with tile t of the partner's range (line tiles tile_base ^ D ..), landed by the reader once both
// cores' work areas are final for the step and both have pulled the other's (semaphore handshake,
// aten_sort_reader.cpp). Both cores compute the same compare-exchange (one total order, unique positions) and each
// keeps its side: the lower range (bit log2 D of tile_base clear) the min of an ascending run, the max of a
// descending one; the run's direction is bit (P - 4) of tile_base.
void exchange_pass(const Geometry& geo, uint32_t phase, uint32_t dist, WorkArea& src, WorkArea& dst) {
    publish_work_area();
    const uint32_t run_bit = phase - (TILE_LOG2 - 1);
    const bool ascending = run_ascending((geo.dir_base >> run_bit) & 1);
    const bool lower = (geo.dir_base & dist) == 0;
    landed_exchange(geo, geo.line_tiles, (lower != ascending) ? DST_KEY0 : DST_KEY1, src, dst);
}

// network_block: phases 6 .. L-1; the last phase's in-slab merge is left to emit_block. Returns the work area that
// holds the result in `src`. long_merge_split: geo.line_tiles is this core's range, geo.log2_line the whole line's
// network; its steps at a tile distance of a range or more are exchanges with a partner core.
void network_block(const Geometry& geo, uint32_t block_rows, WorkArea& src, WorkArea& dst) {
    for (uint32_t phase = SLAB_LOG2; phase < geo.log2_line; ++phase) {
        for (uint32_t dist = 1u << (phase - TILE_LOG2); dist >= SLAB_TILES; dist >>= 1) {
            if constexpr (SPLIT) {
                if (dist >= geo.line_tiles) {
                    exchange_pass(geo, phase, dist, src, dst);
                    continue;
                }
            }
            cross_slab_pass(geo, block_rows, phase, dist, src, dst);
        }
        if (phase + 1 < geo.log2_line) {
            in_slab_pass(geo, block_rows, phase, src, dst);
        }
    }
}

// emit_block: final in-slab merge (global direction), transpose_out, restore; slabs holding output tiles only (the
// first OUT_SLABS_PER_LINE: every real slab for sort, the first k ranks for topk).
void emit_block(uint32_t block_rows, uint32_t block_first_unit, const WorkArea& src) {
    cb_wait_front(src.keys, BLOCK_TILES);
    cb_wait_front(src.pos, BLOCK_TILES);
    // long_merge_split: this core's slabs [slab_base, + SLABS_PER_LINE) of the line that hold output tiles
    const uint32_t out_slabs =
        SPLIT ? (OUT_SLABS_PER_LINE > slab_base() ? OUT_SLABS_PER_LINE - slab_base() : 0) : OUT_SLABS_PER_LINE;
    const uint32_t emit_slabs = out_slabs < SLABS_PER_LINE ? out_slabs : SLABS_PER_LINE;
    for (uint32_t b = 0; b < block_rows; ++b) {
        for (uint32_t i = 0; i < emit_slabs; ++i) {
            // long_merge_split across an ascending range: last slab first, so the writer meets the range's NaN edge
            // (its highest ranks) first (aten_sort_writer.cpp, AcrossNanWalk)
            const uint32_t s = EMIT_REVERSED ? emit_slabs - 1 - i : i;
            const uint32_t tile0 = b * LINE_TILES_PADDED + SLAB_TILES * s;
            tile_regs_acquire();
            load_slab(src.keys, src.pos, tile0, tile0 + 1);
            topk_tile_init();
            merge_slab_stage(GLOBAL_IDIR);
            line_transpose_slab();
            restore_slab();
            zero_unselected_columns(slab_base() + s);
            zero_garbage_lanes(block_first_unit + b);
            tile_regs_commit();
            pack_output_slab(slab_base() + s);
        }
    }
    cb_pop_front(src.keys, BLOCK_TILES);
    cb_pop_front(src.pos, BLOCK_TILES);
}

// ---- topk_tournament ----
// Level with slab distance D (1, 2, 4, ...): slab s (a multiple of 2 D) and slab s + D are 64-runs sorted in opposite
// directions, so their concatenation is bitonic; the tile-for-tile compare-exchange of (2 s + j, 2 (s + D) + j),
// j = 0, 1 (the half-cleaner) leaves the winning 64 (the top 64 of the 128 in the total order) as a bitonic run. Only
// the winner is packed, into slab s; the loser's tiles are never read again.
void tournament_cross_pass(uint32_t block_rows, uint32_t dist_slabs, WorkArea& src, WorkArea& dst) {
    pass_begin(src, dst, BLOCK_TILES);
    copy_init(src.keys);
    topk_tile_init();
    const uint32_t dist_tiles = SLAB_TILES * dist_slabs;
    for (uint32_t b = 0; b < block_rows; ++b) {
        const uint32_t row_base = b * LINE_TILES_PADDED;
        for (uint32_t s = 0; s < SLABS_PER_LINE; s += 2 * dist_slabs) {
            for (uint32_t j = 0; j < SLAB_TILES; ++j) {
                const uint32_t win_tile = row_base + SLAB_TILES * s + j;
                tile_regs_acquire();
                copy_slab(src.keys, src.pos, win_tile, win_tile + dist_tiles);
                cross_merge();
                tile_regs_commit();
                tile_regs_wait();
                pack_tile</*out_of_order_output=*/true>(DST_WIN_KEY, dst.keys, win_tile);
                pack_tile</*out_of_order_output=*/true>(DST_WIN_POS, dst.pos, win_tile);
                tile_regs_release();
            }
        }
    }
    pass_end(src, dst, BLOCK_TILES);
}

// In-slab merge of every winner of the level with slab distance D (slabs s, multiples of 2 D) into a sorted run whose
// direction alternates with its next-level partner s +- 2 D: ascending iff bit log2(2 D) of s is 0.
void tournament_merge_pass(uint32_t block_rows, uint32_t dist_slabs, WorkArea& src, WorkArea& dst) {
    pass_begin(src, dst, BLOCK_TILES);
    copy_init(src.keys);
    topk_tile_init();
    const uint32_t stride = 2 * dist_slabs;
    for (uint32_t b = 0; b < block_rows; ++b) {
        for (uint32_t s = 0; s < SLABS_PER_LINE; s += stride) {
            const uint32_t tile0 = b * LINE_TILES_PADDED + SLAB_TILES * s;
            tile_regs_acquire();
            copy_slab(src.keys, src.pos, tile0, tile0 + 1);
            in_slab_merge(idir_of(run_ascending((s / stride) & 1)));
            tile_regs_commit();
            tile_regs_wait();
            pack_slab(dst.keys, dst.pos, tile0, tile0 + 1);
            tile_regs_release();
        }
    }
    pass_end(src, dst, BLOCK_TILES);
}

// tournament_block: keys_block left slab s sorted ascending iff bit 0 of s is 0 (level 1's opposite pairs); the final
// winner (slab 0) is a bitonic run that emit_block merges in the global direction.
void tournament_block(uint32_t block_rows, WorkArea& src, WorkArea& dst) {
    for (uint32_t dist = 1; dist < SLABS_PER_LINE; dist <<= 1) {
        tournament_cross_pass(block_rows, dist, src, dst);
        if (2 * dist < SLABS_PER_LINE) {
            tournament_merge_pass(block_rows, dist, src, dst);
        }
    }
}

// ---- topk_select (Refinement 3; Perf 2: half tile rows) ----
// One DEST residency (SyncFull: 8 x 32-bit tiles) per work unit = HALF a tile row (Perf 2, moe_face_split: unit u is
// lines 16 (u % 2) .. + 15 of tile row u / 2, i.e. faces 2 (u % 2) .. + 1 of every x tile; second_last: tile column
// u / 2, faces (u % 2) and 2 + (u % 2)). The reader packs two x tiles' halves into each cb_x_tiles page, so a chunk of
// SEL_CHUNK_TILES DEST tiles carries 2 SEL_CHUNK_TILES x tiles (copied raw, transposed on the last dim: line = column);
// the in-register top-8 network (aten_sort_sfpu.h select_chunk_half) runs only the half's two bundles, merging every
// chunk into the running top 8 (acc) in DEST tiles SEL_OUT_TILE (keys) and +1 (positions); select_finish_half zeroes
// every row past k, then both are transposed back and packed (the half's lines in rows 0..15: the writer puts them in
// faces 2 (u % 2) .. + 1 of the output pages). No position tiles, work area or restore: positions are generated in
// registers, keys are x's raw words. The output CBs keep the writer's SLAB_TILES quantum (only page 0 is packed).
// Measured (perf_experiments/moe_face_split, p150b): moe_routing_1024 6727 -> 4821 ns (half the copies, transposes
// and SFPU stages per core, twice the cores); (4096, 2048) k 8 144287 -> 125128; second_last (1024, 128) d0 25455 ->
// 13777. The whole-tile-row path was deleted.
// FS_PERIOD / FS_LAST_VALID (host defines, topk_select programs only): a matrix's tile rows (tile columns on
// second_last) and the valid lines of its last one; a last tile row of <= 16 lines has no half 1 (skipped on every
// RISC; its half 0 writes the whole output page).
#ifndef FS_PERIOD
#define FS_PERIOD 1
#endif
#ifndef FS_LAST_VALID
#define FS_LAST_VALID 32
#endif
constexpr uint32_t SEL_OUT_TILE = 4;    // aten_sort_sfpu.h sel::ACC_TILE: acc keys, positions one tile above
constexpr uint32_t SEL_X_PER_TILE = 2;  // x tiles' halves per DEST tile / cb_x_tiles page
constexpr bool FS_HALF1_EMPTY_LAST = FS_LAST_VALID <= 16;
ALWI bool fs_unit_empty(uint32_t u) {
    return FS_HALF1_EMPTY_LAST && (u & 1) && ((u >> 1) % FS_PERIOD == FS_PERIOD - 1);
}
constexpr uint32_t SEL_CHUNK_N = SEL_CHUNK_TILES * SEL_X_PER_TILE * aten_sort::TILE_DIM;
constexpr uint32_t SEL_CHUNKS = TOPK_SELECT ? LINE_TILES_PADDED / SEL_CHUNK_TILES : 1;
// the last chunk: its real DEST tiles (x tiles / 2 rounded up) and its positions (those past n are sentinels)
constexpr uint32_t SEL_LAST_TILES =
    TOPK_SELECT ? (TENSOR_LINE_TILES - SEL_X_PER_TILE * SEL_CHUNK_TILES * (SEL_CHUNKS - 1) + SEL_X_PER_TILE - 1) /
                      SEL_X_PER_TILE
                : 1;
constexpr uint32_t SEL_LAST_N = TOPK_SELECT ? LINE_N - SEL_CHUNK_N * (SEL_CHUNKS - 1) : 1;
constexpr uint32_t SEL_K = TOPK_SELECT ? OUT_N : 1;  // kept in range when the regime is compiled out
static_assert(
    !TOPK_SELECT || (IS_TOPK && OUT_LINE_TILES == 1 && SEL_CHUNK_TILES >= 1 && SEL_CHUNK_TILES <= SEL_OUT_TILE &&
                     SEL_CHUNKS * SEL_CHUNK_TILES == LINE_TILES_PADDED && SEL_LAST_TILES >= 1 && LINE_N <= 2048),
    "topk_select: k <= 8, chunks of <= 4 tiles below acc in DEST, positions in a 12-bit immediate");
static_assert(!TOPK_SELECT || DIM_LAST || DIM_DOWN, "topk_select: last / second_last");

// One chunk: wait for its SEL_CHUNK_TILES pages (sentinel pages unread), copy + transpose its REAL_TILES DEST tiles,
// merge every stage into acc.
template <uint32_t REAL_TILES, uint32_t CHUNK_N, bool SEED>
ALWI void select_chunk(uint32_t pos_base) {
    {
        MaybeDeviceZoneScope("C-sel-wait");  // unpack: the chunk's x tiles arriving
        cb_wait_front(cb_x_tiles, SEL_CHUNK_TILES);
    }
    MaybeDeviceZoneScope("C-sel-chunk");  // copy + transpose + the top-8 network of the chunk
    x_srca_begin();
    copy_init(cb_x_tiles);
    for (uint32_t t = 0; t < REAL_TILES; ++t) {
        copy_tile(cb_x_tiles, t, t);
    }
    x_srca_end();
    if constexpr (DIM_LAST) {  // second_last: the lines already run down the columns
        transpose_dest_init</*is_32bit=*/true, /*transpose_of_faces=*/true>();
        for (uint32_t t = 0; t < REAL_TILES; ++t) {
            transpose_dest</*is_32bit=*/true, /*transpose_of_faces=*/true>(t);
        }
    }
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_sort_sfpu::select_chunk_half<DESCENDING, CHUNK_N, SEED, IO16>, 0, VectorMode::RC_custom, pos_base)));
    cb_pop_front(cb_x_tiles, SEL_CHUNK_TILES);
}

void topk_select(uint32_t core_units, uint32_t first_unit) {
    for (uint32_t i = 0; i < core_units; ++i) {
        const uint32_t u = first_unit + i;
        if (fs_unit_empty(u)) {
            continue;
        }
        tile_regs_acquire();
        if constexpr (SEL_CHUNKS == 1) {
            select_chunk<SEL_LAST_TILES, SEL_LAST_N, /*SEED=*/true>(0);
        } else {
            select_chunk<SEL_CHUNK_TILES, SEL_CHUNK_N, /*SEED=*/true>(0);
            for (uint32_t c = 1; c + 1 < SEL_CHUNKS; ++c) {
                select_chunk<SEL_CHUNK_TILES, SEL_CHUNK_N, /*SEED=*/false>(SEL_CHUNK_N * c);
            }
            select_chunk<SEL_LAST_TILES, SEL_LAST_N, /*SEED=*/false>(SEL_CHUNK_N * (SEL_CHUNKS - 1));
        }
        MaybeDeviceZoneScope("C-sel-finish");  // finish + transpose out + pack
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_sort_sfpu::select_finish_half<DESCENDING, SEL_K>, 0, VectorMode::RC_custom)));
        if constexpr (DIM_LAST) {
            transpose_dest_init</*is_32bit=*/true, /*transpose_of_faces=*/true>();
            transpose_dest</*is_32bit=*/true, /*transpose_of_faces=*/true>(SEL_OUT_TILE);
            transpose_dest</*is_32bit=*/true, /*transpose_of_faces=*/true>(SEL_OUT_TILE + 1);
        }
        if constexpr (ZERO_GARBAGE_LANES) {
            // second_last: the half's lines are acc columns 0..15; a matrix's last tile column's lanes >= its valid
            // columns are garbage lines (half 0: columns >= LAST_TILE_COLS when < 16; half 1: >= LAST_TILE_COLS - 16)
            if (has_garbage_lanes(u >> 1)) {
                MATH((SFPU_UNARY_INIT(unused)));
                if ((u & 1) == 0) {
                    if constexpr (GARBAGE_COL0 < 16) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            aten_sort_sfpu::zero_columns_tile<GARBAGE_COL0, /*INDEX_TILE_OFF=*/1>,
                            SEL_OUT_TILE,
                            VectorMode::RC_custom)));
                    }
                } else {
                    if constexpr (GARBAGE_COL0 > 16) {
                        MATH((_llk_math_eltwise_unary_sfpu_params_(
                            aten_sort_sfpu::zero_columns_tile<GARBAGE_COL0 - 16, /*INDEX_TILE_OFF=*/1>,
                            SEL_OUT_TILE,
                            VectorMode::RC_custom)));
                    }
                }
            }
        }
        if constexpr (IO16) {
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::values_to_pack16_tile, SEL_OUT_TILE, VectorMode::RC_custom)));
        }
        tile_regs_commit();

        cb_reserve_back(cb_values_out, SLAB_TILES);
        cb_reserve_back(cb_indices_out, SLAB_TILES);
        tile_regs_wait();
        values_pack_begin();
        pack_tile</*out_of_order_output=*/true>(SEL_OUT_TILE, cb_values_out, 0);
        values_pack_end();
        pack_tile</*out_of_order_output=*/true>(SEL_OUT_TILE + 1, cb_indices_out, 0);
        tile_regs_release();
        cb_push_back(cb_values_out, SLAB_TILES);
        cb_push_back(cb_indices_out, SLAB_TILES);
    }
}

// ---- long_merge_split topk: a tournament over the group's ranges (Refinement 5b) ----
// Each core sorts its range (the whole line's local phases + the last local phase's in-slab merge: range r ascending in
// the global order iff r is even). Level j = 1 .. log2(group): the lower core of each surviving pair (rank r, bit j-1
// clear, r a multiple of 2^j) takes the upper's best SPLIT_TOPK_TILES tiles (level 1: the last ones of its range,
// sorted against the global order; later: its whole merged run, sorted against it), so its own best run (global order)
// followed by them is bitonic: the tile-for-tile compare-exchange keeps the winners (the half-cleaner), and a
// uniform-direction merge sorts them for the next level (global iff bit j of r is clear) or, at the last level, for
// emit_block (whose final in-slab merge is the global one). The upper publishes its work area and waits for the
// reader's ack (the lower pulled it) before the next unit may overwrite it; it emits nothing (its slabs are past the
// output). Per level: one landed exchange of SPLIT_TOPK_TILES tiles + a log2(32 SPLIT_TOPK_TILES)-step merge, instead
// of the full sort's (level count + 1) / 2 whole-range exchanges and range merges per level.
// A uniform-direction merge: phase UNIFORM_PHASE puts the run bit at bit 31 of dir_base + t (cross_slab_pass) and bit
// 30 of dir_base / 2 + s (in_slab_pass), so dir_base 0 runs every pair in the global order, UNIFORM_AGAINST_GLOBAL
// against it.
constexpr uint32_t UNIFORM_PHASE = (TILE_LOG2 - 1) + 31;
constexpr uint32_t UNIFORM_AGAINST_GLOBAL = 1u << 31;

void split_tournament(const Geometry& geo, WorkArea& src, WorkArea& dst) {
    constexpr uint32_t RUN_TILES = SPLIT_TOPK_TILES ? SPLIT_TOPK_TILES : SLAB_TILES;
    constexpr uint32_t LOCAL_LOG2 = TILE_LOG2 + 31 - __builtin_clz(LINE_TILES_PADDED);  // log2(32 x the range)
    constexpr uint32_t LEVELS = LOG2_LINE - LOCAL_LOG2;                                 // log2(group)
    // Checked only where the tournament is built: split_tournament is a plain function, so its body is compiled into
    // every variant (topk_select's chunked lines have LINE_TILES_PADDED == 1 < SLAB_TILES).
    static_assert(
        SPLIT_TOPK_TILES == 0 || (RUN_TILES >= SLAB_TILES && RUN_TILES <= LINE_TILES_PADDED),
        "candidate run: 1 slab .. the range");
    // the range sorted (its own local phases; with no level the last in-slab merge is emit_block's)
    const Geometry local{LINE_TILES_PADDED, LOCAL_LOG2, BLOCK_TILES, geo.dir_base};
    network_block(local, 1, src, dst);
    if (LEVELS == 0) {
        return;
    }
    if constexpr (LOCAL_LOG2 > SLAB_LOG2) {
        in_slab_pass(local, 1, LOCAL_LOG2 - 1, src, dst);
    }
    const uint32_t rank = geo.dir_base / LINE_TILES_PADDED;
    constexpr uint32_t RUN_LOG2 = TILE_LOG2 + 31 - __builtin_clz(RUN_TILES);
    for (uint32_t level = 1; level <= LEVELS; ++level) {
        if (rank & (1u << (level - 1))) {
            // the upper of the pair: the lower pulls its candidates; wait for the ack before the work area is reused
            publish_work_area();
            cb_wait_front(cb_split_land_keys, LINE_TILES_PADDED);
            cb_pop_front(cb_split_land_keys, LINE_TILES_PADDED);
            return;
        }
        landed_exchange(geo, RUN_TILES, DST_WIN_KEY, src, dst);
        const bool last = level == LEVELS;
        const bool against = !last && (rank & (1u << level)) != 0;
        const Geometry run{RUN_TILES, RUN_LOG2, BLOCK_TILES, against ? UNIFORM_AGAINST_GLOBAL : 0};
        for (uint32_t dist = RUN_TILES / 2; dist >= SLAB_TILES; dist >>= 1) {
            cross_slab_pass(run, 1, UNIFORM_PHASE, dist, src, dst);
        }
        if (!last) {
            in_slab_pass(run, 1, UNIFORM_PHASE, src, dst);
        }
    }
}

// Units first_unit + i * unit_step, i < core_tile_rows (unit_step 1 but on long_merge_split, whose BLOCK_TILE_ROWS is
// 1).
void resident_sort(uint32_t core_tile_rows, uint32_t first_unit, uint32_t unit_step) {
    for (uint32_t done = 0; done < core_tile_rows; done += BLOCK_TILE_ROWS) {
        const uint32_t block_rows =
            (core_tile_rows - done) < BLOCK_TILE_ROWS ? (core_tile_rows - done) : BLOCK_TILE_ROWS;
        WorkArea src{cb_work_keys_a, cb_work_pos_a};
        WorkArea dst{cb_work_keys_b, cb_work_pos_b};
        {
            MaybeDeviceZoneScope("C-keys");  // canonicalize + transpose + local sort 64 (incl. x arrivals)
            keys_block(block_rows);
        }
        const Geometry geo{LINE_TILES_PADDED, LOG2_LINE, BLOCK_TILES, tile_base()};
        {
            MaybeDeviceZoneScope("C-network");  // the cross-slab / in-slab passes (tournament, split exchanges)
            if constexpr (TOPK_TOURNAMENT) {
                tournament_block(block_rows, src, dst);
            } else if constexpr (SPLIT_TOPK_TILES != 0) {
                split_tournament(geo, src, dst);
            } else {
                network_block(geo, block_rows, src, dst);
            }
        }
        MaybeDeviceZoneScope("C-emit");  // final merge + transpose out + restore + pack (incl. output back-pressure)
        emit_block(block_rows, first_unit + done * unit_step, src);
    }
}

// ---- long_line_sort (Refinement 2) ----
// Every core sorts a block of T tiles (T a power of 2 >= 2) as ONE sequence: rank j = c R + q in column-major order
// (lane / column c, position q = 32 t + r down the column, R = 32 T). The column network sorts each lane (level 0);
// then 5 cross-column merge levels join groups of 2, 4, .., 32 columns. Level k: the cross-column compare-exchanges
// (column distances 2^(k-1) .. 1) run on transposed tiles, where a column is a DEST row and the LLK's single phase
// k-1 does them (phases 0..2 take no direction and leave group 0 decreasing, phase 3 follows idir: called with idir
// 0 so group 0 is decreasing too; level 5 is phase 5 from step 5 in the global direction; test_aten_sort_llk_probe.py
// pins all three facts). Then the in-column merge of every column in its group's direction. The LLK takes one
// direction per call, so lanes whose group runs against the global direction are reversed first (reverse_lanes:
// an involution that reverses the total order in a lane) and the merge runs in the global direction everywhere.
// Code size: one block_sort with runtime input / output flags and runtime levels (the long build has three block
// sorts per round; templating them tripled the kernel text past the config ring).

constexpr int LLK_GROUP0_IDIR = 0;  // single phases 0..3 leave group 0 decreasing (phase 3 when called with idir 0)
constexpr uint32_t CROSS_COLUMN_LEVELS = 5;  // 32 columns = 2^5

// Level whose lanes are reversed while its in-column merge runs in the global direction: level 0 (the column sort)
// reverses odd columns (pairs of opposite runs for level 1); level k = 1..4 reverses the lanes whose group (column
// bit k) the LLK sorted against the global direction; level 5 runs global everywhere (nothing reversed).
template <uint32_t LEVEL>
constexpr uint32_t reversed_when() {
    return LEVEL == 0 ? 1u : static_cast<uint32_t>(GLOBAL_IDIR ^ 1);
}

template <uint32_t LEVEL>
ALWI void reverse_lanes_at() {
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_sort_sfpu::reverse_lanes_slab<LEVEL, reversed_when<LEVEL>()>, DST_KEY0, VectorMode::RC_custom)));
}

__attribute__((noinline)) void reverse_lanes(uint32_t level) {
    switch (level) {
        case 0: reverse_lanes_at<0>(); break;
        case 1: reverse_lanes_at<1>(); break;
        case 2: reverse_lanes_at<2>(); break;
        case 3: reverse_lanes_at<3>(); break;
        case 4: reverse_lanes_at<4>(); break;
        default: break;  // level 5: nothing reversed
    }
}

// Cross-column part of merge level `level` (1..5) on the slab in DEST (lanes in level-1's domains on entry, in
// level's on exit).
__attribute__((noinline)) void cross_column_merge(uint32_t level) {
    reverse_lanes(level - 1);
    transpose_slab();
    topk_tile_init();
    const bool last = level == CROSS_COLUMN_LEVELS;
    // levels 1..4: phase level-1 alone (groups of 2^level columns); level 5: phase 5 from step 5 (distances 16..1,
    // each 32-run of the transposed slab merged in the global direction)
    network_call(
        last ? GLOBAL_IDIR : LLK_GROUP0_IDIR,
        last ? IN_SLAB_MERGE_PHASE : static_cast<int>(level) - 1,
        last ? IN_SLAB_MERGE_PHASE : static_cast<int>(level) - 1,
        IN_SLAB_MERGE_END_STEP,
        TILE_LOG2);
    transpose_slab();
    reverse_lanes(level);
}

// Completes the pending in-column merge of the slab in DEST (in-slab steps, global direction in every lane's domain).
ALWI void pending_in_slab_merge() {
    topk_tile_init();
    in_slab_merge(GLOBAL_IDIR);
}

struct BlockIo {
    bool dense;        // input: x's dense slice from cb_x_tiles (canonicalized here) | canonical pairs in L1
    bool restored;     // output: (value, index) for the writer | canonical pairs
    uint32_t in_keys;  // resident input (dense: unused)
    uint32_t in_pos;
    uint32_t in_quantum;  // resident input: pages waited / popped (the CB's capacity)
    uint32_t slot_pos2;   // dense: 2 p of element (0, 0) of dense tile 0
    uint32_t pos2_end;    // dense: 2 x (one past the slice's last position)
    uint32_t out_keys;
    uint32_t out_pos;
    uint32_t out_quantum;  // pages reserved / pushed on the outputs
};

// Slab s of the block into DEST slots 0..3. Dense: waits for the slab's cb_x_tiles pages one dense tile at a time
// (the long_line_topk reader pushes each as soon as it landed, Refinement 6) and canonicalizes each as it arrives; the
// caller pops the slab. Otherwise the caller holds the slab's pages.
__attribute__((noinline)) void load_block_slab(const BlockIo& io, uint32_t s) {
    if (io.dense) {
        constexpr uint32_t DENSE_TILE_POS2 = 2 * aten_sort::TILE_DIM * aten_sort::TILE_DIM;  // 2 p per dense tile
        for (uint32_t u = 0; u < SLAB_TILES; ++u) {
            cb_wait_front(cb_x_tiles, u + 1);
            copy_init(cb_x_tiles);
            copy_tile(cb_x_tiles, u, DST_KEY0 + u);
            MATH((SFPU_UNARY_INIT(unused)));
            if constexpr (LONG_TOPK) {
                // raw keys for the unstable column sort (aten_sort_net.h raw::dense_tile)
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_sort_net::raw::dense_tile<DESCENDING, INT_KEYS>,
                    DST_KEY0 + u,
                    VectorMode::RC_custom,
                    io.slot_pos2 + DENSE_TILE_POS2 * (SLAB_TILES * s + u),
                    io.pos2_end)));
            } else {
                const uint32_t tile_pos2 = io.slot_pos2 + DENSE_TILE_POS2 * (SLAB_TILES * s + u);
#if defined(ARCH_BLACKHOLE)
                // Perf 2 (block_sort_v2): a full dense tile through the TTI canonicalize (aten_sort_dense_canon.h,
                // 2.66 -> 1.49 us per slab, bit-exact); a partial one (the line's end) through the sfpi version
                if (tile_pos2 + DENSE_TILE_POS2 <= io.pos2_end) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_sort_dense_canon::canon_dense_full<DESCENDING, INT_KEYS>,
                        DST_KEY0 + u,
                        VectorMode::RC_custom,
                        DST_KEY0 + u,
                        tile_pos2)));
                    continue;
                }
#endif
                MATH((_llk_math_eltwise_unary_sfpu_params_(
                    aten_sort_sfpu::canonicalize_dense_tile<DESCENDING, X_KIND>,
                    DST_KEY0 + u,
                    VectorMode::RC_custom,
                    tile_pos2,
                    io.pos2_end)));
            }
        }
    } else {
        load_slab(io.in_keys, io.in_pos, SLAB_TILES * s, SLAB_TILES * s + 1);
    }
}

// Level 0 of slab s: load, reverse odd lanes, local sort 64 (idir).
ALWI void column_sort_slab(const BlockIo& io, uint32_t s, int idir) {
    load_block_slab(io, s);
    reverse_lanes(0);
    topk_tile_init();
    local_sort_slab(idir);
}

// The last in-slab merge, transpose_out (rank j at tile (j % R) / 32, row j / R, column j % 32), restore.
__attribute__((noinline)) void finish_slab(const BlockIo& io) {
    pending_in_slab_merge();
    transpose_slab();
    if (io.restored) {
        MATH((SFPU_UNARY_INIT(unused)));
        MATH((_llk_math_eltwise_unary_sfpu_params_(
            aten_sort_sfpu::restore_slab_face<DESCENDING, /*CHECK_SENTINEL=*/true, /*ACROSS=*/false, INT_KEYS>,
            DST_KEY0,
            VectorMode::RC)));
    }
}

// C <-> T switch of the slab in DEST (the 32-bit transpose of its 4 tiles). transpose_dest_init only before a block
// sort's first transpose: the aten_sort_net passes in between touch only ADDR_MOD_7, the DEST base and RWC_D, never
// the transpose MOP / ADDR_MOD_0..3 / FPU replay slots (measured bit-exact, perf_experiments/block_sort_2tile v15).
// Out of line: code size (~150 B of math sequence per tile).
__attribute__((noinline)) void slab_transpose(bool init) {
    if (init) {
        transpose_dest_init</*is_32bit=*/true, /*transpose_of_faces=*/true>();
    }
    for (uint32_t i = 0; i < DST_SLAB_TILES; ++i) {
        transpose_dest</*is_32bit=*/true, /*transpose_of_faces=*/true>(i);
    }
}

// The whole 66-step network of a one-slab block (2048 canonical pairs in the C layout) in DEST, aten_sort_net.h
// (Perf 1): level 0 = the 64-sort of every column, odd columns against the global direction; level 1 = the c0 step
// in C (no transposes); levels 2..5 = cross-column passes in T between two slab transposes, each storing at the
// permuted addresses that put the next in-column merge's direction bit on a whole-vector bit; the last transpose
// returns rank j to tile (j % 64) / 32, row j / 64, column j % 32 (the layout every reader / writer expects).
__attribute__((noinline)) void slab_block_network() {
    using aten_sort_net::DIR_FC;
    using aten_sort_net::DIR_NONE;
    using aten_sort_net::DIR_PAR;
    using aten_sort_net::DIR_T;
    topk_tile_init();  // index tracking on, ADDR_MOD_7
    // level 0
    NET_PASS(SortNet::pass_a);
    NET_PASS(SortNet::pass_b4);
    NET_PASS(SortNet::pass_c, DIR_T, false);
    NET_PASS(SortNet::merge_in_column, DIR_PAR, false);
    // level 1
    NET_PASS(SortNet::pass_c0);
    NET_PASS(SortNet::merge_in_column, DIR_FC, false);
    // level 2
    slab_transpose(true);
    NET_PASS(SortNet::pass_l2);
    slab_transpose(false);
    NET_PASS(SortNet::merge_in_column, DIR_PAR, false);
    // level 3
    slab_transpose(false);
    NET_PASS(SortNet::pass_l3);
    slab_transpose(false);
    NET_PASS(SortNet::merge_in_column, DIR_PAR, false);
    // level 4
    slab_transpose(false);
    NET_PASS(SortNet::pass_l4);
    slab_transpose(false);
    NET_PASS(SortNet::merge_in_column, DIR_FC, false);
    // level 5
    slab_transpose(false);
    NET_PASS(SortNet::pass_l5a);
    NET_PASS(SortNet::pass_l5b);
    slab_transpose(false);
    NET_PASS(SortNet::merge_in_column, DIR_NONE, false);
    // transpose_out
    slab_transpose(false);
}

// Sort a block of line_tiles tiles as one sequence. One slab (line_tiles == SLAB_TILES): the whole network in one DEST
// residency (slab_block_network). Four or more: the aliased ping-pong work area, the LLK per-slab levels interleaved
// with cross-slab passes (carve-out: slab_block_network is a one-residency network; a multi-slab block runs work-area
// passes between its levels, which it does not express).
void block_sort(uint32_t line_tiles, const BlockIo& io) {
    if (!io.dense) {
        cb_wait_front(io.in_keys, io.in_quantum);
        cb_wait_front(io.in_pos, io.in_quantum);
    }
    if (line_tiles == SLAB_TILES) {
        // one slab: the whole network in one DEST residency
        tile_regs_acquire();
        load_block_slab(io, 0);
        slab_block_network();
        if (io.restored) {
            MATH((SFPU_UNARY_INIT(unused)));
            MATH((_llk_math_eltwise_unary_sfpu_params_(
                aten_sort_sfpu::restore_slab_face<DESCENDING, /*CHECK_SENTINEL=*/true, /*ACROSS=*/false, INT_KEYS>,
                DST_KEY0,
                VectorMode::RC)));
        }
        tile_regs_commit();
        if (io.dense) {
            cb_pop_front(cb_x_tiles, SLAB_TILES);
        }
        cb_reserve_back(io.out_keys, io.out_quantum);
        cb_reserve_back(io.out_pos, io.out_quantum);
        tile_regs_wait();
        pack_slab(io.out_keys, io.out_pos, 0, 1);
        tile_regs_release();
    } else {
        // the block on the aliased ping-pong work area, one pass per network stage
        const Geometry geo{line_tiles, TILE_LOG2 + 31 - static_cast<uint32_t>(__builtin_clz(line_tiles)), WORK_CAP, 0};
        const uint32_t slabs = line_tiles / SLAB_TILES;
        WorkArea src{cb_work_keys_a, cb_work_pos_a};
        WorkArea dst{cb_work_keys_b, cb_work_pos_b};
        // level 0: keys stage + column network (its final in-slab merge stays pending)
        cb_reserve_back(src.keys, geo.quantum);
        cb_reserve_back(src.pos, geo.quantum);
        for (uint32_t s = 0; s < slabs; ++s) {
            tile_regs_acquire();
            column_sort_slab(io, s, idir_of(run_ascending(s & 1)));
            tile_regs_commit();
            if (io.dense) {
                cb_pop_front(cb_x_tiles, SLAB_TILES);
            }
            tile_regs_wait();
            pack_slab(src.keys, src.pos, SLAB_TILES * s, SLAB_TILES * s + 1);
            tile_regs_release();
        }
        cb_push_back(src.keys, geo.quantum);
        cb_push_back(src.pos, geo.quantum);
        network_block(geo, 1, src, dst);
        // levels 1..5: pending in-slab merge + cross-column part, then the in-column cross-slab steps (uniform)
        for (uint32_t level = 1; level <= CROSS_COLUMN_LEVELS; ++level) {
            pass_begin(src, dst, geo.quantum);
            for (uint32_t s = 0; s < slabs; ++s) {
                tile_regs_acquire();
                load_slab(src.keys, src.pos, SLAB_TILES * s, SLAB_TILES * s + 1);
                pending_in_slab_merge();
                cross_column_merge(level);
                tile_regs_commit();
                tile_regs_wait();
                pack_slab(dst.keys, dst.pos, SLAB_TILES * s, SLAB_TILES * s + 1);
                tile_regs_release();
            }
            pass_end(src, dst, geo.quantum);
            for (uint32_t dist = line_tiles / 2; dist >= SLAB_TILES; dist >>= 1) {
                cross_slab_pass(geo, 1, geo.log2_line, dist, src, dst);  // phase log2_line: every run global
            }
        }
        // output
        cb_wait_front(src.keys, geo.quantum);
        cb_wait_front(src.pos, geo.quantum);
        cb_reserve_back(io.out_keys, io.out_quantum);
        cb_reserve_back(io.out_pos, io.out_quantum);
        for (uint32_t s = 0; s < slabs; ++s) {
            tile_regs_acquire();
            load_slab(src.keys, src.pos, SLAB_TILES * s, SLAB_TILES * s + 1);
            finish_slab(io);
            tile_regs_commit();
            tile_regs_wait();
            pack_slab(io.out_keys, io.out_pos, SLAB_TILES * s, SLAB_TILES * s + 1);
            tile_regs_release();
        }
        cb_pop_front(src.keys, geo.quantum);
        cb_pop_front(src.pos, geo.quantum);
    }
    cb_push_back(io.out_keys, io.out_quantum);
    cb_push_back(io.out_pos, io.out_quantum);
    if (!io.dense) {
        cb_pop_front(io.in_keys, io.in_quantum);
        cb_pop_front(io.in_pos, io.in_quantum);
    }
}

// The reader fills unused landing slots with sentinel pairs copied from these two tiles (keys, positions).
void make_sentinel_tiles() {
    cb_reserve_back(cb_sentinel, 2);
    tile_regs_acquire();
    MATH((SFPU_UNARY_INIT(unused)));
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        aten_sort_sfpu::sentinel_tile_face<DESCENDING>, DST_KEY0, VectorMode::RC)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile</*out_of_order_output=*/true>(DST_KEY0, cb_sentinel, 0);
    pack_tile</*out_of_order_output=*/true>(DST_POS0, cb_sentinel, 1);
    tile_regs_release();
    cb_push_back(cb_sentinel, 2);
}

// Per round (one line): phase A sorts this core's dense slice into its run (read by the reader: samples, splitter
// search, and the other cores' bucket pulls); the sample sorters (the coordinator; with two, also rank HALF: each a
// half, Refinement 8) sort the gathered samples; phase C sorts the bucket
// the reader assembled (its block size T_C arrives through cb_ctrl) and restores it for the writer.
void long_line_sort() {
#ifdef DENSE_ROW
    const uint32_t rounds = get_arg_val<uint32_t>(aten_sort_args::compute_dense_rt::ROUNDS);
    const bool sorts_samples = get_arg_val<uint32_t>(aten_sort_args::compute_dense_rt::SORTS) != 0;
    const uint32_t slot_pos2 = get_arg_val<uint32_t>(aten_sort_args::compute_dense_rt::TILE_POS2);
    const uint32_t pos2_end = get_common_arg_val<uint32_t>(aten_sort_args::compute_dense_common::POS2_END);
#else
    const uint32_t rounds = get_arg_val<uint32_t>(aten_sort_args::compute_long_rt::ROUNDS);
    const bool sorts_samples = get_arg_val<uint32_t>(aten_sort_args::compute_long_rt::SORTS) != 0;
    const uint32_t slot_pos2 = get_arg_val<uint32_t>(aten_sort_args::compute_long_rt::TILE_POS2);
    const uint32_t pos2_end = get_arg_val<uint32_t>(aten_sort_args::compute_long_rt::POS2_END);
#endif
    make_sentinel_tiles();
#ifdef DENSE_ROW
    // dense_row (Perf 2, short_lines_split; the host's define): one core per line (<= one slab of dense tiles), phase
    // A's sort IS the output — dense in, restored out, one DEST residency (block_sort's one-slab path), to the writer
    (void)sorts_samples;
    for (uint32_t round = 0; round < rounds; ++round) {
        MaybeDeviceZoneScope("C-dense-row");
        block_sort(
            LONG_T_A, BlockIo{true, true, 0, 0, 0, slot_pos2, pos2_end, cb_values_out, cb_indices_out, LAND_CAP});
    }
    return;
#endif
    for (uint32_t round = 0; round < rounds; ++round) {
        {
            MaybeDeviceZoneScope("C-sortA");  // phase A: dense slice (math: incl. the per-tile dense arrivals)
            block_sort(LONG_T_A, BlockIo{true, false, 0, 0, 0, slot_pos2, pos2_end, cb_run_keys, cb_run_pos, LONG_T_A});
        }
        if (sorts_samples) {
            MaybeDeviceZoneScope("C-sortS");  // sample sorter (incl. the wait for the pooled samples)
            block_sort(
                LONG_T_S,
                BlockIo{
                    false,
                    false,
                    cb_samp_keys,
                    cb_samp_pos,
                    LONG_T_S,
                    0,
                    0,
                    cb_samp_sorted_keys,
                    cb_samp_sorted_pos,
                    LONG_T_S});
        }
        {
            MaybeDeviceZoneScope("C-ctrlwait");  // splitters .. bucket pulls (the readers' exchange)
            cb_wait_front(cb_ctrl, 1);
        }
        const uint32_t bucket_tiles = read_tile_value(cb_ctrl, 0, 0);
        cb_pop_front(cb_ctrl, 1);
        MaybeDeviceZoneScope("C-sortC");  // phase C: the bucket + restore
        block_sort(
            bucket_tiles,
            BlockIo{false, true, cb_land_keys, cb_land_pos, LAND_CAP, 0, 0, cb_values_out, cb_indices_out, LAND_CAP});
    }
}

// ---- long_line_topk (Refinement 4) ----
// Per round (one line), per dense slab s of this core's slice (the reader's valid-row packing, 64 source tiles per
// slab): canonicalize with lane-computed line positions (past the slice / the line: sentinels), then ONE 64-sort of
// every column in the global order — 32 sorted runs of the line's pairs, rank q of column c at tile q / 32, row q % 32.
// No transposes and no cross-column merge: the reader selects the slice's first k from the 32 runs on its RISC (a
// k-way merge touches k of the 2048 pairs, where a cross-column merge network would touch them all, log 32 times).
void long_line_topk() {
    const uint32_t rounds = get_arg_val<uint32_t>(aten_sort_args::compute_topk_rt::ROUNDS);
    const uint32_t slot_pos2 = get_arg_val<uint32_t>(aten_sort_args::compute_topk_rt::TILE_POS2);
    const uint32_t pos2_end = get_arg_val<uint32_t>(aten_sort_args::compute_topk_rt::POS2_END);
    const uint32_t slabs = get_arg_val<uint32_t>(aten_sort_args::compute_topk_rt::SLABS);
    const BlockIo io{true, false, 0, 0, 0, slot_pos2, pos2_end, cb_run_keys, cb_run_pos, SLAB_TILES};
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t s = 0; s < slabs; ++s) {
            tile_regs_acquire();
            // hftopk_tail: each dense tile canonicalized AND 32-sorted as it arrives (tile 0's stages 0..4 run while
            // tile 1 is in flight); after tile 1 only its own stages and the merge / top-k reduction remain
            constexpr uint32_t DENSE_TILE_POS2 = 2 * aten_sort::TILE_DIM * aten_sort::TILE_DIM;
            for (uint32_t u = 0; u < SLAB_TILES; ++u) {
                {
                    MaybeDeviceZoneScope("C-tk-load");  // the dense tile's arrival + canonicalize
                    cb_wait_front(cb_x_tiles, u + 1);
                    copy_init(cb_x_tiles);
                    copy_tile(cb_x_tiles, u, DST_KEY0 + u);
                    MATH((SFPU_UNARY_INIT(unused)));
                    MATH((_llk_math_eltwise_unary_sfpu_params_(
                        aten_sort_net::raw::dense_tile<DESCENDING, INT_KEYS>,
                        DST_KEY0 + u,
                        VectorMode::RC_custom,
                        io.slot_pos2 + DENSE_TILE_POS2 * (SLAB_TILES * s + u),
                        io.pos2_end)));
                }
                MaybeDeviceZoneScope("C-tk-sort32");  // stages 0..4 of the tile's columns
                topk_tile_init();                     // index tracking on, ADDR_MOD_7
                if (u == 0) {
                    NET_PASS(RawNet::sort32_tile<0>);
                } else {
                    NET_PASS(RawNet::sort32_tile<1>);
                }
            }
            {
                MaybeDeviceZoneScope("C-tk-colsort");  // the merge (or the top-k reduction) of the two tiles' runs
                if constexpr (INT_KEYS) {
                    NET_PASS(RawNet::merge_in_column, aten_sort_net::DIR_NONE, false);
                } else if constexpr (OUT_N <= 32) {
                    NET_PASS(RawNet::reduce_top32_one);
                } else {
                    NET_PASS(RawNet::reduce_top64);
                }
            }
            tile_regs_commit();
            cb_pop_front(cb_x_tiles, SLAB_TILES);
            cb_reserve_back(cb_run_keys, SLAB_TILES);
            cb_reserve_back(cb_run_pos, SLAB_TILES);
            tile_regs_wait();
            pack_slab(cb_run_keys, cb_run_pos, 0, 1);
            tile_regs_release();
            cb_push_back(cb_run_keys, SLAB_TILES);
            cb_push_back(cb_run_pos, SLAB_TILES);
        }
    }
}

}  // namespace

void kernel_main() {
    if constexpr (IS_LONG) {
        if constexpr (LONG_TOPK) {
            compute_kernel_hw_startup(cb_x_tiles, cb_x_tiles, cb_run_keys);
            long_line_topk();
        } else {
            compute_kernel_hw_startup(cb_x_tiles, cb_x_tiles, cb_values_out);
            long_line_sort();
        }
    } else {
        const uint32_t core_units = get_arg_val<uint32_t>(aten_sort_args::compute_rt::CORE_UNITS);
        const uint32_t first_unit = get_arg_val<uint32_t>(aten_sort_args::compute_rt::FIRST_UNIT);
        const uint32_t unit_step = get_arg_val<uint32_t>(aten_sort_args::compute_rt::UNIT_STEP);
        split_tile_base = get_arg_val<uint32_t>(aten_sort_args::compute_rt::TILE_BASE);
        if constexpr (TOPK_SELECT && IO16) {
            compute_kernel_hw_startup(cb_word, cb_word, cb_word);  // Int32 outside the x copies / value packs
            topk_select(core_units, first_unit);
        } else if constexpr (TOPK_SELECT) {
            compute_kernel_hw_startup(cb_x_tiles, cb_x_tiles, cb_values_out);
            topk_select(core_units, first_unit);  // positions from registers: no base tile
        } else {
            // the position base tile serves the last dim only (the other dims compute positions in canonicalize)
            if constexpr (IO16) {
                compute_kernel_hw_startup(cb_word, cb_word, cb_word);  // Int32 outside the x copies / value packs
            } else {
                compute_kernel_hw_startup(cb_x_tiles, DIM_LAST ? cb_pos_base : cb_x_tiles, cb_values_out);
            }
            if constexpr (DIM_LAST) {
                cb_wait_front(cb_pos_base, 1);  // resident for the whole kernel
            }
            if constexpr (LINE_TILES_PADDED == SLAB_TILES && !SPLIT) {
                slab_sort(core_units, first_unit);
            } else {
                resident_sort(core_units, first_unit, unit_step);
            }
            if constexpr (DIM_LAST) {
                cb_pop_front(cb_pos_base, 1);
            }
        }
    }
}
