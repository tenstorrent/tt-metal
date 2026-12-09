// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_where compute — block operation `select_block`: per block, the select sequence below (a raw per-window loop for
// tile operands next to the select; one eltwise_chain for a one-element cond's copy).
//
// Per output tile (all inside one DEST window, no intermediate CB), one of three sequences, chosen at compile time from
// the operand modes:
//   three tile operands (stream / broadcast):
//     copy cond -> D0, a -> D1, b -> D2   (each holder's raw bits: UInt16 for a bfloat16 holder through srcA as 16-bit
//                                         integers, Float32 / Int32 unpacked straight to DEST, never the 19-bit srcA)
//     bcast_expand each row / col / scalar operand's slot (Perf 2, below)
//     fused_select D1 = (D0 << k) != 0 ? D1 : D2   (aten_where_select_sfpu.h: the cond mask as a left shift
//                                                  k = 32 - mask bits inside the select's LOADMACRO schedule; bf16
//                                                  cond 17, f32 cond 1 (-0.0 false; in a 32-bit DEST the bf16 cond's
//                                                  garbage high half shifts out too), int32 cond 0: every bit counts)
//     pack D1
//   a word in a and / or b (MODE_NUMBER: a Python number, its DEST word an RT arg; MODE_ELEMENT: a one-element tensor,
//   its word read once from its 64-B page, element_word):
//     copy cond -> D0, the tile value -> D1
//     number_select  (aten_where_select_sfpu.h: (D0 & cond_mask) tested per row, the word stored from an SFPU register
//                    into D1's winning lanes; both words: into D0)
//     pack D1 (both words: D0)
//   a one-element cond (MODE_ELEMENT; Perf 2): its word is tested once, every output tile is the picked side:
//     CopyTile picked -> D0 (or FillInt D0 with its word), PackTile D0 (one eltwise_chain); the other side's tile pages
//     (if any) are waited and popped per block, unread.
// Values move as whole raw DEST words (INT32 loads / stores in a 32-bit DEST, LO16 in a 16-bit DEST).
//
// Broadcast expansion (Perf 2, perf_experiments/compute_side_bcast): a row / col / scalar operand's page holds only its
// valid row 0 / column 0 / element (0,0) (the reader reads just that and copies the raw page into its run's later
// slots); right after the window's copies the math thread expands that slot over the whole tile in DEST
// (aten_where_select_sfpu.h bcast_expand: raw-word lane moves, the select's load / store mode), before the select reads
// it, and in the one-element cond's copy chain (BcastExpand element) before the pack. It replaced the reader's L1
// replication on the critical chain before compute's first tile.
//
// V16*C32 (UInt16 values under the 32-bit DEST a 32-bit cond needs): the select moves each value's whole DEST word, so
// the packer reads back exactly the word the unpacker wrote. Measured: no half-swap / shift is needed (the design's
// `SwapHalves` step); adding a 16-bit left shift before the pack corrupts every value. A NUMBER's word there is not its
// bits: the host remaps it to the word the UInt16 packer reads back as those bits (number_word in
// aten_where_program_descriptor.py), and a one-element tensor's word gets the same remap here (element_word).
//
// The data-format regime (`compute_path`, op_design.md "Compute path") is chosen by the host from the dtypes only; it
// fixes the DEST width (fp32_dest_acc_en, mirrored here by DST_ACCUM_MODE) and so the SFPU load / store modes.
//
// Operand lifecycles (CT mode per operand): a streaming operand (stream or broadcast: the reader hands over one page
// per output tile; a split stream, MODE_STREAM_NOC1: the writer does, in the same push groups) is waited / popped at
// the handoff granularity; a one-element tensor (one 64-B page per core, pushed by the writer) is waited and read once
// before the first block (`load_words`: every thread at the same point, read_tile_value) and popped once after the last
// (`release_elements`); a number has no page.
//
// Helper deviation (raw LLK, measured — see aten_where_select_sfpu.h's head comment): fused_select and number_select
// replace kernel_lib `ckl::Where` (+ the former raw `bitwise_and_tile` mask element); bcast_expand has no kernel_lib
// counterpart (its broadcasts go through the 19-bit srcB).
//
// Helper deviation (raw LLK, Perf 2, perf_experiments/compute_tile_cost): the select sequences above are a raw
// per-window loop (copy_tile / the select / pack_tile), not an eltwise_chain. The chain re-emits per DEST window, for
// each of its CopyTiles, a srcA format reconfig on both the unpack and math threads (the first one unconditional) and
// copy_init (unpack MOP, math datacopy MOP + addr mods, zero-flag state), plus the select's SFPU init (load-macro
// programming): its CopyTiles read different CBs, and the chain hoists init only when every element reads one CB per
// side (InitReconfigOwner::Caller static_asserts the same). The formats need far less:
//   * the unpack MOP differs only between the srcA path (16-bit CBs) and the unpack-to-DEST path (32-bit CBs): one
//     unpack init per class switch inside a window (V32*C16, V16*C32), none when cond and values share a class;
//   * the unpack format reconfig only where consecutive CBs' formats can differ (a and b share the value format);
//   * the math thread only MOVA2Ds the srcA-path operand: its datacopy init, INT8-math enable and zero-flag state are
//     set once (an unpack-to-DEST copy runs no math MOP: semaphores + ZEROACC with ADDR_MOD_3, set by the same init);
//   * the select's SFPU state (ADDR_MOD_6/7, SFPU config, load macros) is untouched by the copies: set once.
// All of it is emitted once, before the first wait (select_setup), off the first tile's critical path. Measured
// (Blackhole p150b, device ns, median of 3, full op): where_f32_l1 5494 -> 5004, nonalign_bf16 3492 -> 3250,
// where_bf16 8157 -> 7553; compute's own cost (ATEN_WHERE_ABLATE reads,writes minus compute,reads,writes) -9%
// (icond_bf16) to -50% (where_bf16) on every select path. The helper can run these elements; it cannot emit their
// setup per format class instead of per CB (its hoist is keyed on CB ids, so three CBs re-emit everything per window).
//
// Stage zones (MaybeDeviceZoneScope, PERMANENT; free when the profiler is off), one set per block, never per tile:
//   compute_wait_first  the block's first page of every operand (unpack thread only: starvation until the first tile)
//   compute_select      the block's select sequence (unpack: later waits + unpack; math: SFPU + stalls; pack: packs +
//                       output reserves). Occupancy, not payload: confirm with CKL_ELTWISE_CHAIN_SKIP_COMPUTE ablation.

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/generators/fill.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "aten_where_select_sfpu.h"
#include "aten_where_walk.hpp"

namespace ckl = compute_kernel_lib;
using namespace aten_where;

namespace {

using aten_where_sfpu::NumPos;

// ---- broadcast expansion (Perf 2) ----------------------------------------------------------------------------------

// The expansion of an operand mode: 0 row, 1 col, 2 scalar, -1 none (stream / batch / word / split stream).
constexpr int bx_kind(uint32_t mode) {
    return mode == MODE_BCAST_ROW ? 0 : (mode == MODE_BCAST_COL ? 1 : (mode == MODE_BCAST_SCALAR ? 2 : -1));
}

// DEST slot idx of an operand of mode Mode, expanded in place (nothing for a mode without expansion).
template <uint32_t Mode, bool Dest32>
ALWI void expand(uint32_t idx) {
    constexpr int kind = bx_kind(Mode);
    if constexpr (kind >= 0) {
        aten_where_sfpu::bcast_expand_tile<Dest32, static_cast<uint32_t>(kind)>(idx);
    }
}

// The expansion as a chain element (the one-element cond's copy chain: CopyTile, BcastExpand, PackTile). Its init
// programs ADDR_MOD_7 (no increment) and the SFPU config, as the select inits do.
template <uint32_t Mode, bool Dest32, ckl::Dst Slot>
struct BcastExpand : ckl::UnaryOp<BcastExpand<Mode, Dest32, Slot>, Slot> {
    static ALWI void init() { aten_where_sfpu::number_select_tile_init(); }
    static ALWI void exec_impl(uint32_t slot_offset) { expand<Mode, Dest32>(ckl::to_u32(Slot) + slot_offset); }
};

// ---- the raw select sequence (Helper deviation, Perf 2) ----------------------------------------------------------

// Is the cond / value holder's CB 32-bit (unpacked straight to DEST) on this compute path?
constexpr bool cond_u2d(uint32_t path) { return path == PATH_V32_C32 || path == PATH_V16_C32; }
constexpr bool val_u2d(uint32_t path) { return path == PATH_V32_C16 || path == PATH_V32_C32; }

// Unpack thread only: move the srcA unpacker from CB `from` to CB `to` (format reconfig where the formats can differ, a
// new MOP where the unpack class differs).
template <bool ClassSwitch, bool MayDiffer>
ALWI void unpack_switch(uint32_t from, uint32_t to) {
    if constexpr (ClassSwitch || MayDiffer) {
        UNPACK((llk_unpack_reconfig_data_format_srca<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(from, to)));
    }
    if constexpr (ClassSwitch) {
        UNPACK((
            llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(0, 0, to)));
    }
}

// n tiles of CB `cb` (its front window) into DEST slots base + lane * j.
template <bool Skip>
ALWI void copy_n(uint32_t cb, uint32_t n, uint32_t base, uint32_t lane) {
    cb_wait_front(cb, n);
    if constexpr (!Skip) {
        for (uint32_t j = 0; j < n; ++j) {
            copy_tile(cb, j, base + lane * j);
        }
    }
    cb_pop_front(cb, n);
}

// The select sequence's one-time setup, after compute_kernel_hw_startup(cond, out) and before the first wait: the math
// thread's MOVA2D setup for the srcA-path CB, the unpacker's MOP for cond (every window starts on cond; hw_startup set
// its format), the select's SFPU init.
template <uint32_t Kind, int Shift, uint32_t CbCond, uint32_t CbSrcA>
ALWI void select_setup() {
    MATH((llk_math_reconfig_data_format_srca<DST_ACCUM_MODE>(CbSrcA)));
    copy_init(CbSrcA);
    if constexpr (CbSrcA != CbCond) {
        UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
            0, 0, CbCond)));
    }
    if constexpr (Kind == 0) {
        aten_where_sfpu::fused_select_tile_init<Shift>();
    } else {
        aten_where_sfpu::number_select_tile_init();
    }
}

// One block of `extent` output tiles, `win` (dest_block) tiles per DEST window, CB lifecycles per window. Every row /
// col / scalar operand slot is expanded (bcast_expand) between the copies and the select.
//   Kind 0: three tile operands (cond D0, a D1, b D2; fused_select; pack D1)
//   Kind 1: one word (cond D0, the tile value D1; number_select; pack D1)
//   Kind 2: two words (cond D0; number_select into D0; pack D0)
// Skip (CKL_ELTWISE_CHAIN_SKIP_COMPUTE, the ATEN_WHERE_ABLATE "compute" stage): every CB / DEST handshake, no payload.
template <
    uint32_t Kind,
    uint32_t Path,
    bool Dest32,
    int Shift,
    NumPos Pos,
    bool Mask,
    bool Skip,
    uint32_t CbCond,
    uint32_t CbA,
    uint32_t CbB,
    uint32_t CbOut,
    uint32_t ModeCond,
    uint32_t ModeA,
    uint32_t ModeB>
ALWI void select_windows(uint32_t extent, uint32_t win, uint32_t word_a, uint32_t word_b, uint32_t mask) {
    constexpr uint32_t lane = Kind == 0 ? 3 : (Kind == 1 ? 2 : 1);
    constexpr uint32_t out_slot = Kind == 2 ? 0 : 1;
    constexpr bool class_switch = !Skip && Kind != 2 && cond_u2d(Path) != val_u2d(Path);
    // V32*C32: an int32 cond next to float32 values (or the reverse) shares the class, not the format
    constexpr bool may_differ = !Skip && Kind != 2 && Path == PATH_V32_C32;
    constexpr uint32_t cb_val = Pos == NumPos::A ? CbB : CbA;        // Kind 1: the tile value's CB
    constexpr uint32_t mode_val = Pos == NumPos::A ? ModeB : ModeA;  // and its mode
    for (uint32_t done = 0; done < extent;) {
        const uint32_t n = (extent - done) < win ? (extent - done) : win;
        tile_regs_acquire();
        copy_n<Skip>(CbCond, n, 0, lane);
        if constexpr (Kind == 0) {
            unpack_switch<class_switch, may_differ>(CbCond, CbA);
            copy_n<Skip>(CbA, n, 1, lane);
            copy_n<Skip>(CbB, n, 2, lane);
            unpack_switch<class_switch, may_differ>(CbB, CbCond);
        } else if constexpr (Kind == 1) {
            unpack_switch<class_switch, may_differ>(CbCond, cb_val);
            copy_n<Skip>(cb_val, n, 1, lane);
            unpack_switch<class_switch, may_differ>(cb_val, CbCond);
        }
        if constexpr (!Skip) {
            for (uint32_t j = 0; j < n; ++j) {
                expand<ModeCond, Dest32>(lane * j);
                if constexpr (Kind == 0) {
                    expand<ModeA, Dest32>(lane * j + 1);
                    expand<ModeB, Dest32>(lane * j + 2);
                } else if constexpr (Kind == 1) {
                    expand<mode_val, Dest32>(lane * j + 1);
                }
                if constexpr (Kind == 0) {
                    aten_where_sfpu::fused_select_tile<Dest32>(lane * j, lane * j + 1, lane * j + 2);
                } else {
                    aten_where_sfpu::number_select_tile<Dest32, Pos, Mask>(
                        lane * j, lane * j + out_slot, word_a, word_b, mask);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(CbOut, n);
        if constexpr (!Skip) {
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(lane * j + out_slot, CbOut);
            }
        }
        cb_push_back(CbOut, n);
        tile_regs_release();
        done += n;
    }
}

// One-element cond picking a word: the word stored over the whole DEST slot by kernel_lib FillInt, whose store mode is
// number_select's (INT32 in a 32-bit DEST, LO16 in a 16-bit DEST), so the packer emits the bits number_select would.
template <bool Dest32, ckl::Dst Slot>
using WordFill = ckl::FillInt<Dest32 ? DataFormat::Int32 : DataFormat::UInt16, Slot>;

template <bool IsA>
struct Side {
    static constexpr bool is_a = IsA;
};

// The DEST word of a one-element value tensor, from word 0 of its page (number_word in the descriptor, on device): a
// 32-bit holder's word as is; a 16-bit holder's element is the low half (the high half is element (0,1): padding); in a
// 32-bit DEST (V16_C32) the UInt16 packer reads the word's HIGH half as bfloat16 fields [s | e8 | m7] and emits
// s << 15 | m7 << 8 | e8, so the word is the inverse of that remap.
template <uint32_t Path>
ALWI uint32_t element_word(uint32_t v) {
    if constexpr (Path == PATH_V32_C16 || Path == PATH_V32_C32) {
        return v;
    } else if constexpr (Path == PATH_V16_C16) {
        return v & 0xFFFFu;
    } else {
        v &= 0xFFFFu;
        return ((v & 0x8000u) | ((v & 0xFFu) << 7) | ((v >> 8) & 0x7Fu)) << 16;
    }
}

// Word 0 of a one-element tensor's page, on every compute thread: the unpack thread waits for the page and reads L1,
// math and pack get the word over the mailbox (read_tile_value). Called at the same program point on every thread.
ALWI uint32_t element_bits(uint32_t cb) {
    cb_wait_front(cb, 1);
    return ckernel::read_tile_value(cb, 0, 0);
}

// Bits a cond mask keeps (it always keeps the low n bits): the fused select's shift is 32 - n.
constexpr int mask_bits(uint32_t m) {
    int n = 0;
    for (; m != 0; m >>= 1) {
        n += static_cast<int>(m & 1u);
    }
    return n;
}

}  // namespace

void kernel_main() {
    constexpr uint32_t cb_cond_tiles = get_compile_time_arg_val(compute_ct::CB_COND);
    constexpr uint32_t cb_a_tiles = get_compile_time_arg_val(compute_ct::CB_A);
    constexpr uint32_t cb_b_tiles = get_compile_time_arg_val(compute_ct::CB_B);
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(compute_ct::CB_OUT);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(compute_ct::BLOCK_TILES);
    constexpr uint32_t push_tiles = get_compile_time_arg_val(compute_ct::PUSH_TILES);
    constexpr uint32_t compute_path = get_compile_time_arg_val(compute_ct::COMPUTE_PATH);
    constexpr uint32_t cond_mask = get_compile_time_arg_val(compute_ct::COND_MASK);
    constexpr uint32_t mode_cond = get_compile_time_arg_val(compute_ct::MODE_COND);
    constexpr uint32_t mode_a = get_compile_time_arg_val(compute_ct::MODE_A);
    constexpr uint32_t mode_b = get_compile_time_arg_val(compute_ct::MODE_B);
    constexpr uint32_t dest_block = get_compile_time_arg_val(compute_ct::DEST_BLOCK);

    static_assert(compute_path <= PATH_V16_C32, "unknown compute_path");
    // The DEST width the host configured (fp32_dest_acc_en) must be the one the path assumes.
    constexpr bool dest32 = path_dest32(compute_path);
    static_assert(dest32 == DST_ACCUM_MODE, "fp32_dest_acc_en does not match the compute path");
    constexpr bool masks_cond = cond_mask != 0;
    static_assert(!masks_cond || (cond_mask & (cond_mask + 1)) == 0, "a cond mask keeps the low n bits");
    static_assert(!is_number(mode_cond), "cond is always a tensor");
    // A value held as one SFPU-register word: a Python number or a one-element tensor.
    constexpr bool num_a = is_word(mode_a);
    constexpr bool num_b = is_word(mode_b);
    // A one-element cond: every output element picks the same side.
    constexpr bool cond_elem = is_element(mode_cond);

    const uint32_t core_tiles = get_arg_val<uint32_t>(compute_rt::CORE_TILES);
    // MODE_NUMBER: the number's DEST word (number_word on host)
    uint32_t word_a = get_common_arg_val<uint32_t>(compute_common::WORD_A);
    uint32_t word_b = get_common_arg_val<uint32_t>(compute_common::WORD_B);

    DataflowBuffer cond_buf(cb_cond_tiles);
    DataflowBuffer a_buf(cb_a_tiles);
    DataflowBuffer b_buf(cb_b_tiles);
    DataflowBuffer out_buf(cb_out_tiles);

    compute_kernel_hw_startup(cb_cond_tiles, cb_out_tiles);

    // load_words: the one-element pages, read once before the first block, on every thread. Measured (Perf 2,
    // perf_experiments/elem_lreg): fetching a value's word at the first select instead (after the first tile's unpack)
    // was flat (gpt2_f32 5758 vs 5613 ns, median of 3). A cond's word picks the chain, so it is needed first anyway.
    [[maybe_unused]] bool pick_a = true;
    if constexpr (cond_elem) {
        const uint32_t bits = element_bits(cb_cond_tiles);  // the cond holder's raw word: (bits & mask) != 0, as a tile
        pick_a = masks_cond ? (bits & cond_mask) != 0 : bits != 0;
    }
    if constexpr (is_element(mode_a)) {
        word_a = element_word<compute_path>(element_bits(cb_a_tiles));
    }
    if constexpr (is_element(mode_b)) {
        word_b = element_word<compute_path>(element_bits(cb_b_tiles));
    }

    // The select sequence (three tile operands / words) and its one-time setup, before the first wait.
    constexpr uint32_t sel_kind = (num_a && num_b) ? 2u : ((num_a || num_b) ? 1u : 0u);
    constexpr int sel_shift = masks_cond ? 32 - mask_bits(cond_mask) : 0;
    constexpr NumPos sel_pos = (num_a && num_b) ? NumPos::BOTH : (num_a ? NumPos::A : NumPos::B);
    // The CB the math thread MOVA2Ds: cond, unless cond is 32-bit and a 16-bit value tile exists (V16*C32).
    constexpr uint32_t sel_cb_srca = (!cond_u2d(compute_path) || sel_kind == 2 || val_u2d(compute_path))
                                         ? cb_cond_tiles
                                         : (num_a ? cb_b_tiles : cb_a_tiles);
    constexpr bool skip_compute = CKL_ELTWISE_CHAIN_SKIP_COMPUTE != 0;
    if constexpr (!cond_elem && !skip_compute) {
        select_setup<sel_kind, sel_shift, cb_cond_tiles, sel_cb_srca>();
    }

    using ckl::Dst;
    using ckl::InputTileMapping;
    using ckl::PopPolicy;
    using ckl::PushPolicy;
    using ckl::ReservePolicy;
    using ckl::WaitPolicy;

    // CB lifecycle. The select sequence waits / pops every input and reserves / pushes the output per DEST window
    // (dest_block tiles): right at any reader handoff granularity (push_tiles), compute starts on a block's first tile
    // and the writer sees each tile at once. The one-element cond's copy chain follows the handoff granularity:
    //   push_tiles == block_tiles: one wait/pop per input CB and one reserve/push on the output per block
    //                               (Upfront / AtEnd, tiles indexed across the block);
    //   push_tiles <  block_tiles: stream the block tile by tile (PerTile, front tile);
    //   push_tiles <  block_tiles, dest_block > 1: stream the block dest_block tiles at a time (PerBlockSize).
    // dest_block (DEST_BLOCK_TILES / DST_FULL_SYNC on the host) is parked at 1. Measured (Perf 2,
    // perf_experiments/compute_tile_cost): with the setup out of the loop there is little left to amortize (compute
    // alone: f32 -7.6% at 2 tiles per full-sync window, bf16 +3..+6%), and a window of more than one tile DEADLOCKS
    // next to a split-read operand (MODE_STREAM_NOC1): compute waits for the window's second tile of an operand the
    // writer reads, while the writer waits for the window's first output tile before handing that tile over
    // (where_f32_l1 hung).
    static_assert(
        dest_block >= 1 && dest_block * DEST_SLOTS_PER_TILE <= ckl::DEST_AUTO_LIMIT, "dest_block overflows DEST");
    constexpr bool per_block = push_tiles >= block_tiles;
    constexpr bool per_window = !per_block && dest_block > 1;
    constexpr WaitPolicy in_wait = per_block    ? WaitPolicy::Upfront
                                   : per_window ? WaitPolicy::PerBlockSize
                                                : WaitPolicy::PerTile;
    constexpr PopPolicy in_pop = per_block    ? PopPolicy::AtEnd
                                 : per_window ? PopPolicy::PerBlockSize
                                              : PopPolicy::PerTile;
    constexpr InputTileMapping in_map = (per_block || per_window) ? InputTileMapping::Block : InputTileMapping::Scalar;
    constexpr ReservePolicy out_reserve = per_block    ? ReservePolicy::Upfront
                                          : per_window ? ReservePolicy::PerBlockSize
                                                       : ReservePolicy::PerTile;
    constexpr PushPolicy out_push = per_block    ? PushPolicy::AtEnd
                                    : per_window ? PushPolicy::PerBlockSize
                                                 : PushPolicy::PerTile;
    constexpr ckl::InputSpec cond_in = ckl::input(cb_cond_tiles, in_wait, in_pop, in_map);
    constexpr ckl::InputSpec a_in = ckl::input(cb_a_tiles, in_wait, in_pop, in_map);
    constexpr ckl::InputSpec b_in = ckl::input(cb_b_tiles, in_wait, in_pop, in_map);

    // Per block: a one-element cond's copy chain (the picked side into D0, expanded if it is a row / col / scalar
    // operand, pack D0), or the select sequence (three tile operands: copy them into D0..D2, the fused select, pack D1;
    // a word: copy cond into D0 and the tile value (if any) into D1, the number select, pack its slot).
    constexpr auto out_spec = ckl::output(cb_out_tiles, out_reserve, out_push);
    // The copy chain's element types, named here (naming out_spec inside the nested lambdas below fails to compile once
    // the chain has more than two shapes: "use of local variable with automatic storage from containing function").
    using PackOut = ckl::PackTile<out_spec, Dst::D0>;
    using CopyA = ckl::CopyTile<a_in, Dst::D0>;
    using CopyB = ckl::CopyTile<b_in, Dst::D0>;
    // A generic lambda, so only the operand kinds' own sequence is instantiated (the others are discarded).
    auto select_block = [&](auto extent) {
        const auto shape = ckl::IterationShape::tiles(extent).block_size(dest_block);
        if constexpr (cond_elem) {
            auto copy_side = [&](auto side) {
                constexpr bool is_a = decltype(side)::is_a;
                if constexpr (is_a ? num_a : num_b) {
                    ckl::eltwise_chain(shape, WordFill<dest32, Dst::D0>{is_a ? word_a : word_b}, PackOut{out_buf});
                } else if constexpr (is_a && bx_kind(mode_a) >= 0) {
                    ckl::eltwise_chain(shape, CopyA{a_buf}, BcastExpand<mode_a, dest32, Dst::D0>{}, PackOut{out_buf});
                } else if constexpr (!is_a && bx_kind(mode_b) >= 0) {
                    ckl::eltwise_chain(shape, CopyB{b_buf}, BcastExpand<mode_b, dest32, Dst::D0>{}, PackOut{out_buf});
                } else if constexpr (is_a) {
                    ckl::eltwise_chain(shape, CopyA{a_buf}, PackOut{out_buf});
                } else {
                    ckl::eltwise_chain(shape, CopyB{b_buf}, PackOut{out_buf});
                }
                // The other side's tile pages: the reader hands them over regardless; released unread.
                if constexpr (is_a && !num_b) {
                    b_buf.wait_front(extent);
                    b_buf.pop_front(extent);
                } else if constexpr (!is_a && !num_a) {
                    a_buf.wait_front(extent);
                    a_buf.pop_front(extent);
                }
            };
            if (pick_a) {
                copy_side(Side<true>{});
            } else {
                copy_side(Side<false>{});
            }
        } else {
            select_windows<
                sel_kind,
                compute_path,
                dest32,
                sel_shift,
                sel_pos,
                masks_cond,
                skip_compute,
                cb_cond_tiles,
                cb_a_tiles,
                cb_b_tiles,
                cb_out_tiles,
                mode_cond,
                mode_a,
                mode_b>(extent, dest_block, word_a, word_b, cond_mask);
        }
    };

    const uint32_t blocks = num_blocks(core_tiles, block_tiles);
    for (uint32_t block_idx = 0; block_idx < blocks; ++block_idx) {
        const uint32_t extent = block_extent(block_idx, blocks, core_tiles, block_tiles);
        {
            // Hoisted only to time the first tile's arrival apart (the sequence's own wait is then a no-op for it).
            MaybeDeviceZoneScope("compute_wait_first");
            if constexpr (!cond_elem) {
                cond_buf.wait_front(1);
            }
            if constexpr (!num_a) {
                if (pick_a || !cond_elem) {
                    a_buf.wait_front(1);
                }
            }
            if constexpr (!num_b) {
                if (!pick_a || !cond_elem) {
                    b_buf.wait_front(1);
                }
            }
        }
        MaybeDeviceZoneScope("compute_select");
        select_block(extent);
    }

    // release_elements: the writer pushed each one-element page once.
    if constexpr (is_element(mode_cond)) {
        cond_buf.pop_front(1);
    }
    if constexpr (is_element(mode_a)) {
        a_buf.pop_front(1);
    }
    if constexpr (is_element(mode_b)) {
        b_buf.pop_front(1);
    }
}
