// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf round 2 (lane_walk): the image path's face-row-aligned gather (not block-float) is a closed-form lane walk
// (kCfWalk below): runs are sized and issued when opened, copy entries hold staging addresses directly (no run table,
// no patch pass), the source is computed only at run opens. lcm (1,1,2048,64)->(1,1,4096,32) bf16: 10844 -> 5086 ns.
// Perf 1 (planfree_tile_mover, lean_pre_all). Two realizations, chosen at compile time by the geometry:
//  - kStoreDirect (tile_face_row with H_out == 1: one logical row per output tile, so every output face-row is
//    its own write even through the image): plan-free. Sources are closed form per (segment, half) with
//    add-only steps; read runs coalesce consecutive input face-rows; the face-rows are written straight from
//    staging (no plan, no permute copy, no cache invalidate / fence). The write list is built between the read
//    issue and the read barrier, in the DRAM read-latency shadow, and issued in a tight loop after it.
//  - image path (every other geometry): the move-plan walk below, with the merged-run store list likewise
//    built before the read barrier and issued in a tight loop after the permute.
// q553 (1,1,6,256)->(1,1,1536) bf16: 1735 -> ~1090 ns. The two run lambdas MUST stay always_inline (GCC
// outlined them and that alone cost ~300 ns on q553). No raw LLK: dataflow_api NoC calls + TensorAccessor.
//
// One gen_reshape mover. A mover owns a contiguous range of output atoms (atom_rows output rows of one
// output image, in one output tile column) and, block by block, gathers their input face-rows into
// staging, permutes them into an image laid out in output byte order, and writes the image to DRAM.
// Both data-movement RISC-Vs of a core run this source on disjoint atom ranges, each on its own NoC.
//
// Tile geometry: a 32x32 tile is 4 faces of 16x16 in the order (top-left, top-right, bottom-left,
// bottom-right); a face-row (16 elements, F bytes) is the largest unit contiguous in both tensors.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "gen_reshape_permute.hpp"

namespace {

constexpr uint32_t kTile = 32;
constexpr uint32_t kFace = 16;
constexpr uint32_t kNoRun = 0xFFFFFFFF;

FORCE_INLINE uint32_t min_u32(uint32_t a, uint32_t b) { return a < b ? a : b; }
FORCE_INLINE uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }

}  // namespace

void kernel_main() {
    constexpr uint32_t kElem = get_compile_time_arg_val(0);
    constexpr uint32_t kWIn = get_compile_time_arg_val(1);
    constexpr uint32_t kHIn = get_compile_time_arg_val(2);
    constexpr uint32_t kWtIn = get_compile_time_arg_val(3);
    constexpr uint32_t kHtIn = get_compile_time_arg_val(4);
    constexpr uint32_t kWOut = get_compile_time_arg_val(5);
    constexpr uint32_t kHOut = get_compile_time_arg_val(6);
    constexpr uint32_t kBOut = get_compile_time_arg_val(7);
    constexpr uint32_t kWtOut = get_compile_time_arg_val(8);
    constexpr uint32_t kHtOut = get_compile_time_arg_val(9);
    constexpr bool kFaceRowAligned = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t kAtomRows = get_compile_time_arg_val(11);
    constexpr uint32_t kBlockAtoms = get_compile_time_arg_val(12);
    constexpr uint32_t kDramAlign = get_compile_time_arg_val(13);
    constexpr uint32_t kStageDepth = get_compile_time_arg_val(14);
    constexpr uint32_t kImageDepth = get_compile_time_arg_val(15);
    constexpr uint32_t kStageSlotBytes = get_compile_time_arg_val(16);
    constexpr uint32_t kImageSlotBytes = get_compile_time_arg_val(17);
    constexpr uint32_t kMaxCopies = get_compile_time_arg_val(18);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(19);
    constexpr uint32_t cb_image = get_compile_time_arg_val(20);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(21);
    constexpr bool kStoreDirect = get_compile_time_arg_val(22) != 0;
    // Some core of the program splits its atoms' halves over its two movers (else halves are [0, 2) everywhere,
    // folded at compile time: the runtime half bound measured +3% on single-half cells such as f78).
    constexpr bool kHalfSplit = get_compile_time_arg_val(23) != 0;
    // Refinement 6, bfloat8_b tiles (kElem = 1 mantissa byte): a 64-byte exponent section (one shared exponent per
    // face-row, 16 bytes per face) precedes the four mantissa faces. Face-row moves: each output face-row's
    // exponent byte is its source face-row's, staged from the source's 16-byte face exponent row (kExpStageOff in the
    // staging slot), copied into the tile's exponent section in the image (kExpImageOff), and written as one 16-byte
    // exponent row per face the mover fills. Atoms are 16 output rows (one face band of a tile), so a face's
    // exponent row belongs to exactly one (atom, half): no two movers write the same bytes.
    // Element-run moves (Refinement 6c): the permute re-quantizes each output face-row under a new shared exponent
    // (gen_reshape::requant_bfp8_block) and writes it into the same exponent section.
    // Refinement 13, bfloat4_b (kBfpBits == 4, kElem = 1): the same tile structure with 4-bit elements (sign | 3-bit
    // mantissa, element 2i in the low nibble of byte i), so a face-row is 8 bytes. Face-row moves are the bfloat8_b
    // ones. Element-run copy entries address nibbles ({src nibble addr, (image nibble offset << 8) | nibbles}) and the
    // permute re-quantizes with native's bfloat4_b packer rule (gen_reshape::requant_bfp4_block). Each face-column half
    // of an atom (a face band) takes a whole face (16 rows) of image room, so every image region an output write
    // sources keeps the 16-byte NoC phase of its destination even when the band holds an odd number of valid rows.
    constexpr uint32_t kBfpBits = get_compile_time_arg_val(24);
    constexpr bool kBfp = kBfpBits != 0;
    constexpr bool kBfp4 = kBfpBits == 4;
    constexpr uint32_t kExpStageOff = get_compile_time_arg_val(25);
    constexpr uint32_t kExpImageOff = get_compile_time_arg_val(26);
    // Refinement 6b (TILE_READ_LANES): the image path's gather keeps up to kReadLanes read runs open at once, so
    // output face-rows that alternate between input pages (e.g. a W halving: consecutive output rows come from two
    // input tiles) still coalesce into one read per (page, contiguous face-row range). A run is staged and issued
    // when its lane is evicted (or at the end of the walk), so reads still overlap the walk; the copy entries,
    // recorded as run id << 16 | offset, are patched to staging addresses after the walk. kReadGapBytes: a run
    // reads through a gap of up to this many bytes of its page instead of opening a new run (a W doubling's
    // stride-2 face-rows: 2x bytes, half the requests). kReadLanes == 1: the single open run (pre-6b behaviour).
    constexpr uint32_t kReadLanes = get_compile_time_arg_val(27);
    constexpr uint32_t kReadGapBytes = get_compile_time_arg_val(28);
    static_assert(
        kReadLanes >= 1 && (kReadLanes == 1 || !kBfp || kFaceRowAligned), "read lanes: block-float face-rows");
    // Refinement 7, ttnn.reshape(..., pad_value=v): the output tiles' padding (rows past each image's last row, columns
    // past the last valid column) holds kPadBits (one element's bits, replicated to 32 bits for 2-byte elements)
    // instead of being left unspecified. Partial face-rows are completed in the image after the permute; whole padding
    // face-row ranges are written from a pad face (kPadFaceOff into the plan CB) by extra store-list entries.
    constexpr bool kPadFill = get_compile_time_arg_val(29) != 0;
    constexpr uint32_t kPadBits = get_compile_time_arg_val(30);
    constexpr uint32_t kPadFaceOff = get_compile_time_arg_val(31);
    static_assert(!kPadFill || (!kBfp && !kStoreDirect), "pad fill: image path, not bfloat8_b");
    constexpr auto in_args = TensorAccessorArgs<32>();
    constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

    constexpr uint32_t kFaceRowBytes = kBfp4 ? kFace / 2 : kFace * kElem;
    // Image rows a face-column half of n output rows occupies (n, or a whole face for bfloat4_b).
    auto img_rows = [](uint32_t n) __attribute__((always_inline)) -> uint32_t { return (kBfp4 && n != 0) ? kFace : n; };
    constexpr uint32_t kFaceBytes = kFace * kFaceRowBytes;
    constexpr uint32_t kExpBytes = kBfp ? 4 * kFace : 0;
    constexpr uint32_t kTileBytes = kExpBytes + 4 * kFaceBytes;
    static_assert(
        !kBfp || (kElem == 1 && !kStoreDirect && kAtomRows == kFace),
        "bfloat8_b: moves through the image, one face band of an output tile per atom");
    constexpr uint32_t kAtomsPerImage = (kHOut + kAtomRows - 1) / kAtomRows;
    constexpr uint32_t kAtomsPerCol = kBOut * kAtomsPerImage;
    // Consecutive output rows are kWOut apart in the stream; precomputed so the walk only adds.
    constexpr uint32_t kRowStepRows = kWOut / kWIn;
    constexpr uint32_t kRowStepCols = kWOut % kWIn;
    constexpr uint32_t kRowStepImages = kRowStepRows / kHIn;
    constexpr uint32_t kRowStepH = kRowStepRows % kHIn;
    static_assert((kDramAlign & (kDramAlign - 1)) == 0, "DRAM alignment must be a power of two");
    static_assert(kFaceRowBytes <= 0xFF, "plan entries hold a copy length in 8 bits");
    // lane_walk (perf round 2): the image path's face-row-aligned gather (not block-float) walks with closed-form
    // lanes. Output rows r and r + kP (kP = W_in / gcd) source the same input column kQ = W_out / gcd input rows apart,
    // so the rows of one residue class mod kP (a "lane") are one strided face-row sequence of the input. When a lane
    // needs a new run, its length is known in closed form (to the face / image end, and to the lane's last row in the
    // segment), so the run is staged and its read issued at once: one TensorAccessor address per run, no open-run
    // search, no run table, no patch pass; every other face-row of the lane is two adds. kQ == 2 runs read through the
    // skipped face-row (needs kReadGapBytes >= one face-row, which the host's lanes > 1 staging sizing provides).
    constexpr bool kCfWalk = kFaceRowAligned && !kBfp;
    constexpr uint32_t kGcdW = [] {
        uint32_t a = kWIn, b = kWOut;
        while (b != 0) {
            const uint32_t t = a % b;
            a = b;
            b = t;
        }
        return a;
    }();
    constexpr uint32_t kP = kWIn / kGcdW;
    constexpr uint32_t kQ = kWOut / kGcdW;
    constexpr uint32_t kMaxCfLanes = 32;
    constexpr bool kCfCoalesce =
        kCfWalk && kP <= kMaxCfLanes && (kQ == 1 || (kQ == 2 && kReadGapBytes >= kFaceRowBytes));
    constexpr uint32_t kCfLanes = kCfCoalesce ? kP : 1;
    constexpr uint32_t kCfStep = kQ * kFaceRowBytes;
    constexpr bool kCfRegLanes = kCfLanes <= 4;
    static_assert(((kFace - 1) * 2 + 1) * kFaceRowBytes <= NOC_MAX_BURST_SIZE, "lane_walk: a run is one packet");

    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t atom_begin = get_arg_val<uint32_t>(0);
    const uint32_t atom_end = atom_begin + get_arg_val<uint32_t>(1);
    // Face-column halves [half_lo, half_hi) of each atom this mover handles: [0, 2) = whole atoms; the sub-atom
    // split (Perf 1, two_mover_split) gives both movers of a core the same atoms and mover m the half [m, m + 1).
    const uint32_t half_lo = kHalfSplit ? get_arg_val<uint32_t>(2) : 0;
    const uint32_t half_hi = kHalfSplit ? get_arg_val<uint32_t>(3) : 2;

    const auto in = TensorAccessor(in_args, in_addr, kTileBytes);
    const auto out = TensorAccessor(out_args, out_addr, kTileBytes);
    const uint8_t noc = noc_index;

    const uint32_t stage_cb_base = get_write_ptr(cb_stage);
    const uint32_t image_cb_base = get_write_ptr(cb_image);

    if constexpr (kStoreDirect) {
        static_assert(
            !kStoreDirect || (kHOut == 1 && kFaceRowAligned && kHtOut == 1),
            "lean path: one row per output tile, face-rows");
        // Consecutive output rows (atoms of one tile column) are consecutive input rows: runs coalesce.
        constexpr bool kCoalesce = kWOut == kWIn;
        uint32_t stage_slot = 0;
        for (uint32_t a0 = atom_begin; a0 < atom_end; a0 += kBlockAtoms) {
            const uint32_t a1 = min_u32(a0 + kBlockAtoms, atom_end);
            const uint32_t stage_base = stage_cb_base + stage_slot * kStageSlotBytes;

            // Write list (in the plan CB): {staging src, dst NoC addr lo, hi} per output face-row, built between the
            // read issue and the read barrier so the write-side address math hides in the DRAM read latency.
            uint32_t* const wl_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_plan));
            uint32_t* wl = wl_base;
            // One pass over the block's read runs: issue == true reads them, false lists their face-row writes.
            auto runs = [&](const bool issue) __attribute__((always_inline)) {
                uint32_t cursor = stage_base;
                uint32_t a = a0;
                while (a < a1) {
                    const uint32_t tc = a / kBOut;
                    const uint32_t b0 = a - tc * kBOut;
                    const uint32_t seg_end = min_u32(a1, (tc + 1) * kBOut);
                    const uint32_t nrows = seg_end - a;
                    const uint32_t halves = kWOut - kTile * tc > kFace ? 2 : 1;
                    for (uint32_t half = half_lo; half < min_u32(halves, half_hi); ++half) {
                        const uint32_t stream = b0 * kWOut + kTile * tc + kFace * half;
                        const uint32_t r = stream / kWIn;
                        uint32_t c = stream - r * kWIn;
                        uint32_t in_b = r / kHIn;
                        uint32_t in_h = r - in_b * kHIn;
                        uint32_t run_page = kNoRun;
                        uint32_t run_off = 0;
                        uint32_t run_rows = 0;
                        uint32_t run_stage = 0;
                        uint32_t run_b = 0;
                        auto flush = [&]() __attribute__((always_inline)) {
                            if (issue) {
                                noc_async_read_one_packet(
                                    in.get_noc_addr(run_page, run_off, noc), run_stage, run_rows * kFaceRowBytes, noc);
                            } else {
                                for (uint32_t k = 0; k < run_rows; ++k) {
                                    const uint64_t dst =
                                        out.get_noc_addr((run_b + k) * kWtOut + tc, half * kFaceBytes, noc);
                                    wl[0] = run_stage + k * kFaceRowBytes;
                                    wl[1] = static_cast<uint32_t>(dst);
                                    wl[2] = static_cast<uint32_t>(dst >> 32);
                                    wl += 3;
                                }
                            }
                            cursor = run_stage + run_rows * kFaceRowBytes;
                        };
                        for (uint32_t i = 0; i < nrows; ++i) {
                            const uint32_t page = (in_b * kHtIn + in_h / kTile) * kWtIn + c / kTile;
                            const uint32_t fr_off = (2 * ((in_h % kTile) / kFace) + (c % kTile) / kFace) * kFaceBytes +
                                                    (in_h % kFace) * kFaceRowBytes;
                            if (kCoalesce && page == run_page && fr_off == run_off + run_rows * kFaceRowBytes) {
                                ++run_rows;
                            } else {
                                if (run_rows > 0) {
                                    flush();
                                }
                                run_stage = cursor + (((fr_off & (kDramAlign - 1)) - cursor) & (kDramAlign - 1));
                                run_page = page;
                                run_off = fr_off;
                                run_rows = 1;
                                run_b = b0 + i;
                            }
                            c += kRowStepCols;
                            uint32_t carry = 0;
                            if (c >= kWIn) {
                                c -= kWIn;
                                carry = 1;
                            }
                            in_h += kRowStepH + carry;
                            in_b += kRowStepImages;
                            if (in_h >= kHIn) {
                                in_h -= kHIn;
                                ++in_b;
                            }
                        }
                        flush();
                        ASSERT(cursor <= stage_base + kStageSlotBytes);
                    }
                    a = seg_end;
                }
            };

            {
                DeviceZoneScopedN("g6.gather");
                if (a0 != atom_begin) {
                    // The previous block's writes may still source this staging slot.
                    noc_async_writes_flushed(noc);
                }
                runs(true);
                runs(false);
            }
            {
                DeviceZoneScopedN("g6.await");
                noc_async_read_barrier(noc);
            }
            {
                DeviceZoneScopedN("g6.store");
                for (const uint32_t* e = wl_base; e != wl; e += 3) {
                    noc_async_write_one_packet(e[0], (static_cast<uint64_t>(e[2]) << 32) | e[1], kFaceRowBytes, noc);
                }
            }
            stage_slot = stage_slot + 1 == kStageDepth ? 0 : stage_slot + 1;
        }
        {
            DeviceZoneScopedN("g6.drain");
            noc_async_write_barrier(noc);
        }
        return;
    }

    // Store-list entries per output tile: <= 4 merged write runs, + 2 exponent rows (bfloat8_b), + 4 padding runs (pad
    // fill).
    constexpr uint32_t kSlEntries = 4 + (kBfp ? 2 : 0) + (kPadFill ? 4 : 0);
    // Pad fill: the last tile column's partial face-column half and its valid element count (kPartialN < kFace: the
    // face-rows of that half end in padding elements); the valid rows of an image's last tile row.
    constexpr uint32_t kLastColLeft = kWOut - kTile * (kWtOut - 1);
    constexpr uint32_t kPartialHalf = (kLastColLeft - 1) / kFace;
    constexpr uint32_t kPartialN = kLastColLeft - kFace * kPartialHalf;
    constexpr uint32_t kLastRowHi = (kHOut - 1) % kTile + 1;
    const uint32_t pad_face = get_write_ptr(cb_plan) + kPadFaceOff;
    if constexpr (kPadFill) {
        // One face-row of the pad value by the CPU, doubled to a whole face by local NoC copies.
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pad_face);
        for (uint32_t w = 0; w < kFaceRowBytes / 4; ++w) {
            p[w] = kPadBits;
        }
        gen_reshape::fence_image(pad_face + kFaceRowBytes - 1);
        for (uint32_t rows = 1; rows < kFace; rows *= 2) {
            noc_async_write(pad_face, get_noc_addr(pad_face + rows * kFaceRowBytes, noc), rows * kFaceRowBytes, noc);
            noc_async_write_barrier(noc);
        }
    }

    // Plan page: kMaxCopies copy entries {src L1 addr, (image offset << 8) | bytes}, then the tile table
    // {output page, image offset, lo | hi << 8 | halves << 16, unused} with one entry per output tile.
    volatile tt_l1_ptr uint32_t* copies = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_plan));
    volatile tt_l1_ptr uint32_t* tiles = copies + 2 * kMaxCopies;
    // lean_pre_all: the image path's store list follows the tile table (<= 4 write runs per output tile).
    uint32_t* const sl_base =
        reinterpret_cast<uint32_t*>(get_write_ptr(cb_plan) + (2 * kMaxCopies + 4 * kBlockAtoms) * 4);
    // bfloat8_b: exponent copies {src, dst} (absolute L1 addresses) after the store list (<= 6 writes per tile).
    uint32_t* const ecopies = sl_base + 4 * kSlEntries * kBlockAtoms;
    // Read lanes: the block's run table {staging addr} (one entry per run, <= kMaxCopies) after the store list
    // (<= 4 entries per tile) and, block-float face-row copies (Refinement 13), after the exponent copies.
    volatile tt_l1_ptr uint32_t* const run_tab =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ecopies + (kBfp ? 2 * kMaxCopies : 0));

    uint32_t stage_slot = 0;
    uint32_t image_slot = 0;
    for (uint32_t a0 = atom_begin; a0 < atom_end; a0 += kBlockAtoms) {
        const uint32_t a1 = min_u32(a0 + kBlockAtoms, atom_end);
        const uint32_t stage_base = stage_cb_base + stage_slot * kStageSlotBytes;
        const uint32_t image_base = image_cb_base + image_slot * kImageSlotBytes;
        uint32_t num_copies = 0;
        uint32_t num_tiles = 0;
        uint32_t* sl = sl_base;
        uint32_t* ec = ecopies;

        {
            DeviceZoneScopedN("g6.gather");
            // Open read run: [run_src_off, run_src_end) of input page run_page, landing at run_stage.
            uint32_t run_page = kNoRun;
            uint32_t run_src_off = 0;
            uint32_t run_src_end = 0;
            uint32_t run_stage = stage_base;
            uint64_t run_noc_addr = 0;

            auto close_run = [&]() {
                if (run_page != kNoRun) {
                    noc_async_read(run_noc_addr, run_stage, run_src_end - run_src_off, noc);
                }
            };

            // Read lanes (kReadLanes > 1): open runs {page, [off, end), run id}; a miss evicts the oldest lane.
            uint32_t lane_page[kReadLanes];
            uint32_t lane_off[kReadLanes];
            uint32_t lane_end[kReadLanes];
            uint32_t lane_id[kReadLanes];
            for (uint32_t l = 0; l < kReadLanes; ++l) {
                lane_page[l] = kNoRun;
            }
            uint32_t num_runs = 0;
            uint32_t victim = 0;
            uint32_t lane_cursor = stage_base;
            // Stage (phase-aligned to its source) and issue a lane's run; its staging address goes to the run table.
            auto finalize_lane = [&](uint32_t l) __attribute__((always_inline)) {
                if (lane_page[l] != kNoRun) {
                    const uint64_t addr = in.get_noc_addr(lane_page[l], lane_off[l], noc);
                    const uint32_t phase = static_cast<uint32_t>(addr) & (kDramAlign - 1);
                    const uint32_t stage = lane_cursor + ((phase - lane_cursor) & (kDramAlign - 1));
                    const uint32_t bytes = lane_end[l] - lane_off[l];
                    noc_async_read(addr, stage, bytes, noc);
                    run_tab[lane_id[l]] = stage;
                    lane_cursor = stage + bytes;
                    ASSERT(lane_cursor <= stage_base + (kBfp ? kExpStageOff : kStageSlotBytes));
                }
            };
            // Run-relative source (run id << 16 | offset) of the input face-row at (page, fr_off).
            auto lane_face_row = [&](uint32_t page, uint32_t fr_off) __attribute__((always_inline)) -> uint32_t {
                for (uint32_t l = 0; l < kReadLanes; ++l) {
                    if (page == lane_page[l] && fr_off >= lane_off[l] && fr_off < lane_end[l]) {
                        return (lane_id[l] << 16) | (fr_off - lane_off[l]);
                    }
                }
                for (uint32_t l = 0; l < kReadLanes; ++l) {
                    if (page == lane_page[l] && fr_off >= lane_end[l] && fr_off - lane_end[l] <= kReadGapBytes) {
                        lane_end[l] = fr_off + kFaceRowBytes;
                        return (lane_id[l] << 16) | (fr_off - lane_off[l]);
                    }
                }
                const uint32_t l = victim;
                victim = victim + 1 == kReadLanes ? 0 : victim + 1;
                finalize_lane(l);
                lane_page[l] = page;
                lane_off[l] = fr_off;
                lane_end[l] = fr_off + kFaceRowBytes;
                lane_id[l] = num_runs++;
                return lane_id[l] << 16;
            };

            // Staging address of the input face-row at (page, fr_off): reused when the open run holds it,
            // appended when it is the next face-row of the run's page, else read by a new run whose
            // staging address matches the source address modulo the DRAM read alignment.
            auto stage_face_row = [&](uint32_t page, uint32_t fr_off) -> uint32_t {
                if (page == run_page && fr_off >= run_src_off && fr_off < run_src_end) {
                    return run_stage + (fr_off - run_src_off);
                }
                if (page == run_page && fr_off == run_src_end) {
                    run_src_end += kFaceRowBytes;
                    return run_stage + (fr_off - run_src_off);
                }
                const uint32_t cursor = run_page == kNoRun ? stage_base : run_stage + (run_src_end - run_src_off);
                close_run();
                run_noc_addr = in.get_noc_addr(page, fr_off, noc);
                const uint32_t phase = static_cast<uint32_t>(run_noc_addr) & (kDramAlign - 1);
                run_stage = cursor + ((phase - cursor) & (kDramAlign - 1));
                run_page = page;
                run_src_off = fr_off;
                run_src_end = fr_off + kFaceRowBytes;
                ASSERT(run_stage + kFaceRowBytes <= stage_base + (kBfp ? kExpStageOff : kStageSlotBytes));
                return run_stage;
            };

            // bfloat8_b: the same run machinery for the sources' 16-byte face exponent rows, in their own staging
            // region (consecutive copies of one source face column read one exponent row; runs never interleave
            // with the mantissa runs).
            uint32_t erun_page = kNoRun;
            uint32_t erun_src_off = 0;
            uint32_t erun_src_end = 0;
            uint32_t erun_stage = stage_base + kExpStageOff;
            uint64_t erun_noc_addr = 0;
            auto close_erun = [&]() {
                if (kBfp && erun_page != kNoRun) {
                    noc_async_read(erun_noc_addr, erun_stage, erun_src_end - erun_src_off, noc);
                }
            };
            auto stage_exp_row = [&](uint32_t page, uint32_t er_off) -> uint32_t {
                if (page == erun_page && er_off >= erun_src_off && er_off < erun_src_end) {
                    return erun_stage + (er_off - erun_src_off);
                }
                if (page == erun_page && er_off == erun_src_end) {
                    erun_src_end += kFace;
                    return erun_stage + (er_off - erun_src_off);
                }
                const uint32_t cursor =
                    erun_page == kNoRun ? stage_base + kExpStageOff : erun_stage + (erun_src_end - erun_src_off);
                close_erun();
                erun_noc_addr = in.get_noc_addr(page, er_off, noc);
                const uint32_t phase = static_cast<uint32_t>(erun_noc_addr) & (kDramAlign - 1);
                erun_stage = cursor + ((phase - cursor) & (kDramAlign - 1));
                erun_page = page;
                erun_src_off = er_off;
                erun_src_end = er_off + kFace;
                ASSERT(erun_stage + kFace <= stage_base + kStageSlotBytes);
                return erun_stage;
            };

            uint32_t image_off = 0;
            uint32_t a = a0;
            while (a < a1) {
                // Column segment: the block's atoms in output tile column tc are consecutive output rows.
                const uint32_t tc = a / kAtomsPerCol;
                const uint32_t q_first = a % kAtomsPerCol;
                const uint32_t seg_end = min_u32(a1, (tc + 1) * kAtomsPerCol);
                const uint32_t q_last = q_first + (seg_end - a) - 1;
                const uint32_t row_begin = (q_first / kAtomsPerImage) * kHOut + (q_first % kAtomsPerImage) * kAtomRows;
                const uint32_t row_end =
                    (q_last / kAtomsPerImage) * kHOut + min_u32(kHOut, (q_last % kAtomsPerImage + 1) * kAtomRows);
                const uint32_t col_left = kWOut - kTile * tc;
                const uint32_t halves = col_left > kFace ? 2 : 1;

                // Output tile entries of the segment, with each tile's compacted image region.
                const uint32_t seg_first_tile = num_tiles;
                {
                    uint32_t b = row_begin / kHOut;
                    uint32_t h = row_begin % kHOut;
                    uint32_t rows_left = row_end - row_begin;
                    while (rows_left > 0) {
                        const uint32_t lo = h % kTile;
                        const uint32_t rows = min_u32(min_u32(kTile - lo, kHOut - h), rows_left);
                        const uint32_t hi = lo + rows;
                        // An atom never straddles an output tile, so a block has at most kBlockAtoms tiles.
                        ASSERT(num_tiles < kBlockAtoms);
                        volatile tt_l1_ptr uint32_t* t = tiles + 4 * num_tiles;
                        t[0] = (b * kHtOut + h / kTile) * kWtOut + tc;
                        t[1] = image_off;
                        t[2] = lo | (hi << 8) | (halves << 16);
                        ++num_tiles;
                        image_off += halves * img_rows(rows) * kFaceRowBytes;
                        h += rows;
                        rows_left -= rows;
                        if (h == kHOut) {
                            h = 0;
                            ++b;
                        }
                    }
                }
                ASSERT(image_off <= kImageSlotBytes);

                // Face-column walk: all rows of half 0, then all rows of half 1, so consecutive output
                // face-rows of one face column pull consecutive face-rows of one input face column.
                for (uint32_t half = half_lo; half < min_u32(halves, half_hi); ++half) {
                    const uint32_t n = min_u32(kFace, col_left - kFace * half);
                    const uint64_t stream = static_cast<uint64_t>(row_begin) * kWOut + kTile * tc + kFace * half;
                    const uint32_t r = static_cast<uint32_t>(stream / kWIn);
                    uint32_t c = static_cast<uint32_t>(stream % kWIn);
                    uint32_t in_b = r / kHIn;
                    uint32_t in_h = r % kHIn;
                    // lane_walk state: per lane, face-rows left in its issued run and the staging address of the next.
                    uint32_t cf_rem[kCfLanes];
                    uint32_t cf_next[kCfLanes];
                    for (uint32_t l = 0; l < kCfLanes; ++l) {
                        cf_rem[l] = 0;
                    }
                    uint32_t cf_lane = 0;
                    uint32_t cf_i = 0;  // the current row's index in the segment
                    const uint32_t cf_rows = row_end - row_begin;

                    for (uint32_t ti = seg_first_tile; ti < num_tiles; ++ti) {
                        volatile tt_l1_ptr uint32_t* t = tiles + 4 * ti;
                        const uint32_t lo = t[2] & 0xFF;
                        const uint32_t hi = (t[2] >> 8) & 0xFF;
                        const uint32_t n0 = lo < kFace ? min_u32(hi, kFace) - lo : 0;
                        const uint32_t n1 = hi > kFace ? hi - max_u32(lo, kFace) : 0;
                        const uint32_t top_dst = t[1] + half * img_rows(n0) * kFaceRowBytes;
                        const uint32_t bot_dst = t[1] + (halves * img_rows(n0) + half * img_rows(n1)) * kFaceRowBytes;
                        const uint32_t bot_lo = max_u32(lo, kFace);

                        for (uint32_t rho = lo; rho < hi; ++rho) {
                            const uint32_t dst = rho < kFace ? top_dst + (rho - lo) * kFaceRowBytes
                                                             : bot_dst + (rho - bot_lo) * kFaceRowBytes;

                            if constexpr (kCfWalk) {
                                // Lane state: with kCfRegLanes the arrays rotate so index 0 is always the current
                                // row's lane (every index a constant after unrolling: the state stays in registers).
                                const uint32_t l = kCfRegLanes ? 0 : cf_lane;
                                uint32_t src;
                                if (cf_rem[l] != 0) {
                                    src = cf_next[l];
                                    cf_next[l] = src + kCfStep;
                                    --cf_rem[l];
                                } else {
                                    // Source of segment row cf_i in closed form (32-bit: cf_i * min(W_in, W_out) is
                                    // bounded by the block's elements).
                                    const uint32_t cc = c + cf_i * kRowStepCols;
                                    const uint32_t dr = cf_i * kRowStepRows + cc / kWIn;
                                    const uint32_t sc = cc % kWIn;
                                    const uint32_t hh = in_h + dr;
                                    const uint32_t sb = in_b + hh / kHIn;
                                    const uint32_t sh = hh % kHIn;
                                    const uint32_t page = (sb * kHtIn + sh / kTile) * kWtIn + sc / kTile;
                                    const uint32_t fr_off =
                                        (2 * ((sh % kTile) / kFace) + (sc % kTile) / kFace) * kFaceBytes +
                                        (sh % kFace) * kFaceRowBytes;
                                    uint32_t nrun = 1;
                                    if constexpr (kCfCoalesce) {
                                        const uint32_t span = min_u32(kFace - sh % kFace, kHIn - sh);
                                        nrun = min_u32((cf_rows - cf_i + kP - 1) / kP, (span - 1) / kQ + 1);
                                    }
                                    const uint64_t addr = in.get_noc_addr(page, fr_off, noc);
                                    const uint32_t phase = static_cast<uint32_t>(addr) & (kDramAlign - 1);
                                    src = lane_cursor + ((phase - lane_cursor) & (kDramAlign - 1));
                                    const uint32_t bytes = ((nrun - 1) * kQ + 1) * kFaceRowBytes;
                                    noc_async_read_one_packet(addr, src, bytes, noc);
                                    lane_cursor = src + bytes;
                                    ASSERT(lane_cursor <= stage_base + kStageSlotBytes);
                                    cf_next[l] = src + kCfStep;
                                    cf_rem[l] = nrun - 1;
                                }
                                ASSERT(num_copies < kMaxCopies);
                                copies[2 * num_copies] = src;
                                copies[2 * num_copies + 1] = (dst << 8) | kFaceRowBytes;
                                ++num_copies;
                                if constexpr (kCfRegLanes && kCfLanes > 1) {
                                    const uint32_t r0 = cf_rem[0];
                                    const uint32_t x0 = cf_next[0];
#pragma GCC unroll 4
                                    for (uint32_t q = 0; q + 1 < kCfLanes; ++q) {
                                        cf_rem[q] = cf_rem[q + 1];
                                        cf_next[q] = cf_next[q + 1];
                                    }
                                    cf_rem[kCfLanes - 1] = r0;
                                    cf_next[kCfLanes - 1] = x0;
                                } else if constexpr (kCfLanes > 1) {
                                    cf_lane = cf_lane + 1 == kCfLanes ? 0 : cf_lane + 1;
                                }
                                ++cf_i;
                            } else {
                                // Pieces of this output face-row: each stays inside one input face-row and
                                // inside the logical input row, so input padding is never copied.
                                uint32_t pb = in_b;
                                uint32_t ph = in_h;
                                uint32_t pc = c;
                                uint32_t k = 0;
                                while (true) {
                                    const uint32_t c_in_fr = pc % kFace;
                                    const uint32_t len =
                                        kFaceRowAligned ? kFace : min_u32(min_u32(n - k, kFace - c_in_fr), kWIn - pc);
                                    const uint32_t page = (pb * kHtIn + ph / kTile) * kWtIn + pc / kTile;
                                    const uint32_t in_face = 2 * ((ph % kTile) / kFace) + (pc % kTile) / kFace;
                                    const uint32_t fr_off =
                                        kExpBytes + in_face * kFaceBytes + (ph % kFace) * kFaceRowBytes;
                                    const uint32_t src =
                                        (kReadLanes > 1 ? lane_face_row(page, fr_off) : stage_face_row(page, fr_off)) +
                                        c_in_fr * kElem;
                                    if constexpr (kBfp) {
                                        const uint32_t out_face = 2 * (rho / kFace) + half;
                                        ec[0] = stage_exp_row(page, in_face * kFace) + ph % kFace;
                                        ec[1] =
                                            image_base + kExpImageOff + ti * kExpBytes + out_face * kFace + rho % kFace;
                                        ec += 2;
                                    }
                                    ASSERT(num_copies < kMaxCopies);
                                    if constexpr (kBfp4 && !kFaceRowAligned) {  // nibble addresses (src: c_in_fr *
                                                                                // kElem = c)
                                        copies[2 * num_copies] = 2 * (src - c_in_fr) + c_in_fr;
                                        copies[2 * num_copies + 1] = ((2 * dst + k) << 8) | len;
                                    } else {
                                        copies[2 * num_copies] = src;
                                        copies[2 * num_copies + 1] =
                                            ((dst + k * kElem) << 8) | (len * kFaceRowBytes / kFace);
                                    }
                                    ++num_copies;
                                    if (kFaceRowAligned) {
                                        break;
                                    }
                                    k += len;
                                    if (k == n) {
                                        break;
                                    }
                                    pc += len;
                                    if (pc == kWIn) {
                                        pc = 0;
                                        if (++ph == kHIn) {
                                            ph = 0;
                                            ++pb;
                                        }
                                    }
                                }
                            }  // !kCfWalk

                            if constexpr (kCfWalk) {
                                continue;  // lane_walk: sources in closed form at run opens, no per-row stepping
                            }
                            c += kRowStepCols;
                            uint32_t carry = 0;
                            if (c >= kWIn) {
                                c -= kWIn;
                                carry = 1;
                            }
                            in_h += kRowStepH + carry;
                            in_b += kRowStepImages;
                            if (in_h >= kHIn) {
                                in_h -= kHIn;
                                ++in_b;
                            }
                        }
                    }
                }
                a = seg_end;
            }
            if constexpr (kCfWalk) {
                // lane_walk: every run was issued when opened; copy entries already hold staging addresses.
            } else if constexpr (kReadLanes > 1) {
                // Issue the still-open runs, then point the copy entries at their staging bytes (the patch hides in
                // the read latency).
                for (uint32_t l = 0; l < kReadLanes; ++l) {
                    finalize_lane(l);
                }
                for (uint32_t i = 0; i < num_copies; ++i) {
                    const uint32_t src = copies[2 * i];
                    copies[2 * i] = run_tab[src >> 16] + (src & 0xFFFF);
                }
            } else {
                close_run();
            }
            close_erun();
            {
                // Store list, built in the read shadow: {image src, dst NoC addr lo, hi, bytes} per merged write run.
                // Per output tile, regions f0 f1 f2 f3 in DRAM byte order (f1 / f3 only with two halves),
                // merged into one write whenever byte-contiguous in the page.
                for (uint32_t ti = 0; ti < num_tiles; ++ti) {
                    volatile tt_l1_ptr uint32_t* t = tiles + 4 * ti;
                    const uint32_t page = t[0];
                    uint32_t img = image_base + t[1];
                    const uint32_t lo = t[2] & 0xFF;
                    const uint32_t hi = (t[2] >> 8) & 0xFF;
                    const uint32_t halves = t[2] >> 16;
                    const uint32_t n0 = lo < kFace ? min_u32(hi, kFace) - lo : 0;
                    const uint32_t n1 = hi > kFace ? hi - max_u32(lo, kFace) : 0;
                    const uint32_t bot_row = max_u32(lo, kFace) - kFace;

                    uint32_t run_off = 0;
                    uint32_t run_len = 0;
                    uint32_t run_img = img;
                    for (uint32_t face = 0; face < 4; ++face) {
                        const uint32_t face_half = face & 1;
                        if (face_half >= halves) {
                            continue;
                        }
                        const uint32_t rows = face < 2 ? n0 : n1;
                        if (rows == 0) {
                            continue;
                        }
                        if (face_half < half_lo || face_half >= half_hi) {  // the partner mover's half
                            img += img_rows(rows) * kFaceRowBytes;
                            continue;
                        }
                        const uint32_t off = kExpBytes + face * kFaceBytes + (face < 2 ? lo : bot_row) * kFaceRowBytes;
                        const uint32_t len = rows * kFaceRowBytes;
                        if (run_len > 0 && off == run_off + run_len) {
                            run_len += len;
                        } else {
                            if (run_len > 0) {
                                {
                                    const uint64_t dst = out.get_noc_addr(page, run_off, noc);
                                    sl[0] = run_img;
                                    sl[1] = static_cast<uint32_t>(dst);
                                    sl[2] = static_cast<uint32_t>(dst >> 32);
                                    sl[3] = run_len;
                                    sl += 4;
                                }
                            }
                            run_off = off;
                            run_len = len;
                            run_img = img;
                        }
                        img += img_rows(rows) * kFaceRowBytes;
                    }
                    if (run_len > 0) {
                        const uint64_t dst = out.get_noc_addr(page, run_off, noc);
                        sl[0] = run_img;
                        sl[1] = static_cast<uint32_t>(dst);
                        sl[2] = static_cast<uint32_t>(dst >> 32);
                        sl[3] = run_len;
                        sl += 4;
                    }
                    if constexpr (kPadFill) {
                        // Padding of this tile owned by this mover: the face-column half past the last valid column
                        // (its rows lo..hi; the half-0 mover owns it) and, when the tile holds its image's last row,
                        // the rows past it, from the pad face.
                        const bool pad_rows =
                            kLastRowHi < kTile && hi == kLastRowHi && (page / kWtOut) % kHtOut == kHtOut - 1;
                        for (uint32_t face = 0; face < 4; ++face) {
                            const uint32_t fh = face & 1;
                            const bool owned = fh >= halves ? half_lo == 0 : (fh >= half_lo && fh < half_hi);
                            if (!owned) {
                                continue;
                            }
                            const uint32_t r0 = fh >= halves ? lo : hi;
                            const uint32_t r1 = pad_rows ? kTile : hi;
                            const uint32_t face_base = face < 2 ? 0 : kFace;
                            const uint32_t fr0 = max_u32(r0, face_base);
                            const uint32_t fr1 = min_u32(r1, face_base + kFace);
                            if (fr0 >= fr1) {
                                continue;
                            }
                            const uint64_t dst =
                                out.get_noc_addr(page, face * kFaceBytes + (fr0 - face_base) * kFaceRowBytes, noc);
                            sl[0] = pad_face;
                            sl[1] = static_cast<uint32_t>(dst);
                            sl[2] = static_cast<uint32_t>(dst >> 32);
                            sl[3] = (fr1 - fr0) * kFaceRowBytes;
                            sl += 4;
                        }
                    }
                    if constexpr (kBfp) {
                        // The exponent row of every face this mover filled (its rows past the tile's last valid row
                        // are tile padding, owned by this atom too).
                        for (uint32_t face = 0; face < 4; ++face) {
                            const uint32_t face_half = face & 1;
                            if (face_half >= halves || face_half < half_lo || face_half >= half_hi ||
                                (face < 2 ? n0 : n1) == 0) {
                                continue;
                            }
                            const uint64_t dst = out.get_noc_addr(page, face * kFace, noc);
                            sl[0] = image_base + kExpImageOff + ti * kExpBytes + face * kFace;
                            sl[1] = static_cast<uint32_t>(dst);
                            sl[2] = static_cast<uint32_t>(dst >> 32);
                            sl[3] = kFace;
                            sl += 4;
                        }
                    }
                }
            }
        }

        {
            DeviceZoneScopedN("g6.await");
            noc_async_read_barrier(noc);
        }

        {
            DeviceZoneScopedN("g6.permute");
            if constexpr (kBfp4 && !kFaceRowAligned) {
                // Refinement 13: bfloat4_b element-run pieces, re-quantized (truncating, as native's packer does).
                gen_reshape::requant_bfp4_block(copies, ecopies, num_copies, image_base, noc);
            } else if constexpr (kBfp && !kFaceRowAligned) {
                // Refinement 6c: element-run pieces re-quantize under each output face-row's new shared exponent.
                gen_reshape::requant_bfp8_block<kFaceRowBytes>(copies, ecopies, num_copies, image_base, noc);
            } else {
                gen_reshape::permute_block<kElem, kFaceRowAligned ? kFaceRowBytes / 4 : 0>(
                    copies, num_copies, image_base, noc);
            }
            if constexpr (kPadFill && kPartialN < kFace) {
                // The padding elements of the last tile column's partial face-rows (the permute wrote the valid ones).
                if (kPartialHalf >= half_lo && kPartialHalf < half_hi) {
                    uint32_t last = image_base;
                    for (uint32_t ti = 0; ti < num_tiles; ++ti) {
                        volatile tt_l1_ptr uint32_t* t = tiles + 4 * ti;
                        if (t[0] % kWtOut != kWtOut - 1) {
                            continue;
                        }
                        const uint32_t lo = t[2] & 0xFF;
                        const uint32_t hi = (t[2] >> 8) & 0xFF;
                        const uint32_t halves = t[2] >> 16;
                        const uint32_t n0 = lo < kFace ? min_u32(hi, kFace) - lo : 0;
                        const uint32_t n1 = hi > kFace ? hi - max_u32(lo, kFace) : 0;
                        const uint32_t bot_lo = max_u32(lo, kFace);
                        for (uint32_t rho = lo; rho < hi; ++rho) {
                            const uint32_t off =
                                rho < kFace ? t[1] + (kPartialHalf * n0 + rho - lo) * kFaceRowBytes
                                            : t[1] + (halves * n0 + kPartialHalf * n1 + rho - bot_lo) * kFaceRowBytes;
                            const uint32_t first = image_base + off + kPartialN * kElem;
                            if constexpr (kElem == 4) {
                                volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(first);
                                for (uint32_t e = 0; e < kFace - kPartialN; ++e) {
                                    d[e] = kPadBits;
                                }
                            } else {
                                volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(first);
                                for (uint32_t e = 0; e < kFace - kPartialN; ++e) {
                                    d[e] = static_cast<uint16_t>(kPadBits);
                                }
                            }
                            last = first + (kFace - kPartialN) * kElem - 1;
                        }
                    }
                    gen_reshape::fence_image(last);
                }
            }
            if constexpr (kBfp && kFaceRowAligned) {
                uint32_t last = image_base;
                for (const uint32_t* e = ecopies; e != ec; e += 2) {
                    *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(e[1]) =
                        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(e[0]);
                    last = e[1];
                }
                gen_reshape::fence_image(last);
            }
        }

        {
            DeviceZoneScopedN("g6.store");
            for (const uint32_t* e = sl_base; e != sl; e += 4) {
                noc_async_write(e[0], (static_cast<uint64_t>(e[2]) << 32) | e[1], e[3], noc);
            }
        }

        stage_slot = stage_slot + 1 == kStageDepth ? 0 : stage_slot + 1;
        image_slot = image_slot + 1 == kImageDepth ? 0 : image_slot + 1;
    }

    {
        DeviceZoneScopedN("g6.drain");
        noc_async_write_barrier(noc);
    }
}
