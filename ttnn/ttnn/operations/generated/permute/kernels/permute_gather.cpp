// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// permute gather: the TileColumnGather regime. TILE calls whose M tile is the input tile (q = H, p[3] = 2) and whose
// transposed rows are scattered (p[2] != 3), with one or two valid input columns (the host's selection,
// regimes.select_regime): no compute kernel and no ring.
//
// One data-movement kernel of T threads. The unit is an input tile; hart t takes every T-th tile of its cluster's
// two lists:
//   own    (an L1 input whose banks are all on engaged clusters, CT own_path) the tiles in this cluster's own L1
//          bank(s), gathered in place, no NoC read. The cluster finds its bank(s) itself: page j of an interleaved
//          buffer lives in bank j mod NUM_L1_BANKS, and a bank is this cluster's when the bank table's NoC
//          coordinates are its own.
//   extra  (CT extra_path: a DRAM input, or L1 banks the host cannot put on engaged clusters) a contiguous range of
//          tiles: the faces that hold the valid columns are read into a slot of the scratchpad, then gathered there.
// For each valid input column c, the 32 values of the column (one per tile row, 32 B apart in TILE face layout) are
// regrouped by the hart's own loads and stores into a 64-B staging row of the scratchpad: the transposed row, whose
// halves are the output face rows (row_out, 0) and (row_out, 1). Each half goes out in one NoC write of 32 B, as
// TileSlabTranspose's scatter writes; a half of only input padding rows is not moved (the input's padding never
// becomes an element of the output).
//
// Caches. The NoC (or the host) writes tiles into L1 behind the data-movement cores' caches, which do not snoop it:
// the hart's whole L1 D$ is written back and dropped once at the start, and the L2's copies of the lines a tile's
// loads touch are dropped before them (one fence pair a tile); a slot of the scratchpad that held another tile has
// its lines dropped from the L1 D$ too. The staging rows are stored through the caches and written back to L1
// (flush_l2_cache_range) before the NoC reads them, and reused after STAGE_SLOTS of them once the hart's writes have
// left L1. On YOLOv8l's (1,4,8400,1) dims (0,3,1,2) call this path measured faster than TileSlabTranspose, than
// loads through L1's uncached alias (served one at a time), and than each value written straight to the output by a
// 2-B NoC write. A hart's D$ misses are served one at a time, harts do not contend, and code size costs: the DM I$
// is 4 KiB, so only the lists a call uses are built (own_path, extra_path).
//
// Transaction ids: hart t tags every transfer trid_base + t (its own count; nothing else waits on it). One barrier
// on it at the end, and the tag is handed back as the last statements.
//
// Raw dataflow API and the cores' cache operations: no kernel-lib helper regroups elements by a core's loads and
// stores or keeps the data-movement caches coherent with the NoC; the page address of every write is taken once per
// column (Noc::async_write with a page id looks the page up on every write).

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/scratchpad.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

namespace {

constexpr uint32_t T = get_arg(args::gather_threads);
constexpr uint32_t stage_slots = get_arg(args::stage_slots);  // 64-B staging rows per hart before a flush
constexpr uint32_t read_slots = get_arg(args::read_slots);    // tile slots per hart (extra tiles)
constexpr bool own_path = get_arg(args::own_path);
constexpr bool extra_path = get_arg(args::extra_path);
constexpr uint32_t num_pages = get_arg(args::num_pages);  // the input's pages (tiles)

// Input page grid (S0, S1, Ht, Wt): page j = ((c0 * S1 + c1) * Ht + qt) * Wt + wt.
constexpr uint32_t s1 = get_arg(args::s1);
constexpr uint32_t ht = get_arg(args::ht);
constexpr uint32_t wt = get_arg(args::wt);

// Output tile of (c0, c1, wt, qt) and column c: (c0 >> oshb1) ob1 + (c1 >> oshb2) ob2 + qt + (32 wt + c) ow, at
// row (c0 or c1, the one that is the output's H) % 32. As permute_program_artifacts.plan_call's TileSlabTranspose.
constexpr uint32_t ob1 = get_arg(args::ob1), ob2 = get_arg(args::ob2), ow = get_arg(args::ow);
constexpr uint32_t oshb1 = get_arg(args::oshb1), oshb2 = get_arg(args::oshb2);
constexpr uint32_t out_row_src = get_arg(args::out_row_src);
constexpr uint32_t s_q = get_arg(args::s_q), s_w = get_arg(args::s_w);

constexpr uint32_t tile_rows = get_arg(args::tile_rows);  // 32
constexpr uint32_t face_rows = get_arg(args::face_rows);  // 16
constexpr uint32_t face_bytes = get_arg(args::face_bytes);
constexpr uint32_t face_row_bytes = get_arg(args::face_row_bytes);
constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
constexpr uint32_t line_bytes = 64;                  // a DM cache line (L1 D$ and L2)
constexpr uint32_t row_bytes = 2 * face_row_bytes;  // one staging row: a transposed row, both halves
static_assert(get_arg(args::faces_per_row) == 2 && get_arg(args::elem_bytes) == 2 && face_rows == 16,
              "the regroup packs two 2-byte values a word (bfloat16, 32x32 tiles of 16x16 faces)");

constexpr uint32_t face_row_offset(uint32_t r, uint32_t f) {
    return ((r / face_rows) * 2 + f) * face_bytes + (r % face_rows) * face_row_bytes;
}

FORCE_INLINE void full_fence() { asm volatile("fence" ::: "memory"); }

// What a unit needs from its tile's page id.
struct Unit {
    uint32_t out_base, row_out, w0, valid_w, valid_q;
};

FORCE_INLINE Unit unit_of(uint32_t page) {
    const uint32_t c_wt = page % wt;
    uint32_t r = page / wt;
    const uint32_t c_qt = r % ht;
    r /= ht;
    const uint32_t c1 = r % s1;
    const uint32_t c0 = r / s1;
    Unit u;
    u.out_base = (c0 >> oshb1) * ob1 + (c1 >> oshb2) * ob2 + c_qt;
    u.row_out = (out_row_src == 1 ? c0 : c1) % tile_rows;
    u.w0 = c_wt * tile_rows;
    u.valid_w = s_w - u.w0 < tile_rows ? s_w - u.w0 : tile_rows;
    u.valid_q = s_q - c_qt * tile_rows;
    return u;
}

// The bytes of a half's faces that hold valid columns: face 2h (and 2h + 1 when a column past 15 is valid).
FORCE_INLINE uint32_t half_bytes(const Unit& u) { return (u.valid_w > face_rows ? 2 : 1) * face_bytes; }

FORCE_INLINE void drop_l2_lines(uint32_t addr, uint32_t bytes) {
    volatile uint64_t* inv = reinterpret_cast<volatile uint64_t*>(L2_INVALIDATE_ADDR);
    for (uint32_t a = addr & ~(line_bytes - 1); a < addr + bytes; a += line_bytes) {
        *inv = a;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t extra_start = get_arg(args::extra_start);
    const uint32_t extra_count = get_arg(args::extra_count);
    const uint32_t t = get_my_thread_id();
    const NocOptVals user_txn = {.trid = get_arg(args::trid_base) + t};

    const Scratchpad<uint8_t> pad(scratch::pad);
    Noc noc;
    const auto in_acc = TensorAccessor(tensor::input);
    const auto out_acc = TensorAccessor(tensor::output);

    const uint32_t pad_addr = static_cast<uint32_t>(local_mem::detail::AddressAccess::address(pad.local_mem()));
    const uint32_t stage_off = t * stage_slots * row_bytes;                                // offset in the pad
    const uint32_t read_off = T * stage_slots * row_bytes + t * read_slots * tile_bytes;  // offset in the pad
    flush_l1_dcache(0);  // this hart's whole L1 D$ written back and dropped, once: no line of it is stale after

    uint32_t slot = 0;  // the next staging row of this hart

    // The tile at L1 address `tile`: every valid column's 32 values regrouped into a 64-B staging row (its two halves
    // are the output face rows (row_out, 0) and (row_out, 1)), each half written to its output tile in one write.
    auto emit_tile = [&](const Unit& u, uint32_t tile) {
        const uint32_t halves = u.valid_q > face_rows ? 2 : 1;  // a half of only padding rows is not moved
        // The tile is in L1 behind the caches: drop the L2's copies of the lines the loads touch.
        full_fence();
        for (uint32_t h = 0; h < halves; ++h) {
            drop_l2_lines(tile + h * 2 * face_bytes, half_bytes(u));
        }
        full_fence();
        for (uint32_t c = 0; c < u.valid_w; c += 2) {  // a pair of columns shares a 32-bit word of every row
            if (slot + 2 > stage_slots) {
                noc.async_writes_flushed<NocOptions::TXN_ID>(user_txn);  // the staging rows have left L1
                slot = 0;
            }
            const bool pair = c + 1 < u.valid_w;
            const uint32_t row0 = pad_addr + stage_off + slot * row_bytes;
            for (uint32_t h = 0; h < halves; ++h) {
                const auto* in = reinterpret_cast<const uint32_t*>(
                    tile + (h * 2 + c / face_rows) * face_bytes + (c % face_rows) * 2);
                auto* out0 = reinterpret_cast<uint32_t*>(row0 + h * face_row_bytes);
                auto* out1 = reinterpret_cast<uint32_t*>(row0 + row_bytes + h * face_row_bytes);
                constexpr uint32_t stride = face_row_bytes / 4;  // words between two rows of a face
                uint32_t x[face_rows];
#pragma GCC unroll 16
                for (uint32_t r = 0; r < face_rows; ++r) {
                    x[r] = in[r * stride];
                }
                asm volatile("" ::: "memory");
#pragma GCC unroll 8
                for (uint32_t k = 0; k < face_rows / 2; ++k) {
                    out0[k] = (x[2 * k] & 0xFFFFu) | (x[2 * k + 1] << 16);
                    if (pair) {
                        out1[k] = (x[2 * k] >> 16) | (x[2 * k + 1] & 0xFFFF0000u);
                    }
                }
            }
            flush_l2_cache_range(row0, (pair ? 2 : 1) * row_bytes);  // the rows in L1 before the NoC reads them
            for (uint32_t k = 0; k < (pair ? 2u : 1u); ++k) {
                // The output page's address once for both halves (the accessor's page lookup is per call).
                const uint64_t dst =
                    out_acc.get_noc_addr(u.out_base + (u.w0 + c + k) * ow, face_row_offset(u.row_out, 0));
                for (uint32_t h = 0; h < halves; ++h) {
                    noc_async_write_one_packet_with_trid(
                        row0 + k * row_bytes + h * face_row_bytes, dst + h * face_bytes, face_row_bytes,
                        user_txn.trid, write_cmd_buf, noc.get_noc_id());
                }
            }
            slot += 2;
        }
    };

    // Own tiles: the pages of this cluster's L1 bank(s), one aligned page apart in the bank, gathered in place.
    if constexpr (own_path) {
        const uint32_t page_step = in_acc.get_aligned_page_size();
        const uint8_t noc_id = noc.get_noc_id();
        auto gather_bank = [&](uint32_t b) {
            const uint32_t count = (num_pages - b + NUM_L1_BANKS - 1) / NUM_L1_BANKS;
            if (t >= count) {
                return;
            }
            const uint64_t noc0 = in_acc.get_noc_addr(b);
            const uint32_t addr0 = static_cast<uint32_t>(noc0 & ((uint64_t(1) << NOC_ADDR_LOCAL_BITS) - 1));
            for (uint32_t k = t; k < count; k += T) {
                emit_tile(unit_of(b + k * NUM_L1_BANKS), addr0 + k * page_step);
            }
        };
        // This cluster's banks, as a mask. The bank table holds each bank's packed NoC coordinates: compare them with
        // this core's own, packed the same way, and confirm a match with the NoC's own check. Were nothing to match (a
        // packing this comparison does not know), every bank is checked with it instead, so no bank is ever missed.
        // One call site of the regroup: the DM I$ is 4 KiB, and a second inlined copy made the kernel slower.
        static_assert(NUM_L1_BANKS <= 64, "the banks of a cluster are a 64-bit mask");
        const uint32_t here = NOC_XY_ENCODING(my_x[noc_id], my_y[noc_id]);
        const uint32_t banks = num_pages < NUM_L1_BANKS ? num_pages : NUM_L1_BANKS;
        uint64_t mask = 0;
        for (uint32_t b = 0; b < banks; ++b) {
            if (interleaved_addr_gen::get_noc_xy<false>(b, noc_id) == here &&
                noc.is_local_addr(get_noc_addr_from_bank_id<false>(b, 0, noc_id))) {
                mask |= uint64_t(1) << b;
            }
        }
        for (uint32_t b = 0; mask == 0 && b < banks; ++b) {
            if (noc.is_local_addr(get_noc_addr_from_bank_id<false>(b, 0, noc_id))) {
                mask |= uint64_t(1) << b;
            }
        }
        while (mask) {
            const uint32_t b = __builtin_ctzll(mask);
            mask &= mask - 1;
            gather_bank(b);
        }
    }

    // Extra tiles: the faces with valid columns read into this hart's tile slots, read_slots tiles at a time.
    bool any_read = false;
    if constexpr (extra_path) {
        for (uint32_t k0 = t; k0 < extra_count; k0 += T * read_slots) {
            uint32_t n = 0;
            for (uint32_t k = k0; k < extra_count && n < read_slots; k += T, ++n) {
                const uint32_t page = extra_start + k;
                const Unit u = unit_of(page);
                const uint32_t dst = read_off + n * tile_bytes;
                for (uint32_t h = 0; h < (u.valid_q > face_rows ? 2u : 1u); ++h) {
                    noc.async_read<NocOptions::TXN_ID>(
                        in_acc, pad, half_bytes(u), {.page_id = page, .offset_bytes = h * 2 * face_bytes},
                        {.offset_bytes = dst + h * 2 * face_bytes}, user_txn);
                }
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            any_read = true;
            n = 0;
            for (uint32_t k = k0; k < extra_count && n < read_slots; k += T, ++n) {
                const uint32_t tile = pad_addr + read_off + n * tile_bytes;
                // The slot held another tile before: drop its lines from this hart's L1 D$ (emit_tile drops the L2's).
                full_fence();
                for (uint32_t a = tile; a < tile + tile_bytes; a += line_bytes) {
                    asm volatile("tt.cache.cflush.d.l1 %0" ::"r"(a) : "memory");
                }
                full_fence();
                emit_tile(unit_of(extra_start + k), tile);
            }
        }
    }

    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);  // every write landed before the kernel ends
    if (any_read) {
        noc_async_read_set_trid(0, noc.get_noc_id());
    }
    noc_async_write_set_trid(0, noc.get_noc_id());
}
