// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul writer: block operation `store_unit`.
//
// Writer hart w of W drains NEOs w, w+W, ... (C/W of them) through the STRIDED out ring, one entry each in strict
// rotation: the mirror of the reader. A NEO packs its unit's sub_block_m x sub_block_n tiles in row-major order
// (entry i*sub_block_n + j), so the hart's e-th turn at NEO t is tile (i, j) = (e / sn, e % sn) of t's unit.
// A unit a NEO recomputed in the last round (padding) is stored again to the same pages with the same bytes.
// Units are numbered in groups of round_m x round_n (a round of the shared regime; one unit in the per-NEO regime),
// groups in blocks of block_m_groups x block_n_groups (the multicast regime: a cluster's block; else an image): the
// reader's map.
//
// Implicit sync: each tagged write is one ring entry and the DM0 interrupt handler acks it.
//
// A resident result (out_resident): the out ring is the result's own shard on this cluster; the writer only retires
// it.
//
// A K split (SPLIT_K, a round's K cut over k_split clusters, one round each). A sender (slice s > 0) does not store:
// per NEO in rotation it takes the NEO's partial unit from partial_out and writes its tiles into the owner's
// partials_in, at the slots this NEO's partial unit s - 1 has there, then signals the owner's `split_arrived` once per
// NEO. Every cluster holds the same program's rings at the same L1 addresses, so the slots are those of the hart's own
// partials_in: its write pointer before any reserve is its first NEO's first slot, the NEO j * W further in its
// rotation sits j * W entries on (a STRIDED ring interleaves the NEOs' entries), and a NEO's entries are a stride
// apart. The owner (slice 0) waits until every sender NEO has signalled, posts the slots to its NEOs (they add them
// onto their own slice before the activation) and stores the results as above. Both partial rings use explicit sync
// (the host opts them out): every transfer here is tagged with the user id, or with the ring's for out_tiles.
//
// WIDEN_OUT (a float32 result under a 16-bit DEST): the out ring holds bfloat16 entries, which is every bit DEST had.
// widen_entry copies the next entry into one of this hart's widen_slots scratch slots as float32 (a bfloat16 is the
// high half of the float32 of the same value: exact) and frees the ring entry; the slot is then stored like the entry
// itself. A store from one slot is in flight while the next entry is widened into the other: the barrier before each
// store retires the previous one. The out ring is on explicit sync (the host opts it out) and every transfer carries
// the user id. No kernel-library helper converts formats on a data-movement core; the packer could (DEST to a float32
// ring), but the simulator does not implement a float32 pack from a 16-bit DEST.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/endpoints.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#if defined(SPLIT_K)
#include "api/semaphore.h"
#endif
#if defined(WIDEN_OUT)
#include "api/core_local_mem.h"
#include "api/scratchpad.h"
#endif

void kernel_main() {
    const uint32_t num_units = get_arg(args::num_units);
    const uint32_t first_unit = get_arg(args::first_unit);
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t sm = get_arg(args::sub_block_m);
    constexpr uint32_t sn = get_arg(args::sub_block_n);
    constexpr uint32_t m_blocks = get_arg(args::m_blocks);
    constexpr uint32_t n_blocks = get_arg(args::n_blocks);
    constexpr uint32_t Mt = get_arg(args::Mt);
    constexpr uint32_t Nt = get_arg(args::Nt);
    constexpr uint32_t rm = get_arg(args::round_m);
    constexpr uint32_t rn = get_arg(args::round_n);
    constexpr uint32_t gm_blocks = m_blocks / rm;
    constexpr uint32_t gn_blocks = n_blocks / rn;
    constexpr uint32_t bmg = get_arg(args::block_m_groups);  // rounds of a block along M (a cluster's, or the image's)
    constexpr uint32_t bng = get_arg(args::block_n_groups);
    constexpr uint32_t group = C / W;  // NEOs this hart drains
    static_assert(C % W == 0, "a writer hart must always drain the same NEOs");

    const uint32_t w_id = get_my_thread_id();
    const uint32_t rounds = (num_units + C - 1) / C;  // the same for every NEO of the cluster

    DataflowBuffer out(dfb::out_tiles);
    Noc noc;
    const auto acc_out = TensorAccessor(tensor::out);

    // A resident result (out_resident: the tiles of this cluster's result shard; 0: stored): the out ring is the
    // result's own shard on this cluster, which the NEO fills in page order. Nothing is stored; the writer retires the
    // shard's entries once the last unit is packed (explicit sync: the host opts the ring out of implicit sync), so
    // the program ends only when the shard is whole.
    constexpr uint32_t out_resident = get_arg(args::out_resident);
    if constexpr (out_resident != 0) {
        static_assert(out_resident == 0 || (W == 1 && C == 1), "a resident result is filled on plan (1, 1, 1)");
        out.wait_front(out_resident);
        out.pop_front(out_resident);
        return;
    }

#if defined(WIDEN_OUT)
    constexpr uint32_t widen_slots = get_arg(args::widen_slots);
    constexpr NocOptVals user_txn_w = {.trid = 0};
    Scratchpad<uint32_t> widened(scratch::widened);
    const uint32_t half_words = out.get_entry_size() / sizeof(uint32_t);  // two bfloat16 values a word
    const uint32_t wide_bytes = 2 * out.get_entry_size();
    const uint32_t first_slot = w_id * widen_slots * wide_bytes;  // this hart's slots, in bytes from the scratchpad
    [[maybe_unused]] const uint32_t widened_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(&widened[0]));
    uint32_t next_slot = 0;
#if defined(ARCH_QUASAR)
    constexpr uint32_t uncached_offset = MEM_L1_UNCACHED_BASE;  // DataflowBuffer::get_read_ptr()'s alias
#else
    constexpr uint32_t uncached_offset = 0;
#endif
    // widen_entry: the next out entry as float32 in the next slot; returns the slot's byte offset in the scratchpad.
    auto widen_entry = [&]() __attribute__((always_inline)) {
        const uint32_t offset = first_slot + next_slot * wide_bytes;
        next_slot = next_slot + 1 == widen_slots ? 0 : next_slot + 1;
        if constexpr (widen_slots == 1) {
            noc.async_write_barrier<NocOptions::TXN_ID>(user_txn_w);  // the slot's last store has landed
        }
        out.wait_front(1);
        {
            // Both sides through the data cache: the entry's cached alias (get_read_ptr() is the uncached one, whose
            // word loads are slow), invalidated on acquire, and the slot, flushed on release before the store reads it.
            const auto from = CoreLocalMem<const uint32_t>(out.get_read_ptr() - uncached_offset);
            auto from_lock = from.scoped_lock(half_words);
            const auto to = widened.local_mem() + offset / sizeof(uint32_t);
            auto to_lock = to.scoped_lock(2 * half_words);
            // 64-bit words (the DM harts are RV64; entries and slots are 16-B aligned): elements e0..e3 of a source
            // word (e0 lowest) become float32 words e_i << 16, two to a destination word.
            const uint64_t* src = reinterpret_cast<const uint64_t*>(&from[0]);
            uint64_t* dst = reinterpret_cast<uint64_t*>(&to[0]);
            for (uint32_t q = 0; q < half_words / 2; ++q) {
                const uint64_t x = src[q];
                dst[2 * q] = ((x & 0xFFFFull) << 16) | ((x & 0xFFFF0000ull) << 32);
                dst[2 * q + 1] = ((x >> 16) & 0xFFFF0000ull) | (x & 0xFFFF000000000000ull);
            }
        }
        out.pop_front(1);
        return offset;
    };
#endif

    // First output tile (row m0, column n0) of the unit NEO `neo` computes in `round`.
    auto out_base_of = [&](uint32_t neo, uint32_t round) __attribute__((always_inline)) {
        const uint32_t local = round * C + neo;
        const uint32_t unit = first_unit + (local < num_units ? local : round * C);
        const uint32_t g = unit / (rm * rn);
        const uint32_t t = unit % (rm * rn);
        const uint32_t block = g / (bmg * bng);
        const uint32_t in_block = g % (bmg * bng);
        const uint32_t mb = ((block % (gm_blocks / bmg)) * bmg + in_block % bmg) * rm + t % rm;
        const uint32_t nb = (((block / (gm_blocks / bmg)) % (gn_blocks / bng)) * bng + in_block / bmg) * rn + t / rm;
        const uint32_t image = block / ((gm_blocks / bmg) * (gn_blocks / bng));
        return image * Mt * Nt + mb * sm * Nt + nb * sn;
    };

#if defined(SPLIT_K)
    constexpr uint32_t k_split = get_arg(args::k_split);
    constexpr uint32_t unit_tiles = sm * sn;
    constexpr uint32_t partials = (k_split - 1) * unit_tiles;  // partials_in entries of one owner NEO
    static_assert(k_split > 1, "SPLIT_K is the K split's path");
    const bool owner = get_arg(args::owner) != 0;
    const uint32_t slice = get_arg(args::slice);
    DataflowBuffer partials_in(dfb::partials_in);
    Semaphore arrived(sem::split_arrived);
    constexpr NocOptVals user_txn = {.trid = 0};
    if (!owner) {
        DataflowBuffer partial_out(dfb::partial_out);
        const uint32_t owner_x = get_arg(args::owner_x);
        const uint32_t owner_y = get_arg(args::owner_y);
        const uint32_t entry = partials_in.get_entry_size();
        const uint32_t to_stride = partials_in.get_stride_size();
        const uint32_t to_base = partials_in.get_write_ptr() + (slice - 1) * unit_tiles * to_stride;
        const uint32_t from_stride = partial_out.get_stride_size();
        for (uint32_t round = 0; round < rounds; ++round) {
            for (uint32_t j = 0; j < group; ++j) {
                partial_out.wait_front(unit_tiles);
                const uint32_t from = partial_out.get_read_ptr();
                const uint32_t to = to_base + j * W * entry;
                for (uint32_t d = 0; d < unit_tiles; ++d) {
                    noc.async_write<NocOptions::TXN_ID>(
                        CoreLocalMem<uint32_t>(from + d * from_stride), UnicastEndpoint{}, entry, {},
                        {.noc_x = owner_x, .noc_y = owner_y, .addr = to + d * to_stride}, user_txn);
                }
                noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
                partial_out.pop_front(unit_tiles);
            }
        }
        // The partial units have landed (the barrier): count this hart's NEOs at the owner.
        arrived.up(noc, owner_x, owner_y, group);
        noc.async_atomic_barrier();
        noc_async_write_set_trid(0, noc.get_noc_id());
        return;
    }
    // Owner: every sender NEO of the round has written its partial unit into partials_in.
    arrived.wait_min((k_split - 1) * C);
    for (uint32_t j = 0; j < group; ++j) {
        partials_in.reserve_back(partials);
        partials_in.push_back(partials);
    }
#endif
#if defined(UNTILIZE_OUT)
    // store_rows (untilize_out): a ring entry is one tile row of a unit, untilized by the packer: 32 rows of
    // sn * 32 elements, `entry_row_bytes` apart. Each row goes to the row-major result's pages: global row
    // q * out_rows + tr * 32 + r of matrix q (rows and columns past the logical result are not stored), its columns
    // cut where a page ends (a width- or block-shard's page is the shard's width). Where a row is whole pages and the
    // rows of a run sit in one shard, the run is one transfer (`shard_rows`: rows of a shard; 0 never coalesces).
    // Explicit sync (the ring's entry is assembled from several transfers): every transfer carries the user id.
    constexpr uint32_t out_rows = get_arg(args::out_rows);          // logical rows of one result matrix
    constexpr uint32_t out_cols = get_arg(args::out_cols);          // logical columns of the result
    constexpr uint32_t mt_per_matrix = get_arg(args::mt_per_matrix);  // tile rows of one result matrix
    constexpr uint32_t page_cols = get_arg(args::page_cols);        // elements of one result page
    constexpr uint32_t pages_per_row = get_arg(args::pages_per_row);
    constexpr uint32_t page_bytes = get_arg(args::page_bytes);      // the page's aligned size
    constexpr uint32_t elem_bytes = get_arg(args::elem_bytes);
    constexpr uint32_t shard_rows = get_arg(args::shard_rows);
    constexpr uint32_t entry_row_bytes = sn * 32 * elem_bytes;
    constexpr NocOptVals row_txn = {.trid = 0};
    for (uint32_t round = 0; round < rounds; ++round) {
        uint32_t base[group];
        for (uint32_t j = 0; j < group; ++j) {
            base[j] = out_base_of(w_id + j * W, round);
        }
        for (uint32_t i = 0; i < sm; ++i) {
            for (uint32_t j = 0; j < group; ++j) {
#if defined(WIDEN_OUT)
                const uint32_t src = widened_base + widen_entry();
#else
                out.wait_front(1);
                const uint32_t src = out.get_read_ptr();
#endif
                const uint32_t tile_row = base[j] / Nt + i;
                const uint32_t q = tile_row / mt_per_matrix;
                const uint32_t r0 = (tile_row % mt_per_matrix) * 32;  // first row of the tile row in its matrix
                const uint32_t rows = out_rows - r0 < 32 ? out_rows - r0 : 32;
                const uint32_t c0 = (base[j] % Nt) * 32;
                const uint32_t cols = out_cols - c0 < sn * 32 ? out_cols - c0 : sn * 32;
                const uint32_t g0 = q * out_rows + r0;
                const bool whole_pages = shard_rows != 0 && c0 % page_cols == 0 && cols == page_cols &&
                                         entry_row_bytes == page_bytes;
                if constexpr (pages_per_row == 1) {
                    if (!whole_pages) {
                        // A row is one page (an interleaved result): rows `contiguous_page_stride()` apart sit one
                        // aligned page apart in a bank, so the accessor maps a run's first row and the others step its
                        // address (the twin of the reader's read_rows).
                        const uint32_t lanes = acc_out.contiguous_page_stride();
                        const uint32_t step = acc_out.get_aligned_page_size();
                        for (uint32_t lane = 0; lane < lanes && lane < rows; ++lane) {
                            for (uint32_t r = lane; r < rows;) {
                                uint64_t addr = acc_out.get_noc_addr(g0 + r, c0 * elem_bytes);
                                const uint32_t run = acc_out.num_contiguous_pages(g0 + r, g0 + rows);
                                for (uint32_t t = 0; t < run; ++t, r += lanes, addr += step) {
                                    noc.async_write<NocOptions::TXN_ID>(
                                        CoreLocalMem<uint32_t>(src + r * entry_row_bytes), PrecomposedUnicastEndpoint{},
                                        cols * elem_bytes, {}, {.noc_addr = addr}, row_txn);
                                }
                            }
                        }
                        noc.async_write_barrier<NocOptions::TXN_ID>(row_txn);
#if !defined(WIDEN_OUT)
                        out.pop_front(1);
#endif
                        continue;
                    }
                }
                for (uint32_t r = 0; r < rows;) {
                    const uint32_t g = g0 + r;
                    if (whole_pages) {
                        // rows g ... of one shard are consecutive pages of one core: one transfer
                        // (shard_rows is 0 for an interleaved result, where whole_pages is false: never divided by)
                        constexpr uint32_t run_rows = shard_rows != 0 ? shard_rows : 1;
                        uint32_t run = run_rows - g % run_rows;
                        run = run < rows - r ? run : rows - r;
                        noc.async_write<NocOptions::TXN_ID>(
                            CoreLocalMem<uint32_t>(src + r * entry_row_bytes), acc_out, run * page_bytes, {},
                            {.page_id = g * pages_per_row + c0 / page_cols}, row_txn);
                        r += run;
                        continue;
                    }
                    for (uint32_t c = c0; c < c0 + cols;) {
                        const uint32_t in_page = c % page_cols;
                        const uint32_t left = c0 + cols - c;
                        const uint32_t seg = page_cols - in_page < left ? page_cols - in_page : left;
                        noc.async_write<NocOptions::TXN_ID>(
                            CoreLocalMem<uint32_t>(src + r * entry_row_bytes + (c - c0) * elem_bytes), acc_out,
                            seg * elem_bytes, {},
                            {.page_id = g * pages_per_row + c / page_cols, .offset_bytes = in_page * elem_bytes},
                            row_txn);
                        c += seg;
                    }
                    ++r;
                }
                noc.async_write_barrier<NocOptions::TXN_ID>(row_txn);
#if !defined(WIDEN_OUT)
                out.pop_front(1);
#endif
            }
        }
    }
#else
    // The out ring is on explicit sync (the host opts it out). Each tile is waited for, written to its page with this
    // hart's own user id, and popped once the write has left the core (`sent`, not the destination's ack, on the
    // trid's sent counter); one barrier on the id at the end.
    // `OUT_POSTED` (the result is interleaved in DRAM): every round but the last stores its tiles as posted writes (no
    // ack), the last round as acked writes, all on request VC `OUT_STORE_VC`. The last round is the fence: its acked
    // stores leave the same NIU on the same VC for every DRAM bank the posted ones went to (a hart's last round stores
    // rows of `last_width` consecutive pages, one bank each, so it reaches all of them when
    // last_width >= NUM_DRAM_BANKS), and a VC delivers in order, so the trid barrier on their acks also retires the
    // posted stores. A posted write counts in the trid's sent counter (the per-tile flush) and never in its ack
    // counter (the barrier alone does not wait for it); the firmware waits for nothing at kernel end. Without
    // OUT_POSTED (an L1 result: its banks are the cores, which the last round need not reach) every store is acked.
    // The posted stores share the DRAM reads' VC: posted on VC 2 they gain nothing, and acked stores on VC 1 are
    // slower.
    // Helper bypass: noc.h's async_writes_flushed refuses POSTED | TXN_ID, and its POSTED form polls a counter that
    // misses this command buffer's writes on Quasar; the trid's sent counter sees them.
#if defined(TAIL_SPLIT)
    constexpr uint32_t last_width = sn / 2;
#else
    constexpr uint32_t last_width = sn;
#endif
#if defined(OUT_POSTED)
    constexpr bool posted_ok = last_width >= NUM_DRAM_BANKS;
    constexpr uint32_t OUT_STORE_VC = 1;  // posted, the VC of the DRAM reads (acked stores there are slower)
#else
    constexpr bool posted_ok = false;
    constexpr uint32_t OUT_STORE_VC = 2;  // not a VC tt-metal's dispatch kernels use (1: unicast, 9: multicast)
#endif
    const NocOptVals store_txn = {.vc = OUT_STORE_VC, .trid = 1 + w_id};
    const uint32_t store_bytes = out.get_entry_size();
    bool posted_round = false;
    [[maybe_unused]] auto store = [&](uint32_t page) __attribute__((always_inline)) {
        out.wait_front(1);
        if (posted_round) {
            noc.async_write<NocOptions::TXN_ID | NocOptions::CUSTOM_VC | NocOptions::POSTED>(
                CoreLocalMem<uint32_t>(out.get_read_ptr()), acc_out, store_bytes, {}, {.page_id = page}, store_txn);
            // noc.h's async_writes_flushed refuses POSTED | TXN_ID; its POSTED form polls a counter that does not see
            // this command buffer's writes on Quasar. The trid's sent counter does.
            noc_async_write_flushed_with_trid(store_txn.trid, noc.get_noc_id());
        } else {
            noc.async_write<NocOptions::TXN_ID | NocOptions::CUSTOM_VC>(
                CoreLocalMem<uint32_t>(out.get_read_ptr()), acc_out, store_bytes, {}, {.page_id = page}, store_txn);
            noc.async_writes_flushed<NocOptions::TXN_ID>(store_txn);
        }
        out.pop_front(1);
    };
    for (uint32_t round = 0; round < rounds; ++round) {
        posted_round = posted_ok && round + 1 < rounds;
        uint32_t base[group];
        for (uint32_t j = 0; j < group; ++j) {
            base[j] = out_base_of(w_id + j * W, round);
        }
#if defined(TAIL_SPLIT)
#if defined(WIDEN_OUT)
#error "TAIL_SPLIT stores the out ring's tiles as they are (no widened result)"
#endif
        // The host's `tail_split`: the block's last round comes as two rounds of half-width units
        // (sm x sn/2), the left half of the round's columns first; each half re-tiles the round's rn * sn columns.
        static_assert(sn % 2 == 0, "TAIL_SPLIT halves the unit's columns");
        if (round + 1 == rounds) {
            for (uint32_t h = 0; h < 2; ++h) {
                for (uint32_t i = 0; i < sm; ++i) {
                    for (uint32_t n = 0; n < sn / 2; ++n) {
                        for (uint32_t j = 0; j < group; ++j) {
                            // NEO q = neo / rm of a round's rn columns: its half unit sits at q * sn / 2 in half
                            // h's rn * sn / 2 columns, from the round's first column base[j] - q * sn
                            const uint32_t q = ((w_id + j * W) / rm) % rn;
                            store(base[j] - q * (sn / 2) + h * rn * (sn / 2) + i * Nt + n);
                        }
                    }
                }
            }
            continue;
        }
#endif
        for (uint32_t i = 0; i < sm; ++i) {
            for (uint32_t n = 0; n < sn; ++n) {
                for (uint32_t j = 0; j < group; ++j) {
#if defined(WIDEN_OUT)
                    const uint32_t offset = widen_entry();
                    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn_w);  // the other slot's store has landed
                    noc.async_write<NocOptions::TXN_ID>(widened, acc_out, wide_bytes, {.offset_bytes = offset},
                                                        {.page_id = base[j] + i * Nt + n}, user_txn_w);
#else
                    store(base[j] + i * Nt + n);
#endif
                }
            }
        }
    }
#if defined(WIDEN_OUT)
    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn_w);
#else
    noc.async_write_barrier<NocOptions::TXN_ID>(store_txn);
#endif
#endif
    // Hand the hart back with the user id in its tag register (see matmul_reader.cpp).
    noc_async_write_set_trid(0, noc.get_noc_id());
}
