// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, split PADGRID: stage the cluster's PADDED band into cb_band.
//
// The band is the padded input sticks [band_lo, band_lo + band_count) of the images stacked at hp x wp sticks each
// (hp = pt + H + pb padded rows of wp >= pl + W + pr sticks): stick g is image n = g / (hp wp), padded row
// prow = (g % (hp wp)) / wp, padded column pcol = g % wp, the input stick n H W + (prow - pt) W + (pcol - pl) where
// that is inside the image, a zero stick elsewhere. Stick g lands at byte (g - band_lo) * stick_bytes of the ring.
//
// One thread:
// - Every padded position a zero: the whole band is zeroed FIRST by one iDMA zero (async_write_zeros of its bytes, then
//   its barrier), and the reads land over it. One zero for the whole band stands in front of the reads once; a zero a
//   gap between image rows would stand in front of the reads that follow it, gap after gap.
// - The reads walk the band's IMAGE rows (global image row j = n H + r, one run of W sticks contiguous in the input, at
//   padded stick (n hp + pt + r) wp + pl), starting at the band's image row band_turn and wrapping: the host gives N
//   group n the row n * rows / g_n, so the g_n clusters that stage the same band read different input shards at any
//   time (a core serves all its readers together: two readers of one shard at once get half its rate each).
// - A run is cut at the input's shard boundaries and into reads of at most read_bytes.
// - The band's head is handed over ahead of the rest: the host's Plan::band_head_of gives the image rows of what the
//   NEOs' first passes read (band_head_rows, the first of the walk) and the entries of the ring that are wholly in
//   place once those rows have landed (band_head_entries; the padding up to the next image row's run is zero
//   already). conv2d_padgrid_compute.cpp waits for the band pass by pass, as far as each pass reads it, so the first
//   products start under the reads of the rest. The reads are held once for it: a barrier, then the push. No head
//   (band_head_rows 0) where the walk does not start at the band's first image row, which then lands last, or where
//   the head reaches the band's last image row: one push.
//
// The row pass (CONV2D_PADGRID_ROW_PASS, the host's Geometry::in_untilize): the input came in tile layout and every
// cluster's NEOs untilize their own shard of it in place (conv2d_padgrid_compute.cpp). A shard then holds its sticks
// back to back like a row-major one, but the tensor's pages are still tiles to the accessor: stick s is at
// (s - the shard's first stick) * stick_bytes from the shard's first byte. And a shard holds its sticks only once its
// cluster's word holds the launch's nonce: the first word of that cluster's ready block, the entry behind the band in
// cb_band's ring, at the same address on every core (its NEOs store it when all four have converted their rows).
// - The ask. Right BEFORE its first read of a shard the reader reads that cluster's word (the block's first 16 bytes)
//   into the shard's landing slot of its own ready block, once a shard (a second answer in the slot would hide a
//   first that said no); its own cluster is asked like any other. A cluster that was ready when asked was ready when
//   its shard was read: a core answers one reader's reads in the order they were issued, and a ready word stays for
//   the launch.
// - The answers are looked at before those reads' part of the band is handed over (the head's push, the last push),
//   and the reads do not wait for them: an answer stands in line at this core's inlet like any read's data, ahead of
//   the data it vouches for. They are looked at through the uncached view of L1, once all the part's reads are
//   issued (the hart has nothing else to do then, and a slot that holds the nonce is this launch's answer, landed),
//   and again behind the reads' barrier for a cluster not seen ready.
// - Read early: a cluster was not ready when asked. The part is walked again, every shard of it asked again and its
//   reads issued again over the same bytes, until every cluster asked was ready.
// The ask is one more turn of the loop that issues a shard's reads, through the same copy of a read's code; the
// band's address in L1 is read once and every read issued at an L1 address; a shard's address is worked out once a
// shard, not once a run; the nonce is read under the reads.
//
// Explicit sync on cb_band (the host lists it in disable_dfb_implicit_sync_for): one reserve of the whole ring, the
// zero and its barrier, the reads (with the head's barrier and push), one barrier, one push of what is left of the
// ring; every NEO of the cluster waits for the entries it reads (ALL consumer). A read's place in the ring is counted
// from the ring's write pointer, which the head's push moves. Every NoC read carries the user id 1 (the weight
// reader's are id 0), handed back as 0 at the end; the zero's barrier puts the write command buffer back in its write
// configuration.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#ifdef CONV2D_PADGRID_ROW_PASS
#include "api/core_local_mem.h"
#endif

void kernel_main() {
    constexpr uint32_t batch = get_arg(args::batch);
    constexpr uint32_t in_h = get_arg(args::in_h);
    constexpr uint32_t in_w = get_arg(args::in_w);
    constexpr uint32_t pad_top = get_arg(args::pad_top);
    constexpr uint32_t pad_left = get_arg(args::pad_left);
    constexpr uint32_t wp = get_arg(args::row_pitch);
    constexpr uint32_t hp = get_arg(args::padded_rows);
    constexpr uint32_t stick_bytes = get_arg(args::stick_bytes);
    constexpr uint32_t page_pitch = get_arg(args::page_pitch);
    static_assert(page_pitch == stick_bytes, "the sticks of a shard lie back to back (the host's predicate)");
    constexpr uint32_t in_shard_rows = get_arg(args::in_shard_rows);
    constexpr uint32_t read_bytes = get_arg(args::read_bytes);
    constexpr uint32_t read_sticks = read_bytes > stick_bytes ? read_bytes / stick_bytes : 1;
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    static_assert(pad_left + in_w <= wp, "a padded row holds the image row and its padding");
    constexpr uint32_t pad_rows = hp - in_h;

    const uint32_t band_lo = get_arg(args::band_lo);
    const uint32_t band_count = get_arg(args::band_count);
    const uint32_t band_turn = get_arg(args::band_turn);
    const uint32_t head_rows = get_arg(args::band_head_rows);        // the head's image rows; 0: no head
    const uint32_t head_entries = get_arg(args::band_head_entries);  // and the ring's entries in place after them
    const uint32_t hi = band_lo + band_count;

    DataflowBuffer band(dfb::cb_band);
    Noc noc;
    const auto acc_in = TensorAccessor(tensor::input);
    constexpr NocOptVals txn = {.trid = 1};

#ifdef CONV2D_PADGRID_ROW_PASS
    constexpr uint32_t ready_words = get_arg(args::row_pass_words);  // a cluster's NEOs' words: one a NEO
    constexpr uint32_t max_sources = get_arg(args::row_pass_max_sources);
    constexpr uint32_t ready_bytes = ready_words * sizeof(uint32_t);
    static_assert(ready_bytes == 16, "an ask is one 16-byte read");
    // A landing slot for each shard of a band: a band's shards follow one another and are max_sources at most (the
    // host's rule), so shard k's slot is k % slots.
    constexpr uint32_t slots = max_sources + 1;
    constexpr uint32_t tile_bytes = 32 * 32 * sizeof(uint16_t);  // an entry of the band's ring
    static_assert(
        slots < 32 && (slots & (slots - 1)) == 0,
        "the shards asked are bits of one word, which the loops over them shift by a slot's index");
    static_assert((2 + slots) * ready_bytes <= tile_bytes, "the ready block is one entry");
    // The band's first byte in L1 (the ring's write pointer is there now), and behind the band the cluster's ready
    // block, at the same address on every core: the cluster's word (the first of 16 bytes, which an ask reads), its
    // NEOs' words, then the landing slots of the asks.
    const uint32_t band_l1 = band.get_write_ptr() - MEM_L1_UNCACHED_BASE;
    const uint32_t ready_l1 = band_l1 + band_entries * tile_bytes;
    const uint32_t slots_l1 = ready_l1 + 2 * ready_bytes;
    const CoreLocalMem<uint8_t> local_l1(uintptr_t{0});
    uint32_t asked = 0;        // bit i: the shard of slot i has been asked
    uint32_t to_ask = 0;       // bit i: asked, and not yet seen ready
    uint32_t nonce = 0;        // the launch's, fetched under the reads
    uint32_t shard_now = ~0u;  // the shard of the last run, and its first byte's NoC address
    uint64_t shard_noc = 0;
    // What the asks brought, through the uncached view of L1: a cluster is ready when its word holds this launch's
    // nonce.
    auto answers = [&]() __attribute__((noinline)) {
        for (uint32_t i = 0; (to_ask >> i) != 0; ++i) {
            if (((to_ask >> i) & 1) && *reinterpret_cast<const volatile uint32_t*>(static_cast<uintptr_t>(
                                           MEM_L1_UNCACHED_BASE + slots_l1 + i * ready_bytes)) == nonce) {
                to_ask &= ~(1u << i);
            }
        }
    };
#endif

    band.reserve_back(band_entries);
    uint32_t pushed = 0;  // the band's entries handed over
    if (band_count != 0) {
        noc.async_write_zeros(band, band_count * stick_bytes);
        noc.write_zeros_l1_barrier();

        // The first image row whose run starts at or after padded stick g (end false), or ends after it (end true).
        auto image_row_at = [&](uint32_t g, bool end) __attribute__((always_inline)) -> uint32_t {
            const uint32_t row = g / wp;
            const uint32_t n = row / hp;
            const uint32_t prow = row - n * hp;
            if (prow < pad_top) {
                return n * in_h;
            }
            if (prow >= pad_top + in_h) {
                return (n + 1) * in_h;
            }
            const uint32_t edge = row * wp + pad_left + (end ? in_w : 0);
            return n * in_h + (prow - pad_top) + ((end ? g < edge : g <= edge) ? 0 : 1);
        };
        constexpr uint32_t last_row = batch * in_h;
        uint32_t j1 = image_row_at(hi, false);
        j1 = j1 < last_row ? j1 : last_row;
        uint32_t j0 = image_row_at(band_lo, true);
        j0 = j0 < j1 ? j0 : j1;
        const uint32_t rows = j1 - j0;
        uint32_t idx = band_turn < rows ? band_turn : 0;
        // The walk in two parts: the head's image rows, their landing and its entries handed over, then the rest
        // (all of it where no head goes ahead). ring_at: the band's byte the ring's write pointer is at.
        const uint32_t ahead = head_rows < rows && idx == 0 ? head_rows : 0;
        uint32_t ring_at = 0;
        uint32_t k = 0;
        for (uint32_t part = 0; part < 2; ++part) {
#ifdef CONV2D_PADGRID_ROW_PASS
            const uint32_t idx_part = idx;  // the walk at the part's start
            const uint32_t k_part = k;
#endif
            for (const uint32_t to = part == 0 ? ahead : rows; k < to; ++k) {
                const uint32_t j = j0 + idx;
                idx = idx + 1 == rows ? 0 : idx + 1;
                const uint32_t first = (j + (j / in_h) * pad_rows + pad_top) * wp + pad_left;  // the run's padded stick
                const uint32_t g0 = first > band_lo ? first : band_lo;
                const uint32_t g1 = first + in_w < hi ? first + in_w : hi;
                uint32_t s = j * in_w + (g0 - first);  // its input stick
                uint32_t off = (g0 - band_lo) * stick_bytes - ring_at;
                uint32_t left = g1 - g0;
                while (left != 0) {
                    const uint32_t shard_end = (s / in_shard_rows + 1) * in_shard_rows;
                    const uint32_t here = left < shard_end - s ? left : shard_end - s;
#ifdef CONV2D_PADGRID_ROW_PASS
                    // The shard's sticks lie back to back from its first byte. Its cluster is asked right before the
                    // first of them is read: the ask is one more read of this loop, of that cluster's word into the
                    // shard's landing slot.
                    const uint32_t shard = s / in_shard_rows;
                    bool ask = false;
                    if (shard != shard_now) {
                        shard_now = shard;
                        shard_noc = acc_in.get_shard_noc_addr(shard);
                        const uint32_t slot_bit = 1u << (shard % slots);
                        ask = (asked & slot_bit) == 0;
                        if (ask) {
                            asked |= slot_bit;
                            to_ask |= slot_bit;
                        }
                    }
                    const uint64_t src = shard_noc + static_cast<uint64_t>(s - shard * in_shard_rows) * stick_bytes;
                    const uint32_t at = band_l1 + ring_at + off;  // the run's place in L1
                    for (uint32_t q = 0; ask || q < here;) {
                        uint64_t from;
                        uint32_t to, bytes;
                        if (ask) {
                            ask = false;
                            from = (shard_noc >> NOC_ADDR_COORD_SHIFT << NOC_ADDR_COORD_SHIFT) | ready_l1;
                            to = slots_l1 + (shard % slots) * ready_bytes;
                            bytes = ready_bytes;
                        } else {
                            const uint32_t c = here - q < read_sticks ? here - q : read_sticks;
                            from = src + q * stick_bytes;
                            to = at + q * stick_bytes;
                            bytes = c * stick_bytes;
                            q += read_sticks;
                        }
                        noc.async_read<NocOptions::TXN_ID>(
                            PrecomposedUnicastEndpoint{},
                            local_l1,
                            bytes,
                            {.noc_addr = from},
                            {.offset_bytes = to},
                            txn);
                    }
#else
                    const uint64_t src = acc_in.get_noc_addr(s);
                    for (uint32_t q = 0; q < here; q += read_sticks) {
                        const uint32_t c = here - q < read_sticks ? here - q : read_sticks;
                        noc.async_read<NocOptions::TXN_ID>(
                            PrecomposedUnicastEndpoint{},
                            band,
                            c * stick_bytes,
                            {.noc_addr = src + q * stick_bytes},
                            {.offset_bytes = off + q * stick_bytes},
                            txn);
                    }
#endif
                    s += here;
                    off += here * stick_bytes;
                    left -= here;
                }
            }
#ifdef CONV2D_PADGRID_ROW_PASS
            // The part's reads are issued: the answers of the clusters asked in it, before anything of it is handed
            // over.
            const bool head = part == 0 && ahead != 0;
            if (to_ask != 0) {
                nonce = get_arg(args::row_pass_nonce);
                answers();
            }
            if (to_ask != 0 || head) {
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                if (to_ask != 0) {
                    answers();
                    if (to_ask != 0) {
                        // Read early: the part again from its first row, asks and reads.
                        asked = 0;
                        to_ask = 0;
                        shard_now = ~0u;
                        idx = idx_part;
                        k = k_part;
                        --part;
                        continue;
                    }
                }
            }
            if (head) {
                band.push_back(head_entries);
                pushed = head_entries;
                ring_at = head_entries * tile_bytes;
            }
#else
            if (part == 0 && ahead != 0) {
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                band.push_back(head_entries);
                pushed = head_entries;
                ring_at = head_entries * band.get_entry_size();
            }
#endif
        }
    }
    noc.async_read_barrier<NocOptions::TXN_ID>(txn);
    band.push_back(band_entries - pushed);
    // Hand the hart back with id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
