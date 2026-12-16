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
                    s += here;
                    off += here * stick_bytes;
                    left -= here;
                }
            }
            if (part == 0 && ahead != 0) {
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                band.push_back(head_entries);
                pushed = head_entries;
                ring_at = head_entries * band.get_entry_size();
            }
        }
    }
    noc.async_read_barrier<NocOptions::TXN_ID>(txn);
    band.push_back(band_entries - pushed);
    // Hand the hart back with id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
