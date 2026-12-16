// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, regime NEO_CHANNELS: stage the cluster's band into cb_band.
//
// The window is a 1x1 at stride 1 without padding: output position p reads input stick p. The cluster's band is the
// sticks [band_lo, band_lo + band_count) of the flattened input, the 32 sticks of each of its tile-rows back to back:
// stick g lands at byte (g - band_lo) * stick_bytes of the ring. Sticks at or past the input's last (the positions
// past M of the call's last tile-row, and the second tile-row of a row-pair past the last) are zeros.
// One thread: the range is cut at the input's shard boundaries and into reads of at most read_bytes (the host's
// kBandReadBytes: a core serves its readers in the order they ask, and short reads interleave them).
//
// The band is handed over ROW-PAIR by ROW-PAIR, in order: the NEOs' first pass waits for the sticks of the row-pair it
// is about to start, not for the whole band, so the first products start when a row-pair has landed and the later
// row-pairs land under them. A row-pair (unit_sticks sticks, unit_entries entries of the ring) is read on a NoC
// transaction id of its own, 1 + (its index mod units_ahead), and pushed when that id's reads have landed; units_ahead
// row-pairs are in flight at once (the host's kNeoChannelsBandAhead: the cluster's interface lands bytes at the same
// rate whatever is in flight, so reads far ahead only delay the row-pair the NEOs wait for), and the row-pair that held
// an id is pushed before the id is taken again. With the cluster on the core that holds most of its band (the host's
// shard_local_cores) most of these reads are of the cluster's own L1.
//
// Explicit sync on cb_band (the host lists it in disable_dfb_implicit_sync_for): one reserve of the whole ring, a push
// a row-pair (a read's place in the ring is counted from the ring's write pointer, which the pushes move), and one
// last push of what is left of the ring: the zeros, a last partial row-pair (the last tile-row of a cluster with an
// odd count of them, or one the input ends in), and the row-pairs this cluster does not have (a pad of the wave has
// none). Every NoC read carries a user id 1 .. 7 (the weight reader's are id 0), handed back as 0 at the end.
//
// The band in place (CONV2D_NEO_CHANNELS_BAND_IN_PLACE, the host's Plan::band_in_place): the op uploaded the input with
// one shard a cluster, the cluster's own sticks back to back, and cb_band is that shard (borrowed). This hart hands the
// ring over whole at its start and reads nothing. The input's positions are whole tile-rows (the host's
// Plan::band_shard_local), so every tile-row the cluster has is whole in its shard; the entries of the ring past the
// cluster's last tile-row (the plan's last cluster may have fewer than the others) are read by no NEO.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t in_sticks = get_arg(args::in_sticks);  // the input's sticks (N * H * W)
    constexpr uint32_t stick_bytes = get_arg(args::stick_bytes);
    constexpr uint32_t page_pitch = get_arg(args::page_pitch);
    static_assert(page_pitch == stick_bytes, "the sticks of a shard lie back to back (the host's predicate)");
    constexpr uint32_t in_shard_rows = get_arg(args::in_shard_rows);
    constexpr uint32_t read_bytes = get_arg(args::read_bytes);
    constexpr uint32_t read_sticks = read_bytes > stick_bytes ? read_bytes / stick_bytes : 1;
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    constexpr uint32_t unit_sticks = get_arg(args::unit_sticks);    // a row-pair's sticks
    constexpr uint32_t unit_entries = get_arg(args::unit_entries);  // and its entries of the ring
    constexpr uint32_t unit_bytes = unit_sticks * stick_bytes;
    constexpr uint32_t ahead = get_arg(args::units_ahead);  // row-pairs in flight at once, an id each
    static_assert(ahead >= 1 && ahead <= 7, "a row-pair in flight has a user transaction id of its own, 1 .. 7");

#ifdef CONV2D_NEO_CHANNELS_BAND_IN_PLACE
    // The band in place: the ring is the cluster's shard of the input, handed over whole. Nothing is read.
    DataflowBuffer band(dfb::cb_band);
    Noc noc;
    band.reserve_back(band_entries);
    band.push_back(band_entries);
#else
    const uint32_t band_lo = get_arg(args::band_lo);
    const uint32_t band_count = get_arg(args::band_count);
    const uint32_t hi = band_lo + band_count;
    const uint32_t real_hi = hi < in_sticks ? hi : in_sticks;  // the band's sticks the input holds
    const uint32_t real = band_lo < real_hi ? real_hi - band_lo : 0;
    const uint32_t whole = real / unit_sticks;                        // row-pairs the input holds whole
    const uint32_t reading = (real + unit_sticks - 1) / unit_sticks;  // row-pairs with a read

    DataflowBuffer band(dfb::cb_band);
    Noc noc;

    band.reserve_back(band_entries);
    uint32_t pushed = 0;  // row-pairs handed over: the ring's write pointer is at byte pushed * unit_bytes of the band
    if (reading != 0) {
        const auto acc_in = TensorAccessor(tensor::input);
        for (uint32_t u = 0; u < reading; ++u) {
            const NocOptVals txn = {.trid = 1 + u % ahead};
            if (u >= ahead) {  // the id is row-pair u - ahead's (a whole one: it is not the last): hand that one over
                noc.async_read_barrier<NocOptions::TXN_ID>(txn);
                band.push_back(unit_entries);
                ++pushed;
            }
            uint32_t s = band_lo + u * unit_sticks;
            const uint32_t unit_end = s + unit_sticks < real_hi ? s + unit_sticks : real_hi;
            while (s < unit_end) {
                const uint32_t shard_end = (s / in_shard_rows + 1) * in_shard_rows;
                const uint32_t end = unit_end < shard_end ? unit_end : shard_end;
                const uint32_t here = end - s;
                const uint64_t src = acc_in.get_noc_addr(s);
                const uint32_t off = (s - band_lo) * stick_bytes - pushed * unit_bytes;
                for (uint32_t k = 0; k < here; k += read_sticks) {
                    const uint32_t c = here - k < read_sticks ? here - k : read_sticks;
                    noc.async_read<NocOptions::TXN_ID>(
                        PrecomposedUnicastEndpoint{},
                        band,
                        c * stick_bytes,
                        {.noc_addr = src + k * stick_bytes},
                        {.offset_bytes = off + k * stick_bytes},
                        txn);
                }
                s += here;
            }
        }
    }
    const uint32_t zero_lo = band_lo < real_hi ? real_hi : band_lo;
    if (zero_lo < hi) {
        noc.async_write_zeros(
            band,
            (hi - zero_lo) * stick_bytes,
            {.offset_bytes = (zero_lo - band_lo) * stick_bytes - pushed * unit_bytes});
    }
    // The row-pairs in flight, in order: the whole ones a push each.
    for (; pushed < whole; ++pushed) {
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + pushed % ahead});
        band.push_back(unit_entries);
    }
    if (pushed < reading) {  // a last partial row-pair's reads
        noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + pushed % ahead});
    }
    if (zero_lo < hi) {
        noc.write_zeros_l1_barrier();
    }
    if (pushed * unit_entries < band_entries) {
        band.push_back(band_entries - pushed * unit_entries);
    }
#endif
    // Hand the hart back with id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
