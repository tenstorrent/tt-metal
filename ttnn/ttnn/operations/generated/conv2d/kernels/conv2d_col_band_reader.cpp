// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, split PADGRID, regime COL: a cluster's band, and its bias.
//
// The band is the cluster's ONE image on the padded grid (conv2d_padgrid.py: hp padded rows of wp sticks, the image's
// row j at padded row pad_top + j from stick pad_left), whole in the ring cb_band from its first entry; the pads are
// zero. The input is height-sharded in L1, whole image rows a shard, so an image row is one read (in_w sticks back to
// back) and the rows of a shard come from one node.
//
// What this kernel runs before the band has landed is on the call's critical path, and a data-movement hart pays
// for each uncached word and each first touch of a cache line. So:
//   - the ring's address is read from the hart's own interface table (as get_write_ptr() gives it for a fresh ring,
//     checked later), and the rows' reads are issued, and the pads zeroed, BEFORE the ring is constructed (the
//     DataflowBuffer constructor waits for the ring's launch handshake);
//   - the rows go on the stateful read path: per shard the command buffer keeps the node, the length and the
//     transaction id, and a read is its two addresses (the accessor's read recomputes all of it a row);
//   - a SHARD AT A TIME, the image's clusters (one an N group) starting with different shards: see the reads below;
//   - the cluster's place comes in one runtime word.
//
// The bias (CONV2D_HAS_BIAS): of each prepared bias tile only row 0 is real: values 0-15 at the start of its first
// face, 16-31 at the start of its second. The NEOs add the bias in front of their last group (conv2d_col_compute.cpp),
// reading it as a window tile of the band, so this kernel lands the cluster's N_b bias rows as ONE stick behind the
// band: channel tile t's 32 values at the stick's bytes [64 t, 64 t + 64), two small reads a tile. That stick's entry
// and the entries of the 31 sticks the window tile spans behind it (never read: spare) are pushed once the bias has
// landed; nothing of it is on the critical path.
//
// RAW NoC for the reads (bypassed: noc.async_read through the accessor): the stateful one-packet read path. RAW ring
// address (bypassed: DataflowBuffer::get_write_ptr before the first read): see above. RAW semaphore word (bypassed:
// Semaphore<>::set, which goes through the NoC's atomics for a semaphore on many clusters): col_b is a plain word
// this hart alone writes.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t in_h = get_arg(args::in_h);
    constexpr uint32_t in_w = get_arg(args::in_w);
    constexpr uint32_t pad_top = get_arg(args::pad_top);
    constexpr uint32_t pad_left = get_arg(args::pad_left);
    constexpr uint32_t wp = get_arg(args::row_pitch);
    constexpr uint32_t stick_bytes = get_arg(args::stick_bytes);
    constexpr uint32_t page_pitch = get_arg(args::page_pitch);
    static_assert(page_pitch == stick_bytes, "the sticks of a shard lie back to back (the host's predicate)");
    constexpr uint32_t in_shard_rows = get_arg(args::in_shard_rows);  // sticks a shard
    static_assert(
        in_shard_rows % in_w == 0 && (in_h * in_w) % in_shard_rows == 0,
        "whole image rows a shard, whole shards an image");
    constexpr uint32_t band_entries = get_arg(args::band_entries);
    constexpr uint32_t entry_bytes = get_arg(args::entry_bytes);
    constexpr uint32_t row_bytes = in_w * stick_bytes;
    static_assert(row_bytes <= NOC_MAX_BURST_SIZE, "an image row is one packet");
    static_assert(pad_left + in_w <= wp, "a padded row holds the image row and its padding");
    static_assert(
        ((pad_top + in_h - 1) * wp + pad_left + in_w) * stick_bytes <= band_entries * entry_bytes,
        "the image lies in the band's entries");
    constexpr NocOptVals txn = {.trid = 1};

    // One word: bits 0-15 the cluster's image, 16-25 its first channel tile, 26-27 the shard it starts with, 28-31 the
    // wait before its first request (see below).
    const uint32_t arg = get_arg(args::band_arg);
    const uint32_t image = arg & 0xffff;
    Noc noc;
    const LocalDFBInterface& intf = get_local_dfb_interface(dfb::cb_band);
    const uint32_t base = intf.tc_slots[intf.tc_idx].ptr + MEM_L1_UNCACHED_BASE;
    const CoreLocalMem<uint8_t> l1(uintptr_t{0});  // a read lands at its absolute L1 address

    // The rows, a SHARD AT A TIME, and the image's clusters (one an N group) start with different shards. A shard's
    // holder serves its requests in the order they come, and an image's clusters ask the same holders: asked for all
    // at once, the cluster whose requests came first would have both its shards streaming into its one L1 port while
    // the other waited behind it at both holders. A shard at a time, each cluster lands one stream and each holder
    // serves one. What the hart runs before the first read is on the critical path.
    const auto acc_in = TensorAccessor(tensor::input);
    const uint32_t first = base + (pad_top * wp + pad_left) * stick_bytes;  // image row 0 in the band
    constexpr uint32_t shard_rows = in_shard_rows / in_w;  // image rows a shard; an image starts a shard
    constexpr uint32_t shards = (in_h + shard_rows - 1) / shard_rows;
    // The cycles between a shard's requests and the next shard's. The next shard's requests then wait at its holder
    // behind the other cluster's rows (which that cluster asked for first, unless it started more than GAP later),
    // and are served as soon as those are out: asked for only when the first shard is nearly in, they would leave the
    // holder idle (the hart sees the count late, and a request's first data comes well behind it).
    constexpr uint32_t GAP = 250;
    auto now = []() __attribute__((always_inline)) {
        uint64_t c;
        asm volatile("rdcycle %0" : "=r"(c));
        return static_cast<uint32_t>(c);
    };
    const uint32_t turn = (arg >> 26) & 3;  // the shard this cluster starts with (the host's, below `shards`)
    // The cycles this cluster's first request waits (the host's, in units of 64): the clusters that inject the
    // weight slice's first groups land those first. A group and the band share the cluster's L1 port, and every
    // cluster of the N group waits for that group; the band has time (the slice paces the call).
    const uint32_t hold = (arg >> 28) << 6;
    uint32_t asked = 0;  // shards asked for
    auto ask = [&]() __attribute__((always_inline)) {
        const uint32_t shard = asked + turn < shards ? asked + turn : asked + turn - shards;  // (no division)
        const uint32_t j = shard * shard_rows;
        const uint32_t s = (image * in_h + j) * in_w;  // the row's first input stick
        const uint32_t here = shard_rows < in_h - j ? shard_rows : in_h - j;
        const uint64_t src = acc_in.get_noc_addr(s);
        noc.set_async_read_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
            PrecomposedUnicastEndpoint{}, row_bytes, {.noc_addr = src}, txn);
        // (the addresses stepped by constants: no multiplication on the way to the first read)
        uint64_t from = src;
        uint32_t to = first + j * (wp * stick_bytes);
        for (uint32_t q = 0; q < here; ++q, from += row_bytes, to += wp * stick_bytes) {
            noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                PrecomposedUnicastEndpoint{}, l1, row_bytes, {.noc_addr = from}, {.offset_bytes = to});
        }
        ++asked;
    };
    // (the next shard GAP cycles after the one before: polled between the pads' zeros)
    uint32_t t_asked = now();
    auto ask_more = [&]() __attribute__((always_inline)) {
        if (asked < shards && now() - t_asked >= GAP) {
            ask();
            t_asked = now();
        }
    };
    if (hold) {
        const uint32_t t0 = now();
        while (now() - t0 < hold) {
        }
    }
    ask();

    // The pads, while the rows land: only the sticks no row covers (a row's landing and a zero of the same bytes
    // would race), with the tile's own zero device (off the NoC; the write command buffer in its zero mode, as
    // Noc::async_write_zeros sets it up, one command a run of pad sticks).
    {
        overlay::idma_setup_as_copy_cmdbuf_0(/*wrapping=*/false);
        overlay::set_axi_opt_1_cmdbuf_0(/*src_protocol=*/4, /*decouple_aw=*/0);
        overlay::setup_ongoing_cmdbuf_0({.req_vc = true});
        overlay::setup_wrapping_vcs_cmdbuf_0(
            {.start = overlay::CMDBUF_FIRST_IDMA_VC,
             .end = overlay::CMDBUF_FIRST_IDMA_VC + overlay::CMDBUF_NUM_IDMA_VCS - 1});
        overlay::setup_trids_cmdbuf_0(overlay::CMDBUF_DEF_TRID);
        const uint32_t ring = base - MEM_L1_UNCACHED_BASE;  // (the device's view of L1)
        auto zero = [&](uint32_t stick, uint32_t sticks) __attribute__((always_inline)) {
            overlay::set_dest_cmdbuf_0(ring + stick * stick_bytes);
            overlay::set_len_cmdbuf_0(sticks * stick_bytes);
            overlay::issue_cmdbuf_0();
            while (!overlay::idma_acked_cmdbuf_0()) {
            }
            ask_more();  // (between the zeros, not in the wait above, where it would delay the band)
        };
        constexpr uint32_t row0 = pad_top * wp + pad_left;  // image row 0's first stick
        constexpr uint32_t band_sticks = band_entries * entry_bytes / stick_bytes;
        zero(0, row0);
        for (uint32_t j = 0; j + 1 < in_h; ++j) {
            zero(row0 + j * wp + in_w, wp - in_w);  // from row j's end to row j + 1's start
        }
        zero(row0 + (in_h - 1) * wp + in_w, band_sticks - (row0 + (in_h - 1) * wp + in_w));
        init_wr_cmd_buf(noc_local_xy());  // the write command buffer as the library leaves it
    }
    while (asked < shards) {
        ask_more();
    }

    // The band is here: the NEOs read this flag themselves (a plain L1 word, zero at launch), which is quicker than a
    // post to the four NEOs' tile counters and the ring's construction before it.
    static_assert(
        sem::col_b.id == get_arg(args::col_b_id) && sem::col_b.scope == SemScope::EXTERNAL,
        "the band's flag is the plain L1 word the NEOs read (conv2d_col_compute.cpp)");
    noc.async_read_barrier<NocOptions::TXN_ID>(txn);
    *semaphore_detail::local_ptr(
        semaphore_detail::sem_l1_offset<ProgrammableCoreType::TENSIX>(sem::col_b.id, sem::col_b.scope),
        sem::col_b.scope) = 1;

    DataflowBuffer band(dfb::cb_band);
#ifdef CONV2D_HAS_BIAS
    constexpr uint32_t bias_entries = get_arg(args::bias_entries);
#else
    constexpr uint32_t bias_entries = 0;
#endif
    band.reserve_back(band_entries + bias_entries);
    ASSERT(band.get_write_ptr() == base && band.get_entry_size() == entry_bytes);

#ifdef CONV2D_HAS_BIAS
    {
        constexpr uint32_t N_b = get_arg(args::n_block_tiles);
        constexpr uint32_t banks = get_arg(args::dram_banks);
        constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);  // a bias tile
        constexpr uint32_t face_row = tile_bytes >> 6;              // a face row: 16 values
        static_assert(banks == NUM_DRAM_BANKS, "the host's count of DRAM banks is the part's");
        static_assert(N_b * 2 * face_row <= stick_bytes, "the cluster's bias rows are one stick");
        static_assert(bias_entries * entry_bytes >= 32 * stick_bytes, "a window tile's 32 sticks behind the band");
        const uint32_t col_start = (arg >> 16) & 0x3ff;
        const auto acc_bias = TensorAccessor(tensor::bias);
        const uint32_t pitch = acc_bias.get_aligned_page_size();
        const uint32_t at = base + band_entries * entry_bytes;  // the bias's stick
        for (uint32_t k = 0; k < banks && k < N_b; ++k) {
            uint64_t src = acc_bias.get_noc_addr(col_start + k);
            noc.set_async_read_state<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE>(
                PrecomposedUnicastEndpoint{}, face_row, {.noc_addr = src}, txn);
            for (uint32_t t = k; t < N_b; t += banks, src += pitch) {
                noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                    PrecomposedUnicastEndpoint{},
                    l1,
                    face_row,
                    {.noc_addr = src},
                    {.offset_bytes = at + t * 2 * face_row});
                noc.async_read_with_state<NocOptions::DEFAULT, NOC_MAX_BURST_SIZE>(
                    PrecomposedUnicastEndpoint{},
                    l1,
                    face_row,
                    {.noc_addr = src + (tile_bytes >> 2)},
                    {.offset_bytes = at + t * 2 * face_row + face_row});
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(txn);
    }
#endif
    // The ring's entries, posted once everything is in them: the NEOs wait for them before the bias, their last step.
    band.push_back(band_entries + bias_entries);
    // Hand the hart back with id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
