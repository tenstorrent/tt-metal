// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// fold reader of ContiguousStripe / LocalStripes / LocalStripes+OwnerPacks on a height-sharded input:
// fold_contiguous_reader.cpp's work, its per-round decisions made by the host (fold_program_artifacts.reader_lists).
// An interleaved input, or a list past READER_LIST_MAX_WORDS, runs fold_contiguous_reader.cpp. The hart walks a list
// of its copies, each with its source runs resolved, keeps up to rl_window of them in flight (READER_LIST_WINDOW on
// the host: two; a third gains nothing), and credits each NEO's tile counter as its copies land. The data-movement
// cores run cold code slowly (a first NoC read call, a token post and the per-round planning of
// fold_contiguous_reader.cpp each delay the first copy), so the path to the first read is a handful of loads.
//
//   rd_list  words [0, R) the offset of each hart's section; a section is [count, entry...] in issue order:
//              w0     rs | re << 6 | y_valid << 12 | j << 18 | runs << 21 | skip << 25 | check << 30 | token << 31
//              runs x (noc_x | noc_y << 8 | pages << 16, L1 address): the stripe's data rows [rs, re) where they lie,
//                     one run of contiguous input rows inside one shard each (the node from the host's map)
//            A copy fills the slot of NEO j's tile counter (TC) `skip` slots past the previous copy of that TC: the
//            skipped slots are the NEO's tokens (stripes it reads in place), credited together with the copy, one
//            credit call. A token entry (token = 1, no runs) credits `skip` tokens of a TC that has no copy after
//            them in the round. Every TC's copies come in slot order, so credits follow the ring's order; the NEO
//            sees fold_contiguous_reader.cpp's entries (its tokens, then its copies, channels ascending).
//   check    the slot lies past the TC's capacity (a later round): wait for the NEO to free it.
//   engine   copies are tagged base + (copy number mod rl_window); the reads of up to rl_window copies are in flight;
//            after each issue every landed entry at the head is credited (pad-row zeros by their barrier). The reads
//            of the first copies are issued before the ring's ready gate (dfb_ensure_ready, the DataflowBuffer
//            constructor's wait for every producer and the DM0 interrupt handler): they only write the ring's L1,
//            which nothing reads before a credit; the first credit waits for the gate.
//
// Raw dataflow API, no DataflowBuffer object: the hart's TCs are the DFB's own (g_dfb_interface's tc_slots), their
// cursors stepped with the DFB's own step (dfb_dm_step_slot) and credited with the overlay calls push_back makes; at
// the end tc_idx is left where push_back would have left it. Bypassed: DataflowBuffer::reserve_back / push_back (one
// entry of the current TC at a time, behind the constructor's gate) and the TensorAccessor (the host resolved every
// source). No kernel-library helper reads runs of rows into an assembled stripe.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"

namespace {
constexpr uint32_t MAX_TAKEN = 32;  // entries taken and not yet credited
}  // namespace

void kernel_main() {
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / R;  // NEOs this hart feeds: TCs 0 .. group-1 (push_back rotates from tc_idx 0)
    static_assert(group >= 1 && group * R == C && group <= 8, "R must divide C");
    constexpr uint32_t row_bytes = get_arg(args::in_row_bytes);
    constexpr uint32_t window = get_arg(args::rl_window);  // copies in flight a hart
    static_assert(window >= 1 && window < MAX_TAKEN, "rl_window");
    constexpr uint32_t dfb_id = static_cast<uint32_t>(dfb::stripe_rows);

    const uint32_t thread = get_my_thread_id();
    const uint32_t trid0 = get_arg(args::reader_trid_base) + thread * window;
    Noc noc;
    LocalDFBInterface& intf = g_dfb_interface[dfb_id];
    const auto list = get_arg(args::rd_list);
    uint32_t idx = list[thread];
    const uint32_t count = list[idx++];

    uint16_t flags[MAX_TAKEN];  // per taken entry: j | credits << 3 | 0x4000 zeros | 0x8000 a copy
    uint32_t taken_j[group];    // slots taken and not yet credited, per TC
    for (uint32_t j = 0; j < group; ++j) {
        taken_j[j] = 0;
    }
    uint32_t taken = 0, done = 0, copies_taken = 0, copies_done = 0, credited = 0;
    bool ready = false;

    auto tc_of = [&](uint32_t j) { return intf.tc_slots[j].packed_tile_counter; };
    // The oldest taken entry: its zeros and reads waited for, its credits posted.
    auto complete = [&]() {
        const uint32_t f = flags[done % MAX_TAKEN];
        if (f & 0x4000) {
            noc.write_zeros_l1_barrier();
        }
        if (f & 0x8000) {
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid0 + copies_done % window});
            ++copies_done;
        }
        if (!ready) {
            dfb_ensure_ready(g_dfb_config_base_addr, static_cast<uint8_t>(dfb_id));
            ready = true;
        }
        const uint32_t j = f & 0x7, n = (f >> 3) & 0x3f;
        const auto ptc = tc_of(j);
        overlay::fast_llk_intf_inc_posted(dfb::get_tensix_id(ptc), dfb::get_counter_id(ptc), n);
        taken_j[j] -= n;
        credited += n;
        ++done;
    };

    for (uint32_t e = 0; e < count; ++e) {
        const uint32_t w0 = list[idx++];
        const uint32_t j = (w0 >> 18) & 0x7, runs = (w0 >> 21) & 0xf, skip = (w0 >> 25) & 0x1f;
        const bool copy = (w0 >> 31) == 0;
        const uint32_t need = skip + (copy ? 1 : 0);
        while ((copy && copies_taken - copies_done == window) || taken - done == MAX_TAKEN) {
            complete();
        }
        if ((w0 >> 30) & 1) {
            if (!ready) {
                dfb_ensure_ready(g_dfb_config_base_addr, static_cast<uint8_t>(dfb_id));
                ready = true;
            }
            const auto ptc = tc_of(j);
            while (overlay::fast_llk_intf_get_free_space(dfb::get_tensix_id(ptc), dfb::get_counter_id(ptc)) <
                   taken_j[j] + need) {
                if (done < taken) {
                    complete();
                }
            }
        }
        taken_j[j] += need;
        DFBTCSlot& slot = intf.tc_slots[j];
        for (uint32_t k = 0; k < skip; ++k) {
            dfb_dm_step_slot(intf, slot, 1);
        }
        uint32_t f = j | (need << 3);
        if (copy) {
            const uint32_t a = slot.ptr;
            dfb_dm_step_slot(intf, slot, 1);
            const uint32_t trid = trid0 + copies_taken % window;
            const uint32_t rs = w0 & 0x3f, re = (w0 >> 6) & 0x3f, yv = (w0 >> 12) & 0x3f;
            uint32_t dst = a + rs * row_bytes;
            for (uint32_t k = 0; k < runs; ++k) {
                const uint32_t wa = list[idx], addr = list[idx + 1];
                idx += 2;
                const uint32_t bytes = (wa >> 16) * row_bytes;
                noc.async_read<NocOptions::TXN_ID, NOC_MAX_BURST_SIZE, false>(
                    UnicastEndpoint{}, CoreLocalMem<uint32_t>(dst), bytes,
                    {.noc_x = wa & 0xff, .noc_y = (wa >> 8) & 0xff, .addr = addr}, {}, {.trid = trid});
                dst += bytes;
            }
            if (rs) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(a), rs * row_bytes);
                f |= 0x4000;
            }
            if (re < yv) {
                noc.async_write_zeros(CoreLocalMem<uint32_t>(a + re * row_bytes), (yv - re) * row_bytes);
                f |= 0x4000;
            }
            f |= 0x8000;
            ++copies_taken;
        }
        flags[taken % MAX_TAKEN] = f;
        ++taken;
        while (done < taken) {
            const uint32_t h = flags[done % MAX_TAKEN];
            if ((h & 0x8000) && !noc.is_read_trid_flushed(trid0 + copies_done % window)) {
                break;
            }
            complete();
        }
    }
    while (done < taken) {
        complete();
    }
    intf.tc_idx = credited % group;  // push_back rotates tc_idx once an entry
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
