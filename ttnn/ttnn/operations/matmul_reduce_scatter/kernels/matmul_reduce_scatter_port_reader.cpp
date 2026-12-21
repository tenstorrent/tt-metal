// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, NoC0): gather_unit.
//
// Port (direction d, link l) forwards, in entry order, the units (entry, core halves) whose role on this chip is
// start(d) or relay(d), restricted to its cores (link(k) == l). A unit walks its cores' handoff groups in
// mrs_trim::walk_unit's order (Perf 2, early_handoff: group 0 of every core, then group 1, ...: the port starts on the
// entry's first packed rows) and packs their valid tiles into full packets across core boundaries (Perf 2,
// transport_rate, kernels/matmul_reduce_scatter_pack.hpp: up to chunk_tiles tiles and two (core, group) runs per
// packet; the sender runs the same packer). Per (core, group): wait the core's mailbox slot (one increment per
// (core, unit, group), in group order) before its first read, NoC-read the group's valid tiles of the core's finished
// sub-block (dense at the front of slot entry mod depth_handoff of its cb_finished) into the packet slots of
// cb_port_chunks, and ack the core (consumed_d) once the read barrier covering its last tile returned. A batch ends at
// a multiple of `group` packets in the CB (2 group packets, so a reservation never wraps), at the end of a unit, and
// before any blocking mailbox wait (no read or ack is held while waiting: the whole packets go, a packet already begun
// keeps its slot, the next one in the reservation). A unit ends by waiting every core's last group increment (a group
// with nothing valid has no read). At the end every mailbox slot is restored to 0 (all increments have landed).
//
// Raw-API note (design "Helpers considered and rejected"): a pull with per-producer acks; no helper expresses it.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_trim.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_pack.hpp"

namespace mrs = matmul_reduce_scatter;

void kernel_main() {
    namespace ct = mrs::port_ct;
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(ct::CB_PORT_CHUNKS);
    constexpr uint32_t P = get_compile_time_arg_val(ct::P);
    constexpr uint32_t chunk_tiles = get_compile_time_arg_val(ct::CHUNK_TILES);
    constexpr uint32_t group = get_compile_time_arg_val(ct::GROUP);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t depth_handoff = get_compile_time_arg_val(ct::DEPTH_HANDOFF);
    constexpr uint32_t chunk_bytes = chunk_tiles * tile_bytes;
    constexpr uint32_t mailbox_stride = get_compile_time_arg_val(ct::MAILBOX_STRIDE);  // bytes per matmul core
    constexpr uint32_t max_cores = get_compile_time_arg_val(ct::MAX_CORES);    // matmul cores this port serves (bound)
    constexpr uint32_t num_waves = get_compile_time_arg_val(ct::NUM_WAVES);    // entry e is wave e mod num_waves
    constexpr uint32_t num_chunks = get_compile_time_arg_val(ct::NUM_CHUNKS);  // the unit walk repeats per chunk
    constexpr uint32_t entries_per_chunk = get_compile_time_arg_val(ct::ENTRIES_PER_CHUNK);
    constexpr uint32_t trim_base = ct::COUNT;  // mrs_trim::ct args follow the port args
    constexpr uint32_t core_cols = get_compile_time_arg_val(trim_base + mrs_trim::ct::CORE_COLS);
    constexpr uint32_t num_groups = mrs_trim::num_groups<trim_base>();  // mailbox increments per (core, unit)
    static_assert(num_waves == 1, "valid-tile sends assume one wave per entry (the descriptor's num_waves)");

    // cb_finished slot 0, at the same address on every core
    const uint32_t finished_base = get_write_ptr(get_compile_time_arg_val(ct::CB_FINISHED));
    const uint32_t mailbox_base = get_common_arg_val<uint32_t>(mrs::port_reader_common::MAILBOX_BASE);
    const uint32_t consumed_id = get_arg_val<uint32_t>(mrs::port_reader_rt::CONSUMED_ID);
    const uint32_t num_cores = get_arg_val<uint32_t>(mrs::port_reader_rt::NUM_CORES);
    const uint32_t num_units = get_arg_val<uint32_t>(mrs::port_reader_rt::NUM_UNITS);
    const uint32_t wave_tiles_idx = mrs::port_reader_rt::COUNT;  // per wave: tiles one core sends (<= P)
    const uint32_t cores_idx = wave_tiles_idx + num_waves;       // per core: x | y << 8 | half << 16 | k << 20
    const uint32_t units_idx = cores_idx + num_cores;  // per unit: entry | half_mask << 8 | slots (sender side)
    const uint32_t consumed_addr = get_semaphore(consumed_id);
    ASSERT(num_cores <= max_cores);

    uint32_t handoffs[max_cores];
    for (uint32_t i = 0; i < num_cores; ++i) {
        handoffs[i] = 0;
    }

    uint32_t pos = 0;   // chunks pushed so far (batch alignment)
    uint32_t c = 0;     // chunks in the current batch
    uint32_t need = 0;  // chunks the current reservation covers
    uint32_t wptr = 0;
    uint32_t acks[group + 1];
    uint32_t num_acks = 0;
    auto flush = [&]() {
        noc_async_read_barrier();
        if (c > 0) {
            cb_push_back(cb_port_chunks, c * chunk_tiles);
        }
        pos += c;
        c = 0;
        for (uint32_t i = 0; i < num_acks; ++i) {
            const uint32_t cw = acks[i];
            noc_semaphore_inc(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, consumed_addr), 1);
        }
        num_acks = 0;
    };

    MaybeDeviceZoneScope("PR-GATHER");  // every unit: wait each core's slot, read it into packets
    for (uint32_t ug = 0; ug < num_chunks * num_units; ++ug) {
        const uint32_t u = ug % num_units;
#ifdef MRS_FINE_ZONES  // per-unit transport zones for a breakdown run (off: the harness marker budget)
        DeviceZoneScopedN("PR-UNIT");
#endif
        const uint32_t unit = get_arg_val<uint32_t>(units_idx + u);
        const uint32_t entry = unit & 0xFF;
        const uint32_t half_mask = (unit >> 8) & 0x3;
        const uint32_t first_half = (unit >> 10) & 0x1;
        // the producing core's cb_finished slot: its global entry index (chunk-major) mod the handoff depth
        const uint32_t slot_off = (((ug / num_units) * entries_per_chunk + entry) % depth_handoff) * P * tile_bytes;
        const uint32_t out_chunk = ug / num_units;
        // the unit's valid tiles in full packets across core boundaries, in the (core, group) walk (mrs_pack): the
        // sender runs the same packer
        mrs_pack::UnitPacker<trim_base, core_cols> packer(cores_idx, num_cores, half_mask, first_half, out_chunk,
                                                          chunk_tiles);
        mrs_pack::Packet pkt;
        while (packer.next(pkt)) {
            if (c == 0) {
                need = group - pos % group;
                cb_reserve_back(cb_port_chunks, need * chunk_tiles);
                wptr = get_write_ptr(cb_port_chunks);
            }
            uint32_t t0 = 0;  // tiles of this packet already read
            for (uint32_t q = 0; q < pkt.count; ++q) {
                const mrs_pack::Chunk& ch = pkt.c[q];
                const uint32_t cw = ch.cw;
                if (ch.first) {
                    volatile tt_l1_ptr uint32_t* mbox =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + (cw >> 20) * mailbox_stride);
                    // group grp of this unit is the core's handoff count grp + 1 (the counts are cumulative)
                    const uint32_t target = handoffs[ch.i] * num_groups + ch.grp + 1;
                    invalidate_l1_cache();
                    if (*mbox < target && (c > 0 || t0 > 0)) {
                        // never hold reads / acks while blocking on a producer: push the whole packets, ack every
                        // finished core; this packet (begun or not) takes the next slot: the rest of the reservation
                        flush();
                        need = group - pos % group;
                        cb_reserve_back(cb_port_chunks, need * chunk_tiles);
                        wptr = get_write_ptr(cb_port_chunks);
                    }
                    // (no zone per core here: 25 cores x 3 units per call would overflow the profiler's per-program
                    // marker budget that the perf harness relies on; PR-UNIT covers the gather, waits included)
                    noc_semaphore_wait_min(mbox, target);
                }
                const uint64_t src = get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, finished_base + slot_off);
                noc_async_read(src + ch.off * tile_bytes, wptr + c * chunk_bytes + t0 * tile_bytes, ch.n * tile_bytes);
                t0 += ch.n;
                if (pkt.inc == static_cast<int32_t>(q)) {
                    acks[num_acks++] = cw;  // the core's last read: its slot may be reused once this lands
                }
            }
            if (++c == need) {
                flush();
            }
        }
        if (c > 0 || num_acks > 0) {
            flush();  // end of unit
        }
        // every (core, group) handoff of this unit has landed (a group with nothing valid had no read): the counts of
        // the next unit, and the re-arm below, start from here
        for (uint32_t i = 0; i < num_cores; ++i) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + i);
            if (!((half_mask >> ((cw >> 16) & 0xF)) & 1)) {
                continue;
            }
            ++handoffs[i];
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + (cw >> 20) * mailbox_stride),
                handoffs[i] * num_groups);
        }
    }
    noc_async_atomic_barrier();
    // Re-arm: every increment of this call has landed (each slot was waited to its final count).
    for (uint32_t i = 0; i < num_cores; ++i) {
        const uint32_t k = get_arg_val<uint32_t>(cores_idx + i) >> 20;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + k * mailbox_stride) = 0;
    }
}
