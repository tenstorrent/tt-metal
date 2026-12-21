// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port sender (BRISC, NoC1): fence_ready + send_block from the PUSHED staging ring
// (perf_experiments/port_push_s1: port_push rebased onto int_s1's cut-through arrivals; adapted from the production
// matmul_reduce_scatter_prefill port sender and fabric_reduce_scatter).
//
// fence_ready: tell the neighbour's opposite port (which writes into this chip) that this chip has started the call,
//   then, if this port sends anything, wait for the same word from the downstream chip and consume it. Landing slots
//   are reused by the next call, so no packet may land before the downstream chip has finished the previous call.
// send_block: the matmul cores push their finished spans into this core's staging ring (R entries of P tiles, at
//   [fin_end - R * P tiles, fin_end): the matmul CBs' address range, unused on a port core) and bump their mailbox
//   slot once the bytes landed. Walking the units in send order (sequence number s = unit * n_c + core index, entry
//   s mod R), the sender takes a unit's cores in the order `any_order` sets (0: list order, waiting for each core's
//   mailbox; 1: the order the pushes land; 2, the default: the lowest-indexed core whose push has landed: list order
//   whenever the pushes are there, never stuck behind one late core while the unit's other pushes, which arrive
//   together, have landed), then sends each span straight from its entry: every packet goes to the same logical core on
//   the downstream chip, into its land-all slot (L1 landing: cb_land base + slot x P tiles) or the scratch page of
//   (core, slot) (DRAM landing). Cut-through arrivals (int_s1, perf_experiments/subunit_arrival): the last packet of
//   EVERY core's span carries a fused increment of that destination core's own arrival counter for stream d (a global
//   semaphore on the matmul cores; this port is its one ordered sender, and a core's spans go out in unit order
//   whatever `any_order` picks inside a unit). With L1 landing the increment is issued without the router's flush:
//   write and increment go to the SAME core and the router's local delivery keeps them on one NoC VC, in order. A DRAM
//   landing keeps the flush. Headers rotate over `group` pre-routed headers; every `group` packets, and before any
//   blocking mailbox wait, the sender flushes (sources and headers left L1) and credits the freed entries: entry of s
//   is next used by sequence s + R, i.e. core (s + R) mod n_c, whose sem_fin_ack[d] it increments (only when that
//   sequence exists, so every credit is consumed within the call). At the end every mailbox slot is restored to 0.
//
// Runtime args: send_ready, ready_x, ready_y, dst_mesh_id, dst_chip_id, n_cores, n_units, half word x2, core_ctr
// (stream d's per-core counter address), per core [x | y << 8 | half << 16 | i_r << 17 | i_c << 22, k_global], per
// unit [piece | mask << 16, nr | nc << 16 (half 0), (half 1)], per unit slot word (slot half 0 | slot half 1 << 16),
// d | R << 8, then the fabric connection args. Common: scratch addr, ready addr, mailbox addr.
//
// Raw-API note (op_design.md "Helpers considered and rejected"): no kernel-lib helper covers fabric sends.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_zones.hpp"

using namespace tt::tt_fabric;

// One hop: 2D fabrics route by destination fabric node, 1D fabrics by hop count (ROUTING_MODE from the build).
inline void route_one_hop(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(1));
#endif
}

void kernel_main() {
    constexpr uint32_t cb_finished = get_named_compile_time_arg_val("cb_finished");
    constexpr uint32_t d_fin = get_named_compile_time_arg_val("d_fin");
    constexpr uint32_t mailbox_stride = get_named_compile_time_arg_val("mailbox_stride");
    constexpr uint32_t sem_ack0 = get_named_compile_time_arg_val("sem_ack0");
    constexpr uint32_t cb_land = get_named_compile_time_arg_val("cb_land");
    constexpr uint32_t P = get_named_compile_time_arg_val("P");
    constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
    constexpr uint32_t pkt_tiles = get_named_compile_time_arg_val("pkt_tiles");
    constexpr uint32_t group = get_named_compile_time_arg_val("group");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");
    constexpr bool land_dram = get_named_compile_time_arg_val("land_dram") != 0;
    constexpr uint32_t n_land_slots = get_named_compile_time_arg_val("n_land_slots");
    constexpr bool inc_flush = land_dram;  // see the file header: L1 landing needs no router flush before the increment
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t num_headers = group;
    constexpr uint32_t max_cores = get_named_compile_time_arg_val("max_cores");
    // 0: core-list order; 1: the order the pushes land (rotating scan); 2: the lowest-indexed landed core first
    constexpr uint32_t any_order = get_named_compile_time_arg_val("any_order");
    // remainder fold (perf_experiments/remainder_split): a core's span ends at its last main or remainder tile
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    [[maybe_unused]] constexpr auto scratch_args = TensorAccessorArgs<0>();

    // L1 landing: cb_land is defined on this port core too, at the matmul cores' address (same on every chip)
    const uint32_t land_addr = land_dram ? 0 : get_write_ptr(cb_land);
    const uint32_t scratch_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mailbox_base = get_common_arg_val<uint32_t>(2);
    const uint32_t send_ready = get_arg_val<uint32_t>(0);
    const uint32_t ready_x = get_arg_val<uint32_t>(1);
    const uint32_t ready_y = get_arg_val<uint32_t>(2);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(3));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(4));
    const uint32_t num_cores = get_arg_val<uint32_t>(5);
    const uint32_t num_units = get_arg_val<uint32_t>(6);
    const uint32_t half_word[2] = {get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)};
    const uint32_t core_ctr = get_arg_val<uint32_t>(9);  // downstream cores' stream-d arrival counter (L1 address)
    constexpr uint32_t cores_idx = 10;
    const uint32_t units_idx = cores_idx + 2 * num_cores;
    const uint32_t slots_idx = units_idx + 3 * num_units;
    const uint32_t ring_word = get_arg_val<uint32_t>(slots_idx + num_units);
    const uint32_t d = ring_word & 0xFF;
    const uint32_t R = ring_word >> 8;
    size_t arg = slots_idx + num_units + 1;  // fabric connection args follow

    if (num_units == 0 && !send_ready) {
        return;
    }
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
    for (uint32_t h = 0; h < num_headers; ++h) {
        hdrs[h] = PacketHeaderPool::allocate_header();
        route_one_hop(hdrs[h], dst_chip_id, dst_mesh_id);
    }
    conn.open();

    // fence_ready
    {
        MaybeDeviceZoneScope("ps_fence");
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_x, ready_y, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        if (num_units > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
    }

    // send_block from the pushed staging ring
    // cb_finished is defined on this port core too, at the matmul cores' address (same on every chip)
    const uint32_t fin_end = get_write_ptr(cb_finished) + d_fin * slot_bytes;
    const uint32_t stage_lo = fin_end - R * slot_bytes;
    const uint32_t total = num_units * num_cores;  // sequence numbers (every unit covers every listed core)
    const uint32_t credit_off = get_semaphore(sem_ack0 + d);
    uint32_t pend[max_cores];  // fully sent sequences not credited yet (in send order)
    uint32_t n_pend = 0;
    uint32_t pk = 0;  // packets since the last flush
    uint32_t h = 0;
    MRS_ACC(acc_mbox);   // no listed core of the unit has pushed (its piece is not finished yet)
    MRS_ACC(acc_slot);   // waiting for a free fabric write slot (link / router back-pressure)
    MRS_ACC(acc_flush);  // flush before crediting entries / reusing headers
    // flush (sources + headers of the in-flight packets left L1), then credit every fully sent sequence's entry to the
    // core that uses it next. Per core the credits go out in unit order (units are sent one after the other).
    auto release = [&]() {
        MRS_ACC_START(acc_flush);
        noc_async_writes_flushed();
        MRS_ACC_STOP(acc_flush);
        pk = 0;
        for (uint32_t j = 0; j < n_pend; ++j) {
            const uint32_t t = pend[j] + R;
            if (t < total) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * (t % num_cores));
                noc_semaphore_inc(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, credit_off), 1);
            }
        }
        n_pend = 0;
    };
    auto mbox_of = [&](uint32_t i) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_base + i * mailbox_stride);
    };
    // send core i's span of unit un (its push has landed); its last packet carries the destination core's own
    // arrival increment (cut-through arrivals)
    auto send_core = [&](uint32_t un, uint32_t i, uint32_t slot_word) {
        const uint32_t cw = get_arg_val<uint32_t>(cores_idx + 2 * i);
        const uint32_t hf = (cw >> 16) & 0x1;
        const uint32_t nrnc = get_arg_val<uint32_t>(units_idx + 3 * un + 1 + hf);
        const mrs::CoreBlock blk = mrs::block_of<fold>(
            mrs::Range{0, nrnc & 0xFFFF},
            mrs::Range{0, nrnc >> 16},
            half_word[hf] & 0xFF,
            (half_word[hf] >> 8) & 0xFF,
            (cw >> 17) & 0x1F,
            (cw >> 22) & 0x1F);
        const uint32_t span = mrs::span_of(blk, CN);
        const uint32_t n_pkts = (span + pkt_tiles - 1) / pkt_tiles;
        const uint32_t slot = hf ? (slot_word >> 16) : (slot_word & 0xFFFF);
        const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
        uint64_t dst_base;
        if constexpr (land_dram) {
            const auto scratch = TensorAccessor(scratch_args, scratch_addr, slot_bytes);
            const uint32_t k_global = get_arg_val<uint32_t>(cores_idx + 2 * i + 1);
            dst_base = scratch.get_noc_addr(k_global * n_land_slots + slot, 0, 0);
        } else {
            dst_base = get_noc_addr(x, y, land_addr + slot * slot_bytes);
        }
        const uint32_t seq = un * num_cores + i;
        const uint32_t src0 = stage_lo + (seq % R) * slot_bytes;
        for (uint32_t k = 0; k < n_pkts; ++k) {
            const uint32_t n = (span - k * pkt_tiles) < pkt_tiles ? (span - k * pkt_tiles) : pkt_tiles;
#ifdef MRS_ABLATE_FABRIC  // perf ablation: one tile per packet, same packet count and increments
            const uint32_t bytes = tile_bytes;
#else
            const uint32_t bytes = n * tile_bytes;
#endif
            const uint64_t dst = dst_base + k * pkt_bytes;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[h];
            h = (h + 1 == num_headers) ? 0 : h + 1;
            if (k + 1 == n_pkts) {  // this core's last packet: bump its own arrival counter
                hdr->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{dst, get_noc_addr(x, y, core_ctr), 1, inc_flush}, bytes);
            } else {
                hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
            }
            MRS_ACC_START(acc_slot);
            conn.wait_for_empty_write_slot();
            MRS_ACC_STOP(acc_slot);
            conn.send_current_slot_non_blocking(src0 + k * pkt_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
            if (k + 1 == n_pkts) {
                pend[n_pend++] = seq;
            }
            if (++pk == group || n_pend == max_cores) {
                release();  // headers about to be reused
            }
        }
    };
    for (uint32_t un = 0; un < num_units; ++un) {
        MaybeDeviceZoneScope("ps_unit");
        const uint32_t uw = get_arg_val<uint32_t>(units_idx + 3 * un);
        const uint32_t mask = uw >> 16;
        const uint32_t slot_word = get_arg_val<uint32_t>(slots_idx + un);
        // this unit's cores (every listed core whose half is in the unit), as a bit set
        uint64_t todo = 0;
        uint32_t left = 0;
        for (uint32_t i = 0; i < num_cores; ++i) {
            if ((mask >> ((get_arg_val<uint32_t>(cores_idx + 2 * i) >> 16) & 0x1)) & 1) {
                todo |= uint64_t(1) << i;
                ++left;
            }
        }
        if constexpr (any_order == 2) {
            // the lowest-indexed core whose push has landed first: core order whenever the pushes are there (credits
            // go back in that order), never blocked behind one late core while others have landed (the pushes of a
            // unit arrive together, in no particular order)
            while (left > 0) {
                bool waiting = false;
                uint32_t i = 0;
                for (;;) {
                    invalidate_l1_cache();
                    uint64_t t = todo;
                    bool found = false;
                    while (t != 0) {
                        const uint32_t j = __builtin_ctzll(t);
                        if (*mbox_of(j) >= un + 1) {
                            i = j;
                            found = true;
                            break;
                        }
                        t &= t - 1;
                    }
                    if (found) {
                        break;
                    }
                    if (!waiting) {  // nothing landed yet: never hold credits while waiting
                        if (n_pend > 0) {
                            release();
                        }
                        MRS_ACC_START(acc_mbox);
                        waiting = true;
                    }
                }
                if (waiting) {
                    MRS_ACC_STOP(acc_mbox);
                }
                todo &= ~(uint64_t(1) << i);
                --left;
                send_core(un, i, slot_word);
            }
        } else if constexpr (any_order == 1) {
            // send the unit's spans in the order their pushes land (the cores finish together and push at once)
            uint32_t i = 0;
            while (left > 0) {
                uint32_t scanned = 0;
                bool waiting = false;
                invalidate_l1_cache();
                while (!(((todo >> i) & 1) && *mbox_of(i) >= un + 1)) {
                    i = (i + 1 == num_cores) ? 0 : i + 1;
                    if (++scanned == num_cores) {  // nothing landed yet: never hold credits while waiting
                        if (!waiting) {
                            if (n_pend > 0) {
                                release();
                            }
                            MRS_ACC_START(acc_mbox);
                            waiting = true;
                        }
                        scanned = 0;
                        invalidate_l1_cache();
                    }
                }
                if (waiting) {
                    MRS_ACC_STOP(acc_mbox);
                }
                todo &= ~(uint64_t(1) << i);
                --left;
                send_core(un, i, slot_word);
            }
        } else {
            for (uint32_t i = 0; i < num_cores; ++i) {
                if (!((todo >> i) & 1)) {
                    continue;
                }
                --left;
                volatile tt_l1_ptr uint32_t* mbox = mbox_of(i);
                invalidate_l1_cache();
                if (*mbox < un + 1) {
                    release();  // never hold credits while blocking on a producer
                    MRS_ACC_START(acc_mbox);
                    noc_semaphore_wait_min(mbox, un + 1);
                    MRS_ACC_STOP(acc_mbox);
                }
                send_core(un, i, slot_word);
            }
        }
        MRS_ACC_EMIT("ps_wait_mbox_cyc", acc_mbox);
        MRS_ACC_EMIT("ps_wait_slot_cyc", acc_slot);
        MRS_ACC_EMIT("ps_flush_cyc", acc_flush);
    }
    release();
    noc_async_atomic_barrier();
    // Re-arm: every increment of this call has landed (each slot was waited to its final count).
    for (uint32_t i = 0; i < num_cores; ++i) {
        *mbox_of(i) = 0;
    }
    conn.close();
}
