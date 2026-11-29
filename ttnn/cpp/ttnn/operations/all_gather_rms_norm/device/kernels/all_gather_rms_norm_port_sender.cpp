// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm port sender (BRISC / NoC1), one per (direction, link); the only producer on its router
// channel. Per call:
//   fabric_fence (TRANSPORT)      a header-only ready increment to the peer port that writes into this chip; before
//                                 its first send, wait for its own peer's ready (one sent / one consumed per call)
//   exchange_stats (TRANSPORT, link-0 ports = hubs)
//                                 once every active worker wrote its records into my table (records_local), send
//                                 the own stats slot, then relay each upstream slot once it landed (one fused
//                                 increment of the peer hub's stats_arrived per slot, on its last packet)
//   announce_stats_ready (OVERLAP, hubs)
//                                 once my table holds every slot (own + all expected arrivals): one increment of
//                                 every active worker's stats_ready; re-arm stats_arrived
//   gather_normalized_slices (TRANSPORT)
//                                 the chunks the port reader stages, each one packet into the same pages of the
//                                 downstream chip's destination (final output pages, or R_U staging): the routers
//                                 write them, no receive-side kernel. Every inc_every-th chunk and each entry's
//                                 last carry an increment of the downstream port's arrival counter. The bulk is
//                                 bound by per-packet work on this core: the runs come from the reader (cb_desc, no
//                                 second walk) and an interleaved destination's command fields are written directly
//                                 from per-bank router-side addresses (no per-chunk address re-encoding).
// fabric_all_gather's sender + fabric_ring_exchange's stats round, ported.

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "agrn_port_common.hpp"

using namespace tt::tt_fabric;
using namespace agrn_port;

// Perf 1 (reiterate) bulk_far_direct (TRANSPORT): AGRN_FAR_MODE (host define; absent = relay of the far slot) — the far
// slot of a 4-chip 2D ring goes straight from its owner instead of a store-and-forward relay. On the ports whose far
// word bit 0 is set (the ports of the direction of the fabric table's first hop to the ring-opposite chip, with own
// data), every own packet also goes to the far chip from the same port-CB slot (no re-read), far copy first (route_far,
// 2 hops; increments on the far chip's receiving port counter). Measured on 640x32 LN: near-first and fabric multicast
// were slower / equal. Every far-sending port waits the far chip's 2-hop ready once (the stats far fence, extended)
// and re-arms it at the end.
#if defined(AGRN_GF_PACK)
constexpr uint32_t raw_pack = AGRN_GF_PACK;  // raw tiles per packet (scatter chunks, <= 4)
#else
constexpr uint32_t raw_pack = 4;
#endif
#if defined(AGRN_FAR_MODE)
constexpr uint32_t far_mode = AGRN_FAR_MODE;
#else
constexpr uint32_t far_mode = 0;
#endif

// Interleaved destination with few banks (DRAM): per-bank precomputed router-side addresses (see kernel_main).
constexpr bool fast_banks = shard_w == 0 && nb <= 16;

constexpr uint8_t scatter_enc =
    expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
static_assert(
    sizeof(NocUnicastScatterCommandHeader) == 40 && offsetof(NocUnicastScatterCommandHeader, chunk_size) == 32 &&
        offsetof(NocUnicastScatterCommandHeader, chunk_count) == 38 &&
        offsetof(NocUnicastScatterCommandHeader, chunk_encoding) == 39,
    "scatter command field layout (word stores below)");

namespace {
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
// a route to a chip further than the peer (STATS_DIRECT_FAR: the ring-opposite chip, 2 hops): routed by the fabric
// table in 2D; a 1D line build counts 2 hops along the connection's direction
inline void route_far(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
    (void)chip_id;
    (void)mesh_id;
    (void)fabric_set_unicast_route<false>(
        reinterpret_cast<volatile tt_l1_ptr LowLatencyPacketHeader*>(hdr), static_cast<uint16_t>(2));
#endif
}
}  // namespace

void kernel_main() {
    constexpr auto dst_args = TensorAccessorArgs<PORT_CT_ARGS>();
    constexpr uint32_t num_headers = group;
    static_assert(num_headers >= 1 && num_headers <= 12, "packet header pool: <= 12 headers per RISC");

    size_t a = 0;
#if defined(AGRN_GF)
    // gather_first: my raw x tiles (in cb_chunks, pushed by the reader in this order), per tile: the peer's worker
    // NoC xy, the far chip's worker NoC xy (far-dup ports), the landing offset in that worker's cb_x
    const uint32_t n_raw = get_arg_val<uint32_t>(a++);
    const uint32_t raw_idx = a;
    a += 3 * n_raw;
    // the receiving chips' notifier counters of my slice: near (peer) and far (NoC xy, L1 address)
    const uint32_t raw_nn_xy = get_arg_val<uint32_t>(a++);
    const uint32_t raw_nn_addr = get_arg_val<uint32_t>(a++);  // semaphore id
    const uint32_t raw_fn_xy = get_arg_val<uint32_t>(a++);
    const uint32_t raw_fn_addr = get_arg_val<uint32_t>(a++);  // semaphore id
#else
    constexpr uint32_t n_raw = 0;
#endif
    const uint32_t dst_addr = get_arg_val<uint32_t>(a++);
    const uint32_t first_bank = get_arg_val<uint32_t>(a++);
    const uint32_t bank_stride = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // downstream port's counter: same address
    const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t send_ready = get_arg_val<uint32_t>(a++);
    const uint32_t ready_xy = get_arg_val<uint32_t>(a++);
    const uint32_t peer_xy = get_arg_val<uint32_t>(a++);
    const uint16_t dst_mesh_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const uint16_t dst_chip_id = static_cast<uint16_t>(get_arg_val<uint32_t>(a++));
    const bool has_conn = get_arg_val<uint32_t>(a++) != 0;
    const bool is_hub = get_arg_val<uint32_t>(a++) != 0;
    const uint32_t slot_bytes = get_arg_val<uint32_t>(a++);
    const uint32_t stats_arrived_addr = get_arg_val<uint32_t>(a++);
    const uint32_t stats_expect_in = get_arg_val<uint32_t>(a++);
    const uint32_t n_active = get_arg_val<uint32_t>(a++);
    // STATS_DIRECT_FAR: the far slot's arrival counter (on the hub it lands in), and the 2-hop ready of the far chip
    const uint32_t stats_far_addr = get_arg_val<uint32_t>(a++);
    const uint32_t stats_expect_far = get_arg_val<uint32_t>(a++);
    const uint32_t far_ready_addr = get_arg_val<uint32_t>(a++);
    const uint32_t stats_pkt = get_arg_val<uint32_t>(a++);      // stats packet payload bytes (<= payload_bytes)
    const uint32_t n_far_readies = get_arg_val<uint32_t>(a++);  // 2-hop readies I send: chip id, hub NoC xy
    const uint32_t far_readies_idx = a;
    a += 2 * n_far_readies;
    // stats sends, 4 words each: slot, stats_arrived value to wait for first (relay of an upstream slot; 0 = own),
    // destination hub NoC xy (0 = the peer hub), far chip id (0xFFFF = the peer route; else a 2-hop unicast routed by
    // the fabric table, after the far chip's ready, landing on the far counter)
    const uint32_t n_stats = get_arg_val<uint32_t>(a++);
    const uint32_t stats_idx = a;
    a += 4 * n_stats;
    const uint32_t n_entries_args = get_arg_val<uint32_t>(a++);
#if defined(AGRN_ABL_NO_BULK)
    const uint32_t n_entries = 0;  // ablation: bulk stubbed (output garbage; perf ablation only)
#else
    const uint32_t n_entries = n_entries_args;
#endif
    const uint32_t entries_idx = a;  // per entry: slot | part << 16, chunks
    a += 2 * n_entries_args;
    // AGRN_FAR_MODE: whether this port far-sends its own entry, the far receiving port, (reserved)
    const bool bulk_far = far_mode != 0 && get_arg_val<uint32_t>(a) != 0;
    const uint32_t far_arr_xy = get_arg_val<uint32_t>(a + 1);
    const uint32_t far_spec = get_arg_val<uint32_t>(a + 2);
    a += 3;

    const auto dst = TensorAccessor(dst_args, dst_addr, page_bytes);
    const uint32_t table = get_write_ptr(agrn::cb_stats_table);  // same address on every core of every chip
    volatile tt_l1_ptr uint32_t* stats_arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_arrived_addr);

    volatile tt_l1_ptr uint32_t* stats_far_arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stats_far_addr);

    // the one chip beyond the peer this port writes into (STATS_DIRECT_FAR: the ring-opposite chip), 0xFFFF: none
    uint32_t far_chip_id = n_far_readies > 0 ? get_arg_val<uint32_t>(far_readies_idx) : 0xFFFFu;
    for (uint32_t k = 0; k < n_stats; ++k) {
        const uint32_t c = get_arg_val<uint32_t>(stats_idx + 4 * k + 3);
        if (c != 0xFFFF) {
            ASSERT(far_chip_id == 0xFFFF || far_chip_id == c);
            far_chip_id = c;
        }
    }

    if (has_conn) {
        auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
        // Startup order (the readies gate the peers' first writes into this chip): a 2D route costs ~0.35 us to
        // compute (fabric_set_unicast_route walks the routing table), so the connection handshake's reads are issued
        // first and the routes are computed under them; the far route (the longer fence) is computed and its ready
        // sent first; the peer route is computed once and copied into every other bulk header.
        conn.open_start();
        constexpr bool own_far_hdr = num_headers < 12;  // a dedicated pool header (<= 12 per RISC) for the far route
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[num_headers];
        hdrs[0] = PacketHeaderPool::allocate_header();
        volatile tt_l1_ptr PACKET_HEADER_TYPE* far_hdr = hdrs[0];
        const bool has_far = far_chip_id != 0xFFFF;
        if (has_far) {
            if constexpr (own_far_hdr) {
                far_hdr = PacketHeaderPool::allocate_header();
                route_far(far_hdr, static_cast<uint16_t>(far_chip_id), dst_mesh_id);
            }
        } else {
            route_one_hop(hdrs[0], dst_chip_id, dst_mesh_id);
        }
        auto far_begin = [&]() {
            if constexpr (!own_far_hdr) {
                route_far(hdrs[0], static_cast<uint16_t>(far_chip_id), dst_mesh_id);
            }
            return far_hdr;
        };
        auto far_end = [&]() {
            if constexpr (!own_far_hdr) {
                route_one_hop(hdrs[0], dst_chip_id, dst_mesh_id);
            }
        };
        conn.open_finish();
        // ---- fabric_fence ----
        // 2-hop readies (STATS_DIRECT_FAR) first (the longer path), to the far chip's port that writes my table
        for (uint32_t i = 0; i < n_far_readies; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(far_readies_idx + 2 * i + 1);
            volatile tt_l1_ptr PACKET_HEADER_TYPE* fh = far_begin();
            fh->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(xy & 0xFFFF, xy >> 16, far_ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(fh), sizeof(PACKET_HEADER_TYPE));
            far_end();
        }
        if (has_far) {
            route_one_hop(hdrs[0], dst_chip_id, dst_mesh_id);
        }
        if (send_ready) {
            hdrs[0]->to_noc_unicast_atomic_inc(
                NocUnicastAtomicIncCommandHeader{get_noc_addr(ready_xy & 0xFFFF, ready_xy >> 16, ready_addr), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
        }
        static_assert(sizeof(PACKET_HEADER_TYPE) % 4 == 0, "header copy by words");
        for (uint32_t h = 1; h < num_headers; ++h) {
            hdrs[h] = PacketHeaderPool::allocate_header();
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdrs[h]);
            volatile tt_l1_ptr uint32_t* f = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hdrs[0]);
            for (uint32_t i = 0; i < sizeof(PACKET_HEADER_TYPE) / 4; ++i) {
                t[i] = f[i];  // the peer route (command fields are rewritten per packet)
            }
        }
        // Router-side (edm-local) NoC address of every destination bank's first page, and the bank page pitch: a
        // bulk packet header then takes its run addresses as base + offset, with none of the per-chunk address
        // re-encoding of the header builders (the bulk is BRISC-bound on per-packet work, Refinement 2).
        // (after the readies: hdrs[0] is the scratch header; its route stays)
        uint64_t bank_base[fast_banks ? nb : 1];
        uint32_t bank_pitch = 0;
        if constexpr (fast_banks) {
            volatile tt_l1_ptr PACKET_HEADER_TYPE* sh = hdrs[0];
            for (uint32_t b = 0; b < nb; ++b) {
                sh->to_noc_unicast_write(NocUnicastCommandHeader{dst.get_noc_addr(b, 0, 0)}, 0);
                bank_base[b] = sh->command_fields.unicast_write.noc_address;
            }
            bank_pitch = static_cast<uint32_t>(dst.get_noc_addr(nb, 0, 0) - dst.get_noc_addr(0, 0, 0));
        }
        if (n_entries_args > 0 || n_stats > 0 || n_raw > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            AGRN_ZONE("ps_fence_wait");
            noc_semaphore_wait_min(ready, 1);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - 1u);
            noc_async_atomic_barrier();
        }
        bool far_waited_stats = false;  // AGRN_FAR_MODE: the stats far send already consumed this call's far ready
        // ---- exchange_stats ----
        // the hubs' near sends, and the far send (STATS_DIRECT_FAR) on a hub or on the far route's link-1 port
        auto do_stats = [&]() {
            volatile tt_l1_ptr uint32_t* records =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_records_local));
            {
                AGRN_ZONE("ps_rec_wait");
                noc_semaphore_wait_min(records, n_active);
            }
            AGRN_ZONE("ps_stats_send");
            volatile tt_l1_ptr uint32_t* far_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(far_ready_addr);
            bool far_sent = false;
            for (uint32_t k = 0; k < n_stats; ++k) {
                const uint32_t q = get_arg_val<uint32_t>(stats_idx + 4 * k);
                const uint32_t wait_arrived = get_arg_val<uint32_t>(stats_idx + 4 * k + 1);
                const uint32_t dxy_arg = get_arg_val<uint32_t>(stats_idx + 4 * k + 2);
                const uint32_t far_chip = get_arg_val<uint32_t>(stats_idx + 4 * k + 3);
                const bool far = far_chip != 0xFFFF;
                if (wait_arrived > 0) {
                    noc_semaphore_wait_min(stats_arrived, wait_arrived);  // upstream's slot landed in my table
                }
                const uint32_t dxy = dxy_arg ? dxy_arg : peer_xy;
                const uint64_t dst_arrived =
                    get_noc_addr(dxy & 0xFFFF, dxy >> 16, far ? stats_far_addr : stats_arrived_addr);
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[0];
                if (far) {
                    {
                        AGRN_ZONE("ps_far_ready");
                        noc_semaphore_wait_min(far_ready, 1);  // the far chip started this call
                    }
                    hdr = far_begin();
                    far_sent = true;
                }
                const uint32_t src = table + q * slot_bytes;
                for (uint32_t off = 0; off < slot_bytes; off += stats_pkt) {
                    const uint32_t n = (slot_bytes - off) < stats_pkt ? slot_bytes - off : stats_pkt;
                    const uint64_t d = get_noc_addr(dxy & 0xFFFF, dxy >> 16, src + off);
                    if (off + n == slot_bytes) {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{d, dst_arrived, 1, true}, n);
                    } else {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{d}, n);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src + off, n, reinterpret_cast<uint32_t>(hdr));
                    noc_async_writes_flushed();  // header 0 is rewritten by the next packet
                }
                if (far) {
                    far_end();
                }
            }
#if !defined(AGRN_GF)
            if (far_sent && !bulk_far) {
                noc_semaphore_inc(get_noc_addr(far_ready_addr), 0u - 1u);  // re-arm (trace-safe)
                noc_async_atomic_barrier();
            }
#endif
            far_waited_stats = far_sent;
        };
#if !defined(AGRN_GF)
        if (n_stats > 0) {
            do_stats();
        }
#else
        // ---- gather_first: raw x to the peers' (and the far chip's) workers, in the stats round's shadow ----
        // My lane's raw x tiles go as scatter packets of up to raw_pack tiles, one chunk per destination worker's cb_x
        // (no receive-side kernel), then ONE header-only flush increment of the receiving chip's notifier counter of
        // my slice, which wakes the slice's workers with one multicast. One packet per tile with a fused increment
        // was measured slower (2 KB packets are fabric-latency bound: target 15.29 us flushed, 12.47 us unflushed).
        // The stats sends (once the records are local) preempt the raw packets between two packets.
        // Raw fabric API on purpose (capability): no kernel_lib / fabric helper scatters one-tile chunks to per-tile
        // destination cores on two routes (peer, 2-hop far) from one port CB.
        bool stats_pending = n_stats > 0;
        volatile tt_l1_ptr uint32_t* records_l =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_records_local));
        bool far_taken = false;
        if (n_raw > 0) {
            AGRN_ZONE("ps_raw");
            const bool raw_far = bulk_far;                    // this port duplicates its tiles to the far chip
            const uint32_t land = get_write_ptr(agrn::cb_x);  // same address on every core of every chip
            constexpr uint32_t NFR = (12 - num_headers - 1) < group ? (12 - num_headers - 1) : group;
            volatile tt_l1_ptr PACKET_HEADER_TYPE* rf[NFR];
            rf[0] = far_hdr;
            if (raw_far) {
                for (uint32_t h = 1; h < NFR; ++h) {
                    rf[h] = PacketHeaderPool::allocate_header();
                    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rf[h]);
                    volatile tt_l1_ptr uint32_t* fw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rf[0]);
                    for (uint32_t i = 0; i < sizeof(PACKET_HEADER_TYPE) / 4; ++i) {
                        t[i] = fw[i];
                    }
                }
            }
            uint32_t hn = 0, fn = 0, hdirty = 0;
            const uint32_t src0 = get_read_ptr(cb_chunks);
            // v2: scatter packets of up to raw_pack tiles (one chunk per destination worker), no per-tile increment;
            // after the lane's last packet ONE header-only increment (flush: lands after the writes) of the
            // receiving chip's notifier counter of my slice (the notifier then wakes the slice's workers)
            auto fill = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* h, uint32_t i0, uint32_t nt, uint32_t which) {
                uint64_t d[4];
                uint16_t sz[4];
                for (uint32_t t = 0; t < nt; ++t) {
                    const uint32_t xy = get_arg_val<uint32_t>(raw_idx + 3 * (i0 + t) + which);
                    const uint32_t off = get_arg_val<uint32_t>(raw_idx + 3 * (i0 + t) + 2);
                    d[t] = get_noc_addr(xy & 0xFFFF, xy >> 16, land + off);
                    sz[t] = static_cast<uint16_t>(page_bytes);
                }
                if (nt == 1) {
                    h->to_noc_unicast_write(NocUnicastCommandHeader{d[0]}, page_bytes);
                } else {
                    h->to_noc_unicast_scatter_write(
                        NocUnicastScatterCommandHeader(d, sz, static_cast<uint8_t>(nt)), nt * page_bytes);
                }
            };
            for (uint32_t i = 0; i < n_raw; i += raw_pack) {
                const uint32_t nt = (n_raw - i) < raw_pack ? n_raw - i : raw_pack;
                if (stats_pending && *records_l >= n_active) {
                    noc_async_writes_flushed();  // hdrs[0] / far_hdr are rewritten by the stats sends
                    hdirty = 0;
                    do_stats();
                    stats_pending = false;
                }
                cb_wait_front(cb_chunks, i + nt);
                const uint32_t src = src0 + i * page_bytes;
                if (raw_far) {
                    if (!far_taken) {
                        if (!far_waited_stats) {
                            AGRN_ZONE("ps_far_ready");
                            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(far_ready_addr), 1);
                        }
                        far_taken = true;
                    }
                    const uint32_t hk = fn;
                    fn = (fn + 1 == NFR) ? 0 : fn + 1;
                    if (hdirty & (1u << (16 + hk))) {
                        noc_async_writes_flushed();
                        hdirty = 0;
                    }
                    hdirty |= 1u << (16 + hk);
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* fh = rf[hk];
                    fill(fh, i, nt, 1);
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src, nt * page_bytes, reinterpret_cast<uint32_t>(fh));
                }
                {
                    const uint32_t hk = hn;
                    hn = (hn + 1 == num_headers) ? 0 : hn + 1;
                    if (hdirty & (1u << hk)) {
                        noc_async_writes_flushed();
                        hdirty = 0;
                    }
                    hdirty |= 1u << hk;
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* nh = hdrs[hk];
                    fill(nh, i, nt, 0);
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src, nt * page_bytes, reinterpret_cast<uint32_t>(nh));
                }
            }
            // the notifier increments (header-only, flush), far first
            noc_async_writes_flushed();
            if (raw_far) {
                rf[0]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                    get_noc_addr(raw_fn_xy & 0xFFFF, raw_fn_xy >> 16, get_semaphore(raw_fn_addr)), 1, true});
                conn.wait_for_empty_write_slot();
                conn.send_payload_flush_blocking_from_address(
                    reinterpret_cast<uint32_t>(rf[0]), sizeof(PACKET_HEADER_TYPE));
            }
            hdrs[0]->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                get_noc_addr(raw_nn_xy & 0xFFFF, raw_nn_xy >> 16, get_semaphore(raw_nn_addr)), 1, true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(
                reinterpret_cast<uint32_t>(hdrs[0]), sizeof(PACKET_HEADER_TYPE));
            noc_async_writes_flushed();
            cb_pop_front(cb_chunks, n_raw);
        }
        if (stats_pending) {
            noc_async_writes_flushed();
            do_stats();
        }
        if (far_taken || far_waited_stats) {
            noc_semaphore_inc(get_noc_addr(far_ready_addr), 0u - 1u);  // re-arm (trace-safe): one ready per call
            noc_async_atomic_barrier();
        }
#endif
        // ---- announce_stats_ready ----
        if (is_hub) {
            {
                AGRN_ZONE("ps_stats_wait");
                noc_semaphore_wait_min(stats_arrived, stats_expect_in);
                noc_semaphore_wait_min(stats_far_arrived, stats_expect_far);
            }
            // the hub's reader multicasts stats-ready over the program grid (NoC0, see the port reader)
            // (the reader multicasts the table, then re-arms stats_arrived)
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_stats_done)) = 1;
        }
        // ---- gather_normalized_slices ----
        const uint64_t arrival_noc = get_noc_addr(peer_xy & 0xFFFF, peer_xy >> 16, arrival_addr);
        uint32_t sent = 0;
        uint32_t unflushed = 0;
        uint32_t chunks_left = 0;
        for (uint32_t k = 0; k < n_entries; ++k) {
            chunks_left += get_arg_val<uint32_t>(entries_idx + 2 * k + 1);
        }
        // A header is rewritten (command fields only; the route stays) once the NoC has read its previous packet.
        uint32_t h_next = 0, dirty = 0;
        auto next_header = [&]() {
            const uint32_t hk = h_next;
            h_next = (h_next + 1 == num_headers) ? 0 : h_next + 1;
            if (dirty & (1u << hk)) {
                noc_async_writes_flushed();
                dirty = 0;
            }
            dirty |= 1u << hk;
            return hdrs[hk];
        };
        // The command fields of one bulk packet. Returns true when its increment must follow as a header-only packet
        // (an increment on a scatter write of more than 2 runs).
        auto fill_header = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, const Packet& pk, bool inc) -> bool {
            const uint32_t bytes = pk.pages * page_bytes;
            uint16_t sz[4];
            for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                sz[ri] = static_cast<uint16_t>(pk.n[ri] * page_bytes);
            }
            if (fast_banks && !inc) {
                // the header builders' fields, written directly from the precomputed bank addresses
                if (pk.nr == 1) {
                    hdr->noc_send_type = NOC_UNICAST_WRITE;
                    hdr->command_fields.unicast_write.noc_address =
                        bank_base[pk.first[0] % nb] + (pk.first[0] / nb) * bank_pitch;
                } else {
                    // the scatter command fields as ten 32-bit stores (layout pinned by the static_asserts above)
                    hdr->noc_send_type = NOC_UNICAST_SCATTER_WRITE;
                    volatile tt_l1_ptr uint32_t* w =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&hdr->command_fields.unicast_scatter_write);
                    for (uint32_t ri = 0; ri < NOC_SCATTER_WRITE_MAX_CHUNKS; ++ri) {
                        const uint64_t ad =
                            ri < pk.nr ? bank_base[pk.first[ri] % nb] + (pk.first[ri] / nb) * bank_pitch : 0;
                        w[2 * ri] = static_cast<uint32_t>(ad);
                        w[2 * ri + 1] = static_cast<uint32_t>(ad >> 32);
                    }
                    const uint32_t s1 = pk.nr > 2 ? sz[1] : 0, s2 = pk.nr > 3 ? sz[2] : 0;
                    w[8] = static_cast<uint32_t>(sz[0]) | (s1 << 16);
                    w[9] = s2 | (pk.nr << 16) | (static_cast<uint32_t>(scatter_enc) << 24);
                }
                hdr->payload_size_bytes = static_cast<uint16_t>(bytes);
                return false;
            }
            uint64_t d[4];
            for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                d[ri] = dst.get_noc_addr(pk.first[ri], 0, 0);  // NoC0 coordinates (header builders)
            }
            if (pk.nr == 1) {
                if (inc) {
                    hdr->to_noc_fused_unicast_write_atomic_inc(
                        NocUnicastAtomicIncFusedCommandHeader{d[0], arrival_noc, 1, true}, bytes);
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{d[0]}, bytes);
                }
                return false;
            }
            if (pk.nr == 2 && inc) {
                hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                    NocUnicastScatterAtomicIncFusedCommandHeader({d[0], d[1]}, arrival_noc, {sz[0]}, 1, true), bytes);
                return false;
            }
            hdr->to_noc_unicast_scatter_write(
                NocUnicastScatterCommandHeader(d, sz, static_cast<uint8_t>(pk.nr)), bytes);
            return inc;
        };

        // AGRN_FAR_MODE: far headers (route_far), rotated like the near ones
        constexpr uint32_t NF = far_mode == 0 ? 1 : ((12 - num_headers - 1) < group ? (12 - num_headers - 1) : group);
        static_assert(far_mode == 0 || own_far_hdr, "far header pool");
        volatile tt_l1_ptr PACKET_HEADER_TYPE* fhdrs[NF];
        uint64_t far_arrival_noc = 0;
        uint32_t f_next = 0, f_dirty = 0, far_sent_n = 0;
        if constexpr (far_mode != 0) {
            if (bulk_far && n_entries > 0) {
                far_arrival_noc = get_noc_addr(far_arr_xy & 0xFFFF, far_arr_xy >> 16, arrival_addr);
                fhdrs[0] = far_hdr;
                for (uint32_t h = 1; h < NF; ++h) {
                    fhdrs[h] = PacketHeaderPool::allocate_header();
                    volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fhdrs[h]);
                    volatile tt_l1_ptr uint32_t* fw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(fhdrs[0]);
                    for (uint32_t i = 0; i < sizeof(PACKET_HEADER_TYPE) / 4; ++i) {
                        t[i] = fw[i];
                    }
                }
                if (!far_waited_stats) {
                    AGRN_ZONE("ps_far_ready");
                    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(far_ready_addr), 1);
                }
            }
        }
        (void)far_spec;
        (void)far_arr_xy;

        AGRN_ZONE("ps_bulk");
        constexpr uint32_t n_slots = 2 * group;
        const uint32_t desc_base = get_read_ptr(cb_desc);
        uint32_t taken = 0;  // packets taken from the port CB (= the reader's issue index)
        for (uint32_t k = 0; k < n_entries; ++k) {
            const uint32_t entry_total = get_arg_val<uint32_t>(entries_idx + 2 * k + 1);
            if (k == 1) {
                AGRN_ZONE("ps_relay_start");  // marker
            }
            for (uint32_t pi = 0; pi < entry_total; ++pi) {
                cb_wait_front(cb_chunks, run_pages * (unflushed + 1));
                if (k == 0 && pi == 0) {
                    AGRN_ZONE("ps_own_pkt0");  // marker: first own packet handed over
                }
                invalidate_l1_cache();  // the slot's descriptor was written by the reader (NCRISC)
                Packet pk;
                {
                    volatile tt_l1_ptr PacketDesc* dsc =
                        reinterpret_cast<volatile tt_l1_ptr PacketDesc*>(desc_base + (taken % n_slots) * DESC_BYTES);
                    pk.nr = dsc->nr;
                    pk.pages = dsc->pages;
                    for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                        pk.first[ri] = dsc->first[ri];
                        pk.n[ri] = dsc->n[ri];
                    }
                }
                ++taken;
                const uint32_t src = get_read_ptr(cb_chunks) + unflushed * chunk_bytes;
                // The increment lands only after the packet's writes (flush), stalling the receiving router, so only
                // every inc_every-th packet and each entry's last carry one (fabric_all_gather).
                const bool inc = (++sent % inc_every) == 0 || pi + 1 == entry_total;
                if constexpr (far_mode == 0) {
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
                    const bool extra_inc = fill_header(hdr, pk, inc);
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(src, pk.pages * page_bytes, reinterpret_cast<uint32_t>(hdr));
                    if (extra_inc) {
                        // > 2 runs: a header-only increment after the scatter write (flush: lands after the writes)
                        volatile tt_l1_ptr PACKET_HEADER_TYPE* ih = next_header();
                        ih->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{arrival_noc, 1, true});
                        conn.wait_for_empty_write_slot();
                        conn.send_payload_flush_blocking_from_address(
                            reinterpret_cast<uint32_t>(ih), sizeof(PACKET_HEADER_TYPE));
                    }
                } else {
                    auto fill_header_far = [&](volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr,
                                               const Packet& pk,
                                               bool inc,
                                               uint64_t arrival_noc) -> bool {
                        // (a copy of fill_header with the increment target as a parameter: the near path keeps the
                        // op's code unchanged)
                        const uint32_t bytes = pk.pages * page_bytes;
                        uint16_t sz[4];
                        for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                            sz[ri] = static_cast<uint16_t>(pk.n[ri] * page_bytes);
                        }
                        if (fast_banks && !inc) {
                            // the header builders' fields, written directly from the precomputed bank addresses
                            if (pk.nr == 1) {
                                hdr->noc_send_type = NOC_UNICAST_WRITE;
                                hdr->command_fields.unicast_write.noc_address =
                                    bank_base[pk.first[0] % nb] + (pk.first[0] / nb) * bank_pitch;
                            } else {
                                // the scatter command fields as ten 32-bit stores (layout pinned by the static_asserts
                                // above)
                                hdr->noc_send_type = NOC_UNICAST_SCATTER_WRITE;
                                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                    &hdr->command_fields.unicast_scatter_write);
                                for (uint32_t ri = 0; ri < NOC_SCATTER_WRITE_MAX_CHUNKS; ++ri) {
                                    const uint64_t ad =
                                        ri < pk.nr ? bank_base[pk.first[ri] % nb] + (pk.first[ri] / nb) * bank_pitch
                                                   : 0;
                                    w[2 * ri] = static_cast<uint32_t>(ad);
                                    w[2 * ri + 1] = static_cast<uint32_t>(ad >> 32);
                                }
                                const uint32_t s1 = pk.nr > 2 ? sz[1] : 0, s2 = pk.nr > 3 ? sz[2] : 0;
                                w[8] = static_cast<uint32_t>(sz[0]) | (s1 << 16);
                                w[9] = s2 | (pk.nr << 16) | (static_cast<uint32_t>(scatter_enc) << 24);
                            }
                            hdr->payload_size_bytes = static_cast<uint16_t>(bytes);
                            return false;
                        }
                        uint64_t d[4];
                        for (uint32_t ri = 0; ri < pk.nr; ++ri) {
                            d[ri] = dst.get_noc_addr(pk.first[ri], 0, 0);  // NoC0 coordinates (header builders)
                        }
                        if (pk.nr == 1) {
                            if (inc) {
                                hdr->to_noc_fused_unicast_write_atomic_inc(
                                    NocUnicastAtomicIncFusedCommandHeader{d[0], arrival_noc, 1, true}, bytes);
                            } else {
                                hdr->to_noc_unicast_write(NocUnicastCommandHeader{d[0]}, bytes);
                            }
                            return false;
                        }
                        if (pk.nr == 2 && inc) {
                            hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                                NocUnicastScatterAtomicIncFusedCommandHeader(
                                    {d[0], d[1]}, arrival_noc, {sz[0]}, 1, true),
                                bytes);
                            return false;
                        }
                        hdr->to_noc_unicast_scatter_write(
                            NocUnicastScatterCommandHeader(d, sz, static_cast<uint8_t>(pk.nr)), bytes);
                        return inc;
                    };

                    // one far copy (unicast, 2 hops)
                    auto far_copy = [&]() {
                        const bool inc_f = (++far_sent_n % inc_every) == 0 || pi + 1 == entry_total;
                        const uint32_t hk = f_next;
                        f_next = (f_next + 1 == NF) ? 0 : f_next + 1;
                        if (f_dirty & (1u << hk)) {
                            noc_async_writes_flushed();
                            f_dirty = 0;
                            dirty = 0;
                        }
                        f_dirty |= 1u << hk;
                        volatile tt_l1_ptr PACKET_HEADER_TYPE* fh = fhdrs[hk];
                        const bool extra_f = fill_header_far(fh, pk, inc_f, far_arrival_noc);
                        conn.wait_for_empty_write_slot();
                        conn.send_current_slot_non_blocking(src, pk.pages * page_bytes, reinterpret_cast<uint32_t>(fh));
                        if (extra_f) {
                            // the header-only increment on the same far route: reuse the header once the
                            // NoC has read it
                            noc_async_writes_flushed();
                            fh->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{far_arrival_noc, 1, true});
                            conn.wait_for_empty_write_slot();
                            conn.send_payload_flush_blocking_from_address(
                                reinterpret_cast<uint32_t>(fh), sizeof(PACKET_HEADER_TYPE));
                        }
                    };
                    if (bulk_far && k == 0) {
                        far_copy();  // far copy first (the 2-hop copy has the longer path)
                    }
                    {
                        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = next_header();
                        const bool extra_inc = fill_header(hdr, pk, inc);
                        conn.wait_for_empty_write_slot();
                        conn.send_current_slot_non_blocking(
                            src, pk.pages * page_bytes, reinterpret_cast<uint32_t>(hdr));
                        if (extra_inc) {
                            // > 2 runs: a header-only increment after the scatter write (flush: lands after the writes)
                            volatile tt_l1_ptr PACKET_HEADER_TYPE* ih = next_header();
                            ih->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{arrival_noc, 1, true});
                            conn.wait_for_empty_write_slot();
                            conn.send_payload_flush_blocking_from_address(
                                reinterpret_cast<uint32_t>(ih), sizeof(PACKET_HEADER_TYPE));
                        }
                    }
                }
                --chunks_left;
                // pops stay on group boundaries of the 2-group CB (the read offset never wraps), plus the last
                if (++unflushed == group || chunks_left == 0) {
                    noc_async_writes_flushed();  // sources + headers of the in-flight packets have left L1
                    dirty = 0;
                    f_dirty = 0;
                    cb_pop_front(cb_chunks, run_pages * unflushed);
                    unflushed = 0;
                }
            }
        }
        noc_async_writes_flushed();
        if constexpr (far_mode != 0) {
#if defined(AGRN_GF)
            if (false) {  // gather_first: re-armed after the raw sends
#else
            if (bulk_far && (n_entries > 0 || far_waited_stats)) {
#endif
                noc_semaphore_inc(get_noc_addr(far_ready_addr), 0u - 1u);  // re-arm (trace-safe)
                noc_async_atomic_barrier();
            }
        }
        conn.close();
    } else if (is_hub) {
        // receive-only hub (an end of a line): its table is complete once the own records and every expected slot
        // landed; its reader announces it
        noc_semaphore_wait_min(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_records_local)), n_active);
        noc_semaphore_wait_min(stats_arrived, stats_expect_in);
        noc_semaphore_wait_min(stats_far_arrived, stats_expect_far);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(agrn::sem_stats_done)) = 1;
    }
}
