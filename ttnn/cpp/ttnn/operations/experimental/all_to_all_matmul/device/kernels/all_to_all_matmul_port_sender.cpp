// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_to_all_matmul port sender (RISCV_0 / NoC 0), one per (direction, link) port core, on its own fabric
// connection (routing plane = link).
//
//   zeroed        before its first ready a port waits until every compute core of this chip that receives anything
//                 has zeroed its arrival counters (cb_sync), and ports[0] its rope counter (ZEROED_SEM): no arrival may
//                 land before that.
//   send_readies  header-only atomic incs of the caller's ready_semaphore on every port that writes into this chip
//                 (this program running means this chip's previous call, including the compute that read its landing
//                 slots, is done), in this chip's field (1 << (kReadyFieldBits * my_q)): a target port has one field
//                 per destination chip it writes into, the destination's ring position.
//   send groups   the entries are sent in groups of consecutive entries to one destination chip (the host orders
//                 them nearest destination first). Before a group's first packet the port waits for that
//                 destination's ready field only, so a 1-hop group starts after a 1-hop round trip and the 2-hop ready
//                 is awaited behind it. Then takes it back (-1 in that field): the ready_semaphore is zero again when
//                 the call ends.
//   packets       cut like all_to_all_matmul_stream.hpp (the port reader's walk; keep the two in step), over
//                 sub-entries: an entry, or one tail M-split piece of it (a row range delivered to its own core and
//                 arrival counter; tiles in word 0's high half). Packing makes the group one tile stream either way.
//                 From cb_port_chunks straight into the destination compute core's landing slot (same L1 address on
//                 every chip); route by destination node (fabric_set_unicast_route: the routing table's own route, 1 or
//                 2 hops). A packet that ends an entry is fused with an increment of that slot's arrival counter; a
//                 packed packet that straddles two entries is a 2-chunk fused scatter write (end of entry e, start of
//                 entry e + 1) + entry e's increment. One flush + pop per batch (mirrors the reader's batch rule).
// Packet headers: one ring of hdrs_per_dest pre-routed headers per destination chip; a header is rewritten only after
// a flush.
//
// q-stem mode (RT > 0), after the entries: the rope groups (the reader's rope walk). Every rope packet is a scatter
// write of its tiles straight into their rope_seq pages on the destination chip (same address on every chip); a
// group ends with a header-only increment (flush) of the destination's rope arrival counter (a cb_sync slot of its
// ports[0], zeroed there before that chip's readies went out), which that chip's ports[0] sender awaits (ROPE_WAIT
// groups) before its program ends, so rope_seq is complete when the op is. The destinations' readies were awaited by
// their entries.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "all_to_all_matmul_stream.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/all_to_all_matmul_args.hpp"

using namespace tt::tt_fabric;
using namespace all_to_all_matmul;

namespace {
inline void route_to(volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr, uint16_t chip_id, uint16_t mesh_id) {
#if (defined(ROUTING_MODE) && ((ROUTING_MODE & ROUTING_MODE_2D) != 0)) || defined(EMULE_FABRIC_2D)
    (void)fabric_set_unicast_route(hdr, chip_id, mesh_id);
#else
#error "all_to_all_matmul routes by destination node: a 2D fabric config is required"
#endif
}
constexpr uint32_t READY_WORDS = port_sender_ready::COUNT;  // destination index, target port x, y
constexpr uint32_t ENTRY_WORDS = port_sender_sub::COUNT;    // destination index | tiles, x, y, slot offset, arrival
constexpr uint32_t DEST_WORDS = port_sender_dest::COUNT;    // chip id, mesh id, ready field, rope core, via
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(port_sender_ct::CB_PORT_CHUNKS);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(port_sender_ct::TILE_BYTES);
    constexpr uint32_t packet_tiles = get_compile_time_arg_val(port_sender_ct::PACKET_TILES);
    constexpr uint32_t batch_chunks = get_compile_time_arg_val(port_sender_ct::BATCH_CHUNKS);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(port_sender_ct::SLOT_TILES);
    constexpr uint32_t max_headers = get_compile_time_arg_val(port_sender_ct::MAX_HEADERS);
    constexpr bool pack = get_compile_time_arg_val(port_sender_ct::PACK) != 0;
    constexpr uint32_t Rt = get_compile_time_arg_val(port_sender_ct::RT);  // q-stem: rope tiles per row; 0 = off
    constexpr uint32_t RtD = Rt > 0 ? Rt : 1;  // divisor (the rope code is dead when Rt = 0)
    constexpr uint32_t rope_packet_tiles = get_compile_time_arg_val(port_sender_ct::ROPE_PACKET_TILES);
    constexpr uint32_t RptD = rope_packet_tiles > 0 ? rope_packet_tiles : 1;
    constexpr uint32_t B = get_compile_time_arg_val(port_sender_ct::B);
    constexpr uint32_t H = get_compile_time_arg_val(port_sender_ct::H);
    constexpr uint32_t Mq_t = get_compile_time_arg_val(port_sender_ct::MQ_T);
    static_assert(Rt == 0 || (rope_packet_tiles >= 1 && rope_packet_tiles <= NOC_SCATTER_WRITE_MAX_CHUNKS));
    // Row blocks: everything from the ready fence on runs once per block. Before block rb > 0 every compute core of
    // this chip has emptied its landing slots (each bumps this core's freed counter once per block); then the readies
    // go out again and the destinations' readies are awaited again. rope_seq rows of block rb start at rb * Mq_t.
    constexpr uint32_t row_blocks = get_compile_time_arg_val(port_sender_ct::ROW_BLOCKS);
    constexpr uint32_t MqF_t = get_compile_time_arg_val(port_sender_ct::MQ_T_FULL);
    constexpr auto rope_args = TensorAccessorArgs<port_sender_ct::COUNT>();  // RT = 0: a placeholder, unused
    // cb_a_landed's base: the first circular buffer, at the same address on every core of every chip; cb_sync follows
    // it on the same cores (the arrival counters, then the rope counter)
    const uint32_t landing_addr = get_write_ptr(get_compile_time_arg_val(port_sender_ct::CB_A_LANDED));
    const uint32_t sync_addr = get_write_ptr(get_compile_time_arg_val(port_sender_ct::CB_SYNC));
    const uint32_t rope_sem_addr =
        sync_addr + get_compile_time_arg_val(port_sender_ct::ROPE_SLOT) * all_to_all_matmul::kSyncSlotBytes;
    // the caller's ready_semaphore (the same address on every port core of every chip) and this chip's field in it
    const uint32_t ready_addr = get_common_arg_val<uint32_t>(port_sender_common::READY_ADDR);
    const uint32_t my_ready = 1u << (kReadyFieldBits * get_common_arg_val<uint32_t>(port_sender_common::MY_Q));
    static_assert(max_headers >= 1 && max_headers <= 12, "packet header pool: <= 12 headers per RISC");
    static_assert(!pack || packet_tiles <= slot_tiles, "packing needs packet_tiles <= slot_tiles");
    constexpr uint32_t packet_bytes = packet_tiles * tile_bytes;

    const bool has_conn = get_arg_val<uint32_t>(port_sender_rt::HAS_CONN) != 0;
    const uint32_t n_dest = get_arg_val<uint32_t>(port_sender_rt::N_DEST);
    const uint32_t hdrs_per_dest = get_arg_val<uint32_t>(port_sender_rt::HDRS_PER_DEST);
    size_t a = port_sender_rt::DESTS_BASE;
    const uint32_t dest_idx = a;  // per destination: chip id, mesh id, ready field (0: no data to it), ...
    a += DEST_WORDS * n_dest;
    const uint32_t n_ready_out = get_arg_val<uint32_t>(a++);
    const uint32_t ready_idx = a;
    a += READY_WORDS * n_ready_out;
    const uint32_t n_entries = get_arg_val<uint32_t>(a++);
    const uint32_t entry_idx = a;
    a += ENTRY_WORDS * n_entries;
    const uint32_t n_rope = get_arg_val<uint32_t>(a++);
    const uint32_t rope_idx = a;
    a += n_rope;
    const uint32_t n_zero_signal = get_arg_val<uint32_t>(a++);
    const uint32_t zero_signal_idx = a;
    a += 2 * n_zero_signal;

    // q-stem: this core holds the chip's rope arrival counter (this call's cb_sync slot). Zeroed now, before any port
    // of this chip sends a ready (each waits for this core's ZEROED_SEM bump); the fence waits for every rope group
    // bound here.
    if constexpr (Rt > 0) {
        if (get_arg_val<uint32_t>(port_sender_rt::ROPE_WAIT) != 0) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rope_sem_addr)[0] = 0;
            for (uint32_t p = 0; p < n_zero_signal; ++p) {
                noc_semaphore_inc(
                    get_noc_addr(
                        get_arg_val<uint32_t>(zero_signal_idx + 2 * p),
                        get_arg_val<uint32_t>(zero_signal_idx + 2 * p + 1),
                        get_semaphore(sem::ZEROED)),
                    1);
            }
        }
    }
    auto rope_fence = [&]() {
        if constexpr (Rt > 0) {
            const uint32_t groups = get_arg_val<uint32_t>(port_sender_rt::ROPE_WAIT);
            if (groups != 0) {
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rope_sem_addr), groups * row_blocks);
            }
        }
        noc_async_atomic_barrier();  // the ZEROED_SEM bumps
    };
    if (!has_conn) {
        rope_fence();
        return;
    }
    const uint32_t zeroed_wait = get_arg_val<uint32_t>(a++);  // ZEROED_SEM bumps before the first ready
    const uint32_t n_compute = get_arg_val<uint32_t>(a++);    // FREED_SEM bumps per row block
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);  // appended last
    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdrs[max_headers];
    ASSERT(n_dest * hdrs_per_dest <= max_headers);
    // Connection handshake in flight while the headers are built; open_finish() waits for its reads.
    conn.open_start();
    {
        // One route per destination, built in BRISC local memory (stack) and stored word by word into that
        // destination's L1 headers: fabric_set_unicast_route straight on an L1 header is slow (byte-wise volatile
        // stores, bit-field read-modify-writes) and there are up to 12 headers. Only [routing_fields, end) is
        // stored: that is everything the route writes; the command fields before it are rewritten by to_noc_* for
        // every packet.
        constexpr uint32_t HDR_WORDS = (sizeof(PACKET_HEADER_TYPE) + 3) / 4;
        alignas(16) uint32_t img[HDR_WORDS];
        volatile tt_l1_ptr PACKET_HEADER_TYPE* img_hdr = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(img);
        // offsetof is rejected on the (non-standard-layout) header type: take the member's address
        const uint32_t route_off = static_cast<uint32_t>(
            reinterpret_cast<uintptr_t>(&img_hdr->routing_fields) - reinterpret_cast<uintptr_t>(img));
        ASSERT(route_off % 4 == 0);
        const uint32_t w0 = route_off / 4;
        for (uint32_t d = 0; d < n_dest; ++d) {
            const uint32_t drec = dest_idx + DEST_WORDS * d;
            const uint16_t chip = static_cast<uint16_t>(get_arg_val<uint32_t>(drec + port_sender_dest::CHIP_ID));
            const uint16_t mesh = static_cast<uint16_t>(get_arg_val<uint32_t>(drec + port_sender_dest::MESH_ID));
            const uint32_t via = get_arg_val<uint32_t>(drec + port_sender_dest::VIA);
            if (via == 0) {
                route_to(img_hdr, chip, mesh);
            } else {
                // Two hops straight on through the neighbour via - 1: route to it, then make its byte forward the
                // way this chip's does and move the delivery to the destination's byte.
                route_to(img_hdr, static_cast<uint16_t>(via - 1), mesh);
                tt_l1_ptr routing_l1_info_t* rt = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
                const uint32_t xs = rt->mesh_x_size;
                const uint32_t ys = rt->mesh_y_size;
                volatile uint8_t* rb = img_hdr->route_buffer;
                const uint8_t act_y = rb[rt->my_mesh_coord_y];
                if (act_y != 0) {
                    rb[(via - 1) / xs] = act_y;
                    rb[chip / xs] = 0;
                } else {
                    rb[ys + (via - 1) % xs] = rb[ys + rt->my_mesh_coord_x];
                    rb[ys + chip % xs] = Routing2DCodec::ACTION_LOCAL_DELIVER;
                }
                img_hdr->dst_start_node_id = (static_cast<uint32_t>(mesh) << 16) | chip;
            }
            for (uint32_t i = 0; i < hdrs_per_dest; ++i) {
                volatile tt_l1_ptr PACKET_HEADER_TYPE* h = PacketHeaderPool::allocate_header();
                hdrs[d * hdrs_per_dest + i] = h;
                volatile tt_l1_ptr uint32_t* hw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h);
                for (uint32_t w = w0; w < HDR_WORDS; ++w) {
                    hw[w] = img[w];
                }
            }
        }
    }
    conn.open_finish();

    uint32_t used[max_headers];  // headers of each destination used since the last flush
    for (uint32_t d = 0; d < n_dest; ++d) {
        used[d] = 0;
    }
    auto flushed = [&]() {
        noc_async_writes_flushed();  // packet sources + headers have left L1
        for (uint32_t d = 0; d < n_dest; ++d) {
            used[d] = 0;
        }
    };
    uint32_t pos = 0;
    uint32_t awaited = 0;  // bit d: destination d's ready consumed (this block)
    for (uint32_t rb = 0; rb < row_blocks; ++rb) {
    if (rb == 0) {
        // every arrival counter of this chip (and the rope counter) is zeroed: the readies may go out
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem::ZEROED)), zeroed_wait);
    } else {
        // this chip's landing slots are free again: every compute core has emptied its slots of block rb - 1
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem::FREED)), n_compute * rb);
        flushed();
        awaited = 0;
    }
    // ---- ready fence: send every ready; the waits are per destination group (below) ----
    auto wait_ready = [&](uint32_t d) {
        const uint32_t pos1 = get_arg_val<uint32_t>(dest_idx + DEST_WORDS * d + port_sender_dest::READY);
        if (pos1 == 0 || (awaited >> d) & 1) {
            return;
        }
        awaited |= 1u << d;
        // the destination's field of the ready_semaphore: at most one ready pending in it, then taken back
        const uint32_t shift = kReadyFieldBits * (pos1 - 1);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
        do {
            invalidate_l1_cache();
        } while (((*ready >> shift) & kReadyFieldMask) == 0);
        noc_semaphore_inc(get_noc_addr(ready_addr), 0u - (1u << shift));
    };
    for (uint32_t k = 0; k < n_ready_out; ++k) {
        const uint32_t t = ready_idx + k * READY_WORDS;
        volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr =
            hdrs[get_arg_val<uint32_t>(t + port_sender_ready::DEST_INDEX) * hdrs_per_dest];
        hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
            get_noc_addr(
                get_arg_val<uint32_t>(t + port_sender_ready::X), get_arg_val<uint32_t>(t + port_sender_ready::Y), ready_addr),
            my_ready,
            true});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
    }
    // ---- entries ----
    for (uint32_t g0 = 0; g0 < n_entries;) {
        // group: entries [g0, g1) to one destination chip
        const uint32_t d =
            get_arg_val<uint32_t>(entry_idx + g0 * ENTRY_WORDS + port_sender_sub::WORD0) & port_sender_sub::DEST_MASK;
        uint32_t g1 = g0 + 1;
        while (g1 < n_entries && (get_arg_val<uint32_t>(entry_idx + g1 * ENTRY_WORDS + port_sender_sub::WORD0) &
                                  port_sender_sub::DEST_MASK) == d) {
            ++g1;
        }
        wait_ready(d);
        // Sub-entries: an entry, or a tail M-split piece of one (rows of the same entry delivered to another core,
        // own arrival counter). The tile stream of the group is the reader's (packing); without packing every
        // sub-entry is a whole entry (host rule), so the per-entry cut matches the reader's too.
        auto tiles_of = [&](uint32_t e) {
            return get_arg_val<uint32_t>(entry_idx + e * ENTRY_WORDS + port_sender_sub::WORD0) >>
                   port_sender_sub::TILES_SHIFT;
        };
        uint32_t group_tiles = 0, packets = 0;
        for (uint32_t e = g0; e < g1; ++e) {
            group_tiles += tiles_of(e);
            packets += (tiles_of(e) + packet_tiles - 1) / packet_tiles;
        }
        if constexpr (pack) {
            packets = (group_tiles + packet_tiles - 1) / packet_tiles;
        }
        struct {
            uint32_t e = 0, off = 0;
        } w;
        uint32_t left_group = group_tiles;
        for (uint32_t c = 0; c < packets;) {
            const uint32_t room = batch_chunks - pos % batch_chunks;
            const uint32_t need = (packets - c) < room ? (packets - c) : room;
            // Wait packet by packet (the reader may push a batch packet by packet); one flush + pop per batch.
            const uint32_t rp = get_read_ptr(cb_port_chunks);
            for (uint32_t i = 0; i < need; ++i) {
                if (!cb_pages_available_at_front(cb_port_chunks, i + 1)) {
                    cb_wait_front(cb_port_chunks, i + 1);
                }
                const uint32_t rec = entry_idx + (g0 + w.e) * ENTRY_WORDS;
                const uint32_t e_tiles =
                    get_arg_val<uint32_t>(rec + port_sender_sub::WORD0) >> port_sender_sub::TILES_SHIFT;
                const uint32_t left_entry = e_tiles - w.off;
                uint32_t n = packet_tiles;
                if constexpr (pack) {
                    n = left_group < n ? left_group : n;
                } else {
                    n = left_entry < n ? left_entry : n;
                }
                const uint32_t n0 = left_entry < n ? left_entry : n;
                const uint32_t n1 = n - n0;
                left_group -= n;
                const uint32_t x = get_arg_val<uint32_t>(rec + port_sender_sub::X);
                const uint32_t y = get_arg_val<uint32_t>(rec + port_sender_sub::Y);
                const uint32_t arrival_addr = sync_addr + get_arg_val<uint32_t>(rec + port_sender_sub::ARRIVAL_OFFSET);
                const uint64_t dst = get_noc_addr(
                    x,
                    y,
                    landing_addr + get_arg_val<uint32_t>(rec + port_sender_sub::SLOT_OFFSET) + w.off * tile_bytes);
                const bool ends_entry = w.off + n0 == e_tiles;
                auto advance = [&]() {
                    w.off += n0 + n1;
                    if (w.off >= e_tiles) {
                        w.off -= e_tiles;
                        ++w.e;
                    }
                };
                const uint32_t bytes = (n0 + n1) * tile_bytes;
                if (used[d] == hdrs_per_dest) {
                    flushed();
                }
                volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[d * hdrs_per_dest + used[d]++];
                if (ends_entry) {
                    const uint64_t arrival_noc = get_noc_addr(x, y, arrival_addr);
                    if (n1 > 0) {
                        const uint32_t rec1 = rec + ENTRY_WORDS;
                        const uint64_t dst1 = get_noc_addr(
                            get_arg_val<uint32_t>(rec1 + port_sender_sub::X),
                            get_arg_val<uint32_t>(rec1 + port_sender_sub::Y),
                            landing_addr + get_arg_val<uint32_t>(rec1 + port_sender_sub::SLOT_OFFSET));
                        hdr->to_noc_fused_unicast_scatter_write_atomic_inc(
                            NocUnicastScatterAtomicIncFusedCommandHeader(
                                {dst, dst1}, arrival_noc, {static_cast<uint16_t>(n0 * tile_bytes)}, 1, true),
                            bytes);
                    } else {
                        hdr->to_noc_fused_unicast_write_atomic_inc(
                            NocUnicastAtomicIncFusedCommandHeader{dst, arrival_noc, 1, true}, bytes);
                    }
                } else {
                    hdr->to_noc_unicast_write(NocUnicastCommandHeader{dst}, bytes);
                }
                conn.wait_for_empty_write_slot();
                conn.send_current_slot_non_blocking(rp + i * packet_bytes, bytes, reinterpret_cast<uint32_t>(hdr));
                advance();
            }
            flushed();
            cb_pop_front(cb_port_chunks, need);
            pos += need;
            c += need;
        }
        g0 = g1;
    }
    if constexpr (Rt > 0) {
        constexpr uint32_t rope_entry_tiles = B * Mq_t * Rt;
        const auto rope =
            TensorAccessor(rope_args, get_common_arg_val<uint32_t>(port_sender_common::ROPE_ADDR), tile_bytes);
        for (uint32_t g0 = 0; g0 < n_rope;) {
            // group: rope entries [g0, g1) to one destination chip
            const uint32_t d = get_arg_val<uint32_t>(rope_idx + g0) >> port_sender_rope::DEST_SHIFT;
            uint32_t g1 = g0 + 1;
            while (g1 < n_rope && (get_arg_val<uint32_t>(rope_idx + g1) >> port_sender_rope::DEST_SHIFT) == d) {
                ++g1;
            }
            wait_ready(d);  // already consumed by the entries (no-op), kept for a rope-only destination
            uint32_t left = (g1 - g0) * rope_entry_tiles;
            const uint32_t packets = (left + RptD - 1) / RptD;
            uint32_t e = g0, i_e = 0;
            uint32_t h = get_arg_val<uint32_t>(rope_idx + e) & port_sender_rope::HEAD_MASK;
            for (uint32_t c = 0; c < packets;) {
                const uint32_t room = batch_chunks - pos % batch_chunks;
                const uint32_t need = (packets - c) < room ? (packets - c) : room;
                const uint32_t rp = get_read_ptr(cb_port_chunks);
                for (uint32_t i = 0; i < need; ++i) {
                    if (!cb_pages_available_at_front(cb_port_chunks, i + 1)) {
                        cb_wait_front(cb_port_chunks, i + 1);
                    }
                    const uint32_t n = left < rope_packet_tiles ? left : rope_packet_tiles;
                    uint64_t addrs[NOC_SCATTER_WRITE_MAX_CHUNKS];
                    uint16_t sizes[NOC_SCATTER_WRITE_MAX_CHUNKS - 1];
                    for (uint32_t tt = 0; tt < n; ++tt) {
                        // tile (b, mt, rt) of head h -> rope_seq page ((b * H + h) * Mq_t + mt) * Rt + rt
                        const uint32_t b = i_e / (RtD * Mq_t);
                        addrs[tt] = rope.get_noc_addr(
                            (((b * H + h) * MqF_t) + (rb * Mq_t)) * Rt + (i_e - b * RtD * Mq_t));
                        if (tt + 1 < n) {
                            sizes[tt] = static_cast<uint16_t>(tile_bytes);
                        }
                        if (++i_e == rope_entry_tiles) {
                            i_e = 0;
                            if (++e < g1) {
                                h = get_arg_val<uint32_t>(rope_idx + e) & port_sender_rope::HEAD_MASK;
                            }
                        }
                    }
                    left -= n;
                    if (used[d] == hdrs_per_dest) {
                        flushed();
                    }
                    volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[d * hdrs_per_dest + used[d]++];
                    if (n == 1) {
                        hdr->to_noc_unicast_write(NocUnicastCommandHeader{addrs[0]}, tile_bytes);
                    } else {
                        hdr->to_noc_unicast_scatter_write(
                            NocUnicastScatterCommandHeader(addrs, sizes, static_cast<uint8_t>(n)), n * tile_bytes);
                    }
                    conn.wait_for_empty_write_slot();
                    conn.send_current_slot_non_blocking(
                        rp + i * packet_bytes, n * tile_bytes, reinterpret_cast<uint32_t>(hdr));
                }
                flushed();
                cb_pop_front(cb_port_chunks, need);
                pos += need;
                c += need;
            }
            // the group's arrival: the destination's receiving router flushes the group's writes first
            const uint32_t drec = dest_idx + DEST_WORDS * d;
            if (used[d] == hdrs_per_dest) {
                flushed();
            }
            volatile tt_l1_ptr PACKET_HEADER_TYPE* hdr = hdrs[d * hdrs_per_dest + used[d]++];
            hdr->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{
                get_noc_addr(
                    get_arg_val<uint32_t>(drec + port_sender_dest::ROPE_X),
                    get_arg_val<uint32_t>(drec + port_sender_dest::ROPE_Y),
                    rope_sem_addr),
                1,
                true});
            conn.wait_for_empty_write_slot();
            conn.send_payload_flush_blocking_from_address(reinterpret_cast<uint32_t>(hdr), sizeof(PACKET_HEADER_TYPE));
            g0 = g1;
        }
    }
    flushed();
    }  // row blocks
    noc_async_atomic_barrier();  // the ready takebacks
    noc_async_writes_flushed();
    conn.close();
    rope_fence();
}
