// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// One ethernet link in one direction (BRISC, NoC1): the all-reduces of 52 matmul cores ("clients"). An all-reduce is a
// reduce-scatter (quarter q of a client's partial goes to the same core of chip q) and an all-gather (the summed
// quarter is multicast to the other chips), straight from the clients' L1 to the consumers' L1. A client raises its
// word here when its data is ready (once per phase); this core pulls the data into a small ring and hands it to the
// router. Every packet carries an increment of the consumer's arrival counter.
// GATHER (ctx_dm.cpp): the all-gather alone, one raise per round.
#include "dm.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using Hdr = tt::tt_fabric::LowLatencyPacketHeader;
constexpr bool GATHER = PF_CTX;
constexpr uint32_t NCL = 52, NB = 8, PKT = 8192, QB = 2 * R * 2048;  // clients, ring slots, packet, quarter bytes

void kernel_main() {
    if (DBG & 8) return;
    using namespace tt::tt_fabric;
    size_t a = 0;
    const uint32_t sync = get_arg_val<uint32_t>(a++);
    const uint32_t me = get_arg_val<uint32_t>(a++);
    const uint32_t dir = get_arg_val<uint32_t>(a++);   // 0: towards chip + 1, 1: towards chip - 1
    const uint32_t peer = get_arg_val<uint32_t>(a++);  // the core of the other direction of this link
    uint32_t cl[NCL];
    for (auto& c : cl) c = get_arg_val<uint32_t>(a++);
    auto conn = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(a);
    conn.open();
    volatile tt_l1_ptr Hdr* h[NB];
    for (auto& p : h) p = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
    const uint32_t ar = get_write_ptr(CB_A32), ring = ar;
    vu32* ready = reinterpret_cast<vu32*>(sync);
    {  // this chip has launched: its landing buffers are free. The two chips we write to say the same.
        auto* f = reinterpret_cast<volatile tt_l1_ptr Hdr*>(PacketHeaderPool::allocate_header());
        f->to_chip_multicast(MulticastRoutingCommandHeader{1, 2});
        f->to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(peer & 0xFF, peer >> 8, sync, 0), 1});
        conn.wait_for_empty_write_slot();
        conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(f), sizeof(Hdr));
        vu32* seen = reinterpret_cast<vu32*>(sync + 16);
        *seen = *seen + 2;
        wait_ge(ready, *seen);
    }
    // jobs of a client per all-reduce in this direction: reduce-scatter to distance 1, to distance 2 (half of the
    // clients per direction), all-gather (range 2 for the clients whose distance-2 quarter goes this way, else 1)
    struct Job { uint8_t c; bool last; uint16_t len; } fifo[NB];
    uint8_t st[NCL], pk[NCL];  // job index within the current all-reduce; packet within the job
    uint16_t round[NCL];
    for (uint32_t i = 0; i < NCL; ++i) st[i] = pk[i] = 0, round[i] = 0;
    const uint32_t rounds = GATHER ? 1 : 2 * NL * NH;
    uint32_t done = 0, cur = 0, rd = 0, sent = 0, freed = 0;  // packets read / sent / left L1
    const uint32_t up1 = dir == 0 ? (me + 1) & 3 : (me + 3) & 3, up2 = (me + 2) & 3;
    while (done < NCL * rounds || sent < rd) {
        if (freed != sent && ncrisc_noc_nonposted_writes_sent(noc_index)) freed = sent;
        if (done < NCL * rounds && rd - freed < NB) {
            // next client with a packet ready
            for (uint32_t t = 0; t < NCL; ++t, cur = cur + 1 == NCL ? 0 : cur + 1) {
                const uint32_t c = cur;
                if (round[c] == rounds) continue;
                const bool two = (c & 1) == dir;
                if (GATHER || (st[c] == 1 && !two)) st[c] = 2;
                invalidate_l1_cache();
                if (rd_word(sync + 16 * (8 + c)) < (GATHER ? 1u : 2u * round[c] + (st[c] == 2 ? 2 : 1))) continue;
                const uint32_t q = st[c] == 0 ? up1 : up2, off = pk[c] * PKT;
                const uint32_t len = QB - off < PKT ? QB - off : PKT, k = rd % NB;
                const uint32_t hf = round[c] & (NH - 1), set = hf * 4 * QB;  // the half-chunk's buffers
                const uint32_t src = set + (st[c] == 2 ? ar + O_AGR + me * QB : ar + O_ARO + q * QB);
                const uint32_t dst = set + (st[c] == 2 ? ar + O_AGR : ar + O_RSI) + me * QB + off;
                const uint32_t cnt = sync + 16 * ((st[c] == 2 ? 1 : 0) + hf * 5);
                noc_async_read_set_trid(1 + k);
                noc_async_read_one_packet_set_state<true>(at_xy(cl[c], 0), len, 1);
                noc_async_read_one_packet_with_state_with_trid<false, false>(at_xy(cl[c], 0), src + off, ring + k * PKT, 1 + k);
                if (st[c] == 0) h[k]->to_chip_unicast(1);
                else if (st[c] == 1) h[k]->to_chip_unicast(2);
                else h[k]->to_chip_multicast(MulticastRoutingCommandHeader{1, static_cast<uint8_t>(two ? 2 : 1)});
                h[k]->to_noc_fused_unicast_write_atomic_inc(
                    NocUnicastAtomicIncFusedCommandHeader{
                        safe_get_noc_addr(cl[c] & 0xFF, cl[c] >> 8, dst, 0),
                        safe_get_noc_addr(cl[c] & 0xFF, cl[c] >> 8, cnt, 0), 1, false},
                    len);
                const bool last = off + len == QB;
                fifo[k] = {static_cast<uint8_t>(c), last, static_cast<uint16_t>(len)};
                pk[c]++;
                rd++;
                if (last) {
                    pk[c] = 0;
                    if (++st[c] == 3) { st[c] = 0; round[c]++; done++; }
                    cur = cur + 1 == NCL ? 0 : cur + 1;
                }
                break;
            }
        }
        if (sent < rd) {
            const uint32_t k = sent % NB;
            // the count of a read still in the command buffer is 0: poll it only once the buffer is ready
            if (noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + k) && conn.edm_has_space_for_packet()) {
                const uint32_t len = fifo[k].len;
                conn.send_payload_without_header_non_blocking_from_address(ring + k * PKT, len);
                conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h[k]), sizeof(Hdr));
                if (fifo[k].last) inc_xy(cl[fifo[k].c], sync + 16 * 7 + 4 * dir);
                sent++;
            }
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t c = 0; c < NCL; ++c) *reinterpret_cast<vu32*>(sync + 16 * (8 + c)) = 0;  // every raise was served
    while (conn.get_num_free_write_slots() != conn.num_buffers_per_channel) {}
    conn.close();
    noc_async_full_barrier();
}
