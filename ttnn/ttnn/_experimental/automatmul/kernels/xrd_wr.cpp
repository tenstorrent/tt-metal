// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X4 decoupled reduce-scatter worker, sender (xrd_common.h).
//   1. ready: one fabric atomic increment to the neighbour's opposite-direction worker of this link (it writes into
//      this die's R), then wait for this core's ready counter (the neighbour has started this call, so its previous
//      call's reads of its R are done), reset it.
//   2. stages 0 .. NST-2: each cb_o pair (a bank pair: two adjacent pages) as one 4 KB write to the neighbour's R_k;
//      the CH-th packet and each stage's last carry the (flushed) increment of the neighbour worker's arrival counter.
//      Two headers in turn; before packet j, only packet j - 2's writes must have left L1, then its pair is popped.
//   3. stage NST-1: each pair to its two output pages (one local 4 KB DRAM write).
// Runtime args: 0 R address (the neighbour's: same on every die), 1 output address, 2 arrival counter address,
//   3 ready counter address, 4 / 5 the ready target's NoC (x, y), 6 / 7 / 8 the finisher's NoC (x, y) and arrival
//   counter (the neighbour's same finisher core: its last sending stage's packets increment it), then the fabric
//   connection.
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#define XRD_DATAFLOW
#include "xrd_common.h"
// KRN (DESIGN.md 2.41, the collectives fix): AMM_OUT_POSTED (host: always, the output is DRAM interleaved) writes the
// last stage's output pairs posted through amm_fence (amm_ow_fence.h, NOC_UNICAST_WRITE_VC) and fences them before the
// kernel ends; a cb_o pair is popped once its fabric send (non-posted counter) and its output write (posted counter)
// have left L1. The fabric sends are not DRAM writes of this die.
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
#endif

using namespace tt::tt_fabric::linear::experimental;
using namespace xrd;

// X7: NoC addresses carried in fabric headers are built for the receiving router's write NoC (xag_common.h FAB_NOC):
// R's pages resolve to each bank's NoC1 door on the neighbour (D1 / D2, DESIGN.md §1.1, §2.17.X7)
constexpr uint8_t FAB_NOC = tt::tt_fabric::edm_to_local_chip_noc;

void kernel_main() {
    const uint32_t r_addr = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t arr_addr = get_arg_val<uint32_t>(2);
    const uint32_t rdy_addr = get_arg_val<uint32_t>(3);
    const uint32_t rdy_x = get_arg_val<uint32_t>(4);
    const uint32_t rdy_y = get_arg_val<uint32_t>(5);
    // the neighbour's finisher of this (direction, link): its arrival counter takes the last sending stage's packets
    const uint32_t fin_x = get_arg_val<uint32_t>(6);
    const uint32_t fin_y = get_arg_val<uint32_t>(7);
    const uint32_t fin_arr = get_arg_val<uint32_t>(8);
    size_t conn_arg = 9;
    volatile tt_l1_ptr uint32_t* rdy = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy_addr);
    auto conn = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(conn_arg);
    conn.open();
    PacketHeaderPool::reset();
    // headers: plain writes in turn (packet j uses plain[j & 1]: packet j - 2's has left before j is patched), fused
    // write + arrival increment likewise; the plain ones are built once and only their address is patched per packet
    volatile PACKET_HEADER_TYPE* plain[2] = {PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    volatile PACKET_HEADER_TYPE* fused[2] = {PacketHeaderPool::allocate_header(), PacketHeaderPool::allocate_header()};
    constexpr uint32_t HSZ = sizeof(PACKET_HEADER_TYPE);

    // 1. ready handshake
    fabric_unicast_noc_unicast_atomic_inc(
        &conn, fused[0],
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{safe_get_noc_addr(rdy_x, rdy_y, rdy_addr, FAB_NOC), 1, true}, 1);
    {
        DeviceZoneScopedN("XD_RDY");
        while (*rdy < 1) {
        }
    }
    *rdy = 0;
    noc_async_writes_flushed();  // the ready increment's header has left
    for (uint32_t q = 0; q < 2; ++q) {
        plain[q]->to_chip_unicast(1);
        plain[q]->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{0}, PKT);
        fused[q]->to_chip_unicast(1);
    }

    const uint64_t arr_own = safe_get_noc_addr(my_x[0], my_y[0], arr_addr, FAB_NOC);
    const uint64_t arr_fin = safe_get_noc_addr(fin_x, fin_y, fin_arr, FAB_NOC);
    // per-bank NoC bases: the neighbour's R (FAB_NOC doors, carried in the header), the output (this RISC's NoC)
    uint64_t rb[8], ob[8];
    for (uint32_t b = 0; b < 8; ++b) {
        rb[b] = get_noc_addr_from_bank_id<true>(b, r_addr, FAB_NOC);
        ob[b] = get_noc_addr_from_bank_id<true>(b, o_addr, noc_index);
    }
    const uint32_t obase = get_read_ptr(CB_O);  // fresh program: the CB's base
    // NoC write-request count (this RISC's NIU "non-posted writes sent") that marks packet j's writes as gone
    uint32_t sent_tgt[4] = {0, 0, 0, 0};
#ifdef AMM_OUT_POSTED
    AmmOwFence amm_fence;
    uint32_t sent_tgtp[4] = {0, 0, 0, 0};  // the same for the posted output writes (NIU "posted writes sent")
    auto sent_ge = [&](uint32_t k) {
        return static_cast<int32_t>(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - sent_tgt[k]) >= 0 &&
               static_cast<int32_t>(NOC_STATUS_READ_REG(noc_index, NIU_MST_POSTED_WR_REQ_SENT) - sent_tgtp[k]) >= 0;
    };
#else
    auto sent_ge = [&](uint32_t k) {
        return static_cast<int32_t>(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - sent_tgt[k]) >= 0;
    };
#endif
    uint32_t j = 0, popped = 0;
    [[maybe_unused]] uint32_t w_cb = 0, w_slot = 0, w_sent = 0;  // XRD_ACCT: blocked on cb_o, router slots, NIU
    auto pop_to = [&](uint32_t upto) {  // pop packets < upto once their writes have left L1
        while (popped < upto) {
            XWAIT(w_sent, while (!sent_ge(popped & 3)){})
            cb_pop_front(CB_O, 2);
            ++popped;
        }
    };
    for (uint32_t k = K0; k < K1; ++k) {
        const uint32_t ph = RS_OFF + k * PHP;
        const bool last = FIN && k + 1 == K1;
        // stage k's packets are the neighbour's stage k + 1 input: on its finisher from the last sending stage on
        const uint64_t arr_noc = arr_own;  // finishers poll the worker's counter (xrd_rd.cpp REMOTE)
        (void)arr_fin;
        Cur cur;
        cur.set();
        uint32_t last_inc = 0;
        for (uint32_t i = 0; i < N; ++i, ++j) {
            if (j >= 2) {
                pop_to(j - 1);  // packet j - 2's writes have left: its pair and its header are free
            }
            XWAIT(w_cb, cb_wait_front(CB_O, 2 * (j - popped + 1)));
            if (i == 0) {
                DeviceTimestampedData("XD_ST", k);  // stage k's first pair is ready to go
            }
#ifdef XRD_DELAY
            riscv_wait(XRD_DELAY);  // slack probe (host AMM_XRD_WR_DELAY): cycles added per packet on this RISC
#endif
            const uint32_t src = obase + (j % NSO) * PKT;
            if (!last) {
                // the pair to the same two pages of the neighbour's R_k: one 4 KB write (bank pair, adjacent pages)
                const uint32_t q = ph + cur.pg();
                const uint64_t a0 = rb[q & 7] + (q >> 3) * TB;
                volatile PACKET_HEADER_TYPE* h;
                if (i + 1 - last_inc >= CH || i + 1 == N) {
                    h = fused[j & 1];
                    h->to_noc_fused_unicast_write_atomic_inc(
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                            a0, arr_noc, static_cast<uint16_t>(i + 1 - last_inc), true},
                        PKT);
                    last_inc = i + 1;
                } else {
                    h = plain[j & 1];
                    h->command_fields.unicast_write.noc_address = a0;
                }
                XWAIT(w_slot, conn.wait_for_empty_write_slot());
                conn.send_payload_without_header_non_blocking_from_address(src, PKT);
                conn.send_payload_flush_non_blocking_from_address(reinterpret_cast<uint32_t>(h), HSZ);
            } else {
                const uint32_t q = RS_OFF + cur.pg();
#ifdef AMM_OUT_POSTED
                amm_fence.write(src, ob[q & 7] + (q >> 3) * TB, PKT, q & 7u, NOC_UNICAST_WRITE_VC);
#else
                noc_async_write(src, ob[q & 7] + (q >> 3) * TB, PKT);
#endif
            }
            sent_tgt[j & 3] = noc_nonposted_writes_num_issued[noc_index];
#ifdef AMM_OUT_POSTED
            sent_tgtp[j & 3] = noc_posted_writes_num_issued[noc_index];
#endif
            cur.adv();
        }
#ifdef XRD_ACCT
        DeviceTimestampedData("XD_W_CB", w_cb);
        DeviceTimestampedData("XD_W_SLOT", w_slot);
        DeviceTimestampedData("XD_W_SENT", w_sent);
        w_cb = w_slot = w_sent = 0;
#endif
    }
    DeviceTimestampedData("XD_SENT", j);
    noc_async_write_barrier();
    pop_to(j);
#ifdef AMM_OUT_POSTED
    amm_fence.finish((obase + 63u) & ~63u);  // KRN: every pair popped (the compute is done): cb_o takes the fence reads
#endif
    conn.close();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
