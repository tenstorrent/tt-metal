// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, NoC0): the pull half of hand_off (TRANSPORT).
//
// Port (direction d, link l) serves the matmul cores whose row-major rect index % L == l. Per round, per unit (a slice
// this chip sends in direction d, in send order) and per served core: wait the core's mailbox word (one increment per
// unit), NoC-read its cb_send slot (slot = the piece's cb_send FIFO position % capacity) into cb_stage as npk packets,
// then ack the core (its consumed_d semaphore) so it can pop the slot. Two pieces' reads are in flight (transaction
// ids 1 / 2, Perf 1); staged data is never held while the reader waits on a producer. Mailbox words are re-armed to 0
// at the end.
//
// Raw-API note: a remote pull with per-producer acks; no kernel_lib helper expresses it.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/w_read_spread/kernels_remap/matmul_reduce_scatter_common.hpp"

void kernel_main() {
    constexpr uint32_t piece_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t pkt_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t npk = get_compile_time_arg_val(2);
    constexpr uint32_t MBOX_STRIDE = get_compile_time_arg_val(3);
    constexpr uint32_t cb_stage = mrs::cb::STAGE;

    uint32_t a = 0;
    const uint32_t n_cores = get_arg_val<uint32_t>(a++);
    const uint32_t n_units = get_arg_val<uint32_t>(a++);
    const uint32_t R = get_arg_val<uint32_t>(a++);
    const uint32_t n_send = get_arg_val<uint32_t>(a++);    // this chip's cb_send pieces per round
    const uint32_t send_cap = get_arg_val<uint32_t>(a++);  // cb_send capacity in pieces (group-wide)
    const uint32_t consumed_addr = get_semaphore(get_arg_val<uint32_t>(a++));
    const uint32_t mbox_addr = get_arg_val<uint32_t>(a++);
    // cb_send spans the port cores too, with the same address as on the matmul cores (identical CB lists)
    const uint32_t send_base = get_write_ptr(mrs::cb::SEND);
    const uint32_t units_idx = a;
    const uint32_t cores_idx = units_idx + n_units;

    // Pipelined pull (Perf 1, port_pull_pipeline): two pieces' reads in flight, tagged by transaction id (1/2). The
    // previous piece is retired (trid barrier, push, ack) right after the next one's reads are issued, or earlier if
    // the next core's mailbox is not ready / the stage has no room for both, so staged-but-unpushed data never waits on
    // a producer.
    constexpr uint32_t D_STAGE = get_compile_time_arg_val(4);
    constexpr uint32_t piece_stride = npk * pkt_bytes;  // a piece = npk stage pages; the stage holds D_STAGE pieces
    const uint32_t stage_base = get_write_ptr(cb_stage);
    uint32_t piece = 0;
    bool pend = false;
    uint32_t pend_x = 0, pend_y = 0, pend_trid = 0;
    auto retire = [&]() {
        noc_async_read_barrier_with_trid(pend_trid);
        cb_push_back(cb_stage, npk);
        noc_semaphore_inc(get_noc_addr(pend_x, pend_y, consumed_addr), 1);
        pend = false;
    };
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t u = 0; u < n_units; ++u) {
            MaybeDeviceZoneScope("pr_unit");
            const uint32_t fifo = r * n_send + get_arg_val<uint32_t>(units_idx + u);
            const uint32_t slot = send_base + (fifo % send_cap) * piece_bytes;
            const uint32_t want = r * n_units + u + 1;
            for (uint32_t j = 0; j < n_cores; ++j) {
                const uint32_t xy = get_arg_val<uint32_t>(cores_idx + j);
                const uint32_t x = xy & 0xFFFF, y = xy >> 16;
                volatile tt_l1_ptr uint32_t* mbox =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mbox_addr + j * MBOX_STRIDE);
                invalidate_l1_cache();
                if (*mbox < want) {
                    MaybeDeviceZoneScope("pr_mbox_wait");
                    while (true) {
                        invalidate_l1_cache();
                        if (*mbox >= want) {
                            break;
                        }
                        if (pend) {
                            retire();
                        }
                    }
                }
                if (pend && !cb_pages_reservable_at_back(cb_stage, 2 * npk)) {
                    retire();
                }
                if (!cb_pages_reservable_at_back(cb_stage, (pend ? 2 : 1) * npk)) {
                    MaybeDeviceZoneScope("pr_stage_full");
                    cb_reserve_back(cb_stage, (pend ? 2 : 1) * npk);
                }
                const uint32_t wp = stage_base + (piece % D_STAGE) * piece_stride;
                const uint32_t trid = (piece & 1) + 1;
                noc_async_read_set_trid(trid);
                const uint64_t src = get_noc_addr(x, y, slot);
                for (uint32_t k = 0; k < npk; ++k) {
                    const uint32_t off = k * pkt_bytes;
                    const uint32_t bytes = piece_bytes - off < pkt_bytes ? piece_bytes - off : pkt_bytes;
                    noc_async_read(src + off, wp + off, bytes);
                }
                if (pend) {
                    retire();
                }
                pend = true;
                pend_x = x;
                pend_y = y;
                pend_trid = trid;
                ++piece;
            }
        }
    }
    if (pend) {
        retire();
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
    for (uint32_t j = 0; j < n_cores; ++j) {  // re-arm
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mbox_addr + j * MBOX_STRIDE) = 0;
    }
}
