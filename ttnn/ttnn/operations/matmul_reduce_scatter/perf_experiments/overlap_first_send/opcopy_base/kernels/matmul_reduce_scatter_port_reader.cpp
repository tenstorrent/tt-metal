// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, NoC0), the pull half of send_piece.
//
// Port (direction d, link l) serves the matmul cores whose items travel d and whose link is l (core k % L == l). For
// every unit (an item of the served half/halves that leaves this chip in direction d), in item order, and every
// served core: wait the core's mailbox word (one increment per unit, so the target is unit + 1), NoC-read the core's
// finished slot (slot = item % D_fin, its core_m x core_n tiles at the front) into cb_port_stage, one fabric packet
// of pkt_tiles tiles per page, then ack the core (its consumed_d program semaphore) so it can pop the slot.
// A core with an empty extent in the piece is acked without reads (the sender then sends an atomic-only packet).
// At the end every mailbox word is restored to 0 (each was waited to its final count).
//
// Pipelined pull (Refinement 3): up to `depth` packet reads are in flight at once, across cores, each tagged with a
// transaction id (page ordinal % depth + 1). The oldest one is retired (its trid barrier, one page pushed, its core
// acked if it was that core's last packet) before a new one is issued past the depth, and every in-flight read is
// retired before the reader blocks on a mailbox that is not ready (the sender never starves behind a slow core).
// depth = 1 is the old read / barrier / push per packet. Page addresses are base + (page % D_stage) * pkt_bytes: the
// stage CB holds exactly D_stage packet pages, so a single-page reservation never wraps.
//
// Raw-API note: a pull with per-producer acks; no kernel_lib helper expresses it (the trid tagging is kernel_lib's).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/overlap_first_send/opcopy_base/kernels/matmul_reduce_scatter_common.hpp"

namespace port_rt {
enum : uint32_t { N_CORES, N_UNITS, CONSUMED_SEM, COUNT };
}

void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr uint32_t P_fin = get_compile_time_arg_val(1);
    constexpr uint32_t D_fin = get_compile_time_arg_val(2);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t D_stage = get_compile_time_arg_val(4);
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t depth = get_compile_time_arg_val(8);        // packet reads in flight (host PORT_READ_DEPTH)
    constexpr uint32_t MBOX_STRIDE = get_compile_time_arg_val(9);  // bytes per mailbox word (host MBOX_STRIDE)
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;
    static_assert(depth >= 1 && depth < D_stage && depth <= NOC_MAX_TRANSACTION_ID, "port read depth");

    const uint32_t fin_base = get_common_arg_val<uint32_t>(0);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t pieces_idx = 2;
    const uint32_t n_cores = get_arg_val<uint32_t>(port_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(port_rt::N_UNITS);
    const uint32_t consumed_addr = get_semaphore(get_arg_val<uint32_t>(port_rt::CONSUMED_SEM));
    const uint32_t cores_idx = port_rt::COUNT;
    const uint32_t units_idx = cores_idx + n_cores;

    Noc noc;
    const uint32_t stage_base = get_write_ptr(cb_stage);  // page 0 at launch
    uint64_t ack_of[depth];                               // per in-flight page: its core's ack address, 0 if not last
    uint32_t issued = 0, pushed = 0;                      // pages issued / pushed this call
    auto retire = [&]() {  // the oldest in-flight page: wait its reads, push it, ack its core if it was the last
        const uint32_t slot = pushed % depth;
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, slot + 1);
        cb_push_back(cb_stage, 1);
        if (ack_of[slot] != 0) {
            noc_semaphore_inc(ack_of[slot], 1);
        }
        ++pushed;
    };

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t item = get_arg_val<uint32_t>(units_idx + 2 * u);
        const uint32_t uw = get_arg_val<uint32_t>(units_idx + 2 * u + 1);  // ch | rot_m << 8 | rot_n << 12 | ord << 16
        const uint32_t ch = uw & 0xFF, rot_m = (uw >> 8) & 0xF, rot_n = (uw >> 12) & 0xF;
        const uint32_t slot_off = (item % D_fin) * P_fin * tile_bytes;
        MaybeDeviceZoneScope("pr_unit");  // one unit: every served core's mailbox wait + pull
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
            const uint32_t m_idx = (cw >> 16) & 0x1F, n_idx = (cw >> 21) & 0x1F, half = (cw >> 26) & 0x1;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles = mrs::line_extent(dims & 0xFFFF, lines_m, m_idx, rot_m) *
                                   mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
            const uint32_t npk = (tiles + pkt_tiles - 1) / pkt_tiles;
            volatile tt_l1_ptr uint32_t* mbox =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE);
            const uint64_t ack = get_noc_addr(x, y, consumed_addr);
            // never block on a mailbox with reads parked: the sender may be waiting for them
            while (true) {
                invalidate_l1_cache();
                if (*mbox >= u + 1) {
                    break;
                }
                if (pushed < issued) {
                    retire();
                }
            }
            if (npk == 0) {  // empty extent: nothing to pull; ack in order behind the in-flight pages
                while (pushed < issued) {
                    retire();
                }
                noc_semaphore_inc(ack, 1);
                continue;
            }
            const uint64_t src = get_noc_addr(x, y, fin_base + slot_off);
            for (uint32_t q = 0; q < npk; ++q) {
                if (issued - pushed == depth) {
                    retire();
                }
                cb_reserve_back(cb_stage, issued - pushed + 1);  // room for every in-flight page + this one
                const uint32_t slot = issued % depth;
                ack_of[slot] = (q + 1 == npk) ? ack : 0;
                const uint32_t t0 = q * pkt_tiles;
                const uint32_t n = tiles - t0 < pkt_tiles ? tiles - t0 : pkt_tiles;
                dataflow_kernel_lib::set_read_trid(noc, slot + 1);
                noc_async_read(src + t0 * tile_bytes, stage_base + (issued % D_stage) * pkt_bytes, n * tile_bytes);
                ++issued;
            }
        }
    }
    while (pushed < issued) {
        retire();
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
    noc_async_atomic_barrier();
    for (uint32_t j = 0; j < n_cores; ++j) {  // re-arm
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE) = 0;
    }
}
