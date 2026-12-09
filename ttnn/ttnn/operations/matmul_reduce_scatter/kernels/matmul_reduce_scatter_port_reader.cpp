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
// Raw-API note: a pull with per-producer acks; no kernel_lib helper expresses it.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"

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
    constexpr uint32_t batch = get_compile_time_arg_val(8);        // packets per reservation (<= D_stage / 2)
    constexpr uint32_t MBOX_STRIDE = get_compile_time_arg_val(9);  // bytes per mailbox word (host MBOX_STRIDE)
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;

    const uint32_t fin_base = get_common_arg_val<uint32_t>(0);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t pieces_idx = 2;
    const uint32_t n_cores = get_arg_val<uint32_t>(port_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(port_rt::N_UNITS);
    const uint32_t consumed_addr = get_semaphore(get_arg_val<uint32_t>(port_rt::CONSUMED_SEM));
    const uint32_t cores_idx = port_rt::COUNT;
    const uint32_t units_idx = cores_idx + n_cores;

    uint32_t pos = 0;  // pages pushed (batch alignment: a reservation never wraps the CB)
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t item = get_arg_val<uint32_t>(units_idx + 2 * u);
        const uint32_t ch = get_arg_val<uint32_t>(units_idx + 2 * u + 1) & 0xFFFF;
        const uint32_t slot_off = (item % D_fin) * P_fin * tile_bytes;
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
            const uint32_t m_idx = (cw >> 16) & 0x1F, n_idx = (cw >> 21) & 0x1F, half = (cw >> 26) & 0x1;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles =
                mrs::line_extent(dims & 0xFFFF, lines_m, m_idx) * mrs::line_extent(dims >> 16, lines_n, n_idx);
            const uint32_t npk = (tiles + pkt_tiles - 1) / pkt_tiles;
            volatile tt_l1_ptr uint32_t* mbox =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE);
            noc_semaphore_wait_min(mbox, u + 1);
            const uint64_t src = get_noc_addr(x, y, fin_base + slot_off);
            for (uint32_t done = 0; done < npk;) {
                uint32_t b = npk - done;
                b = b < batch ? b : batch;
                const uint32_t room = D_stage - pos % D_stage;
                b = b < room ? b : room;
                cb_reserve_back(cb_stage, b);
                const uint32_t wptr = get_write_ptr(cb_stage);
                for (uint32_t q = 0; q < b; ++q) {
                    const uint32_t t0 = (done + q) * pkt_tiles;
                    const uint32_t n = tiles - t0 < pkt_tiles ? tiles - t0 : pkt_tiles;
                    noc_async_read(src + t0 * tile_bytes, wptr + q * pkt_bytes, n * tile_bytes);
                }
                noc_async_read_barrier();
                cb_push_back(cb_stage, b);
                pos += b;
                done += b;
            }
            noc_semaphore_inc(get_noc_addr(x, y, consumed_addr), 1);
        }
    }
    noc_async_atomic_barrier();
    for (uint32_t j = 0; j < n_cores; ++j) {  // re-arm
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE) = 0;
    }
}
