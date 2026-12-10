// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader, TILE-STREAM variant (perf experiment transport_link_rate, TT_TLR_SPAN=1).
//
// Same walk, mailbox waits, trid pipeline and acks as matmul_reduce_scatter_port_reader.cpp, but cb_port_stage is a
// ring of R single-tile pages instead of D_stage packet pages: every served core's finished slot (its `tiles` tiles)
// is pulled to the next `tiles` ring tiles (split in two reads at the ring end), so the sender can cut the stream
// into full-payload packets that span two cores' slots (a scatter write lands each part at its own core).
// One read entry per core; up to `depth` in flight (trid = entry % depth + 1); retiring an entry pushes its tiles
// and acks its core. Ring addresses are computed here (stage_base + (t % R) * tile_bytes); the CB only counts.
//
// Raw-API note: as the base reader (a pull with per-producer acks; no kernel_lib helper expresses it).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/transport_link_rate/mrs/kernels/matmul_reduce_scatter_common.hpp"

namespace port_rt {
enum : uint32_t { N_CORES, N_UNITS, CONSUMED_SEM, COUNT };
}

void kernel_main() {
    constexpr uint32_t C = get_compile_time_arg_val(0);
    constexpr uint32_t P_fin = get_compile_time_arg_val(1);
    constexpr uint32_t D_fin = get_compile_time_arg_val(2);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(3);  // unused here (the sender cuts packets)
    constexpr uint32_t R = get_compile_time_arg_val(4);          // ring tiles
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t depth = get_compile_time_arg_val(8);
    constexpr uint32_t MBOX_STRIDE = get_compile_time_arg_val(9);
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;
    (void)pkt_tiles;
    static_assert(depth >= 1 && depth <= NOC_MAX_TRANSACTION_ID, "port read depth");

    const uint32_t fin_base = get_common_arg_val<uint32_t>(0);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t pieces_idx = 2;
    const uint32_t n_cores = get_arg_val<uint32_t>(port_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(port_rt::N_UNITS);
    const uint32_t consumed_addr = get_semaphore(get_arg_val<uint32_t>(port_rt::CONSUMED_SEM));
    const uint32_t cores_idx = port_rt::COUNT;
    const uint32_t units_idx = cores_idx + n_cores;

    Noc noc;
    const uint32_t stage_base = get_write_ptr(cb_stage);
    uint64_t ack_of[depth];
    uint32_t n_of[depth];
    uint32_t issued = 0, pushed = 0;  // entries
    uint32_t wt = 0;                  // ring tiles issued
    uint32_t inflight = 0;            // tiles issued, not pushed
    auto retire = [&]() {
        const uint32_t slot = pushed % depth;
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, slot + 1);
        cb_push_back(cb_stage, n_of[slot]);
        inflight -= n_of[slot];
        noc_semaphore_inc(ack_of[slot], 1);
        ++pushed;
    };

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t item = get_arg_val<uint32_t>(units_idx + 2 * u);
        const uint32_t uw = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
        const uint32_t ch = uw & 0xFF, rot_m = (uw >> 8) & 0xF, rot_n = (uw >> 12) & 0xF;
        const uint32_t slot_off = (item % D_fin) * P_fin * tile_bytes;
        MaybeDeviceZoneScope("pr_unit");
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFF, y = (cw >> 8) & 0xFF;
            const uint32_t m_idx = (cw >> 16) & 0x1F, n_idx = (cw >> 21) & 0x1F, half = (cw >> 26) & 0x1;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles = mrs::line_extent(dims & 0xFFFF, lines_m, m_idx, rot_m) *
                                   mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
            volatile tt_l1_ptr uint32_t* mbox =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE);
            const uint64_t ack = get_noc_addr(x, y, consumed_addr);
            while (true) {
                invalidate_l1_cache();
                if (*mbox >= u + 1) {
                    break;
                }
                if (pushed < issued) {
                    retire();
                }
            }
            if (tiles == 0) {
                while (pushed < issued) {
                    retire();
                }
                noc_semaphore_inc(ack, 1);
                continue;
            }
            if (issued - pushed == depth) {
                retire();
            }
            cb_reserve_back(cb_stage, inflight + tiles);
            const uint32_t slot = issued % depth;
            ack_of[slot] = ack;
            n_of[slot] = tiles;
            const uint32_t off = wt % R;
            const uint32_t first = tiles < R - off ? tiles : R - off;
            const uint64_t src = get_noc_addr(x, y, fin_base + slot_off);
            dataflow_kernel_lib::set_read_trid(noc, slot + 1);
            noc_async_read(src, stage_base + off * tile_bytes, first * tile_bytes);
            if (tiles > first) {
                noc_async_read(src + first * tile_bytes, stage_base, (tiles - first) * tile_bytes);
            }
            wt += tiles;
            inflight += tiles;
            ++issued;
        }
    }
    while (pushed < issued) {
        retire();
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
    noc_async_atomic_barrier();
    for (uint32_t j = 0; j < n_cores; ++j) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE) = 0;
    }
}
