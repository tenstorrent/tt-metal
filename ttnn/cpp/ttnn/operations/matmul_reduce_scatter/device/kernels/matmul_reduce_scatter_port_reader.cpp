// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, dedicated NoC0 or NoC1 for swapped ports), pull half of send_piece.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"

void kernel_main() {
    namespace ct = mrs::port_reader_ct;
    constexpr uint32_t C = get_compile_time_arg_val(ct::C);
    constexpr uint32_t P_fin = get_compile_time_arg_val(ct::P_FIN);
    constexpr uint32_t D_fin = get_compile_time_arg_val(ct::D_FIN);
    constexpr uint32_t pkt_tiles = get_compile_time_arg_val(ct::PKT_TILES);
    constexpr uint32_t D_stage = get_compile_time_arg_val(ct::D_STAGE);
    constexpr uint32_t lines_m = get_compile_time_arg_val(ct::LINES_M);
    constexpr uint32_t lines_n = get_compile_time_arg_val(ct::LINES_N);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t depth = get_compile_time_arg_val(ct::DEPTH);
    constexpr uint32_t MBOX_STRIDE = get_compile_time_arg_val(ct::MBOX_STRIDE);
    constexpr uint32_t flush_group = get_compile_time_arg_val(ct::FLUSH_GROUP);
    constexpr bool PACK = get_compile_time_arg_val(ct::PACK) != 0;
    constexpr uint32_t pkt_bytes = pkt_tiles * tile_bytes;
    constexpr uint32_t cb_stage = mrs::cb::PORT_STAGE;
    constexpr uint32_t pieces_idx = mrs::port_reader_common::COUNT;
    static_assert(depth >= 1 && depth < D_stage && depth <= NOC_MAX_TRANSACTION_ID, "port read depth");

    const uint32_t n_cores = get_arg_val<uint32_t>(mrs::port_reader_rt::N_CORES);
    const uint32_t n_units = get_arg_val<uint32_t>(mrs::port_reader_rt::N_UNITS);
    if (n_cores == 0 || n_units == 0) {
        return;
    }
    const uint32_t cores_idx = mrs::port_reader_rt::COUNT;
    const uint32_t tail_idx = cores_idx + n_cores;
    const uint32_t consumed_addr = get_semaphore(get_arg_val<uint32_t>(tail_idx));
    const uint32_t units_idx = tail_idx + 1;

    // Program-owned CB_FINISHED starts at the exact same L1 address on every matmul and port core.
    const uint32_t fin_base = get_read_ptr(mrs::cb::FINISHED);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(mrs::port_reader_common::MAILBOX_ADDR);

    Noc noc;
    const uint32_t stage_base = get_write_ptr(cb_stage);
    uint64_t acks[depth][mrs::pack::MAX_CHUNKS];
    uint32_t nack[depth];
    uint32_t issued = 0, pushed = 0;
    auto retire = [&]() {
        const uint32_t slot = pushed % depth;
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, slot + 1);
        cb_push_back(cb_stage, 1);
        for (uint32_t a = 0; a < nack[slot]; ++a) {
            noc_semaphore_inc(acks[slot][a], 1);
        }
        ++pushed;
    };

    if constexpr (PACK) {
        for (uint32_t u = 0; u < n_units; ++u) {
            const uint32_t item = get_arg_val<uint32_t>(units_idx + 2 * u);
            const uint32_t uw = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
            const uint32_t ch = uw & 0xFFu;
            const uint32_t rot_m = (uw >> 8) & 0xFu;
            const uint32_t rot_n = (uw >> 12) & 0xFu;
            const uint32_t slot_off = (item % D_fin) * P_fin * tile_bytes;
            MaybeDeviceZoneScope("pr_unit");
            uint32_t fill = 0, nch = 0, pslot = 0, page_addr = 0;
            bool open = false;
            auto close_page = [&]() {
                if (open) {
                    ++issued;
                    open = false;
                    fill = nch = 0;
                }
            };
            for (uint32_t j = 0; j < n_cores; ++j) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
                const uint32_t x = cw & 0xFFu;
                const uint32_t y = (cw >> 8) & 0xFFu;
                const uint32_t m_idx = (cw >> 16) & 0x1Fu;
                const uint32_t n_idx = (cw >> 21) & 0x1Fu;
                const uint32_t half = (cw >> 26) & 0x1u;
                const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
                const uint32_t tiles = mrs::line_extent(dims & 0xFFFFu, lines_m, m_idx, rot_m) *
                                       mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
                const bool leader = (j % flush_group) == flush_group - 1 || j + 1 == n_cores;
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
                    if (leader) {
                        close_page();
                    }
                    while (pushed < issued) {
                        retire();
                    }
                    noc_semaphore_inc(ack, 1);
                    continue;
                }
                const uint64_t src = get_noc_addr(x, y, fin_base + slot_off);
                for (uint32_t t0 = 0; t0 < tiles;) {
                    if (open && nch == mrs::pack::MAX_CHUNKS) {
                        close_page();
                    }
                    if (!open) {
                        if (issued - pushed == depth) {
                            retire();
                        }
                        cb_reserve_back(cb_stage, issued - pushed + 1);
                        pslot = issued % depth;
                        nack[pslot] = 0;
                        page_addr = stage_base + (issued % D_stage) * pkt_bytes;
                        open = true;
                    }
                    const uint32_t take = tiles - t0 < pkt_tiles - fill ? tiles - t0 : pkt_tiles - fill;
                    dataflow_kernel_lib::set_read_trid(noc, pslot + 1);
                    noc_async_read(src + t0 * tile_bytes, page_addr + fill * tile_bytes, take * tile_bytes);
                    ++nch;
                    fill += take;
                    t0 += take;
                    if (t0 == tiles) {
                        acks[pslot][nack[pslot]++] = ack;
                    }
                    if (fill == pkt_tiles) {
                        close_page();
                    }
                }
            }
            close_page();
        }
        while (pushed < issued) {
            retire();
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
        noc_async_atomic_barrier();
        for (uint32_t j = 0; j < n_cores; ++j) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE) = 0;
        }
        return;
    }

    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t item = get_arg_val<uint32_t>(units_idx + 2 * u);
        const uint32_t uw = get_arg_val<uint32_t>(units_idx + 2 * u + 1);
        const uint32_t ch = uw & 0xFFu;
        const uint32_t rot_m = (uw >> 8) & 0xFu;
        const uint32_t rot_n = (uw >> 12) & 0xFu;
        const uint32_t slot_off = (item % D_fin) * P_fin * tile_bytes;
        MaybeDeviceZoneScope("pr_unit");
        for (uint32_t j = 0; j < n_cores; ++j) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx + j);
            const uint32_t x = cw & 0xFFu;
            const uint32_t y = (cw >> 8) & 0xFFu;
            const uint32_t m_idx = (cw >> 16) & 0x1Fu;
            const uint32_t n_idx = (cw >> 21) & 0x1Fu;
            const uint32_t half = (cw >> 26) & 0x1u;
            const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
            const uint32_t tiles = mrs::line_extent(dims & 0xFFFFu, lines_m, m_idx, rot_m) *
                                   mrs::line_extent(dims >> 16, lines_n, n_idx, rot_n);
            const uint32_t npk = (tiles + pkt_tiles - 1) / pkt_tiles;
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
            if (npk == 0) {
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
                cb_reserve_back(cb_stage, issued - pushed + 1);
                const uint32_t slot = issued % depth;
                nack[slot] = 0;
                if (q + 1 == npk) {
                    acks[slot][nack[slot]++] = ack;
                }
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
    for (uint32_t j = 0; j < n_cores; ++j) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr + j * MBOX_STRIDE) = 0;
    }
}
