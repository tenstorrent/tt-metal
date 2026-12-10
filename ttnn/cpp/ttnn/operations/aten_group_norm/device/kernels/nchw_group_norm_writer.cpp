// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_group_norm, NCHW path (Refinement 3): writer kernel. One source for every core (aten_group_norm_nchw.py).
//
// Runtime args: start, count (the core's run of the output's flat tile order, the same as x's), ablate_bank,
// write_noc_mask. The NoC this kernel writes on is the descriptor's (_core_nocs).
//
//   store_block  the run's normalized tiles from cb_out, each written as soon as it is packed, STORE_BATCH tiles
//                per barrier and release
//
// mean / rstd are assembled and written by core 0's READER (Perf 1: it is idle by then; here they were a tail after
// the stores).
//
// Raw dataflow by design: page streaming through a TensorAccessor (no kernel_lib helper describes it).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/aten_group_norm_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {
constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
constexpr uint32_t store_batch_tiles = get_named_compile_time_arg_val("store_batch_tiles");
// Refinement 6: the NoC each output tile is written on (WRITE_NOC_POLICY): 0 the kernel's own NoC; 1 alternate tiles
// on both (tile i on noc_index ^ (i & 1)); 2 by the tile's DRAM bank (runtime arg write_noc_mask, bit b: the NoC for
// bank b, page t in bank t % out_banks). 1 and 2 run in dynamic NoC mode.
constexpr uint32_t write_noc_policy = get_named_compile_time_arg_val("write_noc_policy");
constexpr uint32_t out_banks = get_named_compile_time_arg_val("out_banks");
constexpr bool write_noc_spread = write_noc_policy != 0;
// Perf ablation only (ABLATE in aten_group_norm_nchw.py; wrong output by design): skip the output tile writes, keep
// every wait / barrier / pop.
constexpr bool ablate_writes = (get_named_compile_time_arg_val("ablate") & 2) != 0;
// Perf ablation only: every output tile of the core goes to one DRAM bank (runtime arg 2), the page id's bank digit
// replaced (bank-affine write pattern, wrong output).
constexpr bool ablate_bank_writes = (get_named_compile_time_arg_val("ablate") & 4) != 0;

}  // namespace

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();
    namespace args = ::aten_group_norm::nchw;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(args::writer_common::OUT_ADDR);
    const uint32_t start = get_arg_val<uint32_t>(args::writer_rt::START);
    const uint32_t count = get_arg_val<uint32_t>(args::writer_rt::COUNT_TILES);
    [[maybe_unused]] const uint32_t write_noc_mask = get_arg_val<uint32_t>(args::writer_rt::WRITE_NOC_MASK);

    Noc noc;
    const auto out_accessor = TensorAccessor(out_args, out_addr);

    // ---------------- store_block ----------------
    CircularBuffer out_tiles(cb_out);
    const uint32_t tile_bytes = out_tiles.get_tile_size();
    const uint32_t ring_limit = get_local_cb_interface(cb_out).fifo_limit;
    const uint32_t ring_bytes = get_local_cb_interface(cb_out).fifo_size;
    {
        MaybeDeviceZoneScope("wr_first_wait");
        out_tiles.wait_front(1);
    }
    {
        MaybeDeviceZoneScope("wr_store");
        for (uint32_t done = 0; done < count; done += store_batch_tiles) {
            const uint32_t batch = count - done < store_batch_tiles ? count - done : store_batch_tiles;
            uint32_t src = out_tiles.get_read_ptr();
            for (uint32_t i = 0; i < batch; ++i) {
                // Each tile goes out as soon as it is packed (Refinement 6: the first write no longer waits for a
                // whole batch); one barrier and one release per batch, as before.
                out_tiles.wait_front(i + 1);
                if (src >= ring_limit) {
                    src -= ring_bytes;
                }
                if constexpr (ablate_writes) {
                } else if constexpr (ablate_bank_writes) {
                    const uint32_t t = start + done + i;
                    noc_async_write(
                        src,
                        out_accessor.get_noc_addr(t - t % 8 + get_arg_val<uint32_t>(args::writer_rt::ABLATE_BANK)),
                        tile_bytes);
                } else if constexpr (write_noc_spread) {
                    const uint8_t tile_noc =
                        write_noc_policy == 1
                            ? noc_index ^ static_cast<uint8_t>(i & 1)
                            : static_cast<uint8_t>((write_noc_mask >> ((start + done + i) % out_banks)) & 1);
                    noc_async_write(
                        src, out_accessor.get_noc_addr(start + done + i, 0, tile_noc), tile_bytes, tile_noc);
                } else {
                    noc_async_write(src, out_accessor.get_noc_addr(start + done + i), tile_bytes);
                }
                src += tile_bytes;
            }
            noc_async_write_barrier();
            if constexpr (write_noc_spread) {
                noc_async_write_barrier(noc_index ^ 1);
            }
            // One page at a time: the read pointer wraps exactly at the ring's end.
            for (uint32_t i = 0; i < batch; ++i) {
                out_tiles.pop_front(1);
            }
        }
    }

    noc.async_full_barrier();
    if constexpr (write_noc_spread) {
        noc_async_full_barrier(noc_index ^ 1);
    }
}
