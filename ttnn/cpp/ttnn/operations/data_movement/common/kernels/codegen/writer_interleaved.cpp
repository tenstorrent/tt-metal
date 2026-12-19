// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sequential page writer for interleaved tensors (TILE and RM).
// Supports optional batching via the "batch" compile-time arg.
// When batch > 1: pipelined — overlaps NOC DMA of batch N with compute
// delivering batch N+1. Requires the input DFB depth >= 2 * batch.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_pages);
    const uint32_t start_id = get_arg(args::start_id);

    constexpr uint32_t REQUESTED_WRITE_SIZE = get_arg(args::write_size);
    constexpr uint32_t BATCH = get_arg(args::batch);

    // The accessor owns the destination's physical page pitch; write_size is only the requested bytes per page.
    const auto d = TensorAccessor(tensor::dst);
    const uint32_t destination_page_size = d.get_aligned_page_size();

    Noc noc;
    DataflowBuffer cb(dfb::in);

    // The DFB entry is the L1 page stride, independent of the destination pitch: RM concat can stage a 32-byte
    // source page and write a 16-byte interleaved-L1 page. Never read past the entry or write past the page.
    const uint32_t l1_page_stride = cb.get_entry_size();
    const uint32_t write_size_dst =
        REQUESTED_WRITE_SIZE < destination_page_size ? REQUESTED_WRITE_SIZE : destination_page_size;
    const uint32_t write_size = write_size_dst < l1_page_stride ? write_size_dst : l1_page_stride;

    uint32_t tile_id = start_id;

    if constexpr (BATCH > 1) {
        // Pipelined batched writer: overlap NOC DMA of batch N with compute
        // delivering batch N+1. While we wait for the new batch to arrive
        // (wait_front), the NOC finishes reading the previous batch from L1,
        // so the subsequent flush is nearly free.
        uint32_t tiles_left = num_tiles;

        // Prime the pipeline: issue first batch without prior flush
        uint32_t batch = (tiles_left < BATCH) ? tiles_left : BATCH;
        cb.wait_front(batch);
        uint32_t l1_read_offset = 0;
        for (uint32_t t = 0; t < batch; t++) {
            noc.async_write(
                cb, d, write_size, {.offset_bytes = l1_read_offset}, {.page_id = tile_id++, .offset_bytes = 0});
            l1_read_offset += l1_page_stride;
        }
        tiles_left -= batch;
        uint32_t prev_batch = batch;

        // Steady state: wait for old + new tiles, then flush/pop old, issue new.
        // We must wait for prev_batch + batch because prev_batch tiles haven't
        // been popped yet and are still counted as "available" by wait_front.
        while (tiles_left > 0) {
            batch = (tiles_left < BATCH) ? tiles_left : BATCH;
            cb.wait_front(prev_batch + batch);  // wait for NEW batch to arrive
            noc.async_writes_flushed();         // flush prev (NOC drained during wait)
            cb.pop_front(prev_batch);           // reclaim prev batch space

            l1_read_offset = 0;
            for (uint32_t t = 0; t < batch; t++) {
                noc.async_write(
                    cb, d, write_size, {.offset_bytes = l1_read_offset}, {.page_id = tile_id++, .offset_bytes = 0});
                l1_read_offset += l1_page_stride;
            }
            tiles_left -= batch;
            prev_batch = batch;
        }

        // Drain final batch
        noc.async_writes_flushed();
        cb.pop_front(prev_batch);
    } else {
        for (uint32_t i = 0; i < num_tiles; i++) {
            cb.wait_front(1);
            noc.async_write(cb, d, write_size, {.offset_bytes = 0}, {.page_id = tile_id++, .offset_bytes = 0});
            noc.async_writes_flushed();
            cb.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
