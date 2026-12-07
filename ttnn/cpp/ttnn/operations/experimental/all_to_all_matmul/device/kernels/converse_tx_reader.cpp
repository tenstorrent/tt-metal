// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// all_to_all_matmul converse (in_dim=2 -> out_dim=1) fabric_tx reader (NCRISC, NoC 0) — pull_block.
//
// One stream = the heads this chip sends to one destination over one (direction, link). Its packets are
// pulled from the workers' cb_out into cb_tx_stage in batches of up to tx_batch packets; each batch
// occupies one whole tx_batch-packet region of cb_tx_stage (always reserved and pushed whole, so batch
// regions stay contiguous). Every batch also carries one cb_tx_meta page: [k, code_0 .. code_{k-1}], the
// packet count and, per packet, which (mt block, head, packet) it is — the tx writer looks the packet's
// destination addresses up from that code, so it does not care about the order.
//
// Send order: whatever is published, round-robin over the heads from a cursor. Worker cores progress at
// very different rates (DRAM/NoC locality), so a fixed mt-major order would be gated by its slowest head
// every round and leave the link idle; taking whatever is ready keeps the link busy. A batch is sent as
// soon as a poll finds nothing more ready (a partial batch).
//
// Publish check: one remote 4 B read per candidate head of its block counter on its worker (all polls of
// one scan behind one barrier). The counter is monotonic within a call, so a cached value that already
// covers the block skips the poll. Block counters are per-head-slot GlobalSemaphores (persistent
// address, zero at creation), not program semaphores (a program semaphore is re-initialised only when
// its worker core launches, which can be after this core starts polling). This reader, the head's only
// consumer, resets each head's counter to 0 after the head's last block (write barrier before exit).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/zones.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/converse_args.hpp"

namespace args = all_to_all_matmul_converse;

void kernel_main() {
    constexpr uint32_t cb_tx_stage = get_compile_time_arg_val(args::tx_reader_ct::CB_TX_STAGE);
    constexpr uint32_t cb_out = get_compile_time_arg_val(args::tx_reader_ct::CB_OUT);
    constexpr uint32_t Mt = get_compile_time_arg_val(args::tx_reader_ct::MT);
    constexpr uint32_t Nt = get_compile_time_arg_val(args::tx_reader_ct::NT);
    constexpr uint32_t mt_block = get_compile_time_arg_val(args::tx_reader_ct::MT_BLOCK);
    constexpr uint32_t tiles_per_packet = get_compile_time_arg_val(args::tx_reader_ct::TILES_PER_PACKET);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(args::tx_reader_ct::TILE_BYTES);
    constexpr uint32_t tx_batch = get_compile_time_arg_val(args::tx_reader_ct::TX_BATCH);
    constexpr uint32_t max_stream_heads = get_compile_time_arg_val(args::tx_reader_ct::MAX_STREAM_HEADS);
    constexpr uint32_t cb_tx_meta = get_compile_time_arg_val(args::tx_reader_ct::CB_TX_META);
    // L1 alignment of one poll scratch word
    constexpr uint32_t poll_stride = get_compile_time_arg_val(args::tx_reader_ct::POLL_STRIDE);

    constexpr uint32_t num_mt_blocks = (Mt + mt_block - 1) / mt_block;
    // Row blocks (> 1): the workers' cb_out holds two row blocks; block mb of a head sits in slot (its row block) % 2.
    // Once a head's last block of a row block has landed here, bump the worker's CONSUMED_SEM<row block % 2>.
    constexpr uint32_t row_blocks = get_compile_time_arg_val(args::tx_reader_ct::ROW_BLOCKS);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(args::tx_reader_ct::SLOT_TILES);
    constexpr uint32_t MtB = Mt / row_blocks;
    static_assert(MtB % mt_block == 0, "a row block holds whole mt blocks");
    constexpr uint32_t blocks_per_rb = MtB / mt_block;
    uint32_t pending[tx_batch];  // per batch: (head << 1) | slot of each row block completed by its pulls
    constexpr uint32_t packet_bytes = tiles_per_packet * tile_bytes;
    constexpr uint32_t batch_pages = tx_batch * tiles_per_packet;
    // Poll scratch lives in a free packet slot of the batch being filled (a poll only runs with k < tx_batch).
    static_assert(max_stream_heads * poll_stride <= packet_bytes, "poll scratch must fit one packet slot");
    static_assert(max_stream_heads <= 256, "meta code packs the head in 8 bits");

    const uint32_t num_heads = get_arg_val<uint32_t>(args::tx_reader_rt::NUM_HEADS);
    constexpr uint32_t head_args_base = args::tx_reader_rt::HEADS;
    constexpr uint32_t head_args =
        args::tx_reader_head::COUNT;  // per head: worker noc x, worker noc y, head idx in worker, counter address
    auto head_arg = [&](uint32_t s, uint32_t field) {
        return get_arg_val<uint32_t>(head_args_base + head_args * s + field);
    };

    // Every CB spans all program cores, so the workers' cb_out starts at this core's cb_out base.
    const uint32_t remote_cb_out_base = get_read_ptr(cb_out);

    uint32_t seen[max_stream_heads];     // last block count read per head
    uint32_t next_mb[max_stream_heads];  // next mt block to pull, per head
    uint32_t next_p[max_stream_heads];   // next tile offset within that block
    for (uint32_t s = 0; s < max_stream_heads; ++s) {
        seen[s] = 0;
        next_mb[s] = 0;
        next_p[s] = 0;
    }
    uint32_t heads_left = num_heads;
    uint32_t cursor = 0;  // round-robin start of the next scan

    auto published = [&](uint32_t s) { return seen[s] >= next_mb[s] + 1; };

    // Batches can be as small as one packet, so no per-batch zone: the marker budget
    // (~125 zone executions per RISC) would run out silently mid-stream.
    {
        MaybeDeviceZoneScope("tx_reader_stream");  // polls + pulls + back-pressure from the tx writer
        while (heads_left > 0) {
            cb_reserve_back(cb_tx_stage, batch_pages);
            cb_reserve_back(cb_tx_meta, 1);
            const uint32_t base = get_write_ptr(cb_tx_stage);
            volatile tt_l1_ptr uint32_t* meta =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_tx_meta));
            uint32_t k = 0;
            uint32_t np = 0;

            // Take head s's next packet: issue its pull (one barrier for the batch), describe it in the meta
            // page, advance the head. Returns true when that completes the head's block.
            auto take = [&](uint32_t s) {
                const uint32_t mb = next_mb[s];
                const uint32_t mt0 = mb * mt_block;
                const uint32_t mt_rows = (Mt - mt0) < mt_block ? (Mt - mt0) : mt_block;
                const uint32_t block_tiles = mt_rows * Nt;
                const uint32_t p = next_p[s];
                const uint32_t chunks = (block_tiles - p) < tiles_per_packet ? (block_tiles - p) : tiles_per_packet;
                const uint32_t rb = mb / blocks_per_rb;
                const uint32_t first_tile = (row_blocks > 1 ? (rb & 1) * slot_tiles : 0) +
                                            (head_arg(s, args::tx_reader_head::HEAD_IDX) * MtB + (mt0 - rb * MtB)) * Nt;
                noc_async_read(
                    get_noc_addr(
                        head_arg(s, args::tx_reader_head::WORKER_NOC_X),
                        head_arg(s, args::tx_reader_head::WORKER_NOC_Y),
                        remote_cb_out_base + (first_tile + p) * tile_bytes),
                    base + k * packet_bytes,
                    chunks * tile_bytes);
                meta[1 + k] = (mb << 16) | (s << 8) | (p / tiles_per_packet);
                ++k;
                if (p + chunks < block_tiles) {
                    next_p[s] = p + chunks;
                    return false;
                }
                next_p[s] = 0;
                ++next_mb[s];
                if constexpr (row_blocks > 1) {
                    if (next_mb[s] % blocks_per_rb == 0) {
                        pending[np++] = (s << 1) | (rb & 1);
                    }
                }
                if (next_mb[s] == num_mt_blocks) {
                    --heads_left;
                }
                return true;
            };

            for (;;) {
                for (uint32_t n = 0; n < num_heads && k < tx_batch; ++n) {
                    const uint32_t s = cursor;
                    cursor = cursor + 1 == num_heads ? 0 : cursor + 1;
                    while (k < tx_batch && next_mb[s] < num_mt_blocks && published(s)) {
                        take(s);
                    }
                }
                if (k == tx_batch || heads_left == 0) {
                    break;
                }
                // poll the counter of every unfinished head that is short into scratch past the pulled slots
                const uint32_t scratch_base = base + k * packet_bytes;
                uint32_t found = 0;
                for (uint32_t s = 0; s < num_heads; ++s) {
                    if (next_mb[s] < num_mt_blocks && !published(s)) {
                        noc_async_read(
                            get_noc_addr(
                                head_arg(s, args::tx_reader_head::WORKER_NOC_X),
                                head_arg(s, args::tx_reader_head::WORKER_NOC_Y),
                                head_arg(s, args::tx_reader_head::COUNTER_ADDR)),
                            scratch_base + s * poll_stride,
                            sizeof(uint32_t));
                    }
                }
                noc_async_read_barrier();
                for (uint32_t s = 0; s < num_heads; ++s) {
                    if (next_mb[s] < num_mt_blocks && !published(s)) {
                        seen[s] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_base + s * poll_stride);
                        found += published(s) ? 1 : 0;
                    }
                }
                if (found == 0 && k > 0) {
                    break;  // nothing more ready: send the partial batch now rather than idle the link
                }
            }

            noc_async_read_barrier();
            if constexpr (row_blocks > 1) {
                for (uint32_t i = 0; i < np; ++i) {  // these row blocks have landed here: their slots may be reused
                    const uint32_t s = pending[i] >> 1;
                    const uint32_t sem_id = (pending[i] & 1)
                                                ? get_compile_time_arg_val(args::tx_reader_ct::CONSUMED_SEM1)
                                                : get_compile_time_arg_val(args::tx_reader_ct::CONSUMED_SEM0);
                    noc_semaphore_inc(
                        get_noc_addr(
                            head_arg(s, args::tx_reader_head::WORKER_NOC_X),
                            head_arg(s, args::tx_reader_head::WORKER_NOC_Y),
                            get_semaphore(sem_id)),
                        1);
                }
            }
            meta[0] = k;
            cb_push_back(cb_tx_stage, batch_pages);
            cb_push_back(cb_tx_meta, 1);
        }
    }

    // Every head's last block was observed published, so its counter gets no further increments this
    // call: return it to 0 for the next call.
    MaybeDeviceZoneScope("tx_reader_reset");
    for (uint32_t s = 0; s < num_heads; ++s) {
        noc_inline_dw_write(
            get_noc_addr(
                head_arg(s, args::tx_reader_head::WORKER_NOC_X),
                head_arg(s, args::tx_reader_head::WORKER_NOC_Y),
                head_arg(s, args::tx_reader_head::COUNTER_ADDR)),
            0);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
