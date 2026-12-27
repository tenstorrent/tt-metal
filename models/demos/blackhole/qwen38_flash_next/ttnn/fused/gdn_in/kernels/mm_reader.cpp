// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Worker NCRISC of gdn_in: raise the exchange core's `ready` once at start, then stream this core's weight columns
// from its DRAM bank from program start (it runs under the exchange, bounded by the weight CB's depth).  A bank shard
// is [k_tiles x bank_tiles] tiles, row major; this core owns columns col0 .. col0 + chunks x nc and pushes them chunk
// by chunk, kb K tiles at a time (kb x nc tiles per push).
// Compile-time args: 0 weight cb, 1 k_tiles, 2 kb, 3 chunks, 4 nc, 5 bank_tiles, 6 tile bytes, 7 do_mm, 8 ready sem id,
//   9 stamp cb (0xFF none): three marks (start, first push, last push) at its write pointer + 64 for the writer to
//   merge.
// Runtime args: 0 weight addr, 1 bank id, 2 col0, 3-4 exchange core NoC (x, y).
// Named compile-time arg blocked: 1 when the weight is stored bank-blocked (halfprog.block_weight): each bank's shard
// ordered (reader, chunk, k, nc tiles), so one kb x nc block is one contiguous read; 0: the row-major bank shard.
// Named compile-time arg start_semaphore (0xFF: none): wait for it to reach 1 before streaming, so an off-critical-path
// weight phase does not compete with the critical one's reads (the fused half's out-proj waits for PROJ_READY).
// Named compile-time arg depth: blocks in flight. 1: one block, barrier, push. > 1 (the CB holds this core's whole
// slice): block j lands at the start write pointer + j blocks on transaction id 1 + j % depth and is pushed in order
// once landed, while the next depth - 1 blocks stream. GDN_W_TAG_W / GDN_W_TAG_L1 / GDN_W_TAG_SEQ (L1 words):
// GDN_W_TAG_PRODUCE (an earlier program's prefetch into the same CB layout) records the weight address, the CB base and
// its sequence (runtime arg 5) once its reads landed; GDN_W_TAG_CONSUME pushes the prefetched blocks without reading
// when all three match its own (its runtime arg 5 is 0 when the host saw another device operation in between), else
// streams them, and clears the tag either way. GDN_W_TAG_TRUST (measurement only) skips the check.
// GDN_W_PREFETCH_BLOCKS: the prefetch covers the first that many blocks; the consumer streams the rest.
// GDN_W_PREFETCH_DELAY (cycles): the prefetch starts that long after the kernel. GDN_W_HELD: the program before read
// the first blocks into this CB of GDN_W_HELD blocks, which starts at runtime arg 6; their number is at runtime arg 5
// (weight_ahead.h).  The rest streams through it as above, after the start semaphore. GDN_W_STREAM: all blocks stream
// through a CB of that many. GDN_W_START_DELAY (cycles): the
// stream starts that long after the kernel (its weight phase is off the critical path and would queue ahead of the
// critical reads of the same program).

#include "../../halfprog/kernels/halfprog.h"
#include "../../kernels/bulk_read.h"

#if defined(GDN_W_HELD)
#define GDN_W_RING GDN_W_HELD
#elif defined(GDN_W_STREAM)
#define GDN_W_RING GDN_W_STREAM
#endif

constexpr uint32_t cb_w = get_compile_time_arg_val(0);
constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
constexpr uint32_t kb = get_compile_time_arg_val(2);
constexpr uint32_t chunks = get_compile_time_arg_val(3);
constexpr uint32_t nc = get_compile_time_arg_val(4);
constexpr uint32_t bank_tiles = get_compile_time_arg_val(5);
constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
constexpr uint32_t do_mm = get_compile_time_arg_val(7);
constexpr uint32_t ready_sem = get_compile_time_arg_val(8);
constexpr uint32_t stamp_cb = get_compile_time_arg_val(9);

void kernel_main() {
    const uint32_t t_start = get_timestamp_32b();
    uint32_t t_first = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t col0 = get_arg_val<uint32_t>(2);
    if constexpr (ready_sem != 0xFF) {
        halfprog::Ready::arrive(ready_sem, get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4));
    }
#if defined(GDN_W_HELD)
    invalidate_l1_cache();
    const uint32_t held = halfprog::word(get_arg_val<uint32_t>(5))[0];
    cb_push_back(cb_w, held * kb * nc);
#endif
    constexpr uint32_t start_semaphore = get_named_compile_time_arg_val("start_semaphore");
    if constexpr (start_semaphore != 0xFF) {
        halfprog::Flag(start_semaphore).wait(1);
    }
#if defined(GDN_W_START_DELAY)
    while (get_timestamp_32b() - t_start < GDN_W_START_DELAY) {
    }
#endif
    if constexpr (do_mm) {
        constexpr uint32_t blocked = get_named_compile_time_arg_val("blocked");
        constexpr uint32_t depth = get_named_compile_time_arg_val("depth");
        static_assert(depth >= 1 && depth <= 8, "blocks in flight: 1 .. 8 (transaction ids 1 .. depth)");
        constexpr uint32_t per = chunks * nc;
        constexpr uint32_t block_tiles = kb * nc;
        auto read_block = [&](uint32_t c, uint32_t k, uint32_t l1) {
            if constexpr (blocked) {
                const uint32_t reader = col0 / per;
                const uint32_t offset = (((reader * chunks + c) * k_tiles + k) * nc) * tile_bytes;
                bulk_read(get_noc_addr_from_bank_id<true>(bank, w_addr + offset), l1, block_tiles * tile_bytes);
            } else {
                for (uint32_t kk = 0; kk < kb; ++kk) {
                    const uint32_t offset = ((k + kk) * bank_tiles + col0 + c * nc) * tile_bytes;
                    bulk_read(
                        get_noc_addr_from_bank_id<true>(bank, w_addr + offset),
                        l1 + kk * nc * tile_bytes,
                        nc * tile_bytes);
                }
            }
        };
        auto push_block = [&]() {
            cb_push_back(cb_w, block_tiles);
            if (t_first == 0) {
                t_first = get_timestamp_32b();
            }
        };
        if constexpr (depth == 1) {
            for (uint32_t c = 0; c < chunks; ++c) {
                for (uint32_t k = 0; k < k_tiles; k += kb) {
                    cb_reserve_back(cb_w, block_tiles);
                    read_block(c, k, get_write_ptr(cb_w));
                    noc_async_read_barrier();
                    push_block();
                }
            }
        } else {
            constexpr uint32_t blocks = chunks * (k_tiles / kb);
            static_assert(k_tiles % kb == 0, "whole K blocks");
#if defined(GDN_W_PREFETCH_BLOCKS)
            constexpr uint32_t prefetched = GDN_W_PREFETCH_BLOCKS < blocks ? GDN_W_PREFETCH_BLOCKS : blocks;
#else
            constexpr uint32_t prefetched = blocks;
#endif
#if defined(GDN_W_HELD)
            // the write pointer is back at the start when all blocks were held
            const uint32_t base = get_arg_val<uint32_t>(6);
#elif defined(GDN_W_STREAM)
            const uint32_t base = get_write_ptr(cb_w);
#else
            cb_reserve_back(cb_w, blocks * block_tiles);
            const uint32_t base = get_write_ptr(cb_w);
#endif
            // blocks [j0, j1) in (chunk, k) order: block j lands at base + j blocks, pushed in order once landed
            auto stream = [&](uint32_t j0, uint32_t j1) {
                constexpr uint32_t k_blocks = k_tiles / kb;
                for (uint32_t j = j0; j < j1; ++j) {
                    const uint32_t trid = 1 + j % depth;
                    if (j >= j0 + depth) {
                        noc_async_read_barrier_with_trid(trid);
                        push_block();
                    }
#if defined(GDN_W_RING)
                    const uint32_t slot = j % GDN_W_RING, flying = j - j0 < depth ? j - j0 : depth - 1;
                    cb_reserve_back(cb_w, (flying + 1) * block_tiles);
#else
                    const uint32_t slot = j;
#endif
                    noc_async_read_set_trid(trid);
                    read_block(j / k_blocks, (j % k_blocks) * kb, base + slot * block_tiles * tile_bytes);
                }
                noc_async_read_set_trid(0);
                for (uint32_t i = j1 > j0 + depth ? j1 - depth : j0; i < j1; ++i) {
                    noc_async_read_barrier_with_trid(1 + i % depth);
                    push_block();
                }
                noc_async_read_barrier();
            };
#if defined(GDN_W_HELD)
            stream(held, blocks);
#elif defined(GDN_W_STREAM)
            stream(0, blocks);
#elif defined(GDN_W_TAG_PRODUCE)
#if defined(GDN_W_PREFETCH_DELAY)
            while (get_timestamp_32b() - t_start < GDN_W_PREFETCH_DELAY) {
            }
#endif
            stream(0, prefetched);
            halfprog::word(GDN_W_TAG_W)[0] = w_addr;
            halfprog::word(GDN_W_TAG_L1)[0] = base;
            halfprog::word(GDN_W_TAG_SEQ)[0] = get_arg_val<uint32_t>(5);
#elif defined(GDN_W_TAG_CONSUME)
            volatile tt_l1_ptr uint32_t* tag_w = halfprog::word(GDN_W_TAG_W);
            volatile tt_l1_ptr uint32_t* tag_l1 = halfprog::word(GDN_W_TAG_L1);
            volatile tt_l1_ptr uint32_t* tag_seq = halfprog::word(GDN_W_TAG_SEQ);
            invalidate_l1_cache();
#if defined(GDN_W_TAG_TRUST)
            const bool resident = true;  // measurement only: the prefetch's hit check by the outputs' bits
#else
            const uint32_t sequence = get_arg_val<uint32_t>(5);
            const bool resident = sequence != 0 && tag_seq[0] == sequence && tag_w[0] == w_addr && tag_l1[0] == base;
#endif
            tag_w[0] = 0;
            tag_l1[0] = 0;
            tag_seq[0] = 0;
            if (resident) {
                cb_push_back(cb_w, prefetched * block_tiles);
                t_first = get_timestamp_32b();
                stream(prefetched, blocks);
            } else {
                stream(0, blocks);
            }
#else
            stream(0, blocks);
#endif
        }
    }
    if constexpr (stamp_cb != 0xFF) {
        volatile tt_l1_ptr uint32_t* marks = halfprog::word(get_write_ptr(stamp_cb) + 64);
        marks[0] = t_start;
        marks[1] = t_first;
        marks[2] = get_timestamp_32b();
    }
    noc_async_atomic_barrier();
}
