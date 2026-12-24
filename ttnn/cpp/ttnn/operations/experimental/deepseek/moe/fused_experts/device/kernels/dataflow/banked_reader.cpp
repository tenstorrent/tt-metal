// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "api/compile_time_args.h"
#include "api/semaphore.h"
#include "api/debug/kernel_profiler.hpp"

#include "../persistent.h"

// Banked expert path (FE_BANKED), reader. The persistent op's experts (1, 2, 4 or 8 token rows, in (rows x 32) tiles;
// several rows run the union of their picks, whose size the route merge sends: fe_banked_hits) on kFeBankSplit bank
// cores per DRAM bank, 12 banks (each core streams only its own bank, which is what reaches the DRAM's full rate), plus
// helper cores that reduce the bank cores' gate/up K-partials (see banked_compute.cpp, banked_writer.cpp).
//
// The host stores every expert so that bank b holds, contiguously, the expert's share bank core b multiplies:
//   gate/up: the [16 k-tiles x 8 cols] block of K rows [16b, 16b + 16) (cols g0 u0 g1 u1 g2 u2 g3 u3), as the
//            gate/up tensor's K-shards b and b + 12 (64 tiles each, row-major blocks [k][n] in order);
//   down:    the [4 k x 16 n] block of D columns [16b, 16b + 16), as the down tensor's shards b + 12j (j < 8, 8 tiles
//            each).
// With two cores a bank (kFeBankSplit), core h's half of the columns comes first or second: the gate/up's
// [16 x 4] in shard b + 12h, the down's [4 x 8] in shards b + 12j, 4h <= j < 4h + 4. Every chunk is one exponents-first
// run (persistent_moe.py bank_chunks).
// The shared expert is laid out the same way, in its own dtype. The bank core streams, in the compute's order:
// the shared gate/up (before the ids are in), the routed gate/up of every hit, the shared down, the routed downs --
// in chunks, kDepth in flight (one transaction id each), pushed in order into the chunk's CB.
//
// Every core of the grid runs this kernel (and banked_compute / banked_writer); role 0 cores only keep the
// iteration protocol (persistent.h): publish the input, report ready.
//
// Compile-time args: 0 sem_ids, 1 cb_input, 2 k_tiles, 3 cb_bcast, 4 hit gate/up address offset (in cb_bcast),
// 5 hit down address offset, 6 cb_w (routed weights), 7 cb_ws (shared weights), 8 routed tile bytes, 9 shared tile
// bytes, 10 num_routed (the most hits), 11 cb_hin, 12 cb_hw, 13 weight offset (in cb_bcast), 14 batch (token rows),
// 15 sem_weights, 16 num_banks; then TensorAccessorArgs: routed gate/up, routed down, shared gate/up, shared down.
// Runtime args: role (0 idle, 1 bank, 2 helper), then bank: b + num_banks * h; helper: 4 set + i (its expert slots:
// persistent.h kFeHelperSets).

namespace {
constexpr uint32_t sem_ids_id = get_compile_time_arg_val(0);
constexpr uint32_t cb_input = get_compile_time_arg_val(1);
constexpr uint32_t k_tiles = get_compile_time_arg_val(2);
constexpr uint32_t cb_bcast = get_compile_time_arg_val(3);
constexpr uint32_t kHitGateUpAddrs = get_compile_time_arg_val(4);
constexpr uint32_t kHitDownAddrs = get_compile_time_arg_val(5);
constexpr uint32_t cb_w = get_compile_time_arg_val(6);
constexpr uint32_t cb_ws = get_compile_time_arg_val(7);
constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(8);
constexpr uint32_t ws_tile_bytes = get_compile_time_arg_val(9);
constexpr uint32_t num_routed = get_compile_time_arg_val(10);
constexpr uint32_t cb_hin = get_compile_time_arg_val(11);
constexpr uint32_t cb_hw = get_compile_time_arg_val(12);
constexpr uint32_t weight_base = get_compile_time_arg_val(13);
constexpr uint32_t batch = get_compile_time_arg_val(14);
constexpr uint32_t sem_weights = get_compile_time_arg_val(15);
constexpr uint32_t num_banks = get_compile_time_arg_val(16);
constexpr auto gu_args = TensorAccessorArgs<17>();
constexpr auto dn_args = TensorAccessorArgs<gu_args.next_compile_time_args_offset()>();
constexpr auto sgu_args = TensorAccessorArgs<dn_args.next_compile_time_args_offset()>();
constexpr auto sdn_args = TensorAccessorArgs<sgu_args.next_compile_time_args_offset()>();
#if defined(FE_B_PREFETCH)
// FE_B_PREFETCH: the layer table (its rows' first words are the layers' headers) and its row count.
constexpr auto lt_args = TensorAccessorArgs<sdn_args.next_compile_time_args_offset()>();
constexpr uint32_t num_layers = get_compile_time_arg_val(lt_args.next_compile_time_args_offset());
constexpr uint32_t kPfTrid = 4;
#endif

// Chunks: routed 32 tiles (gate/up: 4 k-rows of 8; down: 2 k-rows of 16), shared 16 (2 of 8; 1 of 16); with two cores a
// bank, twice the k-rows of half the columns.
constexpr uint32_t kRoutedChunk = 32;
constexpr uint32_t kSharedChunk = 16;
constexpr uint32_t kGuTiles = 128 / kFeBankSplit;  // a bank core's share of its bank's gate/up block
constexpr uint32_t kDnTiles = 64 / kFeBankSplit;   // and of its down block
constexpr uint32_t kGuShardTiles = 64;
constexpr uint32_t kDnShardTiles = 8;
constexpr uint32_t kDepth = 3;

struct Chunk {
    uint32_t cb;
    uint32_t tiles;
};

// The stream's chunk n of an iteration: which CB, how many tiles (the reader and compute agree on this order).
constexpr uint32_t kSharedGuChunks = kGuTiles / kSharedChunk;  // 8
constexpr uint32_t kRoutedGuChunks = kGuTiles / kRoutedChunk;  // 4 an expert
constexpr uint32_t kSharedDnChunks = kDnTiles / kSharedChunk;  // 4
constexpr uint32_t kRoutedDnChunks = kDnTiles / kRoutedChunk;  // 2 an expert
constexpr uint32_t stream_chunks(uint32_t hits) {
    return kSharedGuChunks + hits * kRoutedGuChunks + kSharedDnChunks + hits * kRoutedDnChunks;
}
}  // namespace

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t arg1 = get_arg_val<uint32_t>(1);
    Noc noc;
#if defined(FE_B_PREFETCH)
    // A bank core prefetches, once its iteration's stream is out, the next layer's (layer + 1) shared expert into
    // cb_ws (which holds all of it, kGuTiles + kDnTiles), so the next iteration reads only the routed experts; the
    // prefetched addresses are checked against the next header (another layer: read as usual).
    const auto layer_table = TensorAccessor(lt_args, get_arg_val<uint32_t>(2));
    uint32_t pf_gu = 0;
    uint32_t pf_dn = 0;
#endif
#if defined(FE_DEBUG_NO_WEIGHT_READS)
    // Profiling aid (TT_FUSED_EXPERTS_DEBUG_NO_WEIGHT_READS=1): the routed experts' chunks are pushed without reading
    // them. Their CB is zeroed here once, so the output is the shared expert's alone.
    if (role == 1u) {
        const auto& cbi = get_local_cb_interface(cb_w);
        volatile tt_l1_ptr uint32_t* words =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbi.fifo_limit - cbi.fifo_size);
        for (uint32_t i = 0; i < cbi.fifo_size / 4u; ++i) {
            words[i] = 0;
        }
    }
#endif
    // A helper's landed partials so far, per wave (cumulative: a wave runs only in the iterations with enough hits).
    uint32_t wave_target[kFeMaxHelperWaves] = {};

    for (uint32_t iter = 0; fe_begin_iteration(iter, cb_input, k_tiles, /*has_writer=*/true); ++iter) {
        // The row is in this core's replica (cb_input aliased over it): publish it to the compute.
        cb_reserve_back(cb_input, k_tiles);
        cb_push_back(cb_input, k_tiles);

        if (role == 1u) {
            const uint32_t b = arg1 % num_banks;
            const uint32_t gu_first = arg1 / num_banks * kGuTiles;                  // its slice's first tile
            const uint32_t dn_first = arg1 / num_banks * kDnTiles / kDnShardTiles;  // and down shard
            CircularBuffer cbb(cb_bcast);
            volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbb.get_write_ptr());
            uint32_t shared_gu = fe_header(kFeHdrSharedGateUp);
            uint32_t shared_dn = fe_header(kFeHdrSharedDown);
            bool pf_hit = false;
#if defined(FE_B_PREFETCH)
            if (pf_gu != 0u) {
                noc_async_read_barrier_with_trid(kPfTrid, noc.get_noc_id());
                pf_hit = pf_gu == shared_gu && pf_dn == shared_dn;
                pf_gu = 0;
            }
            if (pf_hit) {
                cb_reserve_back(cb_ws, kGuTiles + kDnTiles);
                cb_push_back(cb_ws, kGuTiles + kDnTiles);
            }
#endif
            bool have_ids = false;
            // The iteration's hits: for several rows, set once the shared gate/up is issued (below).
            uint32_t hits = num_routed;
            // Issue chunk n into `dst`, tagged `trid`.
            auto issue = [&](uint32_t n, uint32_t dst, uint32_t trid) {
                noc_async_read_set_trid(trid, noc.get_noc_id());
                if (n < kSharedGuChunks) {
                    const uint32_t t0 = gu_first + n * kSharedChunk;
                    const auto w = TensorAccessor(sgu_args, shared_gu);
                    ShardView v(w);
                    noc.async_read(
                        v,
                        CoreLocalMem<uint32_t>(dst),
                        kSharedChunk * ws_tile_bytes,
                        {.shard_id = b + num_banks * (t0 / kGuShardTiles),
                         .offset_bytes = (t0 % kGuShardTiles) * ws_tile_bytes},
                        {.offset_bytes = 0});
                    return;
                }
                n -= kSharedGuChunks;
                if (n < hits * kRoutedGuChunks) {
                    if (!have_ids) {
                        DeviceZoneScopedN("FE_B_WAIT_IDS");
#if !defined(FE_B_NO_IDS_WAIT)
                        Semaphore<>(sem_ids_id).wait(iter + 1u);
#endif
                        invalidate_l1_cache();
                        have_ids = true;
                    }
#if defined(FE_DEBUG_NO_WEIGHT_READS)
                    return;
#endif
                    const uint32_t h = n / kRoutedGuChunks;
                    const uint32_t t0 = gu_first + (n % kRoutedGuChunks) * kRoutedChunk;
                    const auto w = TensorAccessor(gu_args, ids[kHitGateUpAddrs + h]);
                    ShardView v(w);
                    noc.async_read(
                        v,
                        CoreLocalMem<uint32_t>(dst),
                        kRoutedChunk * w_tile_bytes,
                        {.shard_id = b + num_banks * (t0 / kGuShardTiles),
                         .offset_bytes = (t0 % kGuShardTiles) * w_tile_bytes},
                        {.offset_bytes = 0});
                    return;
                }
                n -= hits * kRoutedGuChunks;
                if (n < kSharedDnChunks) {
                    // 16 tiles: 2 down shards of 8.
                    const auto w = TensorAccessor(sdn_args, shared_dn);
                    ShardView v(w);
                    for (uint32_t s = 0; s < kSharedChunk / kDnShardTiles; ++s) {
                        const uint32_t j = dn_first + (n * kSharedChunk) / kDnShardTiles + s;
                        noc.async_read(
                            v,
                            CoreLocalMem<uint32_t>(dst + s * kDnShardTiles * ws_tile_bytes),
                            kDnShardTiles * ws_tile_bytes,
                            {.shard_id = b + num_banks * j, .offset_bytes = 0},
                            {.offset_bytes = 0});
                    }
                    return;
                }
#if defined(FE_DEBUG_NO_WEIGHT_READS)
                return;
#endif
                n -= kSharedDnChunks;
                const uint32_t h = n / kRoutedDnChunks;
                const auto w = TensorAccessor(dn_args, ids[kHitDownAddrs + h]);
                ShardView v(w);
                for (uint32_t s = 0; s < kRoutedChunk / kDnShardTiles; ++s) {
                    const uint32_t j = dn_first + ((n % kRoutedDnChunks) * kRoutedChunk) / kDnShardTiles + s;
                    noc.async_read(
                        v,
                        CoreLocalMem<uint32_t>(dst + s * kDnShardTiles * w_tile_bytes),
                        kDnShardTiles * w_tile_bytes,
                        {.shard_id = b + num_banks * j, .offset_bytes = 0},
                        {.offset_bytes = 0});
                }
            };
            auto chunk_of = [&](uint32_t n) -> Chunk {
                if (n < kSharedGuChunks) {
                    return {cb_ws, kSharedChunk};
                }
                n -= kSharedGuChunks;
                if (n < hits * kRoutedGuChunks) {
                    return {cb_w, kRoutedChunk};
                }
                n -= hits * kRoutedGuChunks;
                if (n < kSharedDnChunks) {
                    return {cb_ws, kSharedChunk};
                }
                return {cb_w, kRoutedChunk};
            };
            // Chunks issued but not yet pushed, per CB: the next one lands that many chunks past the write pointer.
            uint32_t pending_w = 0;   // tiles
            uint32_t pending_ws = 0;  // tiles
#if defined(FE_B_ROUTER_PARTS)
            {
                // The router's partial cores read their gate slices first (they would queue behind the streams).
                DeviceZoneScopedN("FE_B_ROUTER_HOLD");
                Semaphore<>(FE_B_ROUTER_SEM).wait_min(FE_B_ROUTER_PARTS * (iter + 1u));
            }
#endif
            DeviceZoneScopedN("FE_B_STREAM");
            uint32_t chunks = stream_chunks(hits);
            for (uint32_t n = 0; n < chunks + kDepth; ++n) {
                if (n >= kDepth && !(pf_hit && chunk_of(n - kDepth).cb == cb_ws)) {
                    const uint32_t m = n - kDepth;
                    const Chunk c = chunk_of(m);
                    noc_async_read_barrier_with_trid(1u + m % kDepth, noc.get_noc_id());
                    cb_push_back(c.cb, c.tiles);
                    (c.cb == cb_w ? pending_w : pending_ws) -= c.tiles;
                }
                if constexpr (batch > 1u) {
                    if (n == kSharedGuChunks) {
                        DeviceZoneScopedN("FE_B_WAIT_HITS");
                        hits = fe_wait_hits(iter);
                        chunks = stream_chunks(hits);
                    }
                }
                if (n < chunks) {
                    const Chunk c = chunk_of(n);
                    if (pf_hit && c.cb == cb_ws) {
                        continue;
                    }
                    uint32_t& pending = c.cb == cb_w ? pending_w : pending_ws;
                    const uint32_t tile_bytes = c.cb == cb_w ? w_tile_bytes : ws_tile_bytes;
                    cb_reserve_back(c.cb, pending + c.tiles);
                    const auto& cbi = get_local_cb_interface(c.cb);
                    uint32_t dst = get_write_ptr(c.cb) + pending * tile_bytes;
                    if (dst >= cbi.fifo_limit) {
                        dst -= cbi.fifo_size;
                    }
                    issue(n, dst, 1u + n % kDepth);
                    pending += c.tiles;
                }
            }
#if defined(FE_B_PART_NOTIFY)
            // The router's partial cores prefetch the next layer's gate once every bank's stream is out.
            for (uint32_t p = 0; p < FE_B_PART_NOTIFY; ++p) {
                const uint32_t xy = get_arg_val<uint32_t>(3u + p);
                noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, get_semaphore(FE_B_ROUTER_SEM)), 1);
            }
            noc_async_atomic_barrier();
#endif
#if defined(FE_B_PREFETCH)
            {
                DeviceZoneScopedN("FE_B_PREFETCH");
                const uint32_t layer = fe_header(kFeHdrLayer);
                const uint32_t next = layer + 1u >= num_layers ? 0u : layer + 1u;
                // The bank core's cb_hw (a helper's) is free scratch here.
                const uint32_t scratch = get_write_ptr(cb_hw);
                noc_async_read_set_trid(0, noc.get_noc_id());
                noc_async_read(layer_table.get_noc_addr(next), scratch, kFeHdrWords * 4u);
                noc_async_read_barrier();
                invalidate_l1_cache();
                shared_gu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kFeHdrSharedGateUp];
                shared_dn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch)[kFeHdrSharedDown];
                // The compute is done with this iteration's shared tiles once all of cb_ws is free.
                cb_reserve_back(cb_ws, kGuTiles + kDnTiles);
                const auto& cbi = get_local_cb_interface(cb_ws);
                const uint32_t base = cbi.fifo_limit - cbi.fifo_size;
                for (uint32_t j = 0; j < kSharedGuChunks; ++j) {
                    issue(j, base + j * kSharedChunk * ws_tile_bytes, kPfTrid);
                }
                for (uint32_t j = 0; j < kSharedDnChunks; ++j) {
                    issue(
                        kSharedGuChunks + hits * kRoutedGuChunks + j,
                        base + (kGuTiles + j * kSharedChunk) * ws_tile_bytes,
                        kPfTrid);
                }
                pf_gu = shared_gu;
                pf_dn = shared_dn;
            }
#endif
            noc_async_read_set_trid(0, noc.get_noc_id());
        } else if (role == 2u) {
            // Helper: for each of its expert slots e, a wave each, the 12 banks' [gate | up] partials land in the
            // wave's part of cb_hin (2 fp32 tiles a bank, at the bank's slot), counted on the wave's word; the slot's
            // weight tile (row r every element row r's routing weight for the hit, 1 for the shared expert) goes to
            // cb_hw.
            const uint32_t set = arg1 / 4u;
            CircularBuffer hw(cb_hw);
            CircularBuffer hin(cb_hin);
            for (uint32_t wave = 0; fe_helper_has_slot<batch>(iter, num_routed, set, wave); ++wave) {
                const uint32_t e = wave * kFeHelperSets + set;
                hw.reserve_back(1);
                volatile tt_l1_ptr uint32_t* ids = nullptr;
                if (e > 0u) {
#if !defined(FE_B_NO_IDS_WAIT)
                    Semaphore<>(sem_weights).wait_min(iter + 1u);
#endif
                    invalidate_l1_cache();
                    CircularBuffer cbb(cb_bcast);
                    ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbb.get_write_ptr());
                }
                volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hw.get_write_ptr());
                // A (rows x 32) bf16 tile: two (rows x 16) faces, 8 words a face row.
                for (uint32_t r = 0; r < batch; ++r) {
                    const uint32_t w_bits = e == 0u ? 0x3F80u : ids[weight_base + (e - 1u) * batch + r] >> 16;
                    const uint32_t word = (w_bits << 16) | w_bits;
                    for (uint32_t i = 0; i < 8u; ++i) {
                        tile[8u * r + i] = word;
                        tile[8u * (batch + r) + i] = word;
                    }
                }
                hw.push_back(1);
                hin.reserve_back(2u * num_banks);
                {
                    DeviceZoneScopedN("FE_B_HELPER_WAIT");
                    wave_target[wave] += num_banks;
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FE_HDR_ADDR) + kFeHelperWaveWord + wave,
                        wave_target[wave]);
                }
                hin.push_back(2u * num_banks);
            }
        }
    }
    if (role == 2u) {
        // Every partial counted has been waited for: none is still on its way.
        for (uint32_t wave = 0; wave < kFeMaxHelperWaves; ++wave) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FE_HDR_ADDR)[kFeHelperWaveWord + wave] = 0u;
        }
    }
#if defined(FE_B_PREFETCH)
    if (pf_gu != 0u) {
        noc_async_read_barrier_with_trid(kPfTrid, noc.get_noc_id());
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
#endif
}
