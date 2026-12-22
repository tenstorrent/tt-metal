// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/debug/kernel_profiler.hpp"
#include "../persistent.h"
#if FE_GROUP_EXPERTS > 1
#include "fetch_gate_up.h"
#endif

// The shared gate_up's K-split (see the program factory's shared_split): 1 = off.
#ifndef FE_SHARED_SPLIT
#define FE_SHARED_SPLIT 1u
#endif
// The serial path's gate_up K-split (see the program factory's kspl): 1 = off.
#ifndef FE_KSPLIT
#define FE_KSPLIT 1u
#endif
// The routed gate_up's K-split (see the program factory's routed_split): 1 = off.
#ifndef FE_ROUTED_SPLIT
#define FE_ROUTED_SPLIT 1u
#endif

// The routed split's partials a producer has taken (FE_ROUTED_SPLIT), cumulative over the persistent op's
// iterations: one per expert.
uint32_t fe_partials_total = 0;

namespace {

constexpr uint32_t kFaceRowBytes = 16 * 2;              // 16 bf16 columns: one face row
constexpr uint32_t kRowChunkBytes = 2 * kFaceRowBytes;  // 32 bf16 columns: one tile width of a row

// Byte offset of row r's 16-column half h inside a (tile_h x 32) bf16 tile of face_r_dim-row faces:
// faces are raster ordered (0, 1 on top, 2, 3 below when tile_h == 32), each row-major.
FORCE_INLINE uint32_t face_row_offset(uint32_t r, uint32_t h, uint32_t face_r_dim) {
    return ((((r / face_r_dim) * 2u) + h) * face_r_dim + (r % face_r_dim)) * kFaceRowBytes;
}

}  // namespace

// Writer / gather-scatter kernel (runs on every compute core), structured in two phases:
//
//   INPUT (INPUT_RM_ROWS only): several ROW_MAJOR token rows are not a run of tiles, so before
//      anything else this core restripes them into its own cb_input as (tile_h x 32) tiles and
//      publishes it -- from its L1 replica in place (INPUT_REPLICATED), or from DRAM through a
//      double-buffered staging CB. The writer is otherwise idle until compute produces, so this
//      runs alongside the routing and the first gate_up weight fetch.
//
//   PHASE 1 -- GATHER (SwiGLU cores only): for every expert, copies this core's
//      swiglu_tiles-tile SwiGLU activation slice (cb_out) into the cb_act slot of the hub that
//      owns that slice, at tile offset (j*i_tiles + col_start) -- a single NoC write -- then bumps
//      BOTH hubs' gather semaphores. The I dim is split at `split_col`: a slice starting below it
//      goes to hub0, at or above it to hub1. Hub0/hub1 are the two corners of the gather's
//      multicast rectangle -- {0,0} and {GRID_X-1, GRID_Y-1} on the 64-core path (col_start is
//      core_index*swiglu_tiles), and the first/last core of this expert's 16-core group on the
//      6-expert / 96-core path (col_start is local_idx*i_shards_per_core, the core's I-tiles
//      written together -- 1 at TP I=512, 4 at I=2048).
//
//   PHASE 2 -- WRITE OUTPUT:
//      64-core path: the compute kernel has accumulated every expert into cb_down_out, so this
//      core writes its 2-tile H-slice to DRAM.
//      6-expert path: each group holds one expert's H-slice. Non-root groups unicast their
//      shards_per_core*2 tiles to the matching core in group 0; group 0's compute reduces them
//      and this writer then drains the sum to DRAM.
//
// Compile-time args:
//   0: num_active     (routing-selected experts to run)
//   1: i_tiles        (I/32; activation stride between experts in the gathered block)
//   2: cb_out         (this core's SwiGLU activation tiles per expert)
//   3: cb_down_out    (this core's accumulated output tiles)
//   4: cb_act         (gathered activation; used only to locate the leader's L1 address)
//   5: act_tile_bytes (bytes per activation tile)
//   6: out_tile_bytes (bytes per output tile)
//   7: sem_gather     (leader's gather semaphore)
//   8: num_producers  (number of SwiGLU cores in the gather group)
//   9: experts_block  (experts per block; cb_act holds one block per slot)
//   10: cores_per_expert
//   11: shards_per_core (down/H shards this core covers)
//   12: i_shards_per_core (gate_up/I shards this core covers)
//   13: num_expert_groups (1 = 64-core path, 6 = 96-core path)
//   14: cb_reduce
//   15: sem_reduce
//   16: dst_tiles_per_page (compute tiles packed into one output TensorAccessor page;
//       TILE == 1, ROW_MAJOR stick/shard may hold several 1x32 faces)
//   17: split_col (first act tile of each expert that hub1 owns; == i_tiles when there is one hub)
//   18: num_hubs  (1, or 2 for the two-hub gather/broadcast)
//   19+: TensorAccessorArgs(output)
//   then: shared_i_tiles (6-expert path's shared expert I-tiles; 0 without one), shared_first_local
//         (local core of a group's first shared tile)
//   then (used by INPUT_RM_ROWS): rows, k_tiles, cb_input, input_tile_bytes, face_r_dim,
//         input_row_stride (bytes between a replica's rows), cb_rm_stage, stage_chunk_tiles
//         (32-column chunks per staged DRAM read), then TensorAccessorArgs(input)
//   then (FE_ALL_REDUCE): sem_ar_ready, cb_ar_scratch, ring_size, and (FE_PERSISTENT) cb_ar_out and the
//         sender's staging slots per half
//
// Runtime args:
//   0: output base address
//   1: core_index (this core's flat grid index, x*GRID_Y + y)
//   2: hub0_noc_x     3: hub0_noc_y (this core's group's hub0, the low-I gather target)
//   4: reduce_noc_x   5: reduce_noc_y (group-0 counterpart, 6-expert path only)
//   6: hub1_noc_x     7: hub1_noc_y (this core's group's hub1, the high-I gather target)
//   8: down_local     (6-expert path: this core's slot among its group's 16 down cores, picking its
//                      H columns; 0xFFFFFFFF on a gate_up-only 9th-row core, which writes no output)
//   9: input base address (INPUT_RM_ROWS only)
//   10-15 (FE_ALL_REDUCE): scratch address, this chip's slot, sender NoC x/y, out_ready, staging slot
//   16-17 (FE_PERSISTENT): out_ready of the odd iterations, the output staging address (two rows)
//
// FE_PERSISTENT: one pass per iteration (see persistent.h), then FE_SEM_WRITER_DONE. The all-reduce
// becomes a reduce to the root chip (see fe_reduce_sender.cpp): off the root a group-0 core only stages
// its partial at its sender, in the iteration's half of the staging (the sender may still be sending the
// previous iteration's); on the root (FE_REDUCE_ROOT) it writes its own slot of the iteration's
// scratch half, waits for the other chips' slots there, and writes the sum into its place in the
// iteration's half of the control core's output staging.
//
// A producer scatters its I slice to whichever hub owns it (the slice's first column decides: below
// `split_col` goes to hub0, at or above it to hub1) and bumps BOTH hubs' gather semaphores. Bumping
// the hub that did not receive the chunk matters: that bump is the evidence the other hub needs that
// this core's compute has moved past the previous block, and it is the only such evidence for a core
// whose chunk that hub never gathers.
void kernel_main() {
    constexpr uint32_t num_active = get_compile_time_arg_val(0);
    constexpr uint32_t i_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_down_out_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_act_id = get_compile_time_arg_val(4);
    constexpr uint32_t act_tile_bytes_ct = get_compile_time_arg_val(5);
    constexpr uint32_t out_tile_bytes_ct = get_compile_time_arg_val(6);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(7);
    constexpr uint32_t num_producers = get_compile_time_arg_val(8);
    constexpr uint32_t experts_block = get_compile_time_arg_val(9);
    constexpr uint32_t cores_per_expert = get_compile_time_arg_val(10);
    constexpr uint32_t shards_per_core = get_compile_time_arg_val(11);
    constexpr uint32_t i_shards_per_core = get_compile_time_arg_val(12);
    constexpr uint32_t num_expert_groups = get_compile_time_arg_val(13);
    constexpr uint32_t cb_reduce_id = get_compile_time_arg_val(14);
    constexpr uint32_t sem_reduce_id = get_compile_time_arg_val(15);
    constexpr uint32_t dst_tiles_per_page = get_compile_time_arg_val(16);
    constexpr uint32_t split_col = get_compile_time_arg_val(17);
    constexpr uint32_t num_hubs = get_compile_time_arg_val(18);

    constexpr auto out_args = TensorAccessorArgs<19>();
    constexpr uint32_t kSharedArg = out_args.next_compile_time_args_offset();
    constexpr uint32_t shared_i_tiles = get_compile_time_arg_val(kSharedArg);
    constexpr uint32_t shared_first_local = get_compile_time_arg_val(kSharedArg + 1);
    constexpr uint32_t rows = get_compile_time_arg_val(kSharedArg + 2);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(kSharedArg + 3);
    constexpr uint32_t cb_input_id = get_compile_time_arg_val(kSharedArg + 4);
    constexpr uint32_t input_tile_bytes = get_compile_time_arg_val(kSharedArg + 5);
    constexpr uint32_t face_r_dim = get_compile_time_arg_val(kSharedArg + 6);
    constexpr uint32_t input_row_stride = get_compile_time_arg_val(kSharedArg + 7);
    constexpr uint32_t cb_rm_stage_id = get_compile_time_arg_val(kSharedArg + 8);
    constexpr uint32_t stage_chunk_tiles = get_compile_time_arg_val(kSharedArg + 9);
    constexpr auto input_args = TensorAccessorArgs<kSharedArg + 10>();
#ifdef FE_ALL_REDUCE
    constexpr uint32_t kArArg = input_args.next_compile_time_args_offset();
    constexpr uint32_t sem_ar_ready_id = get_compile_time_arg_val(kArArg);
    constexpr uint32_t cb_ar_scratch_id = get_compile_time_arg_val(kArArg + 1);
    constexpr uint32_t ar_ring_size = get_compile_time_arg_val(kArArg + 2);
#if defined(FE_PERSISTENT)
    constexpr uint32_t cb_ar_out_id = get_compile_time_arg_val(kArArg + 3);
    constexpr uint32_t ar_staging_slots = get_compile_time_arg_val(kArArg + 4);
#endif
    static_assert(out_tile_bytes_ct % 64 == 0, "fused all-reduce slots are (rows x 32) bf16 tiles");
    const uint32_t ar_scratch_addr = get_arg_val<uint32_t>(10);
    const uint32_t ar_slot = get_arg_val<uint32_t>(11);
    const uint32_t ar_sender_noc_x = get_arg_val<uint32_t>(12);
    const uint32_t ar_sender_noc_y = get_arg_val<uint32_t>(13);
    const uint32_t ar_out_ready_addr = get_arg_val<uint32_t>(14);
    const uint32_t ar_staging_slot = get_arg_val<uint32_t>(15);
#if defined(FE_PERSISTENT)
    const uint32_t ar_out_ready_addrs[2] = {ar_out_ready_addr, get_arg_val<uint32_t>(16)};
    const uint32_t out_staging_addr = get_arg_val<uint32_t>(17);
#endif
#endif

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t core_index = get_arg_val<uint32_t>(1);
    const uint32_t hub0_noc_x = get_arg_val<uint32_t>(2);
    const uint32_t hub0_noc_y = get_arg_val<uint32_t>(3);
    const uint32_t reduce_noc_x = get_arg_val<uint32_t>(4);
    const uint32_t reduce_noc_y = get_arg_val<uint32_t>(5);
    const uint32_t hub1_noc_x = get_arg_val<uint32_t>(6);
    const uint32_t hub1_noc_y = get_arg_val<uint32_t>(7);
    const uint32_t down_local = get_arg_val<uint32_t>(8);
    // Last: this group's shared aggregator (FE_SHARED_SPLIT), after the fused all-reduce's args.
#if defined(FE_ALL_REDUCE) && defined(FE_PERSISTENT)
    constexpr uint32_t kAggArg = 18;
#elif defined(FE_ALL_REDUCE)
    constexpr uint32_t kAggArg = 16;
#else
    constexpr uint32_t kAggArg = 10;
#endif
    const uint32_t agg_noc_x = get_arg_val<uint32_t>(kAggArg);
    const uint32_t agg_noc_y = get_arg_val<uint32_t>(kAggArg + 1);
    // The routed split's peer (FE_ROUTED_SPLIT): a producer's partner, or a partner's producer.
    const uint32_t peer_noc_x = get_arg_val<uint32_t>(kAggArg + 2);
    const uint32_t peer_noc_y = get_arg_val<uint32_t>(kAggArg + 3);
    const bool down_core = down_local != 0xFFFFFFFFu;
    (void)down_core;

    constexpr uint32_t kOutTiles = 2;
    constexpr uint32_t swiglu_tiles =
        num_expert_groups > 1 ? (i_tiles / (num_producers * i_shards_per_core)) : (i_tiles / num_producers);
    const uint32_t local_idx = core_index % cores_per_expert;
    const uint32_t expert_group = core_index / cores_per_expert;
    const bool swiglu_core = local_idx < num_producers;
    const uint32_t swiglu_col_start =
        num_expert_groups > 1 ? local_idx * i_shards_per_core * swiglu_tiles : core_index * swiglu_tiles;
    // Serial: core_index's shards_per_core adjacent down shards are output tiles [core*2S, core*2S + 2S).
    const uint32_t out_col_start =
        num_expert_groups > 1 ? down_local * shards_per_core * kOutTiles : core_index * shards_per_core * kOutTiles;
    // This core's chunk belongs to hub1 if it starts at or past the I split; otherwise to hub0. With
    // one hub `split_col == i_tiles`, so every chunk goes to hub0.
    const bool chunk_is_hub1 = swiglu_col_start >= split_col;
    const uint32_t chunk_hub_x = chunk_is_hub1 ? hub1_noc_x : hub0_noc_x;
    const uint32_t chunk_hub_y = chunk_is_hub1 ? hub1_noc_y : hub0_noc_y;

    Noc noc;
    const auto out = TensorAccessor(out_args, out_addr);
    auto iteration = [&](uint32_t iter) {
        // FE_NATIVE_ONE_ROW: a one-row request runs on the tile-shaped CBs' 1x32 aliases, in one-row tile bytes
        // (persistent.h); its partial goes to the senders' staging in one-row tiles, at the front of the half.
        const bool one_row = fe_one_row();
        const uint32_t act_tile_bytes = one_row ? FE_ONE_ROW_ACT_TILE_BYTES : act_tile_bytes_ct;
        const uint32_t out_tile_bytes = one_row ? FE_ONE_ROW_OUT_TILE_BYTES : out_tile_bytes_ct;
        const uint32_t cb_wtmp_id = fe_cb(FE_CB_WTMP, one_row);
        const uint32_t cb_acc_id = fe_cb(FE_CB_ACC, one_row);
        (void)cb_wtmp_id;
        (void)cb_acc_id;
        CircularBuffer cb_out(fe_cb(cb_out_id, one_row));
        CircularBuffer cb_down_out(fe_cb(cb_down_out_id, one_row));
        CircularBuffer cb_act(fe_cb(cb_act_id, one_row));
        CircularBuffer cb_reduce(fe_cb(cb_reduce_id, one_row));
#ifdef INPUT_RM_ROWS
        {
            // Lays `num_tiles` 32-column chunks of the rows (row r at src + r * src_row_stride) out as
            // consecutive input tiles from dst. Tile rows past `rows` are left as the CB held them: matmul
            // and SwiGLU keep rows independent, and those rows are never written back out.
            auto rows_to_tiles = [](uint32_t src, uint32_t src_row_stride, uint32_t dst, uint32_t num_tiles) {
                constexpr uint32_t kHalfWords = kFaceRowBytes / sizeof(uint32_t);
                for (uint32_t r = 0; r < rows; ++r) {
                    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + r * src_row_stride);
                    const uint32_t lo = face_row_offset(r, 0, face_r_dim);
                    const uint32_t hi = face_row_offset(r, 1, face_r_dim);
                    for (uint32_t t = 0; t < num_tiles; ++t) {
                        auto* d_lo = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + t * input_tile_bytes + lo);
                        auto* d_hi = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + t * input_tile_bytes + hi);
                        for (uint32_t w = 0; w < kHalfWords; ++w) {
                            d_lo[w] = s[w];
                        }
                        for (uint32_t w = 0; w < kHalfWords; ++w) {
                            d_hi[w] = s[kHalfWords + w];
                        }
                        s += 2 * kHalfWords;
                    }
                }
            };

            const uint32_t input_addr = get_arg_val<uint32_t>(9);
            CircularBuffer cb_input(cb_input_id);
            cb_input.reserve_back(k_tiles);
            const uint32_t tiles_l1 = cb_input.get_write_ptr();
#ifdef INPUT_REPLICATED
            // The replica's rows sit in this core's L1 at the same address on every core.
            (void)input_args;
            (void)cb_rm_stage_id;
            (void)stage_chunk_tiles;
            rows_to_tiles(input_addr, input_row_stride, tiles_l1, k_tiles);
#else
            // A DRAM read keeps 64-byte alignment between source and destination, which a 32-byte face
            // row does not have, so each chunk of every row lands contiguously in a staging slot first.
            // While one slot is restriped the next chunk is in flight into the other.
            (void)input_row_stride;
            const auto input = TensorAccessor(input_args, input_addr);
            CircularBuffer cb_stage(cb_rm_stage_id);
            const uint32_t stage_l1 = (cb_stage.get_write_ptr() + 63u) & ~63u;
            constexpr uint32_t stage_row_bytes = stage_chunk_tiles * kRowChunkBytes;
            constexpr uint32_t slot_bytes = rows * stage_row_bytes;
            constexpr uint32_t num_chunks = (k_tiles + stage_chunk_tiles - 1) / stage_chunk_tiles;
            auto chunk_tiles = [](uint32_t c) {
                const uint32_t left = k_tiles - c * stage_chunk_tiles;
                return left < stage_chunk_tiles ? left : stage_chunk_tiles;
            };
            auto read_chunk = [&](uint32_t c) {
                const uint32_t slot = stage_l1 + (c % 2u) * slot_bytes;
                for (uint32_t r = 0; r < rows; ++r) {
                    noc.async_read(
                        input,
                        CoreLocalMem<uint32_t>(slot + r * stage_row_bytes),
                        chunk_tiles(c) * kRowChunkBytes,
                        {.page_id = r, .offset_bytes = c * stage_row_bytes},
                        {});
                }
            };
            read_chunk(0);
            for (uint32_t c = 0; c < num_chunks; ++c) {
                noc.async_read_barrier();
                if (c + 1 < num_chunks) {
                    read_chunk(c + 1);
                }
                rows_to_tiles(
                    stage_l1 + (c % 2u) * slot_bytes,
                    stage_row_bytes,
                    tiles_l1 + c * stage_chunk_tiles * input_tile_bytes,
                    chunk_tiles(c));
            }
#endif
            cb_input.push_back(k_tiles);
        }
#else
        (void)rows;
        (void)k_tiles;
        (void)cb_input_id;
        (void)input_tile_bytes;
        (void)input_row_stride;
        (void)cb_rm_stage_id;
        (void)stage_chunk_tiles;
        (void)input_args;
#endif

        // Drains `num_tiles` output tiles from the front of cb_down_out into H columns from
        // out_col_start. Restriped rows go back as one face row per (row, half), because each row of a
        // ROW_MAJOR output is its own page run; the 32-byte writes only need DRAM's 16-byte write alignment.
        auto write_output = [&](uint32_t num_tiles) {
            for (uint32_t t = 0; t < num_tiles; ++t) {
                const uint32_t global_tile = out_col_start + t;
#ifdef INPUT_RM_ROWS
                constexpr uint32_t pages_per_row = k_tiles / dst_tiles_per_page;
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc.async_write(
                            cb_down_out,
                            out,
                            kFaceRowBytes,
                            {.offset_bytes = t * out_tile_bytes + face_row_offset(r, h, face_r_dim)},
                            {.page_id = r * pages_per_row + global_tile / dst_tiles_per_page,
                             .offset_bytes = (global_tile % dst_tiles_per_page) * kRowChunkBytes + h * kFaceRowBytes});
                    }
                }
#else
                noc.async_write(
                    cb_down_out,
                    out,
                    out_tile_bytes,
                    {.offset_bytes = t * out_tile_bytes},
                    {.page_id = global_tile / dst_tiles_per_page,
                     .offset_bytes = (global_tile % dst_tiles_per_page) * out_tile_bytes});
#endif
            }
            noc.async_write_barrier();
        };

        // cb_act / cb_reduce are allocated identically on every core, so every hub's staging region
        // shares this core's BASE address -- read here, before anything can have advanced the write
        // pointer.
        const uint32_t act_slot_base = cb_act.get_write_ptr();
        const uint32_t reduce_base = cb_reduce.get_write_ptr();
        constexpr uint32_t kNumBlocks = (num_active + experts_block - 1) / experts_block;
        const uint32_t block_act_tiles = experts_block * i_tiles;
        const uint32_t act_slots = kNumBlocks > 1 ? 2 : 1;

        Semaphore<> sem_gather(sem_gather_id);

        // The gather bump goes to BOTH hubs: the owning hub needs it to know the chunk landed, and the
        // other hub needs it as the only evidence that this core is done with the previous block's slot
        // (that hub never gathers this core's chunk, so it has no scatter of its own to observe).
        auto bump_gather = [&]() {
            sem_gather.up(noc, hub0_noc_x, hub0_noc_y, 1);
            if constexpr (num_hubs > 1) {
                sem_gather.up(noc, hub1_noc_x, hub1_noc_y, 1);
            }
        };

        if constexpr (num_expert_groups > 1) {
#if FE_GROUP_EXPERTS > 1
            // Several rows: the group's weight tiles, one per expert, once the route merge's weights (sent after the
            // ids, so the reads start first) have landed.
            if (down_core) {
                DeviceZoneScopedN("FE_W_RSCALARS");
                constexpr uint32_t rs = FE_RSCALAR_CT;
                const uint32_t n = fe_group_hits(fe_wait_hits(iter), expert_group, num_expert_groups);
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_WEIGHTS)), iter + 1u);
                // One row: a 1x32 tile each (the weights' stride in cb_bcast stays the op's rows).
                for (uint32_t j = 0; j < n; ++j) {
                    build_routing_scalars(
                        get_compile_time_arg_val(rs),
                        fe_cb(get_compile_time_arg_val(rs + 1), one_row),
#ifdef FE_SLICE
                        // Slice mode: producer p's j-th expert is real hit j * num_producers + p.
                        j * num_producers + local_idx % num_producers,
#else
                        expert_group + j * num_expert_groups,
#endif
                        1u,
                        get_compile_time_arg_val(rs + 2),
                        get_compile_time_arg_val(rs + 3),
                        one_row ? 1u : get_compile_time_arg_val(rs + 4),
                        one_row ? 1u : get_compile_time_arg_val(rs + 5),
                        one_row ? 1u : get_compile_time_arg_val(rs + 6),
                        one_row ? FE_ONE_ROW_SCALAR_TILE_BYTES : get_compile_time_arg_val(rs + 7));
                }
            }
#endif
            const uint32_t scatter_tiles = i_shards_per_core * swiglu_tiles;
            // This iteration's experts of the group (FE_GROUP_EXPERTS > 1), the j-th's activation at tile j * i_tiles.
            uint32_t my_experts = 1u;
#if FE_GROUP_EXPERTS > 1
            const bool routed_core = swiglu_core || (FE_ROUTED_SPLIT > 1u && local_idx >= FE_PARTNER_BASE &&
                                                     local_idx < FE_PARTNER_BASE + num_producers);
            if (routed_core) {
                my_experts = fe_group_hits(fe_wait_hits(iter), expert_group, num_expert_groups);
            }
#endif
#if FE_ROUTED_SPLIT > 1
            {
                // The routed gate_up's K-split: a partner sends its [gate | up] partial (cb_wtmp) into its producer's
                // cb_wtmp, at the same address there; the producer publishes it to its compute, which adds it before
                // the SwiGLU.
                constexpr uint32_t kPartTiles = 2u * swiglu_tiles;
                const uint32_t half = FE_PARTNER_BASE;
                CircularBuffer cb_wtmp(cb_wtmp_id);
                if (swiglu_core) {
                    // One partial per expert, counted cumulatively over the iterations.
                    for (uint32_t j = 0; j < my_experts; ++j) {
                        cb_wtmp.reserve_back(kPartTiles);
                        fe_partials_total += 1u;
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_SHARED_PART)),
                            fe_partials_total);
                        cb_wtmp.push_back(kPartTiles);
                    }
                } else if (local_idx >= half && local_idx < half + num_producers) {
                    // Expert j's partial into the producer's j-th slot (the producer's cb_wtmp holds an iteration's).
                    const auto& wtmp_if = get_local_cb_interface(cb_wtmp_id);
                    for (uint32_t j = 0; j < my_experts; ++j) {
                        cb_wtmp.wait_front(kPartTiles);
                        noc.async_write(
                            cb_wtmp,
                            UnicastEndpoint{},
                            kPartTiles * out_tile_bytes,
                            {.offset_bytes = 0},
                            {.noc_x = peer_noc_x,
                             .noc_y = peer_noc_y,
                             .addr = wtmp_if.fifo_limit - wtmp_if.fifo_size + j * kPartTiles * out_tile_bytes});
                        noc.async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(peer_noc_x, peer_noc_y, get_semaphore(FE_SEM_SHARED_PART)), 1);
                        noc_async_atomic_barrier();
                        cb_wtmp.pop_front(kPartTiles);
                    }
                }
            }
#endif
            for (uint32_t j = 0; swiglu_core && j < my_experts; ++j) {
                {
                    DeviceZoneScopedN("FE_W_SCATTER_WAIT");
                    cb_out.wait_front(scatter_tiles);
                }
                DeviceZoneScopedN("FE_W_SCATTER");
                noc.async_write(
                    cb_out,
                    UnicastEndpoint{},
                    scatter_tiles * act_tile_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = chunk_hub_x,
                     .noc_y = chunk_hub_y,
                     .addr = act_slot_base + (j * i_tiles + swiglu_col_start) * act_tile_bytes});
                noc.async_write_barrier();
                bump_gather();
                cb_out.pop_front(scatter_tiles);
            }
            // Shared-expert tile j of this group runs on local core j + shared_first_local and lands right
            // after the routed activation, in the last hub's range (see run_reader_loop).
            const uint32_t shared_tiles =
                expert_group < shared_i_tiles
                    ? (shared_i_tiles - expert_group + num_expert_groups - 1u) / num_expert_groups
                    : 0u;
#if FE_SHARED_SPLIT > 1
            // The shared gate_up's K-split: parts past the first send their [gate | up] partial (cb_wtmp, 2 tiles)
            // into the aggregator's cb_wtmp, at the same address there, in part order; the aggregator publishes
            // them to its compute once every part has counted in.
            if (shared_tiles == 1u && local_idx >= shared_first_local &&
                local_idx < shared_first_local + FE_SHARED_SPLIT) {
                const uint32_t part = local_idx - shared_first_local;
                CircularBuffer cb_wtmp(cb_wtmp_id);
                const uint32_t kPartBytes = kOutTiles * out_tile_bytes;
                const auto& wtmp_if = get_local_cb_interface(cb_wtmp_id);
                const uint32_t wtmp_base = wtmp_if.fifo_limit - wtmp_if.fifo_size;
                if (part > 0u) {
                    cb_wtmp.wait_front(kOutTiles);
                    noc.async_write(
                        cb_wtmp,
                        UnicastEndpoint{},
                        kPartBytes,
                        {.offset_bytes = 0},
                        {.noc_x = agg_noc_x, .noc_y = agg_noc_y, .addr = wtmp_base + (part - 1u) * kPartBytes});
                    noc.async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(agg_noc_x, agg_noc_y, get_semaphore(FE_SEM_SHARED_PART)), 1);
                    noc_async_atomic_barrier();
                    cb_wtmp.pop_front(kOutTiles);
                } else {
                    constexpr uint32_t kParts = FE_SHARED_SPLIT - 1u;
                    cb_wtmp.reserve_back(kParts * kOutTiles);
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_SHARED_PART)),
                        kParts * (iter + 1u));
                    cb_wtmp.push_back(kParts * kOutTiles);
                }
            }
#endif
            if (local_idx >= shared_first_local && local_idx < shared_first_local + shared_tiles) {
                cb_out.wait_front(1);
                noc.async_write(
                    cb_out,
                    UnicastEndpoint{},
                    act_tile_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = num_hubs > 1 ? hub1_noc_x : hub0_noc_x,
                     .noc_y = num_hubs > 1 ? hub1_noc_y : hub0_noc_y,
                     .addr = act_slot_base +
                             (FE_GROUP_EXPERTS * i_tiles + local_idx - shared_first_local) * act_tile_bytes});
                noc.async_write_barrier();
                bump_gather();
                cb_out.pop_front(1);
            }
            if (!down_core) {
                noc.async_atomic_barrier();
                return;
            }

#if FE_GROUP_EXPERTS > 1
#if !(defined(FE_ALL_REDUCE) && defined(FE_PERSISTENT))
#error "several-row requests are the persistent op's"
#endif
            {
                // Several rows: H-slice s's block -- [shared | expert 0 | ... | expert n-1], kOutTiles each, the
                // compute's per-expert terms -- goes to the slice's folder (group s's core of this down slot), at
                // this group's place in its cb_reduce.
                constexpr uint32_t kSliceBlock = (1u + FE_GROUP_EXPERTS) * kOutTiles;
                const uint32_t kSliceBytes = kSliceBlock * out_tile_bytes;
                const uint32_t group_hits = fe_group_hits(fe_wait_hits(iter), expert_group, num_expert_groups);
                const uint32_t send_bytes = (1u + group_hits) * kOutTiles * out_tile_bytes;
                cb_down_out.wait_front(shards_per_core * kSliceBlock);
                for (uint32_t s = 0; s < shards_per_core; ++s) {
                    noc.async_write(
                        cb_down_out,
                        UnicastEndpoint{},
                        send_bytes,
                        {.offset_bytes = s * kSliceBytes},
                        {.noc_x = get_arg_val<uint32_t>(kAggArg + 4u + 2u * s),
                         .noc_y = get_arg_val<uint32_t>(kAggArg + 5u + 2u * s),
                         // slice s's folder (group s % groups) holds a block per group for each slice it folds
                         .addr =
                             reduce_base + ((s / num_expert_groups) * num_expert_groups + expert_group) * kSliceBytes});
                }
                noc.async_write_barrier();
                for (uint32_t s = 0; s < shards_per_core; ++s) {
                    Semaphore<>(sem_reduce_id)
                        .up(noc,
                            get_arg_val<uint32_t>(kAggArg + 4u + 2u * s),
                            get_arg_val<uint32_t>(kAggArg + 5u + 2u * s),
                            1);
                }
                cb_down_out.pop_front(shards_per_core * kSliceBlock);
            }
            // This core folds H-slices expert_group, expert_group + groups, ... of its down slot (more slices than
            // groups: several): each sum goes to its columns of the slot's place in the link sender's staging. The
            // halves stay a block's apart; a one-row partial's slots are one-row ones from the half's start (what the
            // senders send, fe_reduce_sender.cpp).
            for (uint32_t s = expert_group; s < shards_per_core; s += num_expert_groups) {
                const uint32_t core_bytes = shards_per_core * kOutTiles * out_tile_bytes;
                constexpr uint32_t half_bytes = ar_staging_slots * shards_per_core * kOutTiles * out_tile_bytes_ct;
                CircularBuffer cb_fold(cb_acc_id);
                cb_fold.wait_front(kOutTiles);
                noc.async_write(
                    cb_fold,
                    UnicastEndpoint{},
                    kOutTiles * out_tile_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = ar_sender_noc_x,
                     .noc_y = ar_sender_noc_y,
                     .addr = ar_scratch_addr + (iter & 1u) * half_bytes + ar_staging_slot * core_bytes +
                             s * kOutTiles * out_tile_bytes});
                noc.async_write_barrier();
                Semaphore<>(sem_ar_ready_id).up(noc, ar_sender_noc_x, ar_sender_noc_y, 1);
                cb_fold.pop_front(kOutTiles);
            }
            (void)ar_slot;
            (void)ar_out_ready_addrs;
            (void)out_staging_addr;
#else
            constexpr uint32_t kLocalTiles = shards_per_core * kOutTiles;
            cb_down_out.wait_front(kLocalTiles);
            if (expert_group == 0) {
#if defined(FE_ALL_REDUCE) && defined(FE_PERSISTENT)
                const uint32_t core_bytes = kLocalTiles * out_tile_bytes;
#if defined(FE_REDUCE_ROOT)
                noc.async_write(
                    cb_down_out,
                    UnicastEndpoint{},
                    core_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = reduce_noc_x,
                     .noc_y = reduce_noc_y,
                     .addr = ar_scratch_addr + ((iter & 1u) * ar_ring_size + ar_slot) * core_bytes});
                noc.async_write_barrier();
#else
                noc.async_write(
                    cb_down_out,
                    UnicastEndpoint{},
                    core_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = ar_sender_noc_x,
                     .noc_y = ar_sender_noc_y,
                     .addr = ar_scratch_addr + ((iter & 1u) * ar_staging_slots + ar_staging_slot) * core_bytes});
                noc.async_write_barrier();
                Semaphore<>(sem_ar_ready_id).up(noc, ar_sender_noc_x, ar_sender_noc_y, 1);
#endif
#elif defined(FE_ALL_REDUCE)
                // This chip's partial goes to its own slot of the scratch (reduce_noc_* is this core on
                // group 0) and to this core's place in the link's sender's staging (the same address
                // range there), which the sender multicasts to every other reduced chip.
                noc.async_write(
                    cb_down_out,
                    UnicastEndpoint{},
                    kLocalTiles * out_tile_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = reduce_noc_x,
                     .noc_y = reduce_noc_y,
                     .addr = ar_scratch_addr + ar_slot * kLocalTiles * out_tile_bytes});
                noc.async_write(
                    cb_down_out,
                    UnicastEndpoint{},
                    kLocalTiles * out_tile_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = ar_sender_noc_x,
                     .noc_y = ar_sender_noc_y,
                     .addr = ar_scratch_addr + ar_staging_slot * kLocalTiles * out_tile_bytes});
                noc.async_write_barrier();
                Semaphore<>(sem_ar_ready_id).up(noc, ar_sender_noc_x, ar_sender_noc_y, 1);
#else
                write_output(kLocalTiles);
#endif
            } else {
                const uint32_t slot = (expert_group - 1u) * kLocalTiles * out_tile_bytes;
                noc.async_write(
                    cb_down_out,
                    UnicastEndpoint{},
                    kLocalTiles * out_tile_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = reduce_noc_x, .noc_y = reduce_noc_y, .addr = reduce_base + slot});
                noc.async_write_barrier();
                Semaphore<>(sem_reduce_id).up(noc, reduce_noc_x, reduce_noc_y, 1);
            }
            cb_down_out.pop_front(kLocalTiles);
#if defined(FE_ALL_REDUCE) && defined(FE_PERSISTENT) && defined(FE_REDUCE_ROOT)
            if (expert_group == 0) {
                const uint32_t core_bytes = kLocalTiles * out_tile_bytes;
                const uint32_t parity = iter & 1u;
                // Every other chip's slot of this half bumps its out_ready once; ours was written above.
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ar_out_ready_addrs[parity]),
                    (ar_ring_size - 1u) * (iter / 2u + 1u));
                CircularBuffer(cb_ar_scratch_id).push_back(ar_ring_size * kLocalTiles);
                CircularBuffer cb_ar_out(cb_ar_out_id);
                cb_ar_out.wait_front(kLocalTiles);
                noc.async_write(
                    cb_ar_out,
                    UnicastEndpoint{},
                    core_bytes,
                    {.offset_bytes = 0},
                    {.noc_x = FE_CTRL_X,
                     .noc_y = FE_CTRL_Y,
                     .addr = out_staging_addr + parity * k_tiles * out_tile_bytes + down_local * core_bytes});
                noc.async_write_barrier();
                noc_semaphore_inc(get_noc_addr(FE_CTRL_X, FE_CTRL_Y, get_semaphore(FE_SEM_OUT_COUNT)), 1);
                cb_ar_out.pop_front(kLocalTiles);
                // The sum has consumed this half: the link's sender returns the credit for it.
                Semaphore<>(sem_ar_ready_id).up(noc, ar_sender_noc_x, ar_sender_noc_y, 1);
            }
#elif defined(FE_ALL_REDUCE) && !defined(FE_PERSISTENT)
            if (expert_group == 0) {
                // Every other chip's slot bumps out_ready once; this chip's own slot was written above.
                // out_ready is a GlobalSemaphore, which Semaphore<> (per-program ids) cannot wrap.
                auto* out_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ar_out_ready_addr);
                noc_semaphore_wait(out_ready, ar_ring_size - 1);
                CircularBuffer(cb_ar_scratch_id).push_back(ar_ring_size * kLocalTiles);
                noc_semaphore_set(out_ready, 0);
            }
#endif
#endif  // FE_GROUP_EXPERTS > 1
        } else {
#if FE_KSPLIT > 1
            // The gate_up K-split: core p + s * num_producers (s >= 1) sends its K-part partial of every expert's
            // [gate | up] (cb_mm, fp32) into producer p's FE_CB_KPART -- two slots of the FE_KSPLIT - 1 parts, expert e
            // in slot e % 2, part s at position s - 1 -- once the producer has opened that slot (FE_SEM_KFREE, one
            // bump per expert), and counts it in on the producer's FE_SEM_KPART.
            constexpr uint32_t kKParts = FE_KSPLIT - 1u;
            constexpr uint32_t kKPartTiles = 2u * swiglu_tiles;
            constexpr uint32_t kKArg = kAggArg + 4;
            const uint32_t kpart = core_index / num_producers;
            CircularBuffer cb_kpart(FE_CB_KPART);
            const auto& kpart_if = get_local_cb_interface(FE_CB_KPART);
            const uint32_t kpart_base = kpart_if.fifo_limit - kpart_if.fifo_size;
            const uint32_t kpart_tile_bytes = get_tile_size(FE_CB_MM);
            if (core_index < FE_KSPLIT * num_producers && kpart > 0u) {
                const uint32_t prod_x = get_arg_val<uint32_t>(kKArg);
                const uint32_t prod_y = get_arg_val<uint32_t>(kKArg + 1);
                CircularBuffer cb_mm(FE_CB_KSEND);  // the helper's partial (cb_mm is the down phase's staging)
                auto* free_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_KFREE));
                for (uint32_t e = 0; e < num_active; ++e) {
                    cb_mm.wait_front(kKPartTiles);
                    noc_semaphore_wait_min(free_sem, e + 1u);
                    noc.async_write(
                        cb_mm,
                        UnicastEndpoint{},
                        kKPartTiles * kpart_tile_bytes,
                        {.offset_bytes = 0},
                        {.noc_x = prod_x,
                         .noc_y = prod_y,
                         .addr = kpart_base + ((e % 2u) * kKParts + kpart - 1u) * kKPartTiles * kpart_tile_bytes});
                    noc.async_write_barrier();
                    cb_mm.pop_front(kKPartTiles);
                    noc_semaphore_inc(get_noc_addr(prod_x, prod_y, get_semaphore(FE_SEM_KPART)), 1);
                }
                noc_async_atomic_barrier();
            }
            // Producer: open expert e's slot (free once the compute has added expert e - 2's) to its helpers.
            auto kpart_open = [&]() {
                cb_kpart.reserve_back(kKParts * kKPartTiles);
                for (uint32_t q = 0; q < kKParts; ++q) {
                    noc_semaphore_inc(
                        get_noc_addr(
                            get_arg_val<uint32_t>(kKArg + 2u * q),
                            get_arg_val<uint32_t>(kKArg + 2u * q + 1u),
                            get_semaphore(FE_SEM_KFREE)),
                        1);
                }
            };
            auto* kpart_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_SEM_KPART));
            if (swiglu_core) {
                kpart_open();
            }
#endif
            if (swiglu_core) {
                for (uint32_t blk = 0; blk < kNumBlocks; ++blk) {
                    const uint32_t first_expert = blk * experts_block;
                    const uint32_t remaining = num_active - first_expert;
                    const uint32_t block_experts = remaining < experts_block ? remaining : experts_block;
                    const uint32_t slot_base = act_slot_base + (blk % act_slots) * block_act_tiles * act_tile_bytes;

                    for (uint32_t j = 0; j < block_experts; ++j) {
#if FE_KSPLIT > 1
                        {
                            DeviceZoneScopedN("FE_W_KPART_WAIT");
                            const uint32_t e = first_expert + j;
                            noc_semaphore_wait_min(kpart_sem, (e + 1u) * kKParts);
                            cb_kpart.push_back(kKParts * kKPartTiles);
                            if (e + 1u < num_active) {
                                kpart_open();
                            }
                        }
#endif
                        cb_out.wait_front(swiglu_tiles);
                        const uint32_t hub_addr = slot_base + (j * i_tiles + swiglu_col_start) * act_tile_bytes;
                        noc.async_write(
                            cb_out,
                            UnicastEndpoint{},
                            swiglu_tiles * act_tile_bytes,
                            {.offset_bytes = 0},
                            {.noc_x = chunk_hub_x, .noc_y = chunk_hub_y, .addr = hub_addr});
                        noc.async_write_barrier();
                        bump_gather();
                        cb_out.pop_front(swiglu_tiles);
                    }
                }
            }

            // The compute kernel has already summed routing_w[e] * down_e over all experts into
            // cb_down_out, so the writer drains it once into output pages idx*2S + [0, 2S).
            constexpr uint32_t kSerialOut = shards_per_core * kOutTiles;
            cb_down_out.wait_front(kSerialOut);
            write_output(kSerialOut);
            cb_down_out.pop_front(kSerialOut);
        }
        // Every Semaphore::up above is a non-posted atomic; async_write_barrier does not drain those.
        noc.async_atomic_barrier();
    };

#if defined(FE_PERSISTENT)
    uint32_t iter = 0;
    for (; fe_wait_go(iter); ++iter) {
        fe_rewind_cbs();
        iteration(iter);
        fe_writer_done(iter);
    }
#if defined(FE_ALL_REDUCE) && defined(FE_REDUCE_ROOT)
    // Every bump of the out_ready pair has been waited for, so none can land after this.
    if (expert_group == 0 && down_core) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ar_out_ready_addrs[0]) = 0;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ar_out_ready_addrs[1]) = 0;
    }
#endif
#else
    iteration(0);
#endif
}
