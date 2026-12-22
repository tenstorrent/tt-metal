// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "api/compile_time_args.h"
#include "api/debug/kernel_profiler.hpp"
#include "../persistent.h"

// Per-expert weight base addresses, indexed by the runtime-selected expert id. With FE_ADDRS_RTA they are the
// kernel's common runtime args (L1), starting at common arg 0 in the same order as the compile-time slots
// (FE_ADDR_CT_BASE is the first slot); otherwise the resident kernel_compile_time_args array is indexed, which
// places the whole array in the RISC's local memory (too small on Wormhole for hundreds of experts).
#if defined(FE_ADDRS_RTA)
#define FE_WEIGHT_ADDR(ct_idx) get_common_arg_val<uint32_t>((ct_idx) - (FE_ADDR_CT_BASE))
#else
#define FE_WEIGHT_ADDR(ct_idx) kernel_compile_time_args[(ct_idx)]
#endif

// A routed slot past the union (several rows, fewer distinct experts than num_active): compute_expert_ids names it
// expert 0 with this bit set, at weight 0. Its weight reads are skipped -- the reserve is still pushed, holding the
// previous expert's (finite) slice, so the slot's output is 0 * finite == 0 -- which saves a whole expert's DRAM
// traffic per unused slot. Non-persistent only (the persistent op takes the hits' addresses, not their ids).
constexpr uint32_t kFePadSlot = 0x80000000u;
#define FE_SLOT_EXPERT(v) ((v) & ~kFePadSlot)
#define FE_SLOT_IS_PAD(v) (((v) & kFePadSlot) != 0u)

// Shared dataflow helpers for the fused-experts pipeline (used by every DM kernel).
//
// The selected experts are processed in BLOCKS of `experts_block`, and the pipeline below runs once
// per block: only one block's activations are resident in L1, so a batch may select far more distinct
// experts than L1 could hold at once (32 tokens at top_k 6 select up to 192). Blocking changes no
// arithmetic and no DRAM traffic -- each expert is still fetched exactly once -- at the cost of one
// gather/broadcast synchronization per block. A single block reproduces the original pipeline.
//
// PER-EXPERT PIPELINE (run by the reader on every core, in lock-step across the chip):
//   1. gate_up matmul + SwiGLU produces, on each of the I/64 SwiGLU cores, a 2-tile
//      (64-column) slice of the activation act[B, I] (its I-columns [idx*64, idx*64+64)). The B
//      tokens of the batch are the rows of that slice, so they ride along at no extra cost.
//   2. GATHER: each SwiGLU core's writer copies its act tiles into the cb_act slot of the hub
//      that owns them (a single NoC write) and bumps BOTH hubs' gather semaphores. The I dim is
//      split between the two hubs at `split_col` tiles per expert, so hub0 receives the low
//      columns of every expert of the block and hub1 the high ones. After all chunks land, each
//      hub's slot holds its half of the block's act[B, I] per expert (i_tiles == I/32 tiles each,
//      in K order) and, because each hub receives the other's half too (step 3), the whole block.
//   3. BROADCAST: the two hubs multicast their own half of every expert to every other core's
//      cb_act (same L1 address), each on a DIFFERENT NoC, and each publishes one increment of the
//      broadcast semaphore. Once a core has seen num_hubs increments it has both halves, so it
//      publishes the slot to its compute. One multicast sender per NoC is required: two senders
//      into the same rectangle on one NoC circular-wait on overlapping path reservations.
//   4. DOWN matmul: each of the 64 cores multiplies the full act[B, I] by its own down
//      weight shard ([I, H/64] -> down_slice_tiles tiles) to produce its 2-tile (64-column)
//      slice of the output row[B, H]; the compute kernel scales it by each token's routing
//      weight for that expert and accumulates across experts into the [1, B, H] DRAM output.
//
// DRAM BANDWIDTH OPTIMIZATION (see tech_reports/Saturating_DRAM_bandwidth):
// The weight fetch is the DRAM-bound path of this op. Each expert's per-core weight slice
// is one NoC read. Two techniques from the saturating-DRAM-bandwidth work apply here:
//   1. Sharded tensors in DRAM: the gate_up and down weights are ND-sharded so each core
//      reads only its own partition from its assigned bank (no round-robin interleaved
//      access that would cause NoC congestion) -- already in place.
//   2. Double-buffered weight CBs: the per-expert weight slice is double-buffered so the
//      reader can hold one expert's slice ready in L1 while compute consumes the previous
//      expert's, overlapping data movement with computation (the tech report's
//      "In0 and in1 shards are also double buffered, to overlap the data movement with
//      computation"). The gate_up weight CB is now sized for two slots (it previously held
//      a single slice), and the down weight CB was already double-buffered; both reuse the
//      same CB index across the two phases (gate_up is dead during the down phase).

// The activation row is delivered into every core's cb_input L1 region by the input
// broadcaster's multicast (receivers) or by a direct DRAM read (the broadcaster itself).
// Advancing cb_input by k_tiles pages publishes it to the matmul compute kernel.
inline void publish_input(uint32_t cb_input_id, uint32_t k_tiles) {
    CircularBuffer cb_input(cb_input_id);
    cb_input.reserve_back(k_tiles);
    cb_input.push_back(k_tiles);
}

// gate_up weight layout: each SwiGLU core owns an `swiglu_tiles` slice of the SwiGLU output I
// dim (I/32 tiles spread over the 64 cores), needing the matching gate columns and paired up
// columns of the [K, 2I] weight. The host permutes the weight into per-core [gate | up]
// blocks so each DRAM shard is this core's [K, 64*swiglu_tiles] slice (the first half of the
// tile cols is gate, the second up), read in one NoC read. Shard id == this core's grid index.

// Read this core's weight slice for the i-th selected ("hit") expert into a double-buffered
// weight CB. `i` indexes the deduplicated union of the batch's selections, so this runs once per
// distinct expert, never once per (token, expert) pair.
//
// The CB's reserve_back/push_back provide compute-side flow control: with two
// slots the reader can hold one expert's data ready while compute consumes the previous
// expert's, decoupling the reader from compute (see tech_reports/Saturating_DRAM_bandwidth --
// "double buffered, to overlap the data movement with computation").
//
// `cb_weights_id` must be a CB with total_size >= 2 * reserve_tiles * page_size.
// `ct_w_addr_base` is the compile-time-args offset of the per-expert weight base addresses.
//
// `reserve_tiles` is how far the CB pointer advances, which is `slice_tiles` unless the host padded
// it so that the gate_up and down phases advance by the same stride (they share this CB and alternate
// in it once experts are blocked; see the program factory). The read itself is always slice_tiles,
// leaving the pad at the end of the slot untouched -- and unread, since the consumer indexes tiles
// from the front of the slot.
//
// A `reserve_tiles` below `slice_tiles` splits the slice: it goes in slice_tiles / reserve_tiles
// consecutive pieces of reserve_tiles each (the serial path's K-halves of a gate_up slice).
//
// `k_shards > 1` says the slice is stored as that many K-row shards rather than one: K-shard s of
// column shard `shard_id` is shard s * col_shards + shard_id, so a weight with few column shards
// still covers every DRAM bank. They are read back to back into the slot, which is the same
// row-major [K, cols] slice a single shard holds.
// FE_SLICE (one row, persistent, TP16 shapes): group g computes I-tile g of every expert rather than whole experts --
// its producer p's j-th expert is real hit j * num_producers + p -- so a group's gate_up reads are column shard g of
// every expert, which the host stores on the group's own banks: K-piece k of column c is storage shard
// kSliceBanks[3c + k % 3] + 12 (k / 3) (12 banks, 3 a column, 2 shards a bank). The default table is the plain
// k * 4 + c.
#ifndef FE_SLICE_BANKS
#define FE_SLICE_BANKS 0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11
#endif
constexpr uint32_t kSliceBanks[] = {FE_SLICE_BANKS};
FORCE_INLINE uint32_t fe_slice_shard(uint32_t k, uint32_t col) {
    return kSliceBanks[3u * col + k % 3u] + 12u * (k / 3u);
}
#ifdef FE_SLICE
constexpr bool kFeSlice = true;
#else
constexpr bool kFeSlice = false;
#endif

template <typename WeightArgs>
inline void fetch_weight_one(
    const Noc& noc,
    uint32_t cb_bcast_id,
    uint32_t cb_weights_id,
    uint32_t i,
    uint32_t slice_tiles,
    uint32_t reserve_tiles,
    uint32_t tile_bytes,
    uint32_t shard_id,
    const WeightArgs& weight_args,
    uint32_t ct_w_addr_base,
    uint32_t k_shards = 1,
    uint32_t col_shards = 0,
    uint32_t k_shard_first = 0,
    bool reverse_pieces = false,
    uint32_t rotate_pieces = 0,
    bool slice_banks = false) {
    const uint32_t pieces = reserve_tiles < slice_tiles ? slice_tiles / reserve_tiles : 1u;
    const uint32_t piece_bytes = slice_tiles / pieces * tile_bytes;
    const uint32_t k_shard_bytes = slice_tiles / k_shards * tile_bytes;

    CircularBuffer cb_bcast(cb_bcast_id);
    CoreLocalMem<volatile uint32_t> ids(cb_bcast.get_write_ptr());
#if defined(FE_PERSISTENT)
    // The layer changes per iteration, so the leader broadcasts the hits' addresses with their ids:
    // here `ct_w_addr_base` is where they start in cb_bcast, in hit order.
    const uint32_t w_addr = ids[ct_w_addr_base + i];
    constexpr bool pad = false;
#else
    const uint32_t slot = ids[i];
    const bool pad = FE_SLOT_IS_PAD(slot);
    // Weight base addresses live in the compile-time args (in expert-id order); index the
    // resident kernel_compile_time_args array by the runtime-selected expert id directly.
    const uint32_t w_addr = FE_WEIGHT_ADDR(ct_w_addr_base + FE_SLOT_EXPERT(slot));
#endif
    const auto w = TensorAccessor(weight_args, w_addr);

    CircularBuffer cb_weights(cb_weights_id);
    ShardView w_shard(w);
    // Read the slice's piece p (or, reverse_pieces, its piece pieces - 1 - p: the compute takes them in that order)
    // into L1 at `dst`, tagged with `trid`.
    auto issue_piece = [&](uint32_t slot_p, uint32_t dst, uint32_t trid) {
        if (pad) {
            return;
        }
#ifdef FE_DEBUG_NO_WEIGHT_READS
        return;
#endif
        // Delivered in reverse, or rotated: slot slot_p holds piece (slot_p + rotate_pieces) % pieces.
        const uint32_t p = ((reverse_pieces ? pieces - 1u - slot_p : slot_p) + rotate_pieces) % pieces;
        const uint32_t piece_end = (p + 1u) * piece_bytes;
        for (uint32_t b = p * piece_bytes; b < piece_end;) {
            const uint32_t k_shard = b / k_shard_bytes;
            const uint32_t offset = b % k_shard_bytes;
            const uint32_t len = k_shard_bytes - offset < piece_end - b ? k_shard_bytes - offset : piece_end - b;
            noc.async_read<NocOptions::TXN_ID>(
                w_shard,
                CoreLocalMem<uint32_t>(dst),
                len,
                {.shard_id = slice_banks ? fe_slice_shard(k_shard_first + k_shard, shard_id)
                                         : (k_shard_first + k_shard) * col_shards + shard_id,
                 .offset_bytes = offset},
                {.offset_bytes = b - p * piece_bytes},
                {.trid = trid});
            b += len;
        }
    };

    // Two pieces stay in flight: piece p + 1 is issued before piece p is waited on, so the core
    // keeps reading while each landed piece goes to compute. A piece is waited on by its own
    // transaction id (the reader's other reads use id 0 and a plain barrier).
    constexpr uint32_t kPieceTrid[2] = {1u, 2u};
    const uint32_t reserve_bytes = reserve_tiles * tile_bytes;
    const auto& cb_iface = get_local_cb_interface(cb_weights_id);
    cb_weights.reserve_back(reserve_tiles);
    issue_piece(0, cb_weights.get_write_ptr(), kPieceTrid[0]);
    for (uint32_t p = 0; p < pieces; ++p) {
        if (p + 1u < pieces) {
            // Room for the unpushed piece p plus piece p + 1, which lands one reserve past the write
            // pointer -- wrapped, since the CB is a whole number of reserves.
            {
                DeviceZoneScopedN("FE_GU_ROOM");
                cb_weights.reserve_back(2u * reserve_tiles);
            }
            uint32_t next = cb_weights.get_write_ptr() + reserve_bytes;
            if (next >= cb_iface.fifo_limit) {
                next -= cb_iface.fifo_size;
            }
            issue_piece(p + 1u, next, kPieceTrid[(p + 1u) % 2u]);
        }
        {
            DeviceZoneScopedN("FE_GU_LAND");
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = kPieceTrid[p % 2u]});
        }
        cb_weights.push_back(reserve_tiles);
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
}

// FE_KSPLIT: K-part `part` (of `parts`) of hit `i`'s [K, cols] gate_up slice of column shard `shard_id` -- its rows
// [part * K / parts, (part + 1) * K / parts), one contiguous byte range of the row-major slice (spanning K-shards as
// fetch_weight_one's pieces do) -- issued into L1 at `dst` with transaction id `trid`; the caller waits on the id and
// pushes the reserve it sits at the front of (the rest of the reserve is never read).
template <typename WeightArgs>
inline void issue_weight_part(
    const Noc& noc,
    uint32_t cb_bcast_id,
    uint32_t dst,
    uint32_t trid,
    uint32_t i,
    uint32_t slice_tiles,
    uint32_t tile_bytes,
    uint32_t shard_id,
    const WeightArgs& weight_args,
    uint32_t ct_w_addr_base,
    uint32_t k_shards,
    uint32_t col_shards,
    uint32_t part,
    uint32_t parts) {
    CircularBuffer cb_bcast(cb_bcast_id);
    CoreLocalMem<volatile uint32_t> ids(cb_bcast.get_write_ptr());
#if defined(FE_PERSISTENT)
    const uint32_t w_addr = ids[ct_w_addr_base + i];
#else
    if (FE_SLOT_IS_PAD(ids[i])) {
        return;
    }
    const uint32_t w_addr = FE_WEIGHT_ADDR(ct_w_addr_base + ids[i]);
#endif
    const auto w = TensorAccessor(weight_args, w_addr);
    ShardView w_shard(w);
    const uint32_t part_bytes = slice_tiles / parts * tile_bytes;
    const uint32_t k_shard_bytes = slice_tiles / k_shards * tile_bytes;
    const uint32_t first = part * part_bytes;
    for (uint32_t b = first; b < first + part_bytes;) {
        const uint32_t k_shard = b / k_shard_bytes;
        const uint32_t offset = b % k_shard_bytes;
        const uint32_t len =
            k_shard_bytes - offset < first + part_bytes - b ? k_shard_bytes - offset : first + part_bytes - b;
        noc.async_read<NocOptions::TXN_ID>(
            w_shard,
            CoreLocalMem<uint32_t>(dst),
            len,
            {.shard_id = k_shard * col_shards + shard_id, .offset_bytes = offset},
            {.offset_bytes = b - first},
            {.trid = trid});
        b += len;
    }
}

// Issues the reads of shards [first_shard, first_shard + n) of hit `i`'s weight (whole-K, one slice per reserve:
// reserve_tiles >= slice_tiles) into n consecutive reserves of cb_weights, without waiting for them, if that room
// is free right now; returns whether it did. The caller lands them later: noc.async_read_barrier(), then
// push_back(n * reserve_tiles). For a core whose reader has other work to do meanwhile (a hub's gather).
template <typename WeightArgs>
inline bool issue_weight_reads_if_room(
    const Noc& noc,
    uint32_t cb_bcast_id,
    uint32_t cb_weights_id,
    uint32_t i,
    uint32_t slice_tiles,
    uint32_t reserve_tiles,
    uint32_t tile_bytes,
    uint32_t first_shard,
    uint32_t n,
    const WeightArgs& weight_args,
    uint32_t ct_w_addr_base) {
    CircularBuffer cb_weights(cb_weights_id);
    if (n == 0u || !cb_weights.pages_reservable_at_back(n * reserve_tiles)) {
        return false;
    }
    CircularBuffer cb_bcast(cb_bcast_id);
    CoreLocalMem<volatile uint32_t> ids(cb_bcast.get_write_ptr());
#if defined(FE_PERSISTENT)
    const uint32_t w_addr = ids[ct_w_addr_base + i];
    constexpr bool pad = false;
#else
    const bool pad = FE_SLOT_IS_PAD(ids[i]);
    const uint32_t w_addr = FE_WEIGHT_ADDR(ct_w_addr_base + FE_SLOT_EXPERT(ids[i]));
#endif
    const auto w = TensorAccessor(weight_args, w_addr);
    ShardView w_shard(w);
    const auto& cb_iface = get_local_cb_interface(cb_weights_id);
    const uint32_t reserve_bytes = reserve_tiles * tile_bytes;
    cb_weights.reserve_back(n * reserve_tiles);
    uint32_t dst = cb_weights.get_write_ptr();
    for (uint32_t s = 0; s < n && !pad; ++s) {
        noc.async_read(
            w_shard,
            CoreLocalMem<uint32_t>(dst),
            slice_tiles * tile_bytes,
            {.shard_id = first_shard + s, .offset_bytes = 0},
            {.offset_bytes = 0});
        dst += reserve_bytes;
        if (dst >= cb_iface.fifo_limit) {
            dst -= cb_iface.fifo_size;
        }
    }
    return true;
}

// Which role a core plays in one block's activation gather + broadcast.
//   0 PLAIN: receives the block; never multicasts.
//   1 HUB0 : gathers its half of the I dim, multicasts it, and publishes the block once BOTH hubs
//            have.
//   2 HUB1 : the same, on the other NoC and for the other half.
//
// The two hubs are the two opposite corners of the multicast rectangle. The SwiGLU I dim is split
// at `split_col` act tiles per expert: hub0 owns tiles [0, split_col) of every expert of the block,
// hub1 owns [split_col, i_tiles). Each producer scatters its slice to the hub that owns it (the
// slice's first column decides), so each hub gathers and multicasts half the block.
//
// Splitting the gather AND the broadcast in half is the point -- but the multicast must be issued
// on two DIFFERENT NoCs: two multicast senders whose paths into the same destination rectangle
// overlap circular-wait, so exactly one multicast sender per NoC is allowed. That is the same
// constraint matmul_decode's two-hub gather works around by splitting its two senders across the
// NOCs (hub0 on NOC0, hub1 on NOC1). Here hub1's reader is compiled onto NOC1 for that reason.
//
// `split_col == i_tiles` with `num_hubs == 1` degenerates to the original single-hub pipeline:
// hub0 owns the whole I dim and hub1 is never used. Every core waits for `num_hubs` completion
// increments per block, so both shapes share one code path.
struct ActGatherConfig {
    uint32_t role = 0;
    uint32_t hub0_x = 0;
    uint32_t hub0_y = 0;
    uint32_t hub1_x = 0;
    uint32_t hub1_y = 0;
    uint32_t split_col = 0;  // first act tile of each expert that hub1 owns (== i_tiles if one hub)
    uint32_t num_hubs = 1;   // 1 or 2
};

// NoC 1 traverses a multicast rectangle from high to low coordinates, so its start/end corners are
// swapped relative to NoC 0's. The host always hands over the ascending (bbox min -> bbox max)
// corners, so a kernel running on NoC 1 swaps them here. Unicast coordinates are never inverted.
FORCE_INLINE void orient_mcast(uint32_t& x_start, uint32_t& y_start, uint32_t& x_end, uint32_t& y_end) {
    if (noc_index == 1) {
        const uint32_t tx = x_start;
        const uint32_t ty = y_start;
        x_start = x_end;
        y_start = y_end;
        x_end = tx;
        y_end = ty;
    }
}

// Hub side of ONE BLOCK's activation gather + broadcast.
//
// By the time this runs, every SwiGLU core has produced the block's activation slices (phase 1) and
// its writer has scattered them into the owning hub's cb_act slot for this block -- the block's
// expert j chunk for core idx at tile offset (j*i_tiles + idx*swiglu_tiles). The slot therefore
// holds the block's [n, B, I] activations once `gather_target` bumps have landed (num_producers per
// expert, counted cumulatively across blocks, plus one ack per block from any core that has no
// chunk to send). Each bump is delivered to BOTH hubs, so each hub sees the full count and can
// trust that EVERY core is ready for the slot it is about to overwrite -- not just the cores that
// scatter into it. Within a block cb_act is never reused, so no per-expert back-pressure is needed.
//
// Both hubs run this concurrently, each multicasting only its own half of every expert, on its own
// NoC.
//
// `next_block_act_tiles` is the next block's size, or 0 if this is the last block (or the only one).
// Reserving that space *before* the broadcast is what makes blocking safe: it returns only once this
// core's compute has released the slot the next block will reuse, so a core that has seen this
// broadcast may scatter into the hub's next slot without any further handshake. Note the reserve
// charges `block_act_tiles + next_block_act_tiles`: the current block's data is already written but
// its push_back is deferred to the end (it must not be published to the local compute until the
// peer hub's half has landed), so its pages have to be charged here as well. That reproduces
// exactly the free-space wait the single-hub pipeline got from pushing first.
//
// `send_slot_free_ack` must be set for a hub core that owns NO I slice (hub1 at a small TP I): like
// any other core it owes the OTHER hub one ack per block, and because it runs this path rather than
// receiver_recv_act_block nothing else would send it -- the peer hub's gather target would then
// never be reached. It must NOT ack itself: its own slot was already proven free by its own reserve
// one block earlier, and because that self-bump would arrive early it could stand in for an ack
// still owed by some other core and release this hub before that core was ready (hence the
// -1 applied to this hub's own target increment in run_reader_loop).
inline void hub_gather_broadcast_block(
    const Noc& noc,
    uint32_t cb_act_id,
    uint32_t act_l1,
    uint32_t block_act_tiles,
    uint32_t next_block_act_tiles,
    uint32_t act_tile_bytes,
    uint32_t block_experts,
    uint32_t i_tiles,
    uint32_t region_first,
    uint32_t region_cols,
    uint32_t gather_target,
    uint32_t sem_gather_id,
    uint32_t sem_bcast_id,
    uint32_t blocks_done,
    uint32_t num_dests,
    const ActGatherConfig& gather,
    bool send_slot_free_ack,
    uint32_t mcast_start_x,
    uint32_t mcast_start_y,
    uint32_t mcast_end_x,
    uint32_t mcast_end_y) {
    CircularBuffer cb_act(cb_act_id);
    const bool is_hub0 = gather.role == 1;
    const uint32_t hub_self_x = is_hub0 ? gather.hub0_x : gather.hub1_x;
    const uint32_t hub_self_y = is_hub0 ? gather.hub0_y : gather.hub1_y;

    // This block's synchronization point: wait for each of its experts' chunks from every SwiGLU
    // core (and one ack per block from every core that has no chunk).
    {
        DeviceZoneScopedN("FE_HUB_GATHER_WAIT");
        Semaphore<>(sem_gather_id).wait_min(gather_target);
    }
    DeviceZoneScopedN("FE_HUB_MCAST");

    // Claim space for the current block (written, not yet published) plus the next one before
    // announcing this block (see above).
    if (next_block_act_tiles > 0) {
        cb_act.reserve_back(block_act_tiles + next_block_act_tiles);
    }

    // A hub with no I slice of its own owes the peer hub the same per-block ack a non-producer
    // receiver sends; this reserve is the "my compute is past the previous block" evidence behind it.
    if (send_slot_free_ack) {
        Semaphore<>(sem_gather_id)
            .up(noc, is_hub0 ? gather.hub1_x : gather.hub0_x, is_hub0 ? gather.hub1_y : gather.hub0_y, 1);
    }

    // Multicast this hub's region of every expert of the block, to every other core's cb_act (same
    // L1 address everywhere). When the hub owns the whole I dim its region IS the whole block, so
    // one multicast covers it (this is the single-hub case, unchanged); otherwise the region is a
    // per-expert column range and neither hub's region is contiguous over the block, so it is one
    // multicast per expert. The two hubs' regions are disjoint and they run on different NoCs, so
    // no multicast path is shared.
    orient_mcast(mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y);
    if (region_first == 0u && region_cols == i_tiles) {
        noc.async_write_multicast(
            CoreLocalMem<uint32_t>(act_l1),
            MulticastEndpoint{},
            block_act_tiles * act_tile_bytes,
            num_dests,
            {.offset_bytes = 0},
            {.noc_x_start = mcast_start_x,
             .noc_y_start = mcast_start_y,
             .noc_x_end = mcast_end_x,
             .noc_y_end = mcast_end_y,
             .addr = act_l1},
            /*linked=*/false);
        noc.async_write_barrier();
    } else if (region_cols > 0) {
        const uint32_t region_bytes = region_cols * act_tile_bytes;
        for (uint32_t j = 0; j < block_experts; ++j) {
            const uint32_t region_off = (j * i_tiles + region_first) * act_tile_bytes;
            noc.async_write_multicast(
                CoreLocalMem<uint32_t>(act_l1 + region_off),
                MulticastEndpoint{},
                region_bytes,
                num_dests,
                {.offset_bytes = 0},
                {.noc_x_start = mcast_start_x,
                 .noc_y_start = mcast_start_y,
                 .noc_x_end = mcast_end_x,
                 .noc_y_end = mcast_end_y,
                 .addr = act_l1 + region_off},
                /*linked=*/false);
        }
        noc.async_write_barrier();
    }

    // Publish this hub's half: one increment on every OTHER core of the rectangle, plus an atomic
    // increment of our own (a plain local up() can race with the peer hub's multicast increment; a
    // NoC atomic cannot). The semaphore counts hub broadcasts cumulatively rather than carrying a
    // block number, so it never has to be reset -- a reset would race with a core still reading the
    // previous value -- and a core simply waits for num_hubs increments per block.
    Semaphore<> sem(sem_bcast_id);
    sem.inc_multicast(noc, mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, 1, num_dests);
    sem.up(noc, hub_self_x, hub_self_y, 1);
    noc.async_atomic_barrier();

    // The slot is complete only once BOTH hubs have multicast it: the peer hub's half has to have
    // landed in this core's L1 (and in every other core's) before the local compute may read it.
    {
        DeviceZoneScopedN("FE_HUB_PEER_WAIT");
        sem.wait_min(blocks_done);
    }
    cb_act.push_back(block_act_tiles);
}

// Non-hub side: wait for the hubs' broadcast of one block of activations, then publish it (already
// resident, written straight into this core's cb_act by the multicasts) to the local compute.
//
// The space is claimed first, so the block is only handed to the hubs once compute has released
// whatever block previously occupied it. For a core that scatters, that release is already implied
// by the scatter itself -- it cannot happen until its compute has moved past the previous block --
// but a core with no slice of the I dim sends no chunk, so it acks the gather here instead. The ack
// goes to BOTH hubs: each hub needs evidence that every core is done with the slot it is about to
// overwrite, including the cores that scatter into its peer. Without that a hub would have no
// evidence about the cores whose chunks it does not gather.
inline void receiver_recv_act_block(
    const Noc& noc,
    uint32_t cb_act_id,
    uint32_t block_act_tiles,
    uint32_t sem_bcast_id,
    uint32_t sem_gather_id,
    uint32_t blocks_done,
    bool send_slot_free_ack,
    const ActGatherConfig& gather) {
    CircularBuffer cb_act(cb_act_id);
    cb_act.reserve_back(block_act_tiles);
    if (send_slot_free_ack) {
        Semaphore<> sem_gather(sem_gather_id);
        sem_gather.up(noc, gather.hub0_x, gather.hub0_y, 1);
        if (gather.num_hubs > 1) {
            sem_gather.up(noc, gather.hub1_x, gather.hub1_y, 1);
        }
    }
    Semaphore<>(sem_bcast_id).wait_min(blocks_done);
    cb_act.push_back(block_act_tiles);
}

// Build one bf16 routing-weight tile per expert of the current block (experts
// [first_expert, first_expert + count)) from the per-token weights the leader appended to cb_bcast
// (at index weight_base + e*batch + b, as fp32 bit patterns). Only a block's tiles are held at a
// time; the source weights stay resident in cb_bcast, so each block just refills the same tiles.
//
// Tile row b holds expert e's routing weight for token b, splatted across the row, so the
// down-output stage applies every token's own weight with a single elementwise multiply. That is
// what lets one fetch + one matmul of a shared expert serve all the tokens that selected it: the
// tokens are separated only here, by their weight, and a token that did not select the expert has
// weight 0. Rows past `batch` are zeroed, so the tile-padding rows of the output stay zero.
//
// TILE LAYOUT (bf16, width 32, height `tile_h` in {1,2,4,8,16,32}):
//   * face_r_dim = min(tile_h, 16); num_face_rows_per_tile = ceil(tile_h/16) (1 for tile_h<=16, 2
//     for tile_h==32); num_faces = num_face_rows_per_tile * 2 (two 16-col faces side by side).
//   * Faces are stored in raster order: (0,1) is the top pair of 16x16 (or face_r_dim x 16) faces,
//     (2,3) the bottom pair (only present when tile_h > 16). Row r of the tile lands at face row
//     `r % face_r_dim` of the face pair (r / face_r_dim) * 2, at column groups {0..15, 16..31}.
//   * Every store is a 32-bit write of two bf16 lanes (halved store count on the critical path).
//     Writing every real row (rather than zeroing the tile first) touches each word exactly once;
//     rows past `batch` don't need to be visited at all for tile_h == batch, and for tile_h > batch
//     the padding-row region is pre-zeroed by the reserve_back allocation.
//
// `tile_bytes` is the actual bytes-per-tile derived by the host from `tile.get_tile_size(bf16)`;
// it is num_faces * face_r_dim * 16 * 2 -- the exact stride between consecutive expert tiles in
// cb_rscalar. `face_r_dim` and `num_face_rows` come from the same host tile descriptor.
inline void build_routing_scalars(
    uint32_t cb_bcast_id,
    uint32_t cb_rscalar_id,
    uint32_t first_expert,
    uint32_t count,
    uint32_t weight_base,
    uint32_t batch,
    uint32_t tile_h,
    uint32_t face_r_dim,
    uint32_t num_face_rows,
    uint32_t tile_bytes) {
    CircularBuffer cb_bcast(cb_bcast_id);
    CoreLocalMem<volatile uint32_t> bcast(cb_bcast.get_write_ptr());

    CircularBuffer cb_rscalar(cb_rscalar_id);
    cb_rscalar.reserve_back(count);
    const uint32_t rscalar_l1 = cb_rscalar.get_write_ptr();

    // 32-bit words per face and per face-row (bf16, width 32 => 16-wide faces => 8 words per row).
    const uint32_t face_words = (face_r_dim * 16u * 2u) / 4u;
    constexpr uint32_t kRowWords = 16 / 2;
    // When tile_h < 32 (and specifically tile_h <= face_r_dim), the bottom half of the tile does
    // not exist as storage. `num_face_rows == 1` skips the second face pair entirely.
    const uint32_t real_rows = batch < tile_h ? batch : tile_h;
    (void)num_face_rows;  // implicit in face_r_dim * num_face_rows == tile_h; kept for clarity.
    for (uint32_t e = 0; e < count; ++e) {
        CoreLocalMem<volatile uint32_t> tile(rscalar_l1 + e * tile_bytes);
        // Pre-zero: for tile_h > batch we need padding rows to be 0, and the CB is not guaranteed
        // clean between blocks. Cheaper than a per-row branch inside the splat loop, and the whole
        // tile fits in <= 2 KB.
        if (real_rows < tile_h) {
            const uint32_t words = tile_bytes / 4u;
            for (uint32_t w = 0; w < words; ++w) {
                tile[w] = 0;
            }
        }
        for (uint32_t r = 0; r < real_rows; ++r) {
            const uint32_t w_bf16 = bcast[weight_base + (first_expert + e) * batch + r] >> 16;
            const uint32_t w_pair = (w_bf16 << 16) | w_bf16;
            const uint32_t face_pair = (r / face_r_dim) * 2u * face_words;
            const uint32_t row_off = (r % face_r_dim) * kRowWords;
            for (uint32_t j = 0; j < kRowWords; ++j) {
                tile[face_pair + row_off + j] = w_pair;
                tile[face_pair + face_words + row_off + j] = w_pair;
            }
        }
    }
    cb_rscalar.push_back(count);
}

// Per-core reader loop shared by all DM reader kernels: one pass per BLOCK of experts, each pass
// two phases around a single synchronization.
//
// Both phases loop over HIT INDEX, not over token: the id list from the leader is the deduplicated
// union of the batch's selections, so each distinct expert's gate_up and down slices are fetched
// exactly once here no matter how many of the B tokens selected it, and the single matmul that
// consumes them covers the whole token tile row. Batching is therefore pure DRAM-traffic
// amortization -- the fetch cost is set by the number of distinct experts, not by the token count.
// Blocking does not change that: each expert belongs to exactly one block.
//   Phase 1: fetch this core's gate_up slice for the block's experts (SwiGLU cores only). The
//            compute kernel produces their SwiGLU activations, which the writer scatters to the
//            hub that owns its I slice.
//   Sync:    the two hubs gather the block's activations (one half of the I dim each) and each
//            multicasts its half to every core; everyone waits for both halves -- and, while
//            waiting, prefetches up to `down_prefetch` of the block's down slices so DRAM keeps
//            streaming through the barrier.
//   Phase 2: fetch the block's remaining down slices. The compute kernel runs the down matmul for
//            the block's experts against the now-resident activations and accumulates.
//
// When `num_expert_groups > 1` (the 6-expert path), the 12x8 or 12x9 grid is partitioned into
// 2-column groups of `cores_per_expert` cores, one group per hit expert. The group's first
// `num_producers` cores each cover `i_shards_per_core` gate_up/I shards (I/32 / num_producers); the
// others skip gate_up (6 of 16 cores produce at TP12's I/32 == 6). Down runs on the group's bottom
// 2x8 only: `down_local` is the core's slot there, picking its `shards_per_core` down/H shards, or
// kNoDownShard for a 9th-row core, which does gate_up and the gather but no down or reduce. The
// gather/broadcast is per-group (two hubs per group, the group rectangle's two corners), and the 6
// groups' matching H-slices are reduced onto group 0 (see the writer / compute kernels).
constexpr uint32_t kNoDownShard = 0xFFFFFFFFu;

// A hub's gather target, cumulative over the persistent op's iterations: num_producers chunks per expert of the
// group plus its shared tiles, per iteration (a count that varies with the iteration's hits).
inline uint32_t fe_gather_total = 0;

// The always-active shared expert on the 6-expert path. Its I-tiles are dealt round-robin over the
// groups (tile t to group t % num_groups), and a group's j-th tile runs on local core
// j + first_local, which keeps it off hub0 (local core 0) and hub1 (the last one): first_local is the
// first core past the routed producers when the tiles fit before hub1, so no core streams both a
// routed and a shared shard, and core 1 otherwise. That core streams the tile's [H, 64] gate_up
// shard in [chunk_k, 2] chunks, and its SwiGLU tile is gathered
// behind the group's routed activation in cb_act (at i_tiles + j). Each down core then multiplies
// those tiles by the matching rows of the shared down for its H-slices; down is ND-sharded [32, 64],
// so I-tile t of H-slice h is shard t * num_h_shards + h.
//
// The compile-time block a reader kernel appends after its routed weight addresses is the first
// kSharedExpertCtArgs fields below in order, then the gate_up and down TensorAccessorArgs. i_tiles
// is 0 when there is no shared expert.
constexpr uint32_t kSharedExpertCtArgs = 9;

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

struct SharedExpert {
    uint32_t i_tiles;       // shared I-tiles over all groups (0: no shared expert)
    uint32_t slots;         // cb_act tiles reserved per group, ceil(i_tiles / num_groups)
    uint32_t num_h_shards;  // H-slices: shard (t, h) of the down is t * num_h_shards + h
    uint32_t cb_gate_up;
    uint32_t cb_down;
    uint32_t gate_up_tile_bytes;
    uint32_t down_tile_bytes;
    uint32_t chunk_k;      // K tile-rows per streamed gate_up chunk
    uint32_t first_local;  // local core of a group's first shared tile
    uint32_t gate_up_addr;
    uint32_t down_addr;
};

template <uint32_t base>
inline SharedExpert shared_expert_args(uint32_t gate_up_addr, uint32_t down_addr) {
    return SharedExpert{
        get_compile_time_arg_val(base),
        get_compile_time_arg_val(base + 1),
        get_compile_time_arg_val(base + 2),
        get_compile_time_arg_val(base + 3),
        get_compile_time_arg_val(base + 4),
        get_compile_time_arg_val(base + 5),
        get_compile_time_arg_val(base + 6),
        get_compile_time_arg_val(base + 7),
        get_compile_time_arg_val(base + 8),
        gate_up_addr,
        down_addr,
    };
}

// Shared I-tiles group `group` owns: t = group, group + num_groups, ... below i_tiles.
inline uint32_t shared_tiles_of_group(uint32_t i_tiles, uint32_t group, uint32_t num_groups) {
    return group < i_tiles ? (i_tiles - group + num_groups - 1u) / num_groups : 0u;
}

// Stream rows [k_begin, k_begin + k_tiles) of shared I-tile `tile`'s [K, 2] gate_up shard (row-major, so a K-range
// is contiguous) into cb_gate_up, one chunk at a time.
template <typename Args>
inline void fetch_shared_gate_up(
    const Noc& noc,
    const SharedExpert& shared,
    const Args& args,
    uint32_t tile,
    uint32_t k_tiles,
    uint32_t k_begin = 0) {
    const uint32_t chunk_tiles = 2u * shared.chunk_k;
    const uint32_t chunk_bytes = chunk_tiles * shared.gate_up_tile_bytes;
    const uint32_t begin_bytes = k_begin * 2u * shared.gate_up_tile_bytes;
    const auto w = TensorAccessor(args, shared.gate_up_addr);
    ShardView w_shard(w);
    CircularBuffer cb(shared.cb_gate_up);
    for (uint32_t c = 0; c < k_tiles / shared.chunk_k; ++c) {
        cb.reserve_back(chunk_tiles);
        noc.async_read(
            w_shard,
            cb,
            chunk_bytes,
            {.shard_id = tile, .offset_bytes = begin_bytes + c * chunk_bytes},
            {.offset_bytes = 0});
        noc.async_read_barrier();
        cb.push_back(chunk_tiles);
    }
}

// Read the group's shared down rows for H-slice `h_shard` ([group_tiles, 2] tiles, row j being
// I-tile group + j * num_groups) into one [slots, 2] slot of cb_down.
template <typename Args>
inline void fetch_shared_down(
    const Noc& noc,
    const SharedExpert& shared,
    const Args& args,
    uint32_t group,
    uint32_t group_tiles,
    uint32_t num_groups,
    uint32_t h_shard) {
    constexpr uint32_t kOutTilesPerCore = 2;
    const uint32_t row_bytes = kOutTilesPerCore * shared.down_tile_bytes;
    const auto w = TensorAccessor(args, shared.down_addr);
    ShardView w_shard(w);
    CircularBuffer cb(shared.cb_down);
    cb.reserve_back(shared.slots * kOutTilesPerCore);
    for (uint32_t j = 0; j < group_tiles; ++j) {
        const uint32_t tile = group + j * num_groups;
        noc.async_read(
            w_shard,
            cb,
            row_bytes,
            {.shard_id = tile * shared.num_h_shards + h_shard},
            {.offset_bytes = j * row_bytes});
    }
    noc.async_read_barrier();
    cb.push_back(shared.slots * kOutTilesPerCore);
}

// fetch_shared_down for H-slices [first_h_shard, first_h_shard + n), every read in flight before one barrier.
// cb_down holds all of a core's slices, so this never blocks on the compute.
template <typename Args>
inline void fetch_shared_down_batch(
    const Noc& noc,
    const SharedExpert& shared,
    const Args& args,
    uint32_t group,
    uint32_t group_tiles,
    uint32_t num_groups,
    uint32_t first_h_shard,
    uint32_t n) {
    constexpr uint32_t kOutTilesPerCore = 2;
    const uint32_t row_bytes = kOutTilesPerCore * shared.down_tile_bytes;
    const uint32_t slot_bytes = shared.slots * row_bytes;
    const auto w = TensorAccessor(args, shared.down_addr);
    ShardView w_shard(w);
    CircularBuffer cb(shared.cb_down);
    cb.reserve_back(n * shared.slots * kOutTilesPerCore);
    for (uint32_t s = 0; s < n; ++s) {
        for (uint32_t j = 0; j < group_tiles; ++j) {
            const uint32_t tile = group + j * num_groups;
            noc.async_read(
                w_shard,
                cb,
                row_bytes,
                {.shard_id = tile * shared.num_h_shards + first_h_shard + s},
                {.offset_bytes = s * slot_bytes + j * row_bytes});
        }
    }
    noc.async_read_barrier();
    cb.push_back(n * shared.slots * kOutTilesPerCore);
}

template <typename GateUpArgs, typename DownArgs, typename SharedGateUpArgs, typename SharedDownArgs>
inline void run_reader_loop(
    const Noc& noc,
    uint32_t num_active,
    uint32_t core_index,
    uint32_t i_tiles,
    uint32_t k_tiles,
    uint32_t gate_up_tile_bytes,
    uint32_t down_slice_tiles,
    uint32_t down_tile_bytes,
    uint32_t act_tile_bytes,
    uint32_t num_producers,
    uint32_t cb_bcast_id,
    uint32_t cb_weights_id,
    uint32_t cb_down_w_id,
    uint32_t cb_act_id,
    uint32_t sem_gather_id,
    uint32_t sem_bcast_id,
    uint32_t mcast_start_x,
    uint32_t mcast_start_y,
    uint32_t mcast_end_x,
    uint32_t mcast_end_y,
    uint32_t num_dests,
    const GateUpArgs& gate_up_args,
    uint32_t ct_gu_addr_base,
    const DownArgs& down_args,
    uint32_t ct_down_addr_base,
    uint32_t cb_rscalar_id,
    uint32_t weight_base,
    uint32_t down_prefetch,
    uint32_t batch,
    uint32_t experts_block,
    uint32_t gate_up_reserve_tiles,
    uint32_t down_reserve_tiles,
    // Routing-scalar tile geometry: bf16 tile of the input's height (matches the token-row-shaped
    // pipeline), width fixed at 32. Passed as regular args so callers can plumb them from their
    // compile-time args without changing this template's signature per tile shape.
    uint32_t rscalar_tile_h,
    uint32_t rscalar_face_r_dim,
    uint32_t rscalar_num_face_rows,
    uint32_t rscalar_tile_bytes,
    uint32_t cores_per_expert,
    uint32_t shards_per_core,
    uint32_t i_shards_per_core,
    uint32_t num_expert_groups,
    const ActGatherConfig& gather,
    uint32_t sem_reduce_id,
    uint32_t cb_reduce_id,
    uint32_t down_local,
    const SharedExpert& shared,
    const SharedGateUpArgs& shared_gate_up_args,
    const SharedDownArgs& shared_down_args,
    uint32_t gate_up_k_shards,
    uint32_t gate_up_col_shards,
    uint32_t sem_ids_id,
    // The persistent op's iteration: every semaphore below counts up across iterations, so the
    // 6-expert path waits for (iter + 1) times its one-shot target.
    uint32_t iter = 0) {
    constexpr uint32_t kOutTilesPerCore = 2;
    const bool is_hub = gather.role != 0;
    // Everything but the shared expert's gate_up depends on the expert ids broadcast by {0,0}
    // (whose own copy is already set when it gets here).
    auto wait_for_ids = [&]() {
        DeviceZoneScopedN("FE_WAIT_IDS");
        Semaphore<>(sem_ids_id).wait(iter + 1u);
    };

    // ---- 6-expert path: 16 or 18 gate_up cores per expert, 16 down cores. ----
    if (num_expert_groups > 1) {
        const uint32_t local_idx = core_index % cores_per_expert;
        const uint32_t expert_group = core_index / cores_per_expert;
        const bool swiglu_core = local_idx < num_producers;
        const uint32_t swiglu_tiles = i_tiles / (num_producers * i_shards_per_core);
        const uint32_t gate_up_slice_tiles = k_tiles * (2u * swiglu_tiles);
        const bool down_core = down_local != kNoDownShard;
#if FE_GROUP_EXPERTS > 1
        // Several rows: H-slice s of every group's down core d is summed on group s's core d (the slice's folder),
        // from every group's per-expert slices (see the compute kernel), its own included.
        // With more H-slices than groups a folder takes slices expert_group, + groups, ...: every group's block for
        // each of them.
        const bool is_root = down_core && expert_group < shards_per_core;
        const uint32_t folds =
            is_root ? (shards_per_core - expert_group + num_expert_groups - 1u) / num_expert_groups : 0u;
        const uint32_t reduce_tiles = folds * num_expert_groups * (1u + FE_GROUP_EXPERTS) * kOutTilesPerCore;
        const uint32_t reduce_writers = folds * num_expert_groups;
#else
        const bool is_root = expert_group == 0 && down_core;
        const uint32_t out_tiles = shards_per_core * kOutTilesPerCore;
        const uint32_t reduce_tiles = (num_expert_groups - 1u) * out_tiles;
        const uint32_t reduce_writers = num_expert_groups - 1u;
#endif
        // The group's shared-expert tiles follow its routed activation in the cb_act block, which
        // every group sizes for the largest share so the pages stay in step chip-wide.
        // FE_GROUP_EXPERTS > 1 (several-row requests): the block holds up to that many routed experts, the group's
        // j-th (hit expert_group + 6j) at tile j * i_tiles, then the shared tiles.
        const uint32_t shared_tiles = shared_tiles_of_group(shared.i_tiles, expert_group, num_expert_groups);
        const uint32_t act_tiles = FE_GROUP_EXPERTS * i_tiles + shared.slots;
        auto hit_of = [&](uint32_t j) { return expert_group + j * num_expert_groups; };
        // This iteration's experts of the group (known once the ids are in).
        uint32_t my_experts = 1u;
        const bool shared_core = local_idx >= shared.first_local && local_idx < shared.first_local + shared_tiles;
        // FE_SHARED_SPLIT > 1 (the host sets it only where a group has one shared tile): cores [first_local,
        // first_local + FE_SHARED_SPLIT) each take a K-range of that tile; first_local's is part 0.
        const bool shared_split_core = FE_SHARED_SPLIT > 1u && shared_tiles == 1u && local_idx >= shared.first_local &&
                                       local_idx < shared.first_local + FE_SHARED_SPLIT;

        CircularBuffer cb_act(cb_act_id);
        if (is_hub) {
            cb_act.reserve_back(act_tiles);
        }
        if (is_root) {
            CircularBuffer cb_reduce(cb_reduce_id);
            cb_reduce.reserve_back(reduce_tiles);
        }

        auto fetch_shared_gate_up_tile = [&]() {
            DeviceZoneScopedN("FE_SHARED_GATE_UP");
            if (shared_split_core) {
                const uint32_t part_k = k_tiles / FE_SHARED_SPLIT;
                fetch_shared_gate_up(
                    noc, shared, shared_gate_up_args, expert_group, part_k, (local_idx - shared.first_local) * part_k);
            } else {
                fetch_shared_gate_up(
                    noc,
                    shared,
                    shared_gate_up_args,
                    expert_group + (local_idx - shared.first_local) * num_expert_groups,
                    k_tiles);
            }
        };

        // The shared expert runs for every token, so a core that streams only its gate_up does so
        // while the routing is still being computed. A core that is also a SwiGLU producer keeps it
        // after the routed slices: its compute consumes those first.
        if ((shared_core || shared_split_core) && !swiglu_core) {
            fetch_shared_gate_up_tile();
        }
        // The shared expert's down slices do not depend on the ids either (cb_shared_down holds them all), so
        // they come in behind one barrier rather than a round trip each among the routed down reads. While the
        // ids are still being routed the DRAM is all but idle, so they come in now; when the ids are already
        // here (the router ran a row ahead: several requesters), they wait for this core's own routed reads.
        bool shared_down_pending = down_core && shared_tiles > 0;
        auto fetch_shared_down_all = [&]() {
            if (shared_down_pending) {
                DeviceZoneScopedN("FE_SHARED_DOWN");
                fetch_shared_down_batch(
                    noc,
                    shared,
                    shared_down_args,
                    expert_group,
                    shared_tiles,
                    num_expert_groups,
                    down_local * shards_per_core,
                    shards_per_core);
                shared_down_pending = false;
            }
        };
        invalidate_l1_cache();
        if (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ids_id)) < iter + 1u) {
            fetch_shared_down_all();
        }
        wait_for_ids();
        // The group's per-token routing-weight tiles, one per expert: the producers fold them into the activation.
        auto build_rscalars = [&]() {
            DeviceZoneScopedN("FE_RSCALARS");
            for (uint32_t j = 0; j < my_experts; ++j) {
                build_routing_scalars(
                    cb_bcast_id,
                    cb_rscalar_id,
                    hit_of(j),
                    1u,
                    weight_base,
                    batch,
                    rscalar_tile_h,
                    rscalar_face_r_dim,
                    rscalar_num_face_rows,
                    rscalar_tile_bytes);
            }
        };
#if FE_GROUP_EXPERTS > 1
        // The merge wrote the count before the ids' semaphore (one barrier covers both).
        my_experts = fe_group_hits(fe_wait_hits(iter), expert_group, num_expert_groups);
        // The weight tiles are the writer's (write_gate_up.cpp): the route merge sends the weights after the ids.
        (void)build_rscalars;
#endif

        {
            DeviceZoneScopedN("FE_PHASE1_GATE_UP");
            // FE_ROUTED_SPLIT > 1 (one I-tile per producer, the host checks): the producer reads the first of the
            // slice's K-halves, its partner in the odd column the second.
            constexpr uint32_t kSplit = FE_ROUTED_SPLIT;
            const uint32_t half = FE_PARTNER_BASE;
            const bool routed_partner = kSplit > 1u && local_idx >= half && local_idx < half + num_producers;
            // Odd groups read their K-pieces in reverse: piece k of I-tile c sits on bank (6k + c) % 8, so in order
            // every group's first pieces load banks 0, 1, 4, 5 twice as hard as the rest; staggered, all 8 evenly.
            // Several rows: the readers tell the compute the order (persistent.h kFeHdrPieceFlags), which chains an
            // expert's pieces in K order once all are in, so its activation does not depend on its group.
            const bool group_reverse = kSplit > 1u && (expert_group & 1u) != 0u;
#if FE_GROUP_EXPERTS > 1
            // The read order no longer reaches the bits (the compute chains the pieces in K order once all are in),
            // so it is free for the banks: piece k of I-tile c is storage shard k * col_shards + c, and a producer
            // and its partner read the same banks for their two halves, as does every group. Rotating the order by
            // the group and the half (and the expert) puts each step's reads on all the banks rather than a few.
            // The compute learns the rotation from kFeHdrPieceFlags: 4 bits an expert.
            const uint32_t my_pieces = gate_up_slice_tiles / kSplit / gate_up_reserve_tiles;
            auto reverse_of = [&](uint32_t) { return false; };
            auto rotate_of = [&](uint32_t j) -> uint32_t {
                return my_pieces > 1u ? (expert_group + (routed_partner ? 1u : 0u) + j) % my_pieces : 0u;
            };
            (void)group_reverse;
            if (swiglu_core || routed_partner) {
                uint32_t flags = 0;
                for (uint32_t j = 0; j < my_experts; ++j) {
                    flags |= rotate_of(j) << (4u * j);
                }
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(FE_HDR_ADDR)[kFeHdrPieceFlags] = flags;
            }
#else
            auto reverse_of = [&](uint32_t) { return group_reverse; };
            auto rotate_of = [&](uint32_t) -> uint32_t { return 0u; };
#endif
            for (uint32_t j = 0; j < my_experts; ++j) {
                const bool reverse_pieces = reverse_of(j);
                for (uint32_t s = 0; swiglu_core && s < i_shards_per_core; ++s) {
                    fetch_weight_one(
                        noc,
                        cb_bcast_id,
                        cb_weights_id,
                        kFeSlice ? j * num_producers + local_idx : hit_of(j),
                        gate_up_slice_tiles / kSplit,
                        gate_up_reserve_tiles,
                        gate_up_tile_bytes,
                        kFeSlice ? expert_group : local_idx * i_shards_per_core + s,
                        gate_up_args,
                        ct_gu_addr_base,
                        gate_up_k_shards / kSplit,
                        gate_up_col_shards,
                        0,
                        reverse_pieces,
                        rotate_of(j),
                        kFeSlice);
                }
                if (routed_partner) {
                    fetch_weight_one(
                        noc,
                        cb_bcast_id,
                        cb_weights_id,
                        kFeSlice ? j * num_producers + (local_idx - half) : hit_of(j),
                        gate_up_slice_tiles / kSplit,
                        gate_up_reserve_tiles,
                        gate_up_tile_bytes,
                        kFeSlice ? expert_group : local_idx - half,
                        gate_up_args,
                        ct_gu_addr_base,
                        gate_up_k_shards / kSplit,
                        gate_up_col_shards,
                        gate_up_k_shards / kSplit,
                        reverse_pieces,
                        rotate_of(j),
                        kFeSlice);
                }
            }
            if (shared_core && swiglu_core) {
                fetch_shared_gate_up_tile();
            }
        }

        if (down_core && FE_GROUP_EXPERTS == 1) {
            build_rscalars();
        }

        // The down slices in the compute's order: entry e is H-slice e / my_experts of the group's expert
        // e % my_experts (each slice chains every expert in DEST).
        const uint32_t down_entries = shards_per_core * my_experts;
        auto fetch_down_entry = [&](uint32_t e) {
            fetch_weight_one(
                noc,
                cb_bcast_id,
                cb_down_w_id,
                hit_of(e % my_experts),
                down_slice_tiles,
                down_reserve_tiles,
                down_tile_bytes,
                down_local * shards_per_core + e / my_experts,
                down_args,
                ct_down_addr_base);
        };
        // FE_SLICE: entry e's row tile p is real hit (e % my_experts) * num_producers + p's row tile expert_group of
        // the same H-slice shard, so an entry is i_tiles reads of a tile row each.
        auto fetch_down_slice_entry = [&](uint32_t e, uint32_t dst, uint32_t trid) {
#if defined(FE_PERSISTENT)
            CircularBuffer cb_ids(cb_bcast_id);
            CoreLocalMem<volatile uint32_t> ids(cb_ids.get_write_ptr());
            const uint32_t row_tiles = down_slice_tiles / i_tiles;
            const uint32_t row_bytes = row_tiles * down_tile_bytes;
            for (uint32_t p = 0; p < i_tiles; ++p) {
                const auto w = TensorAccessor(down_args, ids[ct_down_addr_base + (e % my_experts) * num_producers + p]);
                ShardView w_shard(w);
#ifndef FE_DEBUG_NO_WEIGHT_READS
                // trid 0 (the hub's early reads, landed by a plain barrier): untagged -- id 0's outstanding count
                // also carries the hub's gather traffic, so the TXN_ID path's wait for free ids need never end.
                if (trid == 0u) {
                    noc.async_read(
                        w_shard,
                        CoreLocalMem<uint32_t>(dst + p * row_bytes),
                        row_bytes,
                        {.shard_id = down_local * shards_per_core + e / my_experts,
                         .offset_bytes = expert_group * row_bytes},
                        {.offset_bytes = 0});
                } else {
                    noc.async_read<NocOptions::TXN_ID>(
                        w_shard,
                        CoreLocalMem<uint32_t>(dst + p * row_bytes),
                        row_bytes,
                        {.shard_id = down_local * shards_per_core + e / my_experts,
                         .offset_bytes = expert_group * row_bytes},
                        {.offset_bytes = 0},
                        {.trid = trid});
                }
#endif
            }
#else
            (void)e, (void)dst, (void)trid;
#endif
        };
        // Several experts: the entries a slice at a time (my_experts reads), two slices in flight on alternating
        // transaction ids, so a core's 5 * my_experts small reads are not as many serialized round trips.
        auto fetch_down_batched = [&](uint32_t first, uint32_t end) {
            CircularBuffer cb_dw(cb_down_w_id);
            CircularBuffer cb_ids(cb_bcast_id);
            CoreLocalMem<volatile uint32_t> ids(cb_ids.get_write_ptr());
            const auto& cb_iface = get_local_cb_interface(cb_down_w_id);
            const uint32_t entry_bytes = down_reserve_tiles * down_tile_bytes;
            constexpr uint32_t kTrid[2] = {1u, 2u};
            auto issue = [&](uint32_t e0, uint32_t ne, uint32_t dst, uint32_t trid) {
                for (uint32_t e = e0; e < e0 + ne; ++e) {
                    if constexpr (kFeSlice) {
                        fetch_down_slice_entry(e, dst, trid);
                        dst += entry_bytes;
                        if (dst >= cb_iface.fifo_limit) {
                            dst -= cb_iface.fifo_size;
                        }
                        continue;
                    }
#if defined(FE_PERSISTENT)
                    const uint32_t w_addr = ids[ct_down_addr_base + hit_of(e % my_experts)];
                    constexpr bool pad = false;
#else
                    const uint32_t slot = ids[hit_of(e % my_experts)];
                    const bool pad = FE_SLOT_IS_PAD(slot);
                    const uint32_t w_addr = FE_WEIGHT_ADDR(ct_down_addr_base + FE_SLOT_EXPERT(slot));
#endif
                    const auto w = TensorAccessor(down_args, w_addr);
                    ShardView w_shard(w);
                    if (!pad)
                        noc.async_read<NocOptions::TXN_ID>(
                            w_shard,
                            CoreLocalMem<uint32_t>(dst),
                            down_slice_tiles * down_tile_bytes,
                            {.shard_id = down_local * shards_per_core + e / my_experts, .offset_bytes = 0},
                            {.offset_bytes = 0},
                            {.trid = trid});
                    dst += entry_bytes;
                    if (dst >= cb_iface.fifo_limit) {
                        dst -= cb_iface.fifo_size;
                    }
                }
            };
            // As many entries a chunk as two chunks fit in the CB (a whole prefetch, typically): a core's down
            // shards sit on consecutive banks, and every core steps through them in the same order, so a chunk of
            // one slice (my_experts reads, one bank) at a time leaves most banks idle.
            const uint32_t fit = cb_iface.fifo_size / (2u * entry_bytes);
            const uint32_t chunk = fit > my_experts ? fit : my_experts;
            auto count = [&](uint32_t e0) { return end - e0 < chunk ? end - e0 : chunk; };
            if (first >= end) {
                return;
            }
            cb_dw.reserve_back(count(first) * down_reserve_tiles);
            issue(first, count(first), cb_dw.get_write_ptr(), kTrid[0]);
            for (uint32_t e0 = first, k = 0; e0 < end; e0 += chunk, ++k) {
                const uint32_t n0 = count(e0);
                if (e0 + n0 < end) {
                    const uint32_t n1 = count(e0 + n0);
                    cb_dw.reserve_back((n0 + n1) * down_reserve_tiles);
                    uint32_t next = cb_dw.get_write_ptr() + n0 * entry_bytes;
                    if (next >= cb_iface.fifo_limit) {
                        next -= cb_iface.fifo_size;
                    }
                    issue(e0 + n0, n1, next, kTrid[(k + 1u) % 2u]);
                }
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = kTrid[k % 2u]});
                cb_dw.push_back(n0 * down_reserve_tiles);
            }
            noc_async_read_set_trid(0, noc.get_noc_id());
        };
        // A gate_up-only core has no down shards: start past them.
        uint32_t j_down = down_core ? 0u : down_entries;
        if (!is_hub && down_core && my_experts > 1u) {
            DeviceZoneScopedN("FE_DOWN_PREFETCH");
            const uint32_t prefetch = down_prefetch < down_entries ? down_prefetch : down_entries;
            fetch_down_batched(0u, prefetch);
            j_down = prefetch;
        } else if (!is_hub && down_core) {
            DeviceZoneScopedN("FE_DOWN_PREFETCH");
            const uint32_t prefetch = down_prefetch < down_entries ? down_prefetch : down_entries;
            for (; j_down < prefetch; ++j_down) {
                fetch_down_entry(j_down);
            }
        }

        fetch_shared_down_all();

        // A hub's reader runs the gather and broadcast, so it cannot prefetch like the others; its down slices are
        // instead issued now (when cb_weights has the room) and landed after the broadcast, in flight across it.
        uint32_t hub_down_issued = 0;
        if (is_hub && down_core && my_experts > 1u) {
            // Several experts: the first n entries, each its own expert's shard, into consecutive reserves.
            const uint32_t n = down_prefetch < down_entries ? down_prefetch : down_entries;
            CircularBuffer cb_dw(cb_down_w_id);
            if (cb_dw.pages_reservable_at_back(n * down_reserve_tiles)) {
                CircularBuffer cb_ids(cb_bcast_id);
                CoreLocalMem<volatile uint32_t> ids(cb_ids.get_write_ptr());
                const auto& cb_iface = get_local_cb_interface(cb_down_w_id);
                cb_dw.reserve_back(n * down_reserve_tiles);
                uint32_t dst = cb_dw.get_write_ptr();
                for (uint32_t e = 0; e < n; ++e) {
                    if constexpr (kFeSlice) {
                        fetch_down_slice_entry(e, dst, 0u);
                        dst += down_reserve_tiles * down_tile_bytes;
                        if (dst >= cb_iface.fifo_limit) {
                            dst -= cb_iface.fifo_size;
                        }
                        continue;
                    }
#if defined(FE_PERSISTENT)
                    const uint32_t w_addr = ids[ct_down_addr_base + hit_of(e % my_experts)];
                    constexpr bool pad = false;
#else
                    const uint32_t slot = ids[hit_of(e % my_experts)];
                    const bool pad = FE_SLOT_IS_PAD(slot);
                    const uint32_t w_addr = FE_WEIGHT_ADDR(ct_down_addr_base + FE_SLOT_EXPERT(slot));
#endif
                    const auto w = TensorAccessor(down_args, w_addr);
                    ShardView w_shard(w);
                    if (!pad) {
                        noc.async_read(
                            w_shard,
                            CoreLocalMem<uint32_t>(dst),
                            down_slice_tiles * down_tile_bytes,
                            {.shard_id = down_local * shards_per_core + e / my_experts, .offset_bytes = 0},
                            {.offset_bytes = 0});
                    }
                    dst += down_reserve_tiles * down_tile_bytes;
                    if (dst >= cb_iface.fifo_limit) {
                        dst -= cb_iface.fifo_size;
                    }
                }
                hub_down_issued = n;
            }
        } else if (is_hub && down_core) {
            const uint32_t n = down_prefetch < shards_per_core ? down_prefetch : shards_per_core;
            if (issue_weight_reads_if_room(
                    noc,
                    cb_bcast_id,
                    cb_down_w_id,
                    expert_group,
                    down_slice_tiles,
                    down_reserve_tiles,
                    down_tile_bytes,
                    down_local * shards_per_core,
                    n,
                    down_args,
                    ct_down_addr_base)) {
                hub_down_issued = n;
            }
        }

        {
            DeviceZoneScopedN("FE_SYNC");
            if (is_hub) {
                // Single expert per group, so each hub multicasts its own column range of that one
                // expert; `num_producers` chunks plus one per shared tile is the whole gather target
                // (a single block never reuses a slot, so no core owes a slot-free ack). The shared
                // tiles sit right after the routed ones and belong to the last hub, whose range
                // therefore stays contiguous.
                const bool is_hub0 = gather.role == 1;
                // Several experts: one hub (the host's), multicasting the whole block.
                const uint32_t act_cols = FE_GROUP_EXPERTS > 1 ? act_tiles : i_tiles + shared_tiles;
                const uint32_t region_first = is_hub0 ? 0u : gather.split_col;
                const uint32_t region_cols =
                    is_hub0 ? (gather.num_hubs > 1 ? gather.split_col : act_cols) : (act_cols - gather.split_col);
                fe_gather_total += num_producers * my_experts + shared_tiles;
                const uint32_t act_l1 = cb_act.get_write_ptr();
                hub_gather_broadcast_block(
                    noc,
                    cb_act_id,
                    act_l1,
                    act_tiles,
                    /*next_block_act_tiles=*/0u,
                    act_tile_bytes,
                    /*block_experts=*/1u,
                    act_tiles,
                    region_first,
                    region_cols,
                    /*gather_target=*/fe_gather_total,
                    sem_gather_id,
                    sem_bcast_id,
                    /*blocks_done=*/gather.num_hubs * (iter + 1u),
                    num_dests,
                    gather,
                    /*send_slot_free_ack=*/false,
                    mcast_start_x,
                    mcast_start_y,
                    mcast_end_x,
                    mcast_end_y);
            } else {
                receiver_recv_act_block(
                    noc,
                    cb_act_id,
                    act_tiles,
                    sem_bcast_id,
                    sem_gather_id,
                    /*blocks_done=*/gather.num_hubs * (iter + 1u),
                    /*send_slot_free_ack=*/false,
                    gather);
            }
        }

        if (hub_down_issued > 0u) {
            noc.async_read_barrier();
            CircularBuffer(cb_down_w_id).push_back(hub_down_issued * down_reserve_tiles);
            j_down += hub_down_issued;
        }

        {
            DeviceZoneScopedN("FE_PHASE2_DOWN");
            if (my_experts > 1u) {
                fetch_down_batched(j_down, down_entries);
                j_down = down_entries;
            }
            for (; j_down < down_entries; ++j_down) {
                fetch_down_entry(j_down);
            }
        }

        if (is_root) {
            Semaphore<>(sem_reduce_id).wait(reduce_writers * (iter + 1u));
            CircularBuffer cb_reduce(cb_reduce_id);
            cb_reduce.push_back(reduce_tiles);
        }
        return;
    }

    // Both the gate_up and the down DRAM shards for this core are shard `core_index`; the
    // first `num_producers` cores also own a slice of the SwiGLU I dim.
    (void)i_shards_per_core;
    (void)down_local;
    wait_for_ids();
    const bool swiglu_core = core_index < num_producers;
    const uint32_t shard_id = core_index;
    const uint32_t swiglu_tiles = i_tiles / num_producers;
    const uint32_t gate_up_slice_tiles = k_tiles * (2u * swiglu_tiles);

    const uint32_t num_blocks = (num_active + experts_block - 1u) / experts_block;

    auto fetch_down = [&](uint32_t e) {
        if (shards_per_core == 1u) {
            fetch_weight_one(
                noc,
                cb_bcast_id,
                cb_down_w_id,
                e,
                down_slice_tiles,
                down_reserve_tiles,
                down_tile_bytes,
                shard_id,
                down_args,
                ct_down_addr_base);
        } else {
            // A narrow grid's core owns shards_per_core ADJACENT down shards (output tiles [core*2S, core*2S + 2S)):
            // read shards core*S .. core*S + S - 1 back to back into the slot, through the K-shard addressing
            // (shard (k_shard_first + s) * col_shards + shard_id with col_shards 1, shard_id 0). Each is the usual
            // [I, 64] row-major shard, so the slot holds them one after the other (the compute indexes them so).
            fetch_weight_one(
                noc,
                cb_bcast_id,
                cb_down_w_id,
                e,
                down_slice_tiles,
                down_reserve_tiles,
                down_tile_bytes,
                /*shard_id=*/0u,
                down_args,
                ct_down_addr_base,
                /*k_shards=*/shards_per_core,
                /*col_shards=*/1u,
                /*k_shard_first=*/core_index * shards_per_core);
        }
    };

    // The hubs gather into the slot they have reserved for the current block. Block 0's slot is
    // claimed here; every later block's is claimed by the previous block's broadcast step, which is
    // what lets the other cores scatter into it (see hub_gather_broadcast_block).
    CircularBuffer cb_act(cb_act_id);
    if (is_hub) {
        const uint32_t first_block = num_active < experts_block ? num_active : experts_block;
        cb_act.reserve_back(first_block * i_tiles);
    }

    uint32_t gather_target = 0;
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const uint32_t first_expert = blk * experts_block;
        const uint32_t remaining = num_active - first_expert;
        const uint32_t block_experts = remaining < experts_block ? remaining : experts_block;
        const uint32_t block_act_tiles = block_experts * i_tiles;
        const uint32_t next_block_experts =
            blk + 1u < num_blocks
                ? (remaining - block_experts < experts_block ? remaining - block_experts : experts_block)
                : 0u;

        // ---- Phase 1: gate_up weights for the block's experts (SwiGLU cores only). ----
        // cb_weights is double-buffered, so the reader can hold one expert's slice ready while
        // compute consumes the previous expert's -- overlapping data movement with computation.
        {
            DeviceZoneScopedN("FE_PHASE1_GATE_UP");
#if FE_KSPLIT > 1
            // K-split: core p + s * num_producers multiplies K-part s of producer p's slice (part 0: the producer).
            if (core_index < FE_KSPLIT * num_producers) {
                // Two experts' parts in flight: expert j + 1's is issued (one reserve past the unpushed j's, wrapped)
                // before j's is waited on by its transaction id.
                constexpr uint32_t kPartTrid[2] = {1u, 2u};
                CircularBuffer cb_w(cb_weights_id);
                const auto& w_if = get_local_cb_interface(cb_weights_id);
                const uint32_t reserve_bytes = gate_up_reserve_tiles * gate_up_tile_bytes;
                auto issue = [&](uint32_t j, uint32_t dst) {
                    issue_weight_part(
                        noc,
                        cb_bcast_id,
                        dst,
                        kPartTrid[j % 2u],
                        first_expert + j,
                        gate_up_slice_tiles,
                        gate_up_tile_bytes,
                        core_index % num_producers,
                        gate_up_args,
                        ct_gu_addr_base,
                        gate_up_k_shards,
                        gate_up_col_shards,
                        core_index / num_producers,
                        FE_KSPLIT);
                };
                cb_w.reserve_back(gate_up_reserve_tiles);
                issue(0, cb_w.get_write_ptr());
                for (uint32_t j = 0; j < block_experts; ++j) {
                    if (j + 1u < block_experts) {
                        cb_w.reserve_back(2u * gate_up_reserve_tiles);
                        uint32_t next = cb_w.get_write_ptr() + reserve_bytes;
                        if (next >= w_if.fifo_limit) {
                            next -= w_if.fifo_size;
                        }
                        issue(j + 1u, next);
                    }
                    noc.async_read_barrier<NocOptions::TXN_ID>({.trid = kPartTrid[j % 2u]});
                    cb_w.push_back(gate_up_reserve_tiles);
                }
                noc_async_read_set_trid(0, noc.get_noc_id());
            }
            if (false) {
#else
            if (swiglu_core) {
#endif
                for (uint32_t j = 0; j < block_experts; ++j) {
                    fetch_weight_one(
                        noc,
                        cb_bcast_id,
                        cb_weights_id,
                        first_expert + j,
                        gate_up_slice_tiles,
                        gate_up_reserve_tiles,
                        gate_up_tile_bytes,
                        shard_id,
                        gate_up_args,
                        ct_gu_addr_base,
                        gate_up_k_shards,
                        gate_up_col_shards);
                }
            }
        }

        // Build this core's routing-weight scalar tiles for the block's experts, for the down-output
        // weighted accumulation. Deliberately placed after phase 1: it is a few thousand serial L1
        // stores that nothing needs until the down phase, so running it here buries it in the
        // gather/broadcast wait below instead of delaying the first DRAM read.
        {
            DeviceZoneScopedN("FE_RSCALARS");
            build_routing_scalars(
                cb_bcast_id,
                cb_rscalar_id,
                first_expert,
                block_experts,
                weight_base,
                batch,
                rscalar_tile_h,
                rscalar_face_r_dim,
                rscalar_num_face_rows,
                rscalar_tile_bytes);
        }

        // ---- Down-weight prefetch across the sync (receivers only). ----
        // The down weights depend on nothing but the expert ids, while the gather/broadcast below is
        // a chip-wide barrier during which DRAM would otherwise sit idle. Receivers therefore start
        // streaming down slices before waiting on the broadcast. `down_prefetch` is capped below the
        // CB's slot count by the host so that reserve_back cannot block forever here -- the reader
        // must reach receiver_recv_act_block to publish cb_act to its compute kernel. It is also
        // capped at the block, whose experts are the only ones compute will consume next.
        // The hub is excluded from the prefetch: its broadcast gates every other core, so it syncs
        // first.
        uint32_t j_down = 0;
        if (!is_hub) {
            DeviceZoneScopedN("FE_DOWN_PREFETCH");
            const uint32_t prefetch = down_prefetch < block_experts ? down_prefetch : block_experts;
            for (; j_down < prefetch; ++j_down) {
                fetch_down(first_expert + j_down);
            }
        }

        // ---- Synchronization: gather the block's activations + broadcast the block. ----
        {
            DeviceZoneScopedN("FE_BLOCK_SYNC");
            if (is_hub) {
                // Cumulative target: the semaphore counts up across blocks so it never needs a reset.
                // Per block this hub receives one scatter bump per producer per expert, plus one ack
                // from each core that owns no chunk -- except its own, which it does not send itself
                // (see hub_gather_broadcast_block): hence the -1 when this hub owns no I slice.
                gather_target +=
                    num_producers * block_experts + (num_dests + 1u - num_producers) - (swiglu_core ? 0u : 1u);
                const bool is_hub0 = gather.role == 1;
                // Hub0 owns I-tiles [0, split_col) of every expert of the block, hub1 the rest.
                const uint32_t region_first = is_hub0 ? 0u : gather.split_col;
                const uint32_t region_cols = is_hub0 ? gather.split_col : (i_tiles - gather.split_col);
                const uint32_t act_l1 = cb_act.get_write_ptr();
                hub_gather_broadcast_block(
                    noc,
                    cb_act_id,
                    act_l1,
                    block_act_tiles,
                    next_block_experts * i_tiles,
                    act_tile_bytes,
                    block_experts,
                    i_tiles,
                    region_first,
                    region_cols,
                    gather_target,
                    sem_gather_id,
                    sem_bcast_id,
                    /*blocks_done=*/(blk + 1u) * gather.num_hubs,
                    num_dests,
                    gather,
                    /*send_slot_free_ack=*/!swiglu_core,
                    mcast_start_x,
                    mcast_start_y,
                    mcast_end_x,
                    mcast_end_y);
            } else {
                receiver_recv_act_block(
                    noc,
                    cb_act_id,
                    block_act_tiles,
                    sem_bcast_id,
                    sem_gather_id,
                    /*blocks_done=*/(blk + 1u) * gather.num_hubs,
                    /*send_slot_free_ack=*/!swiglu_core,
                    gather);
            }
        }

        // ---- Phase 2: the block's down weights not already prefetched. ----
        // cb_down_w reuses the (now-dead) cb_weights CB, which is large enough for several down
        // slices, so the same reader/compute overlap applies.
        {
            DeviceZoneScopedN("FE_PHASE2_DOWN");
            for (; j_down < block_experts; ++j_down) {
                fetch_down(first_expert + j_down);
            }
        }
    }
}
