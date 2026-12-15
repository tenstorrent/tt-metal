// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The x all-gather (fabric_port_stager / fabric_port_sender): its compile-time args, the row chunks' real row tiles (a
// padded forward), the walk over a chunk's shard and link, where each packet lands (the destination tables) and the
// chips a port tells "started".
#pragma once

#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/row_block.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
// (the counts word's fields and the 64 B alignment, shared with the host - head_sizing.cpp)
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_shared_words.hpp"
#include "api/alignment.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/padded_rows.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels/head_named_args.hpp"

// ---- the named compile-time args: the same list for both kernels (head_gather_program.cpp ChipProgram::gather,
// `port_named_args`; head_named_args.hpp) ----
namespace x_gather_names = moe_head_named_args;
constexpr uint32_t k_step_tiles = get_named_compile_time_arg_val(x_gather_names::kKStepTiles);  // a K step's tiles
// a matmul core's row tiles of a chunk
constexpr uint32_t row_tiles_per_core = get_named_compile_time_arg_val(x_gather_names::kRowTilesPerCore);
// the K steps of one chip's x shard
constexpr uint32_t k_steps_per_shard = get_named_compile_time_arg_val(x_gather_names::kKStepsPerShard);
// The destination tables use engine segments. The fabric can deliver a
// segment in smaller groups so the first X pair need not wait for the last.
constexpr uint32_t x_gather_steps = get_named_compile_time_arg_val(x_gather_names::kXGatherSteps);
constexpr uint32_t x_segments_per_shard = get_named_compile_time_arg_val(x_gather_names::kXSegmentsPerShard);
constexpr uint32_t x_segment_steps = k_steps_per_shard / x_segments_per_shard;
static_assert(x_segment_steps % x_gather_steps == 0);
static_assert(x_segments_per_shard * x_segment_steps == k_steps_per_shard, "a shard's segments: whole K steps");
// a fabric packet's bf16 tiles
constexpr uint32_t tiles_per_packet = get_named_compile_time_arg_val(x_gather_names::kTilesPerPacket);
// a row chunk's row tiles
constexpr uint32_t chunk_row_tiles = get_named_compile_time_arg_val(x_gather_names::kChunkRowTiles);
// the call's row chunks
constexpr uint32_t row_chunks = get_named_compile_time_arg_val(x_gather_names::kRowChunks);
// the fabric links a direction gathers on
constexpr uint32_t gather_links = get_named_compile_time_arg_val(x_gather_names::kGatherLinks);
// The gather, latent and reduce-scatter transfers share a staging buffer.
constexpr uint32_t staging_cb = get_named_compile_time_arg_val(x_gather_names::kXGatherCb);
constexpr uint32_t packets_per_group = get_named_compile_time_arg_val(x_gather_names::kPacketsPerGroup);

// Latent exchange and reduce-scatter share the port's staging ring. Publish
// half a group at a time so the sender can start while we read the rest.
// Keep the sender's group boundary even after a partial flush or a unit change.
struct PacketStager {
    uint32_t& pushed;
    uint32_t pending = 0;
    uint32_t capacity = 0;
    uint32_t address = 0;

    FORCE_INLINE void flush() {
        if (pending) {
            noc_async_read_barrier();
            cb_push_back(staging_cb, pending * tiles_per_packet);
            pushed += pending;
            pending = 0;
        }
    }

    FORCE_INLINE void wait_for_handoff(volatile tt_l1_ptr uint32_t* mailbox, uint32_t target) {
        invalidate_l1_cache();
        if (*mailbox < target) {
            flush();
        }
        noc_semaphore_wait_min(mailbox, target);
    }

    // Read contiguous tiles from one producer. A short final packet still
    // occupies a full slot. Padded rows consume slots without a NoC read.
    FORCE_INLINE void stage(uint64_t source, uint32_t tiles, bool live = true) {
        constexpr uint32_t batch = (packets_per_group + 1) / 2;
        constexpr uint32_t bytes = moe_block_tiles::kBf16TileBytes;
        while (tiles) {
            if (!pending) {
                capacity = std::min(batch, packets_per_group - pushed % packets_per_group);
                cb_reserve_back(staging_cb, capacity * tiles_per_packet);
                address = get_write_ptr(staging_cb);
            }
            const uint32_t count = std::min(tiles, (capacity - pending) * tiles_per_packet);
            if (live) {
                noc_async_read(source, address + pending * tiles_per_packet * bytes, count * bytes);
            }
            source += count * bytes;
            tiles -= count;
            pending += (count + tiles_per_packet - 1) / tiles_per_packet;
            if (pending == capacity) {
                flush();
            }
        }
    }
};

// The latent and reduce-scatter sends share the staging buffer. Service logits,
// routing and credits once per packet group. A producer can publish a partial
// group before waiting on a handoff, so keep polling while any packet is missing.
template <typename Poll>
FORCE_INLINE uint32_t wait_for_staged_packet(uint32_t packet, Poll& poll) {
    if (packet == 0) {
        poll();
    }
    const uint32_t pages = tiles_per_packet * (packet + 1);
    while (!cb_pages_available_at_front(staging_cb, pages)) {
        poll();
    }
    cb_wait_front(staging_cb, pages);
    return get_read_ptr(staging_cb) + packet * tiles_per_packet * moe_block_tiles::kBf16TileBytes;
}

// the matmul cores' columns / rows
constexpr uint32_t engine_columns = get_named_compile_time_arg_val(x_gather_names::kEngineColumns);
constexpr uint32_t engine_rows = get_named_compile_time_arg_val(x_gather_names::kEngineRows);
// the x family 0's / 1's owner columns
constexpr uint32_t num_family_0_columns = get_named_compile_time_arg_val(x_gather_names::kFamily0Columns);
constexpr uint32_t num_family_1_columns = get_named_compile_time_arg_val(x_gather_names::kFamily1Columns);
// the chips of the TP ring / line
constexpr uint32_t tp_size = get_named_compile_time_arg_val(x_gather_names::kTpSize);
// the bytes between a matmul core's hand-off words (reduce_scatter.hpp, latent_all_to_all.hpp), a chunk's latent rows'
// bytes (0: no latent chunks), the reduce-scatter's passes a core's pieces (pass-major: ReduceScatterPlan::pass_major;
// else 1)
constexpr uint32_t x_gather_handoff_bytes = get_named_compile_time_arg_val(x_gather_names::kXGatherHandoffBytes);
constexpr uint32_t latent_chunk_bytes = get_named_compile_time_arg_val(x_gather_names::kLatentChunkBytes);
constexpr uint32_t reduce_scatter_passes = get_named_compile_time_arg_val(x_gather_names::kReduceScatterPasses);
// a padded forward (padded_rows.hpp): the row chunks up to the last with a real row only
constexpr bool skip_padding_chunks = get_named_compile_time_arg_val(x_gather_names::kSkipPaddingChunks) != 0;

// a core's tiles of block `block` from its counts word: a byte a block, or past TP 4 two (block, count) pairs
// (ReduceScatterPlan::counts_word)
FORCE_INLINE uint32_t tiles_of_block(uint32_t counts_word, uint32_t block) {
    namespace words = moe_head_reduce_scatter_words;
    if constexpr (tp_size > words::kCountsBlocks) {
        return (words::kPairBlock0.get(counts_word) == block ? words::kPairCount0.get(counts_word) : 0) +
               (words::kPairBlock1.get(counts_word) == block ? words::kPairCount1.get(counts_word) : 0);
    } else {
        return words::counts_block(block).get(counts_word);
    }
}

// ---- the row chunks' real row tiles ----
// the call's live row chunks (skip_padding_chunks, a padded forward: up to the last with a real row - the kernel sets
// it at the start of each row block; else every chunk)
inline uint32_t x_gather_num_live_chunks = row_chunks;

// The port's order of the x gather and the reduce-scatter (with the latent all-to-all) over the chunks: chunk m's
// reduce-scatter goes out after chunk m + 1's gather, so the links carry the next chunk's x while the engine still
// computes chunk m (all of them gathers first: GLM-5.3 10k on the 4x4 carve +40 us). The reduce-scatter chunks sent
// once chunk `chunk`'s gather is out (the stager and the sender share it: the staging buffer's order).
FORCE_INLINE uint32_t reduce_scatter_chunks_after_gather(uint32_t chunk) {
    return chunk + 1 >= x_gather_num_live_chunks ? x_gather_num_live_chunks : chunk;
}
// The common args a padded forward's live chunks come from (head_chip_program.hpp ChipProgram::live_args:
// padded_rows.hpp's [0 .. 9], then [10] the "valid" scratch word), read once in kernel_main
// (read_x_gather_live_chunk_args; only with skip_padding_chunks)
struct XGatherLiveChunkArgs {
    PaddedForwardArgs forward;       // [0 .. 4] where the metadata comes from, my SP row
    uint32_t first_row;              // [5] the call's first row in my SP row (row block 0's)
    uint32_t owner_chunk_row_tiles;  // [8] global_row_tile's own chunk row tiles (0: chunk-major)
    uint32_t owner_row_tiles;        // [9] its own row tiles
    uint32_t scratch_address;        // [10] rounded up to 64 B: the metadata is read into it
};
FORCE_INLINE XGatherLiveChunkArgs read_x_gather_live_chunk_args() {
    XGatherLiveChunkArgs args{};
    if constexpr (skip_padding_chunks) {
        args.forward = read_padded_forward_args(moe_block_args::common_pointer(0));
        args.first_row = moe_block_args::common(5);
        args.owner_chunk_row_tiles = moe_block_args::common(8);
        args.owner_row_tiles = moe_block_args::common(9);
        args.scratch_address = align(moe_block_args::common(10), moe_head_alignment::kAlignBytes);
    }
    return args;
}
static_assert(
    !skip_padding_chunks || (chunk_row_tiles <= 64 && row_chunks <= 16),
    "a chunk's real row tiles: one 64-bit mask a chunk");
// (a register on the 32-bit RISCs when it fits; a padded forward only - else every row tile is real)
using x_gather_mask_t = std::conditional_t<(skip_padding_chunks && chunk_row_tiles > 32), uint64_t, uint32_t>;
// (a chunk's real chunk-local row tiles, a bit each; a padded forward only)
inline x_gather_mask_t x_gather_real_row_tiles[skip_padding_chunks ? row_chunks : 1];
// (each row block) this block's live chunks and their real row tiles
FORCE_INLINE void x_gather_find_live_chunks(const XGatherLiveChunkArgs& args) {
    if constexpr (skip_padding_chunks) {
        const PaddedRows padded_rows = fetch_padded_rows(args.forward, args.scratch_address);
        const uint32_t first_row =
            args.first_row + row_block::index() * row_block::kPaddedRowStride;  // (row block b's rows)
        x_gather_num_live_chunks = 1;
        for (uint32_t chunk = 0; chunk < row_chunks; ++chunk) {
            x_gather_mask_t real = 0;
            for (uint32_t chunk_row_tile = 0; chunk_row_tile < chunk_row_tiles; ++chunk_row_tile) {
                if (padded_tile_real(
                        padded_rows,
                        first_row,
                        padded_global_row_tile(
                            chunk,
                            chunk_row_tile,
                            chunk_row_tiles,
                            args.owner_chunk_row_tiles,
                            args.owner_row_tiles))) {
                    real |= x_gather_mask_t(1) << chunk_row_tile;
                }
            }
            x_gather_real_row_tiles[chunk] = real;
            if (real) {
                x_gather_num_live_chunks = chunk + 1;
            }
        }
    }
}
// is chunk `chunk`'s chunk-local row tile real (a padding tile's x / reduce-scatter payload is not sent);
// x_gather_mask(chunk) once a chunk, the bit tested a packet
FORCE_INLINE bool x_gather_tile_real(uint32_t chunk, uint32_t chunk_row_tile) {
    if constexpr (skip_padding_chunks) {
        return (x_gather_real_row_tiles[chunk] >> chunk_row_tile) & 1;
    } else {
        return true;
    }
}
FORCE_INLINE x_gather_mask_t x_gather_mask(uint32_t chunk) {
    if constexpr (skip_padding_chunks) {
        return x_gather_real_row_tiles[chunk];
    } else {
        return ~x_gather_mask_t(0);
    }
}
// (down + reduce-scatter) does matmul core `core`'s sub-block of block `block` in chunk `chunk` hold a real row (its
// rows: its chunk-local row tiles core / engine_columns * row_tiles_per_core + r, in block block's
// chunk_row_tiles / tp_size)
FORCE_INLINE bool x_gather_block_real(uint32_t chunk, uint32_t core, uint32_t block) {
    if constexpr (!skip_padding_chunks) {
        return true;  // (every row real - and a latent's blocks are columns)
    } else {
        const uint32_t core_row = core / engine_columns;
        for (uint32_t r = 0; r < row_tiles_per_core; ++r) {
            const uint32_t chunk_row_tile = core_row * row_tiles_per_core + r;
            if (chunk_row_tile / (chunk_row_tiles / tp_size) == block && x_gather_tile_real(chunk, chunk_row_tile)) {
                return true;
            }
        }
        return false;  // (computed once a sub-block, not a packet)
    }
}

// Both port processors walk the same entries. Entry zero is local.
constexpr uint32_t groups_per_shard = k_steps_per_shard / x_gather_steps;
constexpr uint32_t x_priority_rows = get_named_compile_time_arg_val(x_gather_names::kXPriorityRows);
static_assert(
    !x_priority_rows || (row_chunks == 1 && row_tiles_per_core == 2 && x_gather_steps == 1 && x_segment_steps == 2 &&
                         groups_per_shard > 2 && x_priority_rows < engine_rows && x_priority_rows % gather_links == 0 &&
                         engine_rows % gather_links == 0));
struct XGatherEntries {
    volatile tt_l1_ptr uint32_t* words;
    uint32_t shard(uint32_t entry) const { return words[3 * entry]; }
    uint32_t part(uint32_t entry) const { return words[3 * entry + 1]; }  // 0: whole; 1 / 2: a ring half
    uint32_t packets_per_chunk(uint32_t entry) const { return words[3 * entry + 2]; }
};

// Both port kernels walk one group of K steps at a time. Within a group,
// keep row-major order to spread consecutive packets across the owner cores.
// Part 0 covers every row on this link. Parts 1 and 2 relay even and odd rows
// respectively.
template <typename Visit, typename BeforeGroup>
FORCE_INLINE void x_gather_walk(
    uint32_t chunk, uint32_t shard, uint32_t part, uint32_t link, Visit&& visit, BeforeGroup&& before_group) {
    for (uint32_t group = 0; group < groups_per_shard; ++group) {
        uint32_t start = chunk * chunk_row_tiles, stop = (chunk + 1) * chunk_row_tiles;
        uint32_t first_step = group * x_gather_steps, steps = x_gather_steps;
        if (x_priority_rows && part && group + 2 >= groups_per_shard) {
            // The last relay brings the opposite chip's shard. Finish both
            // steps for its output rows before moving on to the other rows.
            // Wait for both inputs before staging the first range.
            const uint32_t first = shard * (chunk_row_tiles / tp_size) / row_tiles_per_core * row_tiles_per_core;
            const uint32_t split = first + x_priority_rows * row_tiles_per_core;
            if (group + 2 == groups_per_shard) {
                before_group();
                before_group();
                start = first;
                stop = split;
            } else {
                start = split;
                stop = first + chunk_row_tiles;
            }
            first_step = k_steps_per_shard - x_segment_steps;
            steps = x_segment_steps;
        } else {
            before_group();
        }
        for (uint32_t index = start; index < stop; ++index) {
            const uint32_t row_tile = x_priority_rows ? index % chunk_row_tiles : index;
            const uint32_t chunk_row_tile = row_tile - chunk * chunk_row_tiles;
            if ((chunk_row_tile / 2) % gather_links != link) {
                continue;
            }
            if (part == 0 || (chunk_row_tile & 1) == part - 1) {
                for (uint32_t group_step = 0; group_step < steps; ++group_step) {
                    const uint32_t step = first_step + group_step;
                    for (uint32_t step_tile = 0; step_tile < k_step_tiles; step_tile += tiles_per_packet) {
                        visit(
                            row_tile,
                            shard * k_steps_per_shard + step,
                            step * k_step_tiles + step_tile,
                            step_tile,
                            k_step_tiles - step_tile < tiles_per_packet ? k_step_tiles - step_tile : tiles_per_packet);
                    }
                }
            }
        }
    }
}
template <typename Visit>
FORCE_INLINE void x_gather_walk(uint32_t chunk, uint32_t shard, uint32_t part, uint32_t link, Visit&& visit) {
    x_gather_walk(chunk, shard, part, link, visit, [] {});
}

// ---- where a packet lands ----
struct XGatherDestination {
    uint32_t noc_x, noc_y, address;
};
// A chip's destination tables in a kernel's args, in place (head_model.cpp HeadModel::tables - the stager's: its own
// chip's, the sender's: the neighbour's): the chip's K segments' ranks in its segment order
// [tp_size x_segments_per_shard]; the family 0 owner columns
// [num_family_0_columns]; the family 1 owner columns [num_family_1_columns]; per engine column (its owned slots, its
// family 1 base slot); per engine column its NoC x; per engine row its NoC y
struct XGatherDestinationTables {
    static constexpr uint32_t num_ranks = tp_size * x_segments_per_shard;
    static constexpr uint32_t num_words =
        num_ranks + num_family_0_columns + num_family_1_columns + 3 * engine_columns + engine_rows;
    static constexpr uint32_t columns_at = num_ranks + num_family_0_columns + num_family_1_columns;
    volatile tt_l1_ptr uint32_t* words;

    // The local shard occupies the first x_segments_per_shard ranks.
    bool first_remote_shard(uint32_t shard) const {
        return words[shard * x_segments_per_shard] == x_segments_per_shard;
    }

    // x K step `k_step` of chunk `chunk`, row tile `row_tile` on the chip: its processing position there (the chip's
    // rank of the step's shard, then the step within the shard), the position's owner core (NoC) and its x-own address
    // (the matmul cores' arena layout) for the packet starting at tile `step_tile` of the step
    XGatherDestination destination(
        uint32_t x_own_address, uint32_t chunk, uint32_t row_tile, uint32_t k_step, uint32_t step_tile) const {
        const uint32_t position = words[k_step / x_segment_steps] * x_segment_steps + k_step % x_segment_steps;
        const uint32_t family = position & 1, index_in_family = position / 2;
        const uint32_t column = family
                                    ? words[num_ranks + num_family_0_columns + index_in_family % num_family_1_columns]
                                    : words[num_ranks + index_in_family % num_family_0_columns];
        const uint32_t owned_slots = words[columns_at + 2 * column],
                       family_1_base_slot = words[columns_at + 2 * column + 1];
        const uint32_t slot = family ? family_1_base_slot + index_in_family / num_family_1_columns
                                     : index_in_family / num_family_0_columns;
        const uint32_t chunk_row_tile = row_tile - chunk * chunk_row_tiles;
        const uint32_t address =
            x_own_address +
            (((chunk * owned_slots + slot) * row_tiles_per_core + chunk_row_tile % row_tiles_per_core) * k_step_tiles +
             step_tile) *
                moe_block_tiles::kBf16TileBytes;
        return {
            words[columns_at + 2 * engine_columns + column],
            words[columns_at + 3 * engine_columns + chunk_row_tile / row_tiles_per_core],
            address};
    }
};

// The chips a port tells "started" (the latent's / the logits' end-to-end fence), in place: per chip (its fabric chip
// id | its mesh id << 16, its port's NoC x | y << 8) - head_gather_program.cpp latent_block / logits_block, `sends`
struct FabricStartedTargets {
    volatile tt_l1_ptr uint32_t* words;
    uint32_t count;
    uint16_t chip_id(uint32_t i) const {
        return static_cast<uint16_t>(moe_head_port_words::kFabricChipId.get(words[2 * i]));
    }
    uint16_t mesh_id(uint32_t i) const {
        return static_cast<uint16_t>(moe_head_port_words::kFabricMeshId.get(words[2 * i]));
    }
    uint32_t port_noc_x(uint32_t i) const { return moe_head_port_words::kNocX.get(words[2 * i + 1]); }
    uint32_t port_noc_y(uint32_t i) const { return moe_head_port_words::kNocY.get(words[2 * i + 1]); }
};
