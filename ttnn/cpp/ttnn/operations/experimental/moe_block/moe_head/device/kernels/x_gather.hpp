// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The x all-gather (fabric_port_stager / fabric_port_sender): its compile-time args, the row chunks' real row tiles (a
// padded forward), the walk over a chunk's shard and link, where each packet lands (the destination tables) and the
// chips a port tells "started".
#pragma once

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
// a shard's x segments (HeadModel::x_segments_per_shard): the walk sends a shard segment by segment, the sender counts
// each on the watcher
constexpr uint32_t x_segments_per_shard = get_named_compile_time_arg_val(x_gather_names::kXSegmentsPerShard);
constexpr uint32_t x_segment_steps = k_steps_per_shard / x_segments_per_shard;
static_assert(x_segments_per_shard * x_segment_steps == k_steps_per_shard, "a shard's segments: whole K steps");
// a fabric packet's bf16 tiles
constexpr uint32_t tiles_per_packet = get_named_compile_time_arg_val(x_gather_names::kTilesPerPacket);
// a row chunk's row tiles
constexpr uint32_t chunk_row_tiles = get_named_compile_time_arg_val(x_gather_names::kChunkRowTiles);
// the call's row chunks
constexpr uint32_t row_chunks = get_named_compile_time_arg_val(x_gather_names::kRowChunks);
// the fabric links a direction gathers on
constexpr uint32_t gather_links = get_named_compile_time_arg_val(x_gather_names::kGatherLinks);
// CB 0's batch: the stager pushes and the sender pops whole groups of this many packets (the sender's data headers)
constexpr uint32_t packets_per_group = get_named_compile_time_arg_val(x_gather_names::kPacketsPerGroup);
// one arrival increment on the downstream port every this many packets of an entry (and on its last)
constexpr uint32_t packets_per_arrival_increment =
    get_named_compile_time_arg_val(x_gather_names::kPacketsPerArrivalIncrement);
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
// no shared expert: the x gather is an all-to-all - an entry's packets go only to the row tiles some chip downstream
// owns (TP chip p owns chunk-local row tiles p x_gather_owner_row_tiles .. - a chunk is a block of every owner, or the
// one chunk the owners' rows in order: global_row_tile); the entries carry the owner masks (x_gather_walk)
constexpr bool x_gather_owner_filter = get_named_compile_time_arg_val(x_gather_names::kXGatherOwnerFilter) != 0;
constexpr uint32_t x_gather_owner_row_tiles = chunk_row_tiles / tp_size;
static_assert(!x_gather_owner_filter || chunk_row_tiles % tp_size == 0, "the owner filter: whole owner blocks a chunk");

constexpr uint32_t packets_per_k_step = (k_step_tiles + tiles_per_packet - 1) / tiles_per_packet;
constexpr uint32_t packets_per_row_tile = k_steps_per_shard * packets_per_k_step;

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
// once chunk `chunk`'s gather is out (the stager and the sender share it: CB 0's order).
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

// ---- the walk ----
// a chunk's row tiles on link `link` (its chunk-local row's pair: (row / 2) % gather_links - the host counts packets
// so)
constexpr uint32_t x_gather_link_rows(uint32_t link) {
    uint32_t rows = 0;
    for (uint32_t chunk_row_tile = 0; chunk_row_tile < chunk_row_tiles; ++chunk_row_tile) {
        rows += (chunk_row_tile / 2) % gather_links == link ? 1 : 0;
    }
    return rows;
}
// The packets of chunk `chunk`'s shard `shard` on link `link`, in the order both kernels walk them: segment-major - per
// segment of the shard (x_segment_steps K steps), per row tile of the chunk on the link (part 0: every such row, 1 / 2:
// its even / odd chunk-local rows), per K step of the segment, per packet of tiles_per_packet tiles - so a segment is
// complete on the wire before the next one starts, while a row tile's steps still spread over their owner cores (a
// K-step-major walk sends a run of packets into one owner: K3 8x4 gate / up +24 us). One segment a shard: row-major,
// per K step. visit(row_tile, k_step, shard_tile, step_tile, num_tiles, packet_index): the row tile of the call, the K
// step (the shard's steps after the earlier shards'), the packet's first tile within the shard's K and within the step,
// its tiles, and its index in the link's full (part 0) walk of the chunk's shard (increasing along any part's walk: a
// relay waits on the upstream's arrivals by it); segment_done(segment) after each segment.
// x_gather_owner_filter (no shared expert): the links split each row tile's packets instead (packet p of a row tile,
// p = step x packets_per_k_step + packet, on link p % gather_links - an owner's few row tiles a chunk would sit on
// one link); only the row tiles whose owner is in send_owners (a bit a TP position) are visited, and the index counts
// only the row tiles whose owner is in index_owners (the upstream's send_owners of the entry, whose packets the index
// counts; send_owners within it): row r of them, its packet p at r x x_gather_link_packets(link) + p / gather_links.
// The shard is one segment there (HeadModel: no shared expert, x_segments_per_shard 1): segment_done(0) after it.
FORCE_INLINE uint32_t x_gather_link_packets(uint32_t link) {
    return packets_per_row_tile / gather_links + (link < packets_per_row_tile % gather_links ? 1 : 0);
}
template <typename Visit, typename SegmentDone>
FORCE_INLINE void x_gather_walk(
    uint32_t chunk,
    uint32_t shard,
    uint32_t part,
    uint32_t link,
    Visit&& visit,
    SegmentDone&& segment_done,
    uint32_t index_owners = ~0u,
    uint32_t send_owners = ~0u) {
    if constexpr (x_gather_owner_filter) {
        static_assert(x_segments_per_shard == 1, "the owner filter: one segment a shard");
        const uint32_t link_packets = x_gather_link_packets(link);
        uint32_t rows = 0;  // (the chunk's row tiles in index_owners before this one)
        for (uint32_t row_tile = chunk * chunk_row_tiles; row_tile < (chunk + 1) * chunk_row_tiles; ++row_tile) {
            const uint32_t chunk_row_tile = row_tile - chunk * chunk_row_tiles;
            const uint32_t owner = chunk_row_tile / x_gather_owner_row_tiles;
            if (!((index_owners >> owner) & 1)) {
                continue;  // (not in the upstream's packets: not counted)
            }
            if (((send_owners >> owner) & 1) && (part == 0 || (chunk_row_tile & 1) == part - 1)) {
                for (uint32_t row_packet = link; row_packet < packets_per_row_tile; row_packet += gather_links) {
                    const uint32_t step = row_packet / packets_per_k_step,
                                   step_tile = (row_packet % packets_per_k_step) * tiles_per_packet;
                    visit(
                        row_tile,
                        shard * k_steps_per_shard + step,
                        step * k_step_tiles + step_tile,
                        step_tile,
                        k_step_tiles - step_tile < tiles_per_packet ? k_step_tiles - step_tile : tiles_per_packet,
                        rows * link_packets + row_packet / gather_links);
                }
            }
            ++rows;
        }
        segment_done(0);
        return;
    }
    constexpr uint32_t packets_per_segment_row = x_segment_steps * packets_per_k_step;
    const uint32_t link_rows_total = x_gather_link_rows(link);
    for (uint32_t segment = 0; segment < x_segments_per_shard; ++segment) {
        uint32_t link_rows = 0;
        for (uint32_t row_tile = chunk * chunk_row_tiles; row_tile < (chunk + 1) * chunk_row_tiles; ++row_tile) {
            const uint32_t chunk_row_tile = row_tile - chunk * chunk_row_tiles;
            if ((chunk_row_tile / 2) % gather_links != link) {
                continue;
            }
            if (part == 0 || (chunk_row_tile & 1) == part - 1) {
                for (uint32_t segment_step = 0; segment_step < x_segment_steps; ++segment_step) {
                    const uint32_t step = segment * x_segment_steps + segment_step;
                    for (uint32_t step_tile = 0, packet = 0; step_tile < k_step_tiles;
                         step_tile += tiles_per_packet, ++packet) {
                        visit(
                            row_tile,
                            shard * k_steps_per_shard + step,
                            step * k_step_tiles + step_tile,
                            step_tile,
                            k_step_tiles - step_tile < tiles_per_packet ? k_step_tiles - step_tile : tiles_per_packet,
                            (segment * link_rows_total + link_rows) * packets_per_segment_row +
                                segment_step * packets_per_k_step + packet);
                    }
                }
            }
            ++link_rows;
        }
        segment_done(segment);
    }
}
template <typename Visit>
FORCE_INLINE void x_gather_walk(uint32_t chunk, uint32_t shard, uint32_t part, uint32_t link, Visit&& visit) {
    x_gather_walk(chunk, shard, part, link, visit, [](uint32_t) {});
}
// (x_gather_owner_filter: the walk of the given owners, no segment callback - the stager's)
template <typename Visit>
FORCE_INLINE void x_gather_walk_owners(
    uint32_t chunk,
    uint32_t shard,
    uint32_t part,
    uint32_t link,
    Visit&& visit,
    uint32_t index_owners,
    uint32_t send_owners) {
    x_gather_walk(chunk, shard, part, link, visit, [](uint32_t) {}, index_owners, send_owners);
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
