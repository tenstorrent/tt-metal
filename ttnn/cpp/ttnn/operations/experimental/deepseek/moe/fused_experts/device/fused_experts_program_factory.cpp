// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fused_experts_device_operation.hpp"
#include "d2d_routes.hpp"
#include "persistent_moe_request_device_operation.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <numeric>
#include <cstdlib>
#include <string>
#include <string_view>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"

namespace ttnn::operations::experimental::deepseek::moe::fused_experts {

using namespace tt;
using namespace tt::tt_metal;

namespace {
constexpr std::string_view kKernelDir =
    "ttnn/cpp/ttnn/operations/experimental/deepseek/moe/fused_experts/device/kernels";

// Each weight shard owns kOutTilesPerCore tiles (64 columns) of the H-dim output row, so a
// down shard is [I, 64] and there are H / 64 shards.
constexpr uint32_t kOutTilesPerCore = 2;

// The 2x9 gate_up group of the 6-expert path (see kParallelExperts).
constexpr uint32_t kTallGateUpCoresPerExpert = 2 * (kGridY + 1);

uint32_t largest_divisor_at_most(uint32_t n, uint32_t cap) {
    uint32_t d = std::min(n, cap);
    while (n % d != 0u) {
        --d;
    }
    return d;
}
// Runtime-arg marker for a core that runs gate_up only (row kGridY of a 2x9 group).
constexpr uint32_t kNoDownShard = 0xFFFFFFFFu;

// The in-op router runs on up to kRouterCores cores of the first grid row below the expert grid, which
// take the gate's [K, 32] tile columns round-robin (core c: columns c, c + cores, ...).
constexpr uint32_t kRouterCores = 12;
// The persistent op's source ring on each sender: kFeSourceRing (kernels/persistent.h) words.
constexpr uint32_t kFeSourceRingBytes = 16u * 4u;
// The persistent op's sharded router: partial cores per chip (the router row's first ones).
constexpr uint32_t kRouterParts = 10;
// Bound on the link-0 sender's candidate exchange routes (the whole-mesh branches out of a chip).
constexpr uint32_t kMaxExchangeRoutes = 4;
// TT_FE_PARTS_ROUTE: the partial cores' header offset in the header tensor's 64 words, and the control core's
// semaphore that takes their cb_rin address.
constexpr uint32_t kPartHeaderOffset = 128;
constexpr uint32_t kPartsRouteMailboxSem = 14;
// A core's score and ranking tiles sit in DEST together: 8 16-bit tiles in half-sync mode.
constexpr uint32_t kRouterMaxTilesPerCore = 4;

// The SwiGLU I dim is split across DRAM shards (rather than the 64-columns-per-core the output
// uses) so every NoC port is busy fetching gate_up weights during phase 1. Shard width stays one
// 32-column I-tile (a [gate_32 | up_32] DRAM shard). At I == 2048 that is 64 shards; TP slices I
// (e.g. 512 -> 16 shards) so the 16 cores of a group still each own at least one shard rather
// than four cores covering the whole I dim and the rest sitting idle.
uint32_t swiglu_tiles_per_shard_for(uint32_t i_tiles, uint32_t num_weight_shards) {
    return std::max<uint32_t>(1u, i_tiles / num_weight_shards);
}

uint32_t align_up_32(uint32_t x) { return (x + 31u) & ~31u; }

// One fabric multicast out of a chip: through the neighbour `first_hop`, over `hops` chips per
// physical direction (indexed by eth_chan_directions E, W, N, S). A line has one nonzero entry; a
// 2D branch is a N or S spine with E/W teeth, landing on every chip of the rows it passes.
struct AllReduceBranch {
    ttnn::MeshCoordinate first_hop;
    std::array<uint32_t, 4> hops;
};

// The persistent op's per-chip extras (see FusedPersistentParams): there is no cross-chip reduce; every chip
// sends its partial row to the iteration's requester (fe_reduce_sender.cpp), which sums them.
struct PersistentEpilogue {
    // GlobalSemaphore on the output cores; unused by the persistent op's kernels, which stage at the senders.
    uint32_t out_ready1_sem_addr;
    // The sharded router's GlobalSemaphores: the reducer's parts count and forwarded count, and the exchange
    // sender's ready count.
    uint32_t parts_sem_addr;
    uint32_t forwarded_sem_addr;
    uint32_t cand_ready_sem_addr;
    // kFeHdrWords + kFeGoWords words on every core of the input replica's grid, zeroed.
    tt::tt_metal::Buffer* header;
    // The writers' output staging argument; unused by the persistent op's kernels.
    tt::tt_metal::Buffer* out_staging;
};

// Everything the all-reduce epilogue adds to one chip's program; built per mesh coordinate by
// MultiCoreAllReduce::create_workload_descriptor.
struct AllReduceEpilogue {
    uint32_t device_index;  // this chip's place among the reduced chips (its scratch slot)
    uint32_t ring_size;
    uint32_t num_links;
    // Per output core, ring_size slots of its [1, H/16] shard; on a sender, the same range stages
    // the slots of its link's output cores. L1 / L1_SMALL.
    tt::tt_metal::Buffer* scratch;
    uint32_t out_ready_sem_addr;  // GlobalSemaphore on the output cores
    ttnn::MeshCoordinate coord;
    // Together they reach every other reduced chip exactly once.
    std::vector<AllReduceBranch> branches;
    // The chips of this chip's mesh column (axis 0) only: the column router's candidate exchange.
    std::vector<AllReduceBranch> col_branches;
    std::optional<PersistentEpilogue> persistent;
};
}  // namespace

// The B (<= 32) token rows of a batch share a single tile row, so every tile count, matmul and NoC
// transfer below is the same as it is for one token: a "row" in this description is the whole
// [B, ...] tile row. Batch enters only through the routing weights -- the hit set is the union of
// the rows' selections, and each expert's down output is scaled by a per-token weight column
// instead of one scalar.
//
// The selected experts are processed in BLOCKS of `experts_block` (operation_attributes
// .experts_block_size), and the two phases below run once per block. Only a block's activations are
// resident, so L1 is sized by the block rather than by the number of selected experts -- which is
// what lets a batch whose tokens select disjoint experts (up to 32 * top_k of them) run at all. Each
// expert is still fetched exactly once and the arithmetic is unchanged; a block costs one
// gather/broadcast synchronization. A single block (the default) reproduces the original pipeline,
// including a single-slot cb_act.
//
// Pipeline (per block of experts: two phases with one synchronization between):
//   - {0,0} (NoC 0) reads the routing ids and scores, computes/broadcasts the selected ("hit")
//     expert ids (ascending) and their per-token weights, and is hub0 of the activation gather.
//   - {1,0} (NoC 1) reads the activation tile row and broadcasts it to every
//     core's L1 (cb_input). A replicated input (`input_replicated`) skips this entirely: every core
//     already holds the row, cb_input is aliased over its shard, and the reader only publishes it.
//   - PHASE 1 -- gate_up + SwiGLU for the block's experts: each SwiGLU core fetches its
//     [K, 64*swiglu_tiles_per_core] gate_up shard per expert (one NoC read -- a per-core
//     [gate | up] block) and produces its slice of each expert's activation act[B, I]. The I
//     dim is spread over all 64 cores (one tile each at I == 2048), so every core's NoC port
//     contributes to this DRAM-bound phase. Each core's writer scatters the block's expert j act
//     tiles to the cb_act slot of the hub that owns them (I below `split_col` -> hub0, at or above
//     it -> hub1) at tile offset (j*i_tiles + idx*swiglu_tiles_per_core).
//   - SYNC -- gather + broadcast across TWO hubs (`two_hub_gather`; the single-hub pipeline is the
//     same code with `split_col == i_tiles` and `num_hubs == 1`): once a hub has the block's chunks
//     for its half from every SwiGLU core (num_producers per expert, via sem_gather), it multicasts
//     its half back to every core -- hub0 on NoC 0 and hub1 on NoC 1, because two multicast senders
//     into the same rectangle on one NoC circular-wait on overlapping path reservations. Every core
//     waits for one increment from each hub (sem_bcast, a cumulative count of hub broadcasts) and
//     only then publishes the slot: both halves have to have landed. Within a block cb_act is never
//     reused, so no per-expert back-pressure is needed; between blocks it is double-buffered, and
//     each hub reserves the next slot before broadcasting -- so a core that has received block j's
//     broadcasts knows the hubs' slots for block j+1 are free and may scatter into them.
//     Symmetrically, a producer's scatter for block j+1 proves its own compute is past block j,
//     which is what makes the hubs' multicasts into every core's slot safe; each bump is delivered
//     to BOTH hubs, so each hub can trust every core, not just the cores it gathers from.
//     Non-producer cores (only when I < 32*64) have no scatter to prove that, so they bump
//     sem_gather once per block instead. A hub that owns no I slice (hub1 at a small TP I) does the
//     same, to the peer hub.
//   - PHASE 2 -- DOWN matmul for the block's experts: each of the 64 cores fetches its [I, H/64]
//     down shard per expert (one NoC read) and multiplies it by that expert's activation to
//     produce its 2-tile slice of the output row[B, H]. The compute kernel scales each
//     expert's slice by the tokens' routing weights for it (a per-token weight tile) and
//     accumulates across all blocks, so the writer writes a single [1, B, H] DRAM output
//     tile row (the weighted sum).
namespace {
ProgramDescriptor build_program_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const AllReduceEpilogue* all_reduce) {
    // Selection arrives in one of three forms (exactly one is set, see validation): the router's own
    // selected ids, an E-wide score row the leader kernel top-k's itself, or the router weight, which
    // the router cores run and the leader merges the candidates of. Only the {0,0} sender kernel turns
    // any of them into cb_bcast; everything downstream consumes cb_bcast.
    const bool rank_from_scores = tensor_args.ranking_scores.has_value();
    const bool run_router = tensor_args.router_weight.has_value();
    const PersistentEpilogue* persistent =
        all_reduce != nullptr && all_reduce->persistent.has_value() ? &*all_reduce->persistent : nullptr;
    const auto& input_tensor = tensor_args.input_tensor;
    auto& output_tensor = tensor_return_value;

    auto* routing_buffer = tensor_args.routing_indices.has_value() ? tensor_args.routing_indices->buffer() : nullptr;
    auto* score_buffer = tensor_args.routing_scores.has_value() ? tensor_args.routing_scores->buffer() : nullptr;
    auto* ranking_buffer = tensor_args.ranking_scores.has_value() ? tensor_args.ranking_scores->buffer() : nullptr;
    // Ranking and weighting on one and the same row is the common "no correction bias" case: the
    // row is then read once and the top-k scan reads it straight out of the score region.
    const bool ranking_is_scores = rank_from_scores && ranking_buffer == score_buffer;
    auto* input_buffer = input_tensor.buffer();
    auto* out_buffer = output_tensor.buffer();
    auto* device = input_tensor.device();

    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_weights = static_cast<uint32_t>(tensor_args.gate_up_weights.size());
    const uint32_t num_routed = operation_attributes.num_experts;
    const uint32_t num_weight_shards =
        static_cast<uint32_t>(input_tensor.logical_shape()[-1]) / (kOutTilesPerCore * tt::constants::TILE_WIDTH);
    // The parallel path's expert groups, one 2-column group each: kParallelExperts (6) on a grid at least 12 wide
    // (Blackhole), else as many as the grid holds (4 on Wormhole's 8-wide grid). A one-row request runs one expert per
    // group when top_k equals the group count; several experts per group are the persistent op's (kMaxGroupExperts).
    const uint32_t kParallelGroups = fused_experts_parallel_groups(grid.x);
    const uint32_t kParallelGridX = kParallelGroups * 2u;
    // Serial path: S adjacent down shards per core when the one-shard grid (H/512 columns) is wider than the device
    // (see fused_experts_serial_shards_per_core); S == 1 reproduces the original one-shard-per-core grid.
    const uint32_t serial_shards = fused_experts_serial_shards_per_core(num_weight_shards, grid.x);
    const uint32_t serial_cores = num_weight_shards / serial_shards;
    const uint32_t serial_grid_x = serial_cores / kGridY;
    const uint32_t expert_i_tiles = static_cast<uint32_t>(tensor_args.gate_up_weights.front().logical_shape()[-1]) /
                                    (2u * tt::constants::TILE_WIDTH);
    // gate_up rows per expert group: 9 (18 cores) only when they split I/32 evenly and 16 cores do not.
    const uint32_t parallel_grid_y =
        expert_i_tiles % kDownCoresPerExpert != 0 && expert_i_tiles % kTallGateUpCoresPerExpert == 0 ? kGridY + 1u
                                                                                                     : kGridY;
    // The persistent op's several-row requests run the union of the rows' selections, up to rows * top_k experts,
    // over the same groups (kMaxGroupExperts): num_active is that bound, a multiple of the group count.
    const bool want_parallel =
        num_routed == kParallelGroups || (persistent != nullptr && num_routed % kParallelGroups == 0 &&
                                          num_routed / kParallelGroups <= kMaxGroupExperts);
    const bool have_parallel_grid = grid.x >= kParallelGridX && grid.y >= parallel_grid_y;
    if (want_parallel && !have_parallel_grid) {
        log_warning(
            tt::LogOp,
            "fused_experts: 6-expert path needs at least {}x{} compute grid, got {}x{}; falling back to {}x{}",
            kParallelGridX,
            parallel_grid_y,
            grid.x,
            grid.y,
            serial_grid_x,
            kGridY);
    }
    const bool parallel_experts = want_parallel && have_parallel_grid;
    // A shared expert off the 6-expert path runs as one more serial expert (FE_SHARED_SLOT): the last of num_active
    // slots, at weight 1, its weights laid out exactly as the routed experts' (validated) and appended to the address
    // tables as expert id num_weights.
    const bool shared_given = tensor_args.shared_gate_up_weights.has_value();
    const bool shared_slot = shared_given && !parallel_experts;
    const uint32_t num_active = num_routed + (shared_slot ? 1u : 0u);
    const uint32_t GRID_X = parallel_experts ? kParallelGridX : serial_grid_x;
    const uint32_t GRID_Y = parallel_experts ? parallel_grid_y : kGridY;
    // gate_up cores of an expert (the whole 2-column group) and down cores (its bottom 2x8).
    const uint32_t cores_per_expert = parallel_experts ? 2u * GRID_Y : serial_cores;
    // Serial: shards_per_core (below) is then the serial S -- core c's down block is shards [c*S, c*S + S), output
    // tiles [c*2S, c*2S + 2S).
    const uint32_t down_cores_per_expert = parallel_experts ? kDownCoresPerExpert : serial_cores;
    const uint32_t num_expert_groups = parallel_experts ? kParallelGroups : 1u;
    // The most experts a group runs in an iteration (FE_GROUP_EXPERTS): 1 but for several-row persistent requests.
    const uint32_t group_experts = parallel_experts ? num_active / kParallelGroups : 1u;
    // Banked expert path (TT_FUSED_EXPERTS_BANKED=1; kernels/dataflow/banked_reader.cpp): one reader core per DRAM
    // bank streams that bank's share of every expert and multiplies it itself; helper cores reduce the gate/up.
    const bool banked = [] {
        const char* e = std::getenv("TT_FUSED_EXPERTS_BANKED");
        return e != nullptr && e[0] == '1';
    }();
    // Down/H shards per core: H is 64-column sharded, so 16 cores cover 4 shards each at H == 4096
    // and 5 at H == 5120.
    TT_FATAL(
        num_weight_shards % down_cores_per_expert == 0,
        "fused_experts: the {} H shards ({} columns each) must divide over the {} down cores of an expert",
        num_weight_shards,
        kOutTilesPerCore * tt::constants::TILE_WIDTH,
        down_cores_per_expert);
    const uint32_t shards_per_core = num_weight_shards / down_cores_per_expert;
    TT_FATAL(
        grid.x >= GRID_X && grid.y >= GRID_Y,
        "fused_experts: expected at least {}x{} compute grid, got {}x{}",
        GRID_X,
        GRID_Y,
        grid.x,
        grid.y);

    // The op takes all experts' weights and uses the routing weights to select which
    // ones to run. `num_weights` is the total provided (and the routing-row width);
    // `num_active` is the routing-selected count that drives the fetch / compute /
    // writer loops and the number of output rows.
    const uint32_t sentinel = num_weights;  // "no expert" marker for unused id slots

    // Experts run in blocks of `experts_block`: phase 1, the gather/broadcast sync and phase 2 all
    // run once per block, and only one block's activations are resident. The last block is short
    // when num_active is not a multiple of the block size. The 6-expert / 96-core path assigns one
    // expert per 16-core group, so it always runs a single block of one expert.
    const uint32_t experts_block =
        parallel_experts ? 1u : std::min(operation_attributes.experts_block_size, num_active);
    const uint32_t num_blocks = parallel_experts ? 1u : (num_active + experts_block - 1u) / experts_block;
    // With more than one block, cb_act is double-buffered: the leader reserves block j+1's slot
    // before broadcasting block j, which is how the other cores learn that the leader's next slot is
    // free (see the pipeline description above). One block needs no such handoff, so it keeps the
    // original single slot -- and so the original (twice as large) usable block size.
    const uint32_t act_slots = num_blocks > 1u ? 2u : 1u;

    // Token rows computed together. B <= 32 (validated), so all rows live in ONE tile row and the
    // whole tile-level pipeline below -- tile counts, matmuls, gather, output pages -- is exactly
    // what it is for a single token. Batch only shows up in the routing path: there are B routing
    // rows to scan for hits, and each expert's routing weight becomes a per-row column vector
    // instead of one scalar. A replicated ROW_MAJOR input counts `num_cores * rows` in dim -2, so
    // the row count comes from its shard height instead.
    const uint32_t batch = fused_experts_input_rows(input_tensor);
    // The activation arrives either from DRAM (broadcast by the {1,0} sender) or already replicated
    // in every core's L1 as a ROW_MAJOR HEIGHT_SHARDED shard, in which case cb_input is aliased over
    // that shard and the whole read+broadcast stage is skipped.
    const bool input_replicated = fused_experts_input_is_replicated(input_tensor);
    // Several ROW_MAJOR rows (from DRAM or a replica) are not a run of tiles, so neither the {1,0}
    // broadcast nor the alias applies: every core's writer restripes the rows into cb_input instead.
    // The persistent op's several rows come as their (rows x 32) tiles (fused_experts_persistent_rows_ok), so its
    // replica is aliased like a one-row one.
    const bool rm_rows = fused_experts_rm_rows(input_tensor) && persistent == nullptr;

    // gate_up weights are [K=H, N=2I] per expert (TILE layout), reshaped+permuted on the
    // host into per-shard [gate_32 | up_32] blocks. Each DRAM shard is one I-tile of gate
    // plus its paired up tile. All experts share the same layout, so one TensorAccessorArgs
    // (from weight 0) is reused.
    const auto& gate_up0 = tensor_args.gate_up_weights.front();
    auto* gate_up0_buffer = gate_up0.buffer();
    constexpr uint32_t TILE_DIM = 32;
    const uint32_t k_tiles = static_cast<uint32_t>(gate_up0.logical_shape()[-2]) / TILE_DIM;
    const uint32_t n_tiles = static_cast<uint32_t>(gate_up0.logical_shape()[-1]) / TILE_DIM;  // 2I / 32
    const uint32_t i_tiles = n_tiles / 2u;  // SwiGLU output tile cols (I / 32)
    // A gate_up weight may be stored as several K-row shards per column shard (so few column shards
    // still cover every DRAM bank); the readers fetch a column's K-shards back to back.
    const uint32_t gate_up_k_shards = static_cast<uint32_t>(gate_up0.logical_shape()[-2]) /
                                      static_cast<uint32_t>(gate_up0.memory_config().nd_shard_spec()->shard_shape[-2]);

    // Token-row tile shape. Every CB whose tiles hold "one tile row of B tokens" -- cb_input,
    // cb_out, cb_mm, cb_act, cb_rscalar, cb_down_out, cb_acc, cb_wtmp -- and the DRAM output
    // tensor use this tile. Weights (gate_up, down) and routing ids stay at 32x32: they don't
    // carry per-token rows and their kernel-side layout math is bound to 16x16 faces. Scores may
    // be TILE 32x32 or a ROW_MAJOR decode stick (indexed linearly). Width must be 32 (kernels
    // index tile columns as 32-wide); height can be any supported tiny value (1, 2, 4, 8, 16,
    // 32). ROW_MAJOR decode (B==1) is forced to 1x32 so the RM stick is loaded as packed 1x16
    // faces without a tilize -- and that is also what lets the replicated ROW_MAJOR input hand its
    // L1 shard to compute verbatim, since a row-major row IS a run of 1x32 faces. Bfp8_b at tiny
    // heights is now valid tt-llk support, so cb_act / cb_out keep the Bfp8_b format their L1
    // budget was sized for.
    const auto input_tile = fused_experts_compute_tile(input_tensor);
    const uint32_t input_tile_h = input_tile.get_height();
    const uint32_t input_tile_hw = input_tile.get_tile_hw();
    // Tiny-tile face layout: face_r_dim = min(tile_h, 16), num_face_rows = 1 for tile_h <= 16
    // else 2. Width is always 32 => 2 face columns per row of faces.
    const uint32_t face_r_dim = std::min<uint32_t>(input_tile_h, 16u);
    const uint32_t num_face_rows = (input_tile_h + 15u) / 16u;
    const TileDescriptor input_tile_desc(input_tile);
    const uint32_t weight_tile_bytes = static_cast<uint32_t>(gate_up0_buffer->page_size());
    // Number of SwiGLU cores and each one's share of the I dim (see swiglu_tiles_per_shard_for).
    const uint32_t swiglu_tiles_per_core = swiglu_tiles_per_shard_for(i_tiles, num_weight_shards);
    // On the 6-expert path the producers are local cores [0, num_producers) of each group; the rest
    // of the group skips gate_up and only receives the activation (and runs down on the bottom 2x8).
    const uint32_t num_producers =
        parallel_experts ? largest_divisor_at_most(i_tiles, cores_per_expert) : (i_tiles / swiglu_tiles_per_core);
    // Gate_up/I shards per producer: 4 at I == 2048, 1 when TP slices I to the group's core count
    // or below (I=512 -> 16 tiles on 16 cores, TP12's 6 tiles on 6 of them).
    const uint32_t i_shards_per_core = parallel_experts ? (i_tiles / num_producers) : 1u;
    // swiglu_tiles_per_core follows the H shard count (it sets the gate_up DRAM shard width, which the weights were
    // packed with), so with several down shards per core the producers must still fit the narrower serial grid.
    TT_FATAL(
        parallel_experts || num_producers <= serial_cores,
        "fused_experts: {} SwiGLU producers (I/32 = {}) exceed the {} cores of the serial grid",
        num_producers,
        i_tiles,
        serial_cores);
    TT_FATAL(
        i_tiles == (parallel_experts ? num_producers * i_shards_per_core : num_producers) * swiglu_tiles_per_core,
        "fused_experts: I/32 ({}) must equal the product of SwiGLU cores/shards ({}) and tiles_per_shard ({})",
        i_tiles,
        parallel_experts ? num_producers * i_shards_per_core : num_producers,
        swiglu_tiles_per_core);

    // Shared expert (6-expert path only). Its I-tiles are dealt round-robin over the groups (tile t
    // to group t % 6), and a group's j-th tile runs on its local core j + 1: local core 0 is hub0,
    // the last one hub1. Each such core streams its [H, 64] gate_up shard in K-chunks and scatters
    // the one SwiGLU tile behind the group's routed activation in cb_act. Every down core then adds
    // act_shared_g @ down_shared[g's tiles, its H-slices] to its weighted routed slice, and the
    // existing group-0 reduce sums those K-partials across the groups.
    const bool has_shared = shared_given && parallel_experts;
    TT_FATAL(
        !shared_slot ||
            (tensor_args.shared_gate_up_weights->tensor_spec() == tensor_args.gate_up_weights.front().tensor_spec() &&
             tensor_args.shared_down_weights->tensor_spec() == tensor_args.down_weights.front().tensor_spec() &&
             operation_attributes.shared_swiglu_limit == operation_attributes.swiglu_limit),
        "fused_experts: off the {}-expert path the shared expert runs as one more expert, so its weights must match "
        "the routed experts' specs and its swiglu limit theirs",
        kParallelGroups);
    TT_FATAL(
        !has_shared || parallel_experts,
        "fused_experts: the fused shared expert needs the {}-expert path (num_experts == {} on a {}x{} or larger "
        "grid), got num_experts {} on a {}x{} grid",
        kParallelGroups,
        kParallelGroups,
        kParallelGridX,
        parallel_grid_y,
        num_active,
        grid.x,
        grid.y);
    Buffer* shared_gate_up_buffer = has_shared ? tensor_args.shared_gate_up_weights->buffer() : nullptr;
    Buffer* shared_down_buffer = has_shared ? tensor_args.shared_down_weights->buffer() : nullptr;
    const uint32_t shared_i_tiles =
        has_shared ? static_cast<uint32_t>(tensor_args.shared_gate_up_weights->logical_shape()[-1]) /
                         (2u * tt::constants::TILE_WIDTH)
                   : 0u;
    // cb_act room for the shared tiles of the group that gets the most of them.
    const uint32_t shared_slots = (shared_i_tiles + num_expert_groups - 1u) / num_expert_groups;
    TT_FATAL(
        shared_slots + 2u <= cores_per_expert,
        "fused_experts: {} shared I-tiles over {} groups put {} on a group, but a group has only {} non-hub cores",
        shared_i_tiles,
        num_expert_groups,
        shared_slots,
        cores_per_expert - 2u);
    // A group's shared tiles run on local cores [shared_first_local, +shared_slots): right after the
    // routed producers when they fit before hub1 (the last core), so no core streams both a routed
    // and a shared gate_up shard; otherwise from core 1, just past hub0.
    const uint32_t shared_first_local = num_producers + shared_slots < cores_per_expert ? num_producers : 1u;
    const uint32_t shared_gate_up_tile_bytes =
        has_shared ? static_cast<uint32_t>(shared_gate_up_buffer->page_size()) : 0u;
    const uint32_t shared_down_tile_bytes = has_shared ? static_cast<uint32_t>(shared_down_buffer->page_size()) : 0u;
    // K tile-rows per streamed gate_up chunk: the largest divisor of k_tiles whose [chunk_k, 2] tiles
    // fit kSharedChunkBytes, so two chunks double-buffer without holding the whole shard in L1.
    // The model's decode keeps L1 buffers right above the op's CBs (48 KB chunks overflowed into
    // them at V4.1, D = 5120), so the chunk stays small: ~44 KB of CB at V4.1, ~35 KB at V4.
    constexpr uint32_t kSharedChunkBytes = 24u * 1024u;
    uint32_t shared_chunk_k = 1u;
    for (uint32_t c = 1; c <= k_tiles; ++c) {
        if (k_tiles % c == 0 && c * 2u * shared_gate_up_tile_bytes <= kSharedChunkBytes) {
            shared_chunk_k = c;
        }
    }
    const uint32_t shared_limit_bits = std::bit_cast<uint32_t>(operation_attributes.shared_swiglu_limit);

    // In-op router: num_router_cores cores of row GRID_Y (the first row below the expert grid). The gate
    // weight's [K, 32] tile columns are dealt round-robin (in their L1, or streamed from DRAM), so core c owns
    // columns c, c + num_router_cores, ... -- the first `router_tiles % num_router_cores` cores one more
    // than the rest. Each computes those experts' bf16 scores and biased ranking on its own copy of the
    // replica, and writes its top_k (key, id, score) candidates into slot c of the leader's cb_routing,
    // then bumps sem_router there.
    const uint32_t router_tiles = run_router ? num_weights / tt::constants::TILE_WIDTH : 0u;
    // The serial path broadcasts the input over the expert grid and the router row as one rectangle, so its router
    // row is the expert grid's width (6 on Wormhole); the 6-expert path takes up to kRouterCores. The persistent op's
    // sharded router (below) has one candidate slot per chip instead, whatever the chip count.
    const uint32_t num_router_cores =
        run_router && persistent != nullptr
            ? router_tiles
            : std::min(!parallel_experts && run_router && !input_replicated ? GRID_X : kRouterCores, router_tiles);
    auto router_tile_count = [&](uint32_t c) {
        return router_tiles / num_router_cores + (c < router_tiles % num_router_cores ? 1u : 0u);
    };
    const uint32_t router_max_tiles = run_router ? router_tile_count(0) : 0u;
    // Wormhole's custom_mm runs high fidelity at ct_dim 1 (one column per call, as the router does) and an fp32 DEST:
    // HiFi4 logits, and fp32 scores and rankings through the top-k (cb_rout), which a sigmoid router with a large
    // correction bias needs (GLM: bias ~35, its 8th and 9th rankings ~2e-4 apart, far below bf16's spacing). Its
    // scores and rankings (2 tiles per column) must then fit the fp32 DEST's 4 tiles.
    const bool router_precise = run_router && device->arch() == tt::ARCH::WORMHOLE_B0 && 2u * router_max_tiles <= 4u;
    Buffer* router_weight_buffer = run_router ? tensor_args.router_weight->buffer() : nullptr;
    Buffer* router_bias_buffer = run_router ? tensor_args.router_bias->buffer() : nullptr;
    const uint32_t router_tile_bytes = run_router ? static_cast<uint32_t>(router_weight_buffer->page_size()) : 0u;
    // An L1 gate sits on the router cores, and cb_rw is aliased over it; a DRAM gate is streamed into
    // cb_rw in four K pieces per column (pieces stay even for custom_mm's split accumulation), so the
    // matmul starts on the first piece while the rest are still in flight.
    const bool router_gate_in_dram =
        run_router && router_weight_buffer->buffer_type() == tt::tt_metal::BufferType::DRAM;
    const uint32_t router_piece_tiles = router_gate_in_dram && k_tiles % 8u == 0 ? k_tiles / 4u : k_tiles;
    // The persistent op's router is sharded by expert over its chips (router_partial.cpp, router_reduce.cpp):
    // chip m scores the gate's tile column m, K-split over router_parts partial cores of the router row, summed
    // and top-k'd on the reducer core next to them; the route merge, the next core, merges every chip's
    // candidates. num_router_cores is then the candidate slot count, one per chip, and the router row takes
    // router_parts + 2 cores whatever the chip count: kRouterParts parts on a grid wide enough for them (Blackhole),
    // else 4 (Wormhole's 8 columns: the parts, the reducer and the merge on x 0-5, the control core and one link
    // sender after them).
    const bool sharded_router = run_router && persistent != nullptr;
    // A narrow grid (Wormhole's 8 columns) shares its last row with the control core, the reducer, the route merge and
    // one link sender per link: 4 parts with one link, 3 with two, 2 with three, 1 with four.
    const uint32_t row_links = all_reduce != nullptr ? all_reduce->num_links : 1u;
    const uint32_t narrow_router_parts = grid.x > row_links + 4u ? std::min<uint32_t>(4u, grid.x - 3u - row_links) : 1u;
    // Banked path: the grid's roles. Bank b's reader sits next to the bank's NoC endpoint (measured; banks 0 and 5
    // sit on the router row, so one row up), its second core beside it; the 8 (9 with one core a bank) x 4 helpers take
    // the next cores in row order, and the sharded router's partial cores kBankedRouterParts of the rest (K slices of
    // 16 tiles, where the router row's 3 parts take 64), so the router row keeps just the reducer and the route merge.
    constexpr uint32_t kBankedBanks = 12;
    // TT_FUSED_EXPERTS_BANK_SPLIT: the cores a bank has, each computing a slice of its columns (default 2; the host's
    // weight layout follows it: persistent_moe.py bank_split). The column router's cores leave room for one.
    const char* bank_split_env = std::getenv("TT_FUSED_EXPERTS_BANK_SPLIT");
    const char* bank_col_router_env = std::getenv("TT_FUSED_EXPERTS_COL_ROUTER");
    const uint32_t bank_split =
        bank_split_env != nullptr
            ? static_cast<uint32_t>(std::atoi(bank_split_env))
            : (bank_col_router_env != nullptr && std::string_view{bank_col_router_env} == "1" ? 1u : 2u);
    TT_FATAL(
        bank_split == 1u || bank_split == 2u,
        "TT_FUSED_EXPERTS_BANK_SPLIT is the cores a DRAM bank has, 1 or 2, got {}",
        bank_split);
    const uint32_t kBankedHelperSets = bank_split == 2u ? 8u : 9u;  // persistent.h kFeHelperSets
    const uint32_t banked_waves = tt::div_up(num_routed + 1u, kBankedHelperSets);
    // TT_FE_ROUTER_PARTS: the banked router's partial count (default 6; K slices of 192 / n tiles).
    const uint32_t kBankedRouterParts = std::getenv("TT_FE_ROUTER_PARTS") != nullptr
                                            ? static_cast<uint32_t>(std::atoi(std::getenv("TT_FE_ROUTER_PARTS")))
                                            : 6u;
    std::vector<CoreCoord> bank_cores = {
        CoreCoord{3, 7},
        CoreCoord{0, 0},
        CoreCoord{0, 4},
        CoreCoord{0, 5},
        CoreCoord{4, 0},
        CoreCoord{7, 7},
        CoreCoord{4, 1},
        CoreCoord{4, 7},
        CoreCoord{4, 6},
        CoreCoord{4, 2},
        CoreCoord{4, 4},
        CoreCoord{4, 5}};
    if (bank_split == 2u) {
        // Bank b's second core, entry 12 + b: beside the first, on the way of its bank's NoC 0 traffic.
        bank_cores.insert(
            bank_cores.end(),
            {CoreCoord{2, 7},
             CoreCoord{1, 0},
             CoreCoord{1, 4},
             CoreCoord{1, 5},
             CoreCoord{5, 0},
             CoreCoord{6, 7},
             CoreCoord{5, 1},
             CoreCoord{5, 7},
             CoreCoord{5, 6},
             CoreCoord{5, 2},
             CoreCoord{5, 4},
             CoreCoord{5, 5}});
    }
    std::vector<CoreCoord> helper_cores;
    std::vector<CoreCoord> banked_router_cores;
    std::vector<CoreCoord> banked_spare_cores;  // grid cores left idle by the banked roles
    if (banked) {
        // kFeHelperSets (persistent.h) sets of 4: one row's 9 expert slots each have their own; several rows' slots
        // take the sets in turn, in waves.
        const uint32_t num_helpers = kBankedHelperSets * 4u;
        for (uint32_t y = 0; y < GRID_Y; ++y) {
            for (uint32_t x = 0; x < GRID_X; ++x) {
                const CoreCoord c{x, y};
                if (std::find(bank_cores.begin(), bank_cores.end(), c) != bank_cores.end()) {
                    continue;
                }
                if (helper_cores.size() < num_helpers) {
                    helper_cores.push_back(c);
                } else if (sharded_router && banked_router_cores.size() < kBankedRouterParts) {
                    banked_router_cores.push_back(c);
                } else {
                    banked_spare_cores.push_back(c);
                }
            }
        }
        TT_FATAL(helper_cores.size() == num_helpers, "fused_experts banked: {} helpers do not fit", num_helpers);
        TT_FATAL(
            !sharded_router || banked_router_cores.size() == kBankedRouterParts,
            "fused_experts banked: no room for {} router parts",
            kBankedRouterParts);
    }
    const uint32_t router_parts =
        sharded_router
            ? (banked ? kBankedRouterParts : (grid.x >= kRouterParts + 2u ? kRouterParts : narrow_router_parts))
            : 0u;
    const uint32_t router_row_parts = banked ? 0u : router_parts;  // the parts on the router row
    // TT_FUSED_EXPERTS_COL_ROUTER=1 (banked): each chip scores its mesh row's experts (4 tile columns, each K-split
    // over 3 of the 12 partial cores, each column its own reducer on the router row), so the candidate exchange runs
    // only down the mesh column, among chips that take their requests from the same requester.
    const char* col_router_env = std::getenv("TT_FUSED_EXPERTS_COL_ROUTER");
    const bool col_router =
        banked && sharded_router && col_router_env != nullptr && std::string_view{col_router_env} == "1";
    constexpr uint32_t kColRouterCols = 4;
    // TT_FE_PARTS_ROUTE (default on, =0 for off; banked, one reducer): the partial cores join the router stage -- the
    // control core writes each its header, its K slice of the row (into its own cb_rin, not the replica) and its go
    // right after the route multicast, instead of their waiting for the grid's row multicast and go.
    const char* parts_route_env = std::getenv("TT_FE_PARTS_ROUTE");
    const bool parts_route = banked && sharded_router && !col_router && persistent != nullptr &&
                             !(parts_route_env != nullptr && parts_route_env[0] == '0');
    const uint32_t num_reducers = col_router ? kColRouterCols : 1u;
    // The column router's reducers take the grid's idle cores (the router row then holds the route merge, the
    // control core and the link senders); they run in the grid's stage, like the partial cores.
    TT_FATAL(
        !col_router || banked_spare_cores.size() >= kColRouterCols,
        "fused_experts: the column router needs {} idle grid cores for its reducers, found {}",
        kColRouterCols,
        banked_spare_cores.size());
    const uint32_t row_reducers = col_router ? 0u : num_reducers;
    const uint32_t router_row_cores = sharded_router ? router_row_parts + row_reducers + 1u : num_router_cores;
    // GLM-style sigmoid routers rank on score + a large correction bias (~35, its 8th and 9th rankings ~2e-4
    // apart): the sharded router then keeps fp32 from the partials (HiFi4, fp32 DEST) through the top-k.
    const bool sharded_precise = sharded_router && operation_attributes.router_sigmoid;
    CoreRangeSet router_cores;
    if (run_router) {
        TT_FATAL(
            grid.y > GRID_Y && grid.x >= router_row_cores,
            "fused_experts: router_weight needs a free grid row below its {}x{} grid for {} router cores, got "
            "num_experts {} on a {}x{} grid",
            GRID_X,
            GRID_Y,
            num_router_cores,
            num_active,
            grid.x,
            grid.y);
        TT_FATAL(
            router_max_tiles <= kRouterMaxTilesPerCore,
            "fused_experts: {} router tile columns over {} cores put {} on a core, more than the {} whose score and "
            "ranking fit DEST together",
            router_tiles,
            num_router_cores,
            router_max_tiles,
            kRouterMaxTilesPerCore);
        TT_FATAL(
            k_tiles >= 2 && k_tiles <= 256 && k_tiles % 2u == 0 &&
                (input_tile.get_height() == 1 || input_tile.get_height() == 2 || input_tile.get_height() == 4 ||
                 input_tile.get_height() == 8),
            "fused_experts: the router's custom_mm needs an even K of 2..256 tiles and a {{1, 2, 4, 8}}x32 input "
            "tile, got K {} tiles and a {}x32 tile",
            k_tiles,
            input_tile.get_height());
        router_cores = CoreRangeSet{CoreRange{{0, GRID_Y}, {router_row_cores - 1u, GRID_Y}}};
        if (persistent == nullptr) {
            const auto& nd = tensor_args.router_weight->memory_config().nd_shard_spec().value();
            TT_FATAL(
                router_gate_in_dram || (nd.grid == router_cores && nd.orientation == ShardOrientation::ROW_MAJOR &&
                                        nd.shard_distribution_strategy == ShardDistributionStrategy::ROUND_ROBIN_1D),
                "fused_experts: an L1 router_weight must be ND-sharded ROW_MAJOR ROUND_ROBIN_1D over the router "
                "cores {}, got grid {}",
                router_cores.str(),
                nd.grid.str());
        }
    }
    const uint32_t parts_per_reducer = sharded_router ? router_parts / num_reducers : 0u;
    const uint32_t router_k_slice = sharded_router ? k_tiles / parts_per_reducer : 0u;
    std::vector<CoreCoord> router_part_list;
    for (uint32_t p = 0; p < router_parts; ++p) {
        router_part_list.push_back(banked ? banked_router_cores[p] : CoreCoord{p, GRID_Y});
    }
    const CoreRangeSet router_part_cores =
        sharded_router ? CoreRangeSet(std::vector<CoreRange>(router_part_list.begin(), router_part_list.end()))
                       : CoreRangeSet{};
    const CoreCoord router_reducer{router_row_parts, GRID_Y};
    std::vector<CoreCoord> router_reducers;
    for (uint32_t j = 0; j < num_reducers; ++j) {
        router_reducers.push_back(col_router ? banked_spare_cores[j] : CoreCoord{router_row_parts + j, GRID_Y});
    }
    if (sharded_router) {
        TT_FATAL(
            router_tiles == num_router_cores && k_tiles % parts_per_reducer == 0 && router_k_slice % 2u == 0 &&
                router_parts % num_reducers == 0,
            "fused_experts: the sharded router takes {} partial cores, each an even K slice, and one candidate slot "
            "per chip (32 experts each); got {} gate tile columns over {} chips and {} K tiles",
            router_parts,
            router_tiles,
            num_router_cores,
            router_tiles,
            k_tiles);
    }
    // Without a replica the router cores take the {1,0} broadcast too, as one multicast rectangle down to
    // the router row, which therefore has to be full.
    const bool router_bcast_input = run_router && !input_replicated;
    TT_FATAL(
        !router_bcast_input || num_router_cores == GRID_X,
        "fused_experts: broadcasting the input to the router row needs it full ({} router cores on a {}-wide grid); "
        "pass the all_gather_for_matmul replica instead",
        num_router_cores,
        GRID_X);

    // Split the SwiGLU I dim across the two gather/broadcast hubs. Every SwiGLU core owns
    // `producer_cols` I-tiles, so halving the producer set splits the I dim exactly on a producer
    // boundary -- no producer ever straddles the two hubs, and the hub choice is a fixed per-core
    // property. Fewer than two producers cannot be split, so that (and a caller asking for a single
    // hub) falls back to one hub owning the whole I dim.
    const uint32_t producer_cols = parallel_experts ? i_shards_per_core : swiglu_tiles_per_core;
    // Several experts per group gather into one hub, which multicasts the whole (small) block.
    const bool split_hubs = operation_attributes.two_hub_gather && num_producers >= 2u && group_experts == 1u;
    const uint32_t hub0_producers = split_hubs ? num_producers / 2u : num_producers;
    const uint32_t num_hubs = split_hubs ? 2u : 1u;
    // hub0 owns I-tiles [0, split_col) of every expert; hub1 owns [split_col, i_tiles). With one hub
    // split_col == i_tiles, so every producer's chunk still lands on hub0.
    const uint32_t split_col = split_hubs ? hub0_producers * producer_cols : i_tiles;
    TT_FATAL(
        split_col > 0u && split_col <= i_tiles,
        "fused_experts: activation I split ({}) must be in (0, {}]",
        split_col,
        i_tiles);

    // Two-hub gather/broadcast: a block's activations are gathered onto, and multicast from, the
    // two opposite corners of the multicast rectangle -- hub0 (low I columns) and hub1 (high I
    // columns). hub1's reader is compiled onto NoC 1 so the two concurrent multicasts never share a
    // NoC (two multicast senders into one rectangle on one NoC circular-wait on overlapping path
    // reservations -- the reason matmul_decode's two-hub gather splits its senders across the NOCs).
    // On the 6-expert path the rectangle is each expert group's 2x8 column pair, so every group has
    // its own hub pair; on the 64-core path there is a single rectangle, the whole grid.
    //
    // A group's hub0 is always a hub (it is the only gather target when there is no split); hub1 is
    // only a hub when the I dim is actually split, otherwise it is an ordinary receiver and stays on
    // NOC 0 with its writer on NOC 1, exactly as before.
    auto is_hub1 = [&](const CoreCoord& c) {
        return parallel_experts ? (c.x % 2u == 1u && c.y == GRID_Y - 1u) : (c.x == GRID_X - 1u && c.y == GRID_Y - 1u);
    };
    auto is_hub0 = [&](const CoreCoord& c) {
        return parallel_experts ? (c.x % 2u == 0u && c.y == 0u) : (c.x == 0u && c.y == 0u);
    };
    auto is_active_hub1 = [&](const CoreCoord& c) { return split_hubs && is_hub1(c); };
    auto hub_role_of = [&](const CoreCoord& c) -> uint32_t {
        if (is_active_hub1(c)) {
            return 2u;
        }
        return is_hub0(c) ? 1u : 0u;
    };
    // Each core's weight slice is its gate tiles + paired up tiles per k-row.
    const uint32_t weight_slice_tiles = k_tiles * (2u * swiglu_tiles_per_core);
    // Double-buffer the weight slice so the reader can hold one expert's slice ready in L1
    // while compute consumes the previous expert's, overlapping data movement with
    // computation (see tech_reports/Saturating_DRAM_bandwidth -- "In0 and in1 shards are
    // also double buffered, to overlap the data movement with computation"). Down weights
    // reuse this CB, so it must be at least as large as the (also double-buffered) down slice.
    // This is the floor; it is rounded up below so the CB holds a whole number of slices of
    // both phases, and how many down slices it ends up holding sets the prefetch depth.
    const uint32_t min_weights_cb_bytes = 2u * weight_slice_tiles * weight_tile_bytes;

    // down weights are [I, H] per expert (TILE layout), DRAM ND-sharded into [I, H/64]
    // column blocks (one per core). Core idx owns the H output cols [idx*64, idx*64+64) ->
    // its 2 output tiles, and needs the full I (== gate_up output) contraction dim, so its
    // shard is [i_tiles, 2] tiles. All experts share one layout, so weight 0's accessor is
    // reused (the fetch indexes by shard id == this core's index).
    const auto& down0 = tensor_args.down_weights.front();
    auto* down0_buffer = down0.buffer();
    // [I, 64] = i_tiles * 2 tiles per shard; a serial core reads its S adjacent shards back to back as one slice.
    const uint32_t down_slice_tiles = i_tiles * kOutTilesPerCore * (parallel_experts ? 1u : shards_per_core);
    const uint32_t down_tile_bytes = static_cast<uint32_t>(down0_buffer->page_size());
    const uint32_t down_slice_bytes = down_slice_tiles * down_tile_bytes;
    const uint32_t down_cb_bytes = 2u * down_slice_bytes;  // double-buffered
    const tt::DataFormat down_df = datatype_to_dataformat_converter(down0.dtype());

    const tt::DataFormat gate_up_df = datatype_to_dataformat_converter(gate_up0.dtype());
    // cb_routing is raw scratch, so its declared format only has to be the 2-byte one the selection
    // inputs use (whatever is read into it).
    const tt::DataFormat routing_df =
        run_router ? tt::DataFormat::Float16_b
                   : datatype_to_dataformat_converter(
                         rank_from_scores ? tensor_args.routing_scores->dtype() : tensor_args.routing_indices->dtype());
    const tt::DataFormat out_df = datatype_to_dataformat_converter(output_tensor.dtype());
    const tt::DataFormat input_df = datatype_to_dataformat_converter(input_tensor.dtype());

    constexpr uint32_t out_elem_bytes = 4;  // uint32 expert ids (broadcast scratch)
    // The ids are one TILE page covering every token row at once (B <= 32 and top_k <= 16 both fit
    // inside a single 32x32 tile), so there is exactly one page to read. It lands in cb_routing at
    // the buffer's *aligned* page stride, so the read's L1 destination shares the alignment of the
    // DRAM page it comes from.
    const uint32_t routing_page_bytes = routing_buffer ? static_cast<uint32_t>(routing_buffer->page_size()) : 0u;
    const uint32_t routing_row_stride =
        routing_buffer ? static_cast<uint32_t>(routing_buffer->aligned_page_size()) : 0u;
    // The score row lives in its own pages (TILE: E/32 tiles of the padded tile-row; ROW_MAJOR
    // decode: one stick of E bf16), read whole and then indexed in L1 (the kernel needs at most
    // top_k scattered elements per token for the weighting, but reading pages keeps every NoC
    // transfer page-aligned). The ranking row, when it is a separate tensor, is read the same way
    // into its own region of cb_routing so the leader can scan all E columns of it.
    // The in-op router hands the leader fp32 candidates instead, so there is no score row to read.
    const uint32_t score_page_bytes = score_buffer ? static_cast<uint32_t>(score_buffer->page_size()) : 0u;
    const uint32_t score_page_stride = score_buffer ? static_cast<uint32_t>(score_buffer->aligned_page_size()) : 0u;
    const uint32_t score_pages = score_buffer ? static_cast<uint32_t>(score_buffer->num_pages()) : 0u;
    const uint32_t rank_page_bytes = ranking_buffer ? static_cast<uint32_t>(ranking_buffer->page_size()) : 0u;
    const uint32_t rank_page_stride = ranking_buffer ? static_cast<uint32_t>(ranking_buffer->aligned_page_size()) : 0u;
    const uint32_t rank_pages = ranking_buffer ? static_cast<uint32_t>(ranking_buffer->num_pages()) : 0u;
    const bool ranking_is_rm =
        rank_from_scores && tensor_args.ranking_scores->layout() == tt::tt_metal::Layout::ROW_MAJOR;
    const uint32_t top_k = operation_attributes.top_k;
    // topk emits uint16 ids; ttnn.embedding can only gather from a bfloat16 table, so a
    // table-driven router delivers the same ids as bf16 (exact below 256). Both are 2-byte
    // elements in the same tile geometry -- only the decode differs.
    const bool index_is_bf16 = tensor_args.routing_indices.has_value() &&
                               tensor_args.routing_indices->dtype() == tt::tt_metal::DataType::BFLOAT16;
    // cb_bcast carries the compacted expert ids (num_weights uint32, ascending hit ids padded
    // with the sentinel) followed by the active experts' routing weights (num_active * batch fp32
    // bit patterns, hit-major then token row), broadcast to every core in one multicast. The persistent
    // op appends the hits' gate_up then down addresses, which change with the layer.
    const uint32_t bcast_page_bytes =
        (num_weights + num_active * batch + (persistent != nullptr ? 2u * num_active : 0u)) * out_elem_bytes;

    // Activation tiles: one 32-wide compute tile per K-slice. TILE tensors already page that
    // way (page == tile). ROW_MAJOR decode is a stick of H bf16; each 32-wide chunk is a 1x32
    // tile, so a source page may hold several compute tiles (the full stick, or a width shard).
    // A replicated input is not read through its accessor at all -- cb_input is aliased straight
    // over the per-core L1 shard, so the shard has to be exactly the tiles it backs.
    const uint32_t input_df_tile_bytes = input_tile.get_tile_size(input_df);
    const uint32_t input_page_size = input_df_tile_bytes;
    const uint32_t input_num_pages = k_tiles;
    uint32_t src_tiles_per_page = 1u;
    // Restriped rows: a row's 32-column chunk is 64 bytes of bf16. The writer reads a replica's rows
    // in place at the shard's page stride; DRAM rows are staged `stage_chunk_tiles` chunks at a time,
    // double-buffered, because a DRAM read must keep 64-byte alignment that a 32-byte face row lacks.
    constexpr uint32_t kRowChunkBytes = tt::constants::TILE_WIDTH * 2u;
    constexpr uint32_t kStageBytes = 16u * 1024u;
    const uint32_t input_row_stride = rm_rows ? static_cast<uint32_t>(input_buffer->aligned_page_size()) : 0u;
    const uint32_t stage_chunk_tiles = std::clamp<uint32_t>(kStageBytes / (2u * batch * kRowChunkBytes), 1u, k_tiles);
    // Two slots plus the slack that lets the writer round the base up to the DRAM read alignment.
    const uint32_t stage_cb_bytes = 2u * batch * stage_chunk_tiles * kRowChunkBytes + 64u;
    if (rm_rows) {
        TT_FATAL(
            input_row_stride >= k_tiles * kRowChunkBytes,
            "fused_experts: ROW_MAJOR input page ({} B) must hold a whole {}-column row",
            input_row_stride,
            k_tiles * tt::constants::TILE_WIDTH);
    } else if (input_replicated) {
        const auto& in_shard = input_tensor.memory_config().shard_spec().value();
        const uint64_t shard_bytes =
            static_cast<uint64_t>(in_shard.shape[0]) * in_shard.shape[1] * input_tensor.element_size();
        TT_FATAL(
            shard_bytes == static_cast<uint64_t>(input_num_pages) * input_page_size,
            "fused_experts: replicated input shard ({}x{} x {} B = {} B) must be exactly the {} compute "
            "tiles of {} B that cb_input is aliased over ({} B)",
            in_shard.shape[0],
            in_shard.shape[1],
            input_tensor.element_size(),
            shard_bytes,
            input_num_pages,
            input_page_size,
            static_cast<uint64_t>(input_num_pages) * input_page_size);
    } else {
        const uint32_t src_page_bytes = static_cast<uint32_t>(input_buffer->page_size());
        TT_FATAL(
            src_page_bytes >= input_df_tile_bytes && src_page_bytes % input_df_tile_bytes == 0,
            "fused_experts: input page size {} must be a multiple of the {}-byte compute tile",
            src_page_bytes,
            input_df_tile_bytes);
        src_tiles_per_page = src_page_bytes / input_df_tile_bytes;
    }

    // Output compute tiles match the input tile. TILE DRAM pages are one tile; ROW_MAJOR pages
    // may pack several 1x32 faces (a shard stick or the full H row). Restriped rows are written back
    // one 32-column row chunk at a time, so there the unit a page is counted in is that chunk.
    const uint32_t out_tile_bytes = input_tile.get_tile_size(out_df);
    const uint32_t dst_unit_bytes = rm_rows ? kRowChunkBytes : out_tile_bytes;
    const uint32_t dst_page_bytes = static_cast<uint32_t>(out_buffer->page_size());
    // The persistent op never writes its output through pages (its partials go to the senders' staging), and a
    // several-row partial's ROW_MAJOR pages are rows, not tiles.
    TT_FATAL(
        persistent != nullptr || (dst_page_bytes >= dst_unit_bytes && dst_page_bytes % dst_unit_bytes == 0),
        "fused_experts: output page size {} must be a multiple of the {}-byte compute tile",
        dst_page_bytes,
        dst_unit_bytes);
    const uint32_t dst_tiles_per_page = persistent != nullptr ? 1u : dst_page_bytes / dst_unit_bytes;
    TT_FATAL(
        !rm_rows || k_tiles % dst_tiles_per_page == 0,
        "fused_experts: ROW_MAJOR output pages ({} columns) must tile its {}-column rows",
        dst_tiles_per_page * tt::constants::TILE_WIDTH,
        k_tiles * tt::constants::TILE_WIDTH);

    // The gathered activation is stored as Bfp8_b (not bf16) to keep the resident
    // [num_active, I] block -- the dominant L1 consumer -- within the L1 budget. The SwiGLU
    // output (cb_out) is packed in the same format so the writer can scatter it byte-for-byte
    // into the leader's cb_act, and the down matmul reads it as its bf8 in0 (paired with the
    // bf4 down weights). The down output stays bf16 to match the DRAM output tensor.
    // Sized from the input tile: tiny-tile bfp8 is now supported by tt-llk, so a (tile_h, 32)
    // bfp8 tile packs to input_tile.get_tile_size(Bfp8_b) bytes (num_faces * face_r_dim * 16 +
    // num_faces * 16 exponent bytes for the block-float format).
    // The expert matmuls use matmul_decode's custom_mm (LoFi, 16-bit DEST) on Blackhole whenever the
    // input tile is one it takes ({1, 2, 4, 8} x 32); taller batch tiles keep matmul_tiles at HiFi4 in
    // fp32 DEST. custom_mm unpacks in0 face by face at a plain datum stride, so the down matmul's
    // activation must then be bf16 -- at those heights no bigger than bf8 at 1 row, under 2x at 8.
    // Wormhole runs the Wormhole custom_mm port (no split accumulators) the same way; TT_FUSED_EXPERTS_WH_CUSTOM_MM=0
    // keeps matmul_tiles there.
    const char* wh_custom_mm_env = std::getenv("TT_FUSED_EXPERTS_WH_CUSTOM_MM");
    const bool custom_mm_arch =
        device->arch() == tt::ARCH::BLACKHOLE ||
        (device->arch() == tt::ARCH::WORMHOLE_B0 && !(wh_custom_mm_env != nullptr && wh_custom_mm_env[0] == '0'));
    const bool expert_custom_mm = custom_mm_arch && input_df == tt::DataFormat::Float16_b &&
                                  (input_tile_h == 1 || input_tile_h == 2 || input_tile_h == 4 || input_tile_h == 8);
    const tt::DataFormat act_df = expert_custom_mm ? tt::DataFormat::Float16_b : tt::DataFormat::Bfp8_b;
    const uint32_t act_tile_bytes = input_tile.get_tile_size(act_df);
    // The persistent op built for several-row blocks runs one-row requests natively (in 1x32 tiles, through the
    // tile-shaped CBs' one-row aliases) unless DEEPSEEK_V41_MOE_NATIVE_ONE_ROW=0 (the padded mode: a one-row request
    // rides row 0 of a block). See kernels/persistent.h kFeOneRowCbOffset.
    const bool native_one_row = persistent != nullptr && batch > 1u && persistent_moe_native_one_row();
    TT_FATAL(
        !(native_one_row && sharded_precise),
        "fused_experts: the fp32 sigmoid router runs one-row requests in the block's tiles; set "
        "DEEPSEEK_V41_MOE_NATIVE_ONE_ROW=0");
    constexpr uint32_t kOneRowCbOffset = 32;
    TT_FATAL(
        !native_one_row || (expert_custom_mm && act_df == tt::DataFormat::Float16_b && input_df == act_df),
        "fused_experts: native one-row requests need the bf16 custom_mm path (DEEPSEEK_V41_MOE_NATIVE_ONE_ROW=0 runs "
        "them padded)");
    auto add_native_one_row_defines = [&](KernelDescriptor& kernel) {
        const tt::tt_metal::Tile one_row({1u, tt::constants::TILE_WIDTH});
        kernel.defines.emplace_back("FE_NATIVE_ONE_ROW", "1");
        kernel.defines.emplace_back("FE_BLOCK_ROWS", std::to_string(batch) + "u");
        kernel.defines.emplace_back("FE_ONE_ROW_ACT_TILE_BYTES", std::to_string(one_row.get_tile_size(act_df)) + "u");
        kernel.defines.emplace_back("FE_ONE_ROW_OUT_TILE_BYTES", std::to_string(one_row.get_tile_size(out_df)) + "u");
        kernel.defines.emplace_back(
            "FE_ONE_ROW_SCALAR_TILE_BYTES", std::to_string(one_row.get_tile_size(tt::DataFormat::Float16_b)) + "u");
    };

    // SwiGLU clamp limit, passed to the compute kernel as a bit-cast float (the kernel
    // derives -limit internally).
    const uint32_t limit_bits = std::bit_cast<uint32_t>(operation_attributes.swiglu_limit);

    // cb_routing is the {0,0} sender's private scratch for turning the routing input into the
    // cb_bcast id/weight list: the single id page (only when the router's ids are the selection
    // source), then the score tile row, then -- when the ranking row is a different tensor -- the
    // ranking tile row the top-k scan walks, then the selection scratch: a num_weights-bit "was
    // this expert selected" bitmap, a num_weights-entry uint16 table mapping an expert id to its
    // position in the compacted hit list, and the batch's decoded ids. All of those are O(E) or
    // O(B*k) and too large for the RISC's stack, so they are carved out of this CB instead.
    const uint32_t score_l1_offset = align_up_32(routing_row_stride);
    // End of the score row's region. The ranking row, when it is a SEPARATE tensor, is placed right
    // after it, and the selection scratch always follows BOTH regions.
    //
    // The scratch must not overlap the score row even when ranking and weighting are the same
    // buffer: that row is the ranking path's input, scanned element by element while the bitmap /
    // rank table / sel_ids are written, so putting the scratch at the score region's own offset
    // (which is 0 whenever there is no ids tensor to push it back) would corrupt the row as it is
    // being read and overflow the undersized CB. When the two collapse to one region, the scratch
    // simply starts past that one region.
    const uint32_t score_region_end = score_l1_offset + score_pages * score_page_stride;
    const uint32_t rank_l1_offset = ranking_is_scores ? score_l1_offset : align_up_32(score_region_end);
    const uint32_t ranking_region_bytes = (rank_from_scores && !ranking_is_scores) ? rank_pages * rank_page_stride : 0u;
    const uint32_t scratch_l1_offset = align_up_32(score_region_end + ranking_region_bytes);
    const uint32_t bitmap_bytes = align_up_32(((num_weights + 31u) / 32u) * 4u);
    const uint32_t rank_bytes = align_up_32(num_weights * 2u);
    const uint32_t scratch_bytes = bitmap_bytes + rank_bytes + align_up_32(batch * top_k * 2u);
    // The router cores' candidate slots follow the scratch: top_k (order key, id, fp32 score) words
    // per core. cb_routing then also spans the router cores, at the same address, so each one stages
    // its slot locally and writes it to the leader's copy.
    const uint32_t router_cand_offset = (scratch_l1_offset + scratch_bytes + 63u) & ~63u;
    // The persistent op's several rows: each row's top_k in turn.
    const uint32_t router_cand_slot_bytes = run_router ? fused_experts_cand_slot_bytes(batch, top_k) : 0u;
    const uint32_t routing_used_bytes =
        run_router ? router_cand_offset + num_router_cores * router_cand_slot_bytes : scratch_l1_offset + scratch_bytes;
    // The persistent leader reads the layer's E gate_up then E down addresses here (a DRAM read, so
    // 64-byte aligned).
    const uint32_t addr_table_offset = (routing_used_bytes + 63u) & ~63u;
    const uint32_t routing_cb_bytes =
        std::max<uint32_t>(persistent != nullptr ? addr_table_offset + 2u * num_weights * 4u : routing_used_bytes, 32u);
    const uint32_t bcast_cb_bytes = std::max<uint32_t>(align_up_32(bcast_page_bytes), 32u);
    const uint32_t input_cb_bytes = input_num_pages * input_page_size;
    // Double-buffer the matmul output so compute can run ahead of the writer. Each core
    // produces swiglu_tiles_per_core SwiGLU output tiles (its slice of the I dim) per expert.
    // cb_out holds the bf8 SwiGLU activation (== act_df) so the writer can scatter it
    // directly into cb_act.
    // A shared-expert core pushes one more SwiGLU tile behind its routed ones.
    const uint32_t out_cb_bytes =
        parallel_experts ? (i_shards_per_core * swiglu_tiles_per_core + (has_shared ? 1u : 0u)) * act_tile_bytes
                         : 2u * swiglu_tiles_per_core * act_tile_bytes;
    // Matmul staging buffer (fp32 for full precision before the SwiGLU SFPU pass, bf16 under custom_mm,
    // whose DEST is 16-bit anyway): phase 1 stages 2*swiglu_tiles_per_core tiles (gate | up) and phase 2
    // reuses it for the kOutTilesPerCore down-matmul tiles, so it is sized for whichever is larger. The
    // DEST tile the matmul produces has in0's face_r_dim (== the input tile's), so a pack writes
    // input_tile_hw datums per tile -- tiny at tiny input heights, full-sized at 32.
    // The Wormhole custom_mm keeps no split accumulators, so it accumulates in an fp32 DEST like matmul_tiles (a 16-bit
    // DEST over K = 192 tiles inflated the output ~16%); Blackhole's split-acc finalize needs the 16-bit one.
    const bool custom_mm_fp32_dest = expert_custom_mm && device->arch() == tt::ARCH::WORMHOLE_B0;
    const bool fp32_mm = !expert_custom_mm || custom_mm_fp32_dest;
    const tt::DataFormat mm_df = fp32_mm ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;
    const uint32_t mm_tile_bytes = input_tile_hw * (fp32_mm ? 4u : 2u);
    // Serial down block: serial_out_tiles (2S) tiles -- the core's S adjacent 64-column H slices in one DEST block.
    const uint32_t serial_out_tiles = parallel_experts ? kOutTilesPerCore : shards_per_core * kOutTilesPerCore;
    const uint32_t mm_cb_bytes = std::max(2u * swiglu_tiles_per_core, serial_out_tiles) * mm_tile_bytes;
    // The serial down block's 2S tiles share one DEST acquire (4 fp32 tiles in half-sync), and only the matmul_tiles
    // path indexes S shards; custom_mm (Blackhole), whose grid always fits S == 1, and the fused all-reduce /
    // persistent epilogues (6-expert path) are left on one shard per core.
    TT_FATAL(
        parallel_experts || shards_per_core == 1u || (all_reduce == nullptr && serial_out_tiles <= 4u),
        "fused_experts: {} down shards per core (H = {} on a {}x{} grid) need no fused all-reduce, and at most 4 "
        "output tiles per core (custom_mm runs one block per shard)",
        shards_per_core,
        num_weight_shards * kOutTilesPerCore * tt::constants::TILE_WIDTH,
        grid.x,
        grid.y);

    // Gathered activation: ONE BLOCK of experts ([experts_block, B, I] == experts_block * i_tiles
    // tiles) per slot. Filled by the gather on {0,0} (the block's chunks) and by the block's
    // broadcast on every other core, then consumed by the down matmul for the block's experts.
    // Sized for a whole block so the down phase needs no per-expert synchronization.
    //
    // NOTE: this is the dominant L1 consumer -- act_slots * experts_block * i_tiles * act_tile_bytes
    // bytes on EVERY core (e.g. experts_block=6, I=2048 -> 6*64*1088 = 408 KB per slot) -- and it is
    // the reason experts_block exists: it, not num_active, is what has to fit, so the op can run far
    // more experts than L1 could hold at once by streaming them through in blocks. The batch rides
    // along inside each tile and costs nothing here: what bounds a block is the number of DISTINCT
    // experts in it, not the token count.
    // The 6-expert path's single block also holds the group's shared-expert tiles after its routed
    // ones (shared_slots is 0 without a shared expert).
    const uint32_t act_cb_bytes =
        act_slots * (std::max(experts_block, group_experts) * i_tiles + shared_slots) * act_tile_bytes;
    // Per-core down output: the single accumulated [B, H] output tile-row slice (kOutTilesPerCore
    // tiles), double-buffered.
    // Several experts per group (several-row requests): each H-slice's shared and per-expert terms apart, [shared |
    // expert 0 | ...] (see the compute kernel's per-row exact reduce).
    const uint32_t slice_block_tiles = (1u + group_experts) * kOutTilesPerCore;
    const uint32_t down_out_tiles = !parallel_experts    ? serial_out_tiles
                                    : group_experts > 1u ? shards_per_core * slice_block_tiles
                                                         : shards_per_core * kOutTilesPerCore;
    const uint32_t down_out_cb_bytes = (parallel_experts ? 1u : 2u) * down_out_tiles * out_tile_bytes;
    // Routing-weight tiles (one per expert in the current block) for the bf16 multiply that scales
    // each expert's down output before accumulation. Built per core by the reader, once per block:
    // row b of a tile holds that expert's routing weight for token b, splatted across the row, so one
    // elementwise multiply applies every token's own weight. Rows past `batch` are zero. Held per
    // block rather than for all experts because at a full 32-token disjoint batch the whole set would
    // be hundreds of KB, and the source weights stay resident in cb_bcast anyway.
    const tt::DataFormat scalar_df = tt::DataFormat::Float16_b;
    const uint32_t scalar_tile_bytes = input_tile.get_tile_size(scalar_df);
    const uint32_t rscalar_cb_bytes = std::max(experts_block, group_experts) * scalar_tile_bytes;
    // Per-core running accumulator for the weighted down-output sum (kOutTilesPerCore tiles),
    // double-buffered so the compute kernel can ping-pong the partial sum across experts.
    const uint32_t acc_tiles = parallel_experts ? shards_per_core * kOutTilesPerCore : serial_out_tiles;
    const uint32_t acc_cb_bytes = (parallel_experts ? 1u : 2u) * acc_tiles * out_tile_bytes;
    // Per-core staging for one expert's weighted down output. Serial: kOutTilesPerCore tiles,
    // double-buffered. Parallel: shards_per_core * 2 tiles for the reduce ping-pong.
    // Several experts per group: a producer holds each expert's routed-split partial (2 tiles) in its own slot.
    const uint32_t wtmp_cb_bytes =
        std::max((parallel_experts ? 1u : 2u) * acc_tiles, group_experts * kOutTilesPerCore) * out_tile_bytes;
    // Group-0 reduce scratch: the other (num_expert_groups-1) groups unicast their H-slice here.
    // Allocated on every core so L1 addresses match; unused on non-root groups.
    // Several experts per group: a slice's folder (group s's core of a down slot folds its H-slice s) takes every
    // group's block for it, its own included.
    const uint32_t reduce_cb_bytes = !parallel_experts ? std::max(32u, out_tile_bytes)
                                     : group_experts > 1u
                                         ? fused_experts_fold_slices(shards_per_core, num_expert_groups) *
                                               num_expert_groups * slice_block_tiles * out_tile_bytes
                                         : (num_expert_groups - 1u) * acc_tiles * out_tile_bytes;

    // Each fetch pulls a whole slice in one contiguous NoC read into the CB's write pointer, so
    // the weight CB must be a whole number of slices for BOTH phases -- otherwise a read
    // straddles the wrap and runs off the end of the buffer. Size it in units of the
    // lcm(gate_up, down) slice.
    const uint32_t gate_up_slice_bytes = weight_slice_tiles * weight_tile_bytes;
    const uint32_t slice_unit_bytes = std::lcm(gate_up_slice_bytes, down_slice_bytes);
    const uint32_t lcm_weights_cb_bytes =
        (min_weights_cb_bytes + slice_unit_bytes - 1u) / slice_unit_bytes * slice_unit_bytes;

    // Down slices a receiver fetches *before* the gather/broadcast barrier, to keep DRAM busy
    // through it. Profiling showed cores idling tens of microseconds in the barrier with DRAM
    // doing nothing, while the weight reads themselves already run close to the DRAM roofline;
    // the down weights depend only on the expert ids, which every core already has, so fetching
    // them early is always legal.
    //
    // The depth is what the weight CB holds minus one. The spare slot is a liveness requirement:
    // compute cannot drain a down slice until the activation broadcast lands, and the broadcast
    // is only published to compute by the reader itself once it is past the barrier, so a reader
    // that filled the CB would block in reserve_back forever. Going deeper than this by enlarging
    // the CB measured *slower* (308 us vs 296 us at num_active=6): the extra pre-barrier read
    // traffic competes with the leader's activation multicast, which gates every core.
    // Pages each phase reserves in the shared weight CB per slice. Unblocked, the two phases are
    // separated by the single sync and each fills the CB starting from a slice-aligned pointer, so
    // each reserves exactly its own slice -- which is what packs four down slices into the CB and
    // gives the prefetch below its depth. Blocked, the phases ALTERNATE in that CB (block j's down
    // slices are followed by block j+1's gate_up slices), and a pointer left mid-CB by one phase can
    // sit closer to the end than the other phase's slice is long -- whose single contiguous NoC read
    // would then run off the end. Reserving a uniform stride for both phases keeps the pointer at a
    // multiple of the larger slice, which the CB size is a multiple of, so no read can ever straddle
    // the wrap. The unused tail of a padded slot costs nothing but prefetch depth.
    const uint32_t weight_slot_tiles = std::max(weight_slice_tiles, down_slice_tiles);
    //
    // When the slice sizes share few factors (18 gate/up cores: i_tiles=18 -> lcm(320, 36) tiles),
    // rounding up to their lcm would overflow L1. The CB is then two gate_up slices. Unblocked, the
    // down phase starts at a multiple of the gate_up slice, so its stride is padded up to the
    // smallest divisor of the gate_up slice that holds a down slice. Blocked, both use the larger slice.
    const bool blocked = num_blocks > 1u;
    const bool lcm_fits = lcm_weights_cb_bytes <= 2u * min_weights_cb_bytes;
    const bool uniform_stride = blocked || (!lcm_fits && down_slice_tiles > weight_slice_tiles);
    uint32_t down_stride_tiles = down_slice_tiles;
    if (!uniform_stride && !lcm_fits) {
        while (weight_slice_tiles % down_stride_tiles != 0u) {
            ++down_stride_tiles;
        }
    }
    // Serial path: an expert's gate_up slice streams in two K-halves through three half-slice slots,
    // which the down slices share at the same stride. That is 3/4 of two whole slices (at V4.1,
    // D = 5120, a whole slice is 180 KB, and the multi-row decode's L1 buffers sit right above the
    // CBs) and keeps the reader 1.5 slices ahead rather than one. The kernels read the split off
    // the reserve: a gate_up reserve below the slice is one of slice / reserve pieces.
    const uint32_t half_slice_tiles = weight_slice_tiles / 2u;
    const bool split_gate_up = !parallel_experts && k_tiles % 2u == 0u && half_slice_tiles >= down_slice_tiles;
    constexpr uint32_t kSplitWeightSlots = 3;
    const uint32_t weights_cb_bytes =
        split_gate_up ? kSplitWeightSlots * half_slice_tiles * weight_tile_bytes
                      : (lcm_fits ? lcm_weights_cb_bytes : 2u * weight_slot_tiles * weight_tile_bytes);
    // 6-expert path: a producer's one slice per I-shard is also pushed in K-pieces, so its matmul
    // runs behind the read instead of after the last byte (the whole-slice wait left ~13 us of
    // compute after the read at TP12). The pieces tile the slice, so the down phase still starts
    // slice-aligned.
    // As many pieces as the weight has K-shards when they split evenly (each piece then one shard, on one bank), else
    // 4.
    const uint32_t kParallelGateUpPieces =
        gate_up_k_shards > 4u && gate_up_k_shards % 2u == 0u && k_tiles % gate_up_k_shards == 0u ? gate_up_k_shards
                                                                                                 : 4u;
    const bool parallel_pieces = parallel_experts && !uniform_stride && k_tiles % kParallelGateUpPieces == 0u;
    const uint32_t gate_up_reserve_tiles = split_gate_up ? half_slice_tiles
                                           : parallel_pieces
                                               ? weight_slice_tiles / kParallelGateUpPieces
                                               : (uniform_stride ? weight_slot_tiles : weight_slice_tiles);
    const uint32_t down_reserve_tiles =
        split_gate_up ? half_slice_tiles : (uniform_stride ? weight_slot_tiles : down_stride_tiles);

    // The routed gate_up, K-split: each producer's I-tile slice (its [K, 2] gate | up, kParallelGateUpPieces K-pieces)
    // is read and multiplied half by the producer (local core c, the even column) and half by its partner (local core
    // cores_per_expert / 2 + c, the odd column of the same row), which sends its 2 partial tiles into the producer's
    // cb_wtmp (counted on sem_shared_part). Six producers alone, stacked in one column, read the group's 1.1 MB at
    // 7-23 GB/s each and set the end of phase 1.
    constexpr uint32_t kRoutedSplit = 2;
    const uint32_t routed_split =
        parallel_experts && cores_per_expert == 2u * kGridY && i_shards_per_core == 1u && swiglu_tiles_per_core == 1u &&
                num_producers < kGridY && parallel_pieces && kParallelGateUpPieces % kRoutedSplit == 0u &&
                gate_up_k_shards % kRoutedSplit == 0u && kOutTilesPerCore * out_tile_bytes <= wtmp_cb_bytes &&
                (!has_shared || shared_first_local + 2u <= kGridY)
            ? kRoutedSplit
            : 1u;
    // The shared expert's gate_up, K-split: where a group owns one shared I-tile, kSharedSplit cores from
    // shared_first_local on (non-producers, idle while the router runs) each read and multiply a K-range of its
    // [K, 2] shard; the first of them, the aggregator, sums the others' 2 partial tiles (written into its cb_wtmp,
    // counted on sem_shared_part) and runs the SwiGLU. One core alone reads at its own NoC's rate, ~28 GB/s.
    // With the routed split on, the partners take the odd column, so the shared parts stay in the even one: 2.
    const uint32_t kSharedSplit = routed_split > 1u ? 2u : 4u;
    constexpr bool kSharedSplitEnabled = true;
    const uint32_t shared_split = kSharedSplitEnabled && has_shared && parallel_experts && shared_slots == 1u &&
                                          cores_per_expert == 2u * kGridY && shared_first_local == num_producers &&
                                          shared_first_local + kSharedSplit < cores_per_expert &&
                                          k_tiles % (kSharedSplit * shared_chunk_k) == 0u &&
                                          (kSharedSplit - 1u) * kOutTilesPerCore * out_tile_bytes <= wtmp_cb_bytes
                                      ? kSharedSplit
                                      : 1u;

    // The serial path's gate_up, K-split: with fewer SwiGLU producers than cores (a TP-sliced I: 8 of 48 at TP8),
    // producer p's [K, 2] slice is read and multiplied in kspl K-parts by cores p, p + P, ..., p + (kspl - 1) P;
    // parts past the first send their fp32 [gate | up] partial into the producer's cb_kpart (two expert slots, opened
    // per expert on sem_kfree, counted on sem_kpart), which its compute adds before the SwiGLU. A producer alone
    // multiplies the whole K=H at ~14 us per expert (32-row tiles at TP8): ~60% of the op.
    // TT_FUSED_EXPERTS_KSPLIT=1 turns it off; a number caps it.
    uint32_t kspl = 1u;
    if (!parallel_experts && persistent == nullptr && all_reduce == nullptr && num_producers > 0u &&
        swiglu_tiles_per_core == 1u) {
        kspl = serial_cores / num_producers;
        if (const char* env = std::getenv("TT_FUSED_EXPERTS_KSPLIT")) {
            kspl = std::min<uint32_t>(kspl, static_cast<uint32_t>(std::max(1, std::atoi(env))));
        }
        while (kspl > 1u &&
               (k_tiles % kspl != 0u || (k_tiles / kspl) * 2u * swiglu_tiles_per_core > gate_up_reserve_tiles)) {
            --kspl;
        }
    }

    // Only the current block's down slices can be prefetched: compute consumes them in block order,
    // so going past the block would stall the reader before its next gather.
    const uint32_t down_slots = weights_cb_bytes / (down_reserve_tiles * down_tile_bytes);
    uint32_t down_prefetch = std::min(
        parallel_experts ? shards_per_core * group_experts : experts_block, down_slots > 1u ? down_slots - 1u : 0u);
    // Profiling aid: cap the down prefetch (TT_FUSED_EXPERTS_DEBUG_DOWN_PREFETCH=n).
    if (const char* v = std::getenv("TT_FUSED_EXPERTS_DEBUG_DOWN_PREFETCH"); v != nullptr && v[0] != '\0') {
        down_prefetch = std::min<uint32_t>(down_prefetch, static_cast<uint32_t>(std::atoi(v)));
    }

    // CB reuse: the gather/broadcast sync is a hard barrier between Phase 1 (gate_up) and Phase 2
    // (down) of a block, so Phase-1 buffers are dead during Phase 2 and can host Phase-2 buffers in
    // the same L1 (across blocks the two just alternate in it, each waiting on the other's pages
    // through the CB's own flow control) -- but ONLY when both share the same producer->consumer
    // (a CB index with two different producers/consumers corrupts its page-sync counters) AND
    // the same page size (a shared-region CB's total size must be divisible by every page size).
    //   - down weights reuse cb_weights: both reader -> compute, both Bfp4_b same page, and the
    //     gate_up weight CB is already >= the down weight slice, so it is reused in place.
    //   - the down output keeps its own CB (see cb_down_out below): it is compute -> writer (so
    //     it cannot share any reader -> compute buffer) and bf16, while the only compute ->
    //     writer buffer (cb_out) is act_df, so neither constraint is satisfiable.
    TT_FATAL(
        gate_up_df == down_df && weight_tile_bytes == down_tile_bytes && weights_cb_bytes >= down_cb_bytes,
        "fused_experts: down weights reuse cb_weights, which requires a matching Bfp4_b format/page "
        "and a gate_up weight CB at least as large as the down weight slice");

    // Core sets: full grid, the two senders {0,0} (expert ids) and {1,0} (activations),
    // and the 62 receivers.
    const CoreCoord sender{0, 0};
    const CoreCoord input_sender{1, 0};
    const CoreRange all_range({0, 0}, {GRID_X - 1, GRID_Y - 1});
    const CoreRangeSet all_cores{all_range};
    const CoreRangeSet input_cores = router_bcast_input ? all_cores.merge(router_cores) : all_cores;
    const CoreRangeSet input_sender_set{CoreRange{input_sender, input_sender}};
    // The persistent op runs the route merge a row ahead of the grid, on the last router core's free DM
    // processor (see compute_expert_ids.cpp, FE_ROUTE_STAGE); {0,0} is then a plain receiver and hub0.
    const CoreCoord route_merge{router_row_cores - 1u, GRID_Y};
    const CoreRangeSet sender_set{CoreRange{sender, sender}};
    const CoreRangeSet route_merge_set{CoreRange{route_merge, route_merge}};
    const CoreRangeSet ids_cores = persistent != nullptr ? all_cores.merge(route_merge_set) : all_cores;
    // Receivers = full grid minus {0,0} and {1,0}: row 0 (x=2..7) plus rows 1..7 (all x); {0,0} too
    // in the persistent op.
    const CoreRangeSet grid_receivers{std::vector<CoreRange>{
        CoreRange{{2, 0}, {GRID_X - 1, 0}},
        CoreRange{{0, 1}, {GRID_X - 1, GRID_Y - 1}},
    }};
    const CoreRangeSet receiver_cores = persistent != nullptr ? grid_receivers.merge(sender_set) : grid_receivers;

    // Collect the grid cores satisfying `want` as row-wise contiguous runs, so the kernel
    // descriptors stay a handful of ranges rather than one per core.
    auto cores_where = [&](auto&& want) {
        std::vector<CoreRange> ranges;
        for (uint32_t y = 0; y < GRID_Y; ++y) {
            uint32_t run_start = GRID_X;
            for (uint32_t x = 0; x <= GRID_X; ++x) {
                const bool in = x < GRID_X && want(CoreCoord{x, y});
                if (in && run_start == GRID_X) {
                    run_start = x;
                } else if (!in && run_start != GRID_X) {
                    ranges.emplace_back(CoreCoord{run_start, y}, CoreCoord{x - 1, y});
                    run_start = GRID_X;
                }
            }
        }
        return CoreRangeSet(ranges);
    };
    // The receiver reader splits by NOC: hub1 (when the I dim is split) runs on NoC 1 so its
    // activation multicast does not share a NoC with hub0's; every other receiver stays on NoC 0.
    const CoreRangeSet receiver_noc0_cores =
        cores_where([&](const CoreCoord& c) { return receiver_cores.contains(c) && !is_active_hub1(c); });
    const CoreRangeSet receiver_hub1_cores =
        cores_where([&](const CoreCoord& c) { return receiver_cores.contains(c) && is_active_hub1(c); });
    // A core's writer takes the DM processor its reader does not use, on the NoC its reader does not
    // use: {1,0}'s reader is NoC 1 (writer NoC 0), hub1's reader is NoC 1 (writer NoC 0, with the
    // writer moving to RISCV_1), and every other core's reader is NoC 0 (writer NoC 1).
    const CoreRangeSet writer_hub1_cores = receiver_hub1_cores;
    const CoreRangeSet writer_noc1_cores =
        cores_where([&](const CoreCoord& c) { return !(c == input_sender) && !is_active_hub1(c); });
    const CoreRangeSet writer_noc0_cores{CoreRange{input_sender, input_sender}};

    ProgramDescriptor desc;

    // Two broadcast-ready semaphores on ALL cores: expert ids ({0,0}) and activations ({1,0}).
    constexpr uint32_t sem_id = 0;
    constexpr uint32_t sem_input_id = 1;
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = sem_id,
        .core_type = CoreType::WORKER,
        .core_ranges = ids_cores,
        .initial_value = 0,
    });
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = sem_input_id,
        .core_type = CoreType::WORKER,
        .core_ranges = input_cores,
        .initial_value = 0,
    });
    // Down-phase semaphores (all on {0,0}, but allocated on every core for a uniform id).
    // Within a block cb_act holds every expert's activation at once and is never reused, so a block
    // needs no per-expert back-pressure -- just these two, both counting monotonically across blocks
    // so no core ever has to reset them (which would race with a peer still reading the old value):
    //   sem_gather : SwiGLU cores bump it after scattering each expert's activation chunk to {0,0};
    //                {0,0} waits for the running total, num_producers chunks per expert processed so
    //                far (plus one bump per block from any non-producer core, which has no chunk to
    //                send but must still report that its cb_act slot is free).
    //   sem_bcast  : {0,0} sets it to the number of blocks it has broadcast; every core waits for
    //                its block's value.
    constexpr uint32_t sem_gather_id = 2;
    constexpr uint32_t sem_bcast_id = 3;
    constexpr uint32_t sem_reduce_id = 4;
    for (uint32_t s : {sem_gather_id, sem_bcast_id, sem_reduce_id}) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = s,
            .core_type = CoreType::WORKER,
            .core_ranges = all_cores,
            .initial_value = 0,
        });
    }
    // sem_shared_part: on a group's shared aggregator, one bump per partial that has landed (see shared_split). Id 10
    // is otherwise only the control core's, outside the grid.
    constexpr uint32_t sem_shared_part_id = 10;
    if (shared_split > 1u || routed_split > 1u) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_shared_part_id,
            .core_type = CoreType::WORKER,
            .core_ranges = all_cores,
            .initial_value = 0,
        });
    }
    // Several experts per group (persistent): the route merge's weights, sent after the ids, counted per iteration on
    // the grid's writers (FE_SEM_WEIGHTS).
    constexpr uint32_t sem_weights_id = 6;
    if (group_experts > 1u) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_weights_id,
            .core_type = CoreType::WORKER,
            .core_ranges = all_cores.merge(route_merge_set),
            .initial_value = 0,
        });
    }
    // sem_router: each router core bumps the leader's once its candidates have landed there.
    constexpr uint32_t sem_router_id = 5;
    if (run_router) {
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_router_id,
            .core_type = CoreType::WORKER,
            .core_ranges = sender_set.merge(router_cores),
            .initial_value = 0,
        });
    }
    // The persistent op's stage handoffs (see fe_ctrl.cpp): the router stage's ready count on the
    // control core, and on the route merge one bump per row the control core has started the grid on.
    constexpr uint32_t sem_route_ready_id = 13;
    constexpr uint32_t sem_expert_go_id = 14;
    // And the reduce stage's (the senders') ready count, also on the control core.
    constexpr uint32_t sem_reduce_ready_id = 15;
    // On the route merge, one bump per row the control core routes (its merge ring entry written).
    constexpr uint32_t sem_merge_go_id = 15;
    if (persistent != nullptr) {
        for (uint32_t id : {sem_expert_go_id, sem_merge_go_id}) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id,
                .core_type = CoreType::WORKER,
                .core_ranges = route_merge_set,
                .initial_value = 0,
            });
        }
    }

    // CBs are allocated identically on all cores so the broadcast CBs land at the same
    // L1 address everywhere (required for the multicast writes to be valid). cb_routing comes first
    // and also spans the router cores, so its candidate slots sit at one address on them and the leader.
    constexpr uint32_t cb_routing = CBIndex::c_0;
    desc.cbs.push_back(CBDescriptor{
        .total_size = routing_cb_bytes,
        .core_ranges = run_router ? all_cores.merge(router_cores) : all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_routing,
            .data_format = routing_df,
            .page_size = routing_cb_bytes,
        }}},
    });

    constexpr uint32_t cb_bcast = CBIndex::c_1;
    desc.cbs.push_back(CBDescriptor{
        .total_size = bcast_cb_bytes,
        .core_ranges = ids_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_bcast,
            .data_format = tt::DataFormat::UInt32,
            .page_size = bcast_cb_bytes,
        }}},
    });

    // Activation tiles (page = one tile) so the matmul can index them tile-by-tile.
    // The token-row-shaped tile (input_tile) is attached so JIT get_tile_size(cb_input) and
    // unpack strides match the real tile geometry rather than the default 32x32.
    //
    // A replicated input hands its per-core L1 shard to compute by aliasing this CB over the input
    // buffer: the ROW_MAJOR row is already k_tiles consecutive 1x32 faces, which IS the tile layout
    // of a 1x32 compute tile, so the reader only has to publish it (no read, no broadcast, no copy).
    // Every compute core must carry that replica, and a globally-allocated CB does not consume the
    // program's L1 budget -- it uses the buffer's own allocation. A replica of several rows is read
    // in place too, but by the writer's restripe into this (then ordinary) CB.
    if (input_replicated) {
        const auto& in_grid = input_tensor.memory_config().shard_spec().value().grid;
        TT_FATAL(
            in_grid.contains(all_cores),
            "fused_experts: every compute core needs the activation replica, but the input's shard grid "
            "{} does not contain the compute grid {}",
            in_grid.str(),
            all_cores.str());
        TT_FATAL(
            !run_router || in_grid.contains(router_cores),
            "fused_experts: the router cores {} need the activation replica too, but the input's shard grid is {}",
            router_cores.str(),
            in_grid.str());
    }
    constexpr uint32_t cb_input = CBIndex::c_2;
    desc.cbs.push_back(CBDescriptor{
        .total_size = input_cb_bytes,
        .core_ranges = input_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_input,
            .data_format = input_df,
            .page_size = input_page_size,
            .tile = input_tile_desc,
        }}},
        .buffer = input_replicated && !rm_rows ? input_buffer : nullptr,
    });

    // Per-core gate_up weight slice ([K, 128] = k_tiles x 4 tiles: gate 0,1 | up 2,3),
    // double-buffered.
    constexpr uint32_t cb_weights = CBIndex::c_3;
    desc.cbs.push_back(CBDescriptor{
        .total_size = weights_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_weights,
            .data_format = gate_up_df,
            .page_size = weight_tile_bytes,
        }}},
    });

    // Per-core SwiGLU output (kOutTilesPerCore tiles per expert), double-buffered. Stored as
    // Bfp8_b (act_df) so it can be scattered byte-for-byte into the bf8 cb_act.
    constexpr uint32_t cb_out = CBIndex::c_4;
    desc.cbs.push_back(CBDescriptor{
        .total_size = out_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_out,
            .data_format = act_df,
            .page_size = act_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Per-core matmul staging buffer (mm_df): the compute kernel packs the gate/up matmul
    // results here (gate 0,1 | up 2,3), then reloads them for the SwiGLU SFPU pass. Its DEST
    // tile inherits face_r_dim from cb_input (in0), so the pack writes an input-tile-shaped
    // tile -- attach the input tile descriptor so unpack strides for the SwiGLU SFPU
    // reload match.
    constexpr uint32_t cb_mm = CBIndex::c_5;
    desc.cbs.push_back(CBDescriptor{
        .total_size = mm_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_mm,
            .data_format = mm_df,
            .page_size = mm_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Gathered activation, act_slots slots of one expert block each (experts_block * i_tiles tiles).
    // Allocated identically on all cores so the gather scatter / broadcast land at the same L1
    // address, and every core reserves/pushes exactly one slot per block so the slots stay in
    // lockstep chip-wide.
    constexpr uint32_t cb_act = CBIndex::c_6;
    desc.cbs.push_back(CBDescriptor{
        .total_size = act_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_act,
            .data_format = act_df,
            .page_size = act_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Reuse (Proposal 1): the per-core down weight slice ([I, 64] = i_tiles x 2 tiles) shares
    // the gate_up weight CB. gate_up (Phase 1) is fully consumed before the sync and down is
    // fetched only afterwards (Phase 2), so the two never coexist; both are Bfp4_b with the same
    // page and cb_weights' double-buffered region is larger than the down slice needs.
    constexpr uint32_t cb_down_weights = cb_weights;

    // Per-core down output (kOutTilesPerCore tiles per expert), double-buffered. NOTE: this is
    // NOT merged into another CB. The down output is produced by compute and consumed by the
    // writer (compute -> writer), so it cannot safely alias any reader -> compute buffer
    // (cb_input/cb_act/cb_weights) -- a CB index can only have one producer or its page-sync
    // counters corrupt. The only compatible compute -> writer buffer, cb_out, has its own
    // act_df page size and a shared-region CB's total size must be divisible by every page
    // size, which would use MORE L1 than keeping them separate. So the down output keeps its
    // own small CB (c_8).
    constexpr uint32_t cb_down_out = CBIndex::c_8;
    desc.cbs.push_back(CBDescriptor{
        .total_size = down_out_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_down_out,
            .data_format = out_df,
            .page_size = out_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Routing-weight tiles (one per expert in a block, bf16) consumed by the down-output multiply.
    // The reader refills row b of each tile with that expert's routing weight for token b per block.
    // The tile shape matches the input's so mul_tiles(cb_mm, cb_rscalar) has agreeing face_r_dim.
    constexpr uint32_t cb_rscalar = CBIndex::c_7;
    desc.cbs.push_back(CBDescriptor{
        .total_size = rscalar_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_rscalar,
            .data_format = scalar_df,
            .page_size = scalar_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Running accumulator for the weighted down-output sum (compute-internal ping-pong).
    constexpr uint32_t cb_acc = CBIndex::c_9;
    desc.cbs.push_back(CBDescriptor{
        .total_size = acc_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_acc,
            .data_format = out_df,
            .page_size = out_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Staging for one expert's weighted down output (compute-internal).
    constexpr uint32_t cb_wtmp = CBIndex::c_10;
    desc.cbs.push_back(CBDescriptor{
        .total_size = wtmp_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_wtmp,
            .data_format = out_df,
            .page_size = out_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // The gate_up K-split's partials on a producer (see kspl): two expert slots of kspl - 1 [gate | up] fp32 parts.
    constexpr uint32_t cb_kpart = CBIndex::c_24;
    // A helper's own partial on its way out (cb_mm is the compute's down-phase staging, which a later block's helper
    // send would otherwise race for).
    constexpr uint32_t cb_ksend = CBIndex::c_25;
    constexpr uint32_t sem_kpart_id = 7;
    constexpr uint32_t sem_kfree_id = 8;
    if (kspl > 1u) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = 2u * (kspl - 1u) * 2u * swiglu_tiles_per_core * mm_tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_kpart,
                .data_format = mm_df,
                .page_size = mm_tile_bytes,
                .tile = input_tile_desc,
            }}},
        });
        desc.cbs.push_back(CBDescriptor{
            .total_size = 2u * 2u * swiglu_tiles_per_core * mm_tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_ksend,
                .data_format = mm_df,
                .page_size = mm_tile_bytes,
                .tile = input_tile_desc,
            }}},
        });
        for (uint32_t id : {sem_kpart_id, sem_kfree_id}) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = id,
                .core_type = CoreType::WORKER,
                .core_ranges = all_cores,
                .initial_value = 0,
            });
        }
    }

    constexpr uint32_t cb_reduce = CBIndex::c_11;
    desc.cbs.push_back(CBDescriptor{
        .total_size = reduce_cb_bytes,
        .core_ranges = all_cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = cb_reduce,
            .data_format = out_df,
            .page_size = out_tile_bytes,
            .tile = input_tile_desc,
        }}},
    });

    // Shared expert weights, in their own dtype (cb_weights is the routed format). gate_up streams
    // through two [shared_chunk_k, 2] chunks. down holds every one of a core's H-slices at once, so
    // the reader's pre-barrier prefetch can never block on it; each slice reserves room for the
    // group with the most shared tiles, [shared_slots, 2].
    constexpr uint32_t cb_shared_gate_up = CBIndex::c_12;
    constexpr uint32_t cb_shared_down = CBIndex::c_13;
    if (has_shared) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = 2u * shared_chunk_k * 2u * shared_gate_up_tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_shared_gate_up,
                .data_format = datatype_to_dataformat_converter(tensor_args.shared_gate_up_weights->dtype()),
                .page_size = shared_gate_up_tile_bytes,
            }}},
        });
        desc.cbs.push_back(CBDescriptor{
            .total_size = shards_per_core * shared_slots * kOutTilesPerCore * shared_down_tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_shared_down,
                .data_format = datatype_to_dataformat_converter(tensor_args.shared_down_weights->dtype()),
                .page_size = shared_down_tile_bytes,
            }}},
        });
    }
    // Banked path CBs (see banked_reader.cpp), in (rows x 32) tiles: the bank cores' gate/up K-partials (fp32), the
    // activation tiles every helper sends every bank core, the shared expert's weight chunks, a helper's weight tile,
    // the bank output / helper activation, and a helper's 12 banks' partial pairs, a set per wave.
    constexpr uint32_t cb_bpart = CBIndex::c_26;
    constexpr uint32_t cb_bact = CBIndex::c_27;
    constexpr uint32_t cb_bws = CBIndex::c_28;
    constexpr uint32_t cb_bhw = CBIndex::c_29;
    constexpr uint32_t cb_bout = CBIndex::c_30;
    constexpr uint32_t cb_bhin = CBIndex::c_31;
    if (banked) {
        TT_FATAL(has_shared, "fused_experts banked: needs the shared expert");
        // The group path's activation, staging, reduce and shared-weight CBs have no user here, and grow with the rows
        // (over 300 KB a core at 8).
        const auto unused = [&](const CBDescriptor& cb) {
            const uint32_t index = cb.format_descriptors.front().buffer_index;
            return index >= static_cast<uint32_t>(cb_out) && index <= static_cast<uint32_t>(cb_shared_down);
        };
        desc.cbs.erase(std::remove_if(desc.cbs.begin(), desc.cbs.end(), unused), desc.cbs.end());
        if (batch > 1u) {
            // The other CBs grow with the rows: the routed weights keep two experts' gate/up (8 chunks of 32 tiles).
            for (auto& cb : desc.cbs) {
                if (cb.format_descriptors.front().buffer_index == static_cast<uint32_t>(cb_weights)) {
                    cb.total_size = std::min<uint32_t>(cb.total_size, 8u * 32u * weight_tile_bytes);
                }
            }
        }
        const uint32_t f32_bytes = input_tile.get_tile_size(tt::DataFormat::Float32);
        const uint32_t bf16_bytes = input_tile.get_tile_size(tt::DataFormat::Float16_b);
        auto rows_cb = [&](uint32_t index, tt::DataFormat df, uint32_t pages, uint32_t bytes) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = pages * bytes,
                .core_ranges = all_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = index,
                    .data_format = df,
                    .page_size = bytes,
                    .tile = input_tile_desc,
                }}},
            });
        };
        rows_cb(cb_bpart, tt::DataFormat::Float32, 16u, f32_bytes);
        rows_cb(cb_bhw, tt::DataFormat::Float16_b, 2u, bf16_bytes);
        rows_cb(cb_bout, tt::DataFormat::Float16_b, 16u, bf16_bytes);
        // One region for both: only the bank cores fill cb_bact and only the helpers cb_bhin, each from its start every
        // iteration, and the other role only takes the address, which every core shares.
        const uint32_t landing_bytes = tt::align(
            std::max((num_routed + 1u) * 4u * bf16_bytes, banked_waves * 2u * kBankedBanks * f32_bytes), f32_bytes);
        desc.cbs.push_back(CBDescriptor{
            .total_size = landing_bytes,
            .core_ranges = all_cores,
            .format_descriptors =
                {{CBFormatDescriptor{
                      .buffer_index = cb_bact,
                      .data_format = tt::DataFormat::Float16_b,
                      .page_size = bf16_bytes,
                      .tile = input_tile_desc,
                  },
                  CBFormatDescriptor{
                      .buffer_index = cb_bhin,
                      .data_format = tt::DataFormat::Float32,
                      .page_size = f32_bytes,
                      .tile = input_tile_desc,
                  }}},
        });
        TT_FATAL(
            shared_gate_up_tile_bytes == shared_down_tile_bytes,
            "fused_experts banked: shared gate/up and down must share a dtype");
        desc.cbs.push_back(CBDescriptor{
            // The whole shared expert's share of a bank core (8 gate/up and 4 down chunks of 16 a bank): the reader
            // prefetches the next
            // layer's into it (FE_B_PREFETCH).
            .total_size = 12u / bank_split * 16u * shared_gate_up_tile_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_bws,
                .data_format = datatype_to_dataformat_converter(tensor_args.shared_gate_up_weights->dtype()),
                .page_size = shared_gate_up_tile_bytes,
            }}},
        });
    }
    // Writer-private landing area for DRAM-resident ROW_MAJOR rows on their way into cb_input.
    constexpr uint32_t cb_rm_stage = CBIndex::c_14;
    if (rm_rows && !input_replicated) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = stage_cb_bytes,
            .core_ranges = all_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_rm_stage,
                .data_format = input_df,
                .page_size = stage_cb_bytes,
            }}},
        });
    }

    // Router-core CBs, after every expert-grid CB so they cannot shift an expert-grid address:
    //   cb_rin    the replica's row as k_tiles 1x32 tiles, aliased over the shard like cb_input (without a
    //             replica the router reads cb_input itself, which then spans the router row);
    //   cb_rw     the core's tile columns of the gate weight, each one column's k_tiles tiles in K order:
    //             aliased over its shards of an L1 gate (which sit back to back), or the reader's copy
    //             of a DRAM gate;
    //   cb_rbias  the whole bf16 bias row as E/32 1x32 tiles, so tile t is the bias of tile column t;
    //   cb_rout   the bf16 scores, then the bf16 ranking (scores + bias), for the reader's top-k
    //             (bf16 because custom_mm only runs with a 16-bit DEST).
    const uint32_t cb_rin = router_bcast_input ? cb_input : static_cast<uint32_t>(CBIndex::c_15);
    constexpr uint32_t cb_rw = CBIndex::c_16;
    constexpr uint32_t cb_rbias = CBIndex::c_17;
    constexpr uint32_t cb_rout = CBIndex::c_18;
    const uint32_t router_bias_tile_bytes = input_tile.get_tile_size(tt::DataFormat::Float16_b);
    const uint32_t router_score_tile_bytes = input_tile.get_tile_size(tt::DataFormat::Float16_b);
    // The sharded router's partial and [score, ranking] tiles: fp32 when sharded_precise.
    const uint32_t router_part_tile_bytes =
        sharded_precise ? input_tile.get_tile_size(tt::DataFormat::Float32) : router_score_tile_bytes;
    // The sharded router's (persistent): a partial core's cb_rin (as above), cb_rw (its K slice of the chip's
    // gate column) and cb_part (its 1x32 partial); the reducer's cb_parts (every partial core's, in part order,
    // declared on the partial cores too so they write it at the same address), cb_rbias and cb_rout.
    constexpr uint32_t cb_rpart = CBIndex::c_22;
    constexpr uint32_t cb_rparts = CBIndex::c_23;
    if (sharded_router) {
        const CoreRangeSet reducer_set{std::vector<CoreRange>(router_reducers.begin(), router_reducers.end())};
        // sharded_precise: the partials and the [score, ranking] tiles are fp32 (the bias stays bf16).
        auto tiny_cb = [&](uint32_t index, uint32_t tiles, const CoreRangeSet& cores, bool fp32 = false) {
            const uint32_t bytes = fp32 ? router_part_tile_bytes : router_score_tile_bytes;
            desc.cbs.push_back(CBDescriptor{
                .total_size = tiles * bytes,
                .core_ranges = cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = index,
                    .data_format = fp32 ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b,
                    .page_size = bytes,
                    .tile = input_tile_desc,
                }}},
            });
        };
        desc.cbs.push_back(CBDescriptor{
            .total_size = input_cb_bytes,
            .core_ranges = router_part_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_rin,
                .data_format = input_df,
                .page_size = input_page_size,
                .tile = input_tile_desc,
            }}},
            .buffer = parts_route ? nullptr : input_buffer,
        });
        desc.cbs.push_back(CBDescriptor{
            .total_size = router_k_slice * router_tile_bytes,
            .core_ranges = router_part_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_rw,
                .data_format = datatype_to_dataformat_converter(tensor_args.router_weight->dtype()),
                .page_size = router_tile_bytes,
            }}},
        });
        tiny_cb(cb_rpart, 1, router_part_cores, sharded_precise);
        tiny_cb(cb_rparts, router_parts, router_part_cores.merge(reducer_set), sharded_precise);
        tiny_cb(cb_rbias, router_tiles, reducer_set);
        tiny_cb(cb_rout, 2, reducer_set, sharded_precise);
    } else if (run_router) {
        if (!router_bcast_input) {
            desc.cbs.push_back(CBDescriptor{
                .total_size = input_cb_bytes,
                .core_ranges = router_cores,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = cb_rin,
                    .data_format = input_df,
                    .page_size = input_page_size,
                    .tile = input_tile_desc,
                }}},
                .buffer = input_buffer,
            });
        }
        // A DRAM gate streams through a ring of one column (at least two pieces, see router_topk.cpp): both columns at
        // once are 768 KB at D = 6144, more than a decode stage's resident L1 buffers leave.
        const uint32_t router_w_tiles =
            router_gate_in_dram ? std::min(router_max_tiles * k_tiles, std::max(k_tiles, 2u * router_piece_tiles))
                                : router_max_tiles * k_tiles;
        desc.cbs.push_back(CBDescriptor{
            .total_size = router_w_tiles * router_tile_bytes,
            .core_ranges = router_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_rw,
                .data_format = datatype_to_dataformat_converter(tensor_args.router_weight->dtype()),
                .page_size = router_tile_bytes,
            }}},
            .buffer = router_gate_in_dram ? nullptr : router_weight_buffer,
        });
        desc.cbs.push_back(CBDescriptor{
            .total_size = router_tiles * router_bias_tile_bytes,
            .core_ranges = router_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_rbias,
                .data_format = tt::DataFormat::Float16_b,
                .page_size = router_bias_tile_bytes,
                .tile = input_tile_desc,
            }}},
        });
        const uint32_t rout_tile_bytes = router_precise ? 2u * router_score_tile_bytes : router_score_tile_bytes;
        desc.cbs.push_back(CBDescriptor{
            .total_size = 2u * router_max_tiles * rout_tile_bytes,
            .core_ranges = router_cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_rout,
                .data_format = router_precise ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b,
                .page_size = rout_tile_bytes,
                .tile = input_tile_desc,
            }}},
        });
    }
    // The readers' shared-expert compile-time block (see SharedExpert in fetch_gate_up.h), then its
    // two accessors. Without a shared expert the routed weights stand in for the accessors, which
    // are then never dereferenced.
    auto append_shared_ct = [&](std::vector<uint32_t>& ct_args) {
        for (uint32_t a :
             {shared_i_tiles,
              shared_slots,
              num_weight_shards,
              static_cast<uint32_t>(cb_shared_gate_up),
              static_cast<uint32_t>(cb_shared_down),
              shared_gate_up_tile_bytes,
              shared_down_tile_bytes,
              shared_chunk_k,
              shared_first_local}) {
            ct_args.push_back(a);
        }
        TensorAccessorArgs(has_shared ? *shared_gate_up_buffer : *gate_up0_buffer).append_to(ct_args);
        TensorAccessorArgs(has_shared ? *shared_down_buffer : *down0_buffer).append_to(ct_args);
    };
    // After it, the routed gate_up layout: K-shards per column shard, and the column shard count.
    auto append_gate_up_layout_ct = [&](std::vector<uint32_t>& ct_args) {
        ct_args.push_back(gate_up_k_shards);
        ct_args.push_back(i_tiles / swiglu_tiles_per_core);
    };
    // The matching runtime args, bound so a program-cache hit patches the addresses.
    Buffer* shared_gate_up_binding = has_shared ? shared_gate_up_buffer : gate_up0_buffer;
    Buffer* shared_down_binding = has_shared ? shared_down_buffer : down0_buffer;

    // Multicast rectangle (NoC coords) covering the whole grid. Non-loopback
    // multicast excludes the sender, so num_dests = total cores - 1.
    const auto corner_a = device->worker_core_from_logical_core(CoreCoord{0, 0});
    const auto corner_b = device->worker_core_from_logical_core(CoreCoord{GRID_X - 1, GRID_Y - 1});
    const uint32_t mcast_start_x = std::min<uint32_t>(corner_a.x, corner_b.x);
    const uint32_t mcast_start_y = std::min<uint32_t>(corner_a.y, corner_b.y);
    const uint32_t mcast_end_x = std::max<uint32_t>(corner_a.x, corner_b.x);
    const uint32_t mcast_end_y = std::max<uint32_t>(corner_a.y, corner_b.y);
    const uint32_t num_dests = GRID_X * GRID_Y - 1;

    auto mcast_rect = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        const auto a = device->worker_core_from_logical_core(CoreCoord{x0, y0});
        const auto b = device->worker_core_from_logical_core(CoreCoord{x1, y1});
        return std::array<uint32_t, 5>{
            std::min<uint32_t>(a.x, b.x),
            std::min<uint32_t>(a.y, b.y),
            std::max<uint32_t>(a.x, b.x),
            std::max<uint32_t>(a.y, b.y),
            (x1 - x0 + 1) * (y1 - y0 + 1) - 1,
        };
    };
    auto group_rect = [&](uint32_t g) {
        if (!parallel_experts) {
            return std::array<uint32_t, 5>{mcast_start_x, mcast_start_y, mcast_end_x, mcast_end_y, num_dests};
        }
        const uint32_t x0 = 2u * g;
        return mcast_rect(x0, 0, x0 + 1, GRID_Y - 1);
    };
    auto group_leader_noc = [&](uint32_t g) {
        const uint32_t x = parallel_experts ? 2u * g : 0u;
        const auto c = device->worker_core_from_logical_core(CoreCoord{x, 0});
        return std::pair<uint32_t, uint32_t>{static_cast<uint32_t>(c.x), static_cast<uint32_t>(c.y)};
    };
    const auto group0_rect = group_rect(0);

    // Every per-core index is derived from the core's flat grid index idx: its gate_up and down
    // DRAM shard ids are both idx, its SwiGLU output tiles are
    // [idx*swiglu_tiles_per_core, +swiglu_tiles_per_core) and its H output tiles are
    // [idx*kOutTilesPerCore, +kOutTilesPerCore). The kernels take idx and reconstruct the rest
    // from the (compile-time) per-core tile counts.
    //
    // The index is column-major (x*GRID_Y + y) rather than the obvious row-major. The weights are
    // round-robined over the 8 DRAM banks by shard id, so idx % 8 picks the bank a core reads
    // from: column-major puts the 8 cores that share a bank in a grid *row* instead of a grid
    // *column*, which spreads their return traffic over different NoC paths. Worth ~10 us.
    //
    // Serial path with fewer SwiGLU producers than cores (a TP-sliced I: 16 of 64 at I = 512): the producers would be
    // the first num_producers column-major indices -- two adjacent grid columns -- and every gate_up read of phase 1
    // returns over those columns' links (~85 GB/s on Wormhole). Spread them instead: column-major position
    // pos = x * GRID_Y + y takes index (pos % stride) * (cores / stride) + pos / stride, so the producers are every
    // stride-th position (all 8 columns), the corners (hub0, hub1) keep 0 and cores - 1, and every other per-core
    // quantity still derives from the index alone. TT_FUSED_EXPERTS_SPREAD=0 keeps the plain column-major index.
    const uint32_t index_cores = GRID_X * GRID_Y;
    const char* spread_env = std::getenv("TT_FUSED_EXPERTS_SPREAD");
    const uint32_t index_stride =
        (!parallel_experts && persistent == nullptr && num_producers > 0u && num_producers < index_cores &&
         index_cores % num_producers == 0u && !(spread_env != nullptr && spread_env[0] == '0'))
            ? index_cores / num_producers
            : 1u;
    // With stride s = GRID_Y / (producers per column) dividing GRID_Y, the producers go on a diagonal instead (column
    // x: rows y = -x mod s, y + s, ...), so they also spread over the rows: producers first in column-major order, then
    // the rest, the far corner (hub1) last. TT_FUSED_EXPERTS_SPREAD=stride keeps the plain stride.
    std::vector<uint32_t> index_table;
    if (index_stride > 1u && !(spread_env != nullptr && std::string_view(spread_env) == "stride") &&
        num_producers % GRID_X == 0u && GRID_Y % (num_producers / GRID_X) == 0u) {
        const uint32_t s = GRID_Y / (num_producers / GRID_X);
        const uint32_t last = (GRID_X - 1u) * GRID_Y + (GRID_Y - 1u);
        auto producer_at = [&](uint32_t x, uint32_t y) { return (x + y) % s == 0u; };
        if (!producer_at(GRID_X - 1u, GRID_Y - 1u)) {
            index_table.assign(index_cores, 0u);
            uint32_t next_p = 0, next_o = num_producers;
            for (uint32_t x = 0; x < GRID_X; ++x) {
                for (uint32_t y = 0; y < GRID_Y; ++y) {
                    const uint32_t pos = x * GRID_Y + y;
                    if (producer_at(x, y)) {
                        index_table[pos] = next_p++;
                    } else if (pos != last) {
                        index_table[pos] = next_o++;
                    }
                }
            }
            index_table[last] = index_cores - 1u;
            TT_FATAL(next_p == num_producers && next_o == index_cores - 1u, "fused_experts: diagonal index table");
        }
    }
    auto core_index_for = [GRID_Y, index_cores, index_stride, index_table](const CoreCoord& c) -> uint32_t {
        const uint32_t pos = c.x * GRID_Y + c.y;
        if (!index_table.empty()) {
            return index_table[pos];
        }
        return (pos % index_stride) * (index_cores / index_stride) + pos / index_stride;
    };
    // index -> logical core (the K-split's peers)
    std::vector<CoreCoord> core_of_index(index_cores);
    for (uint32_t x = 0; x < GRID_X; ++x) {
        for (uint32_t y = 0; y < GRID_Y; ++y) {
            const CoreCoord c{x, y};
            const uint32_t i = core_index_for(c);
            if (i < index_cores) {
                core_of_index[i] = c;
            }
        }
    }
    // The core's down slot within its expert group, which picks its H shards: the group's bottom 2x8
    // (column-major, as core_index_for) on the 6-expert path, kNoDownShard for a 9th-row core. The
    // serial path's down shard is the core index itself.
    auto down_local_for = [&](const CoreCoord& c) -> uint32_t {
        if (!parallel_experts) {
            return core_index_for(c);
        }
        return c.y < kGridY ? (c.x % 2u) * kGridY + c.y : kNoDownShard;
    };
    // Base address of every expert's gate_up weight, in expert-id order. All
    // experts are passed so the fetch can index by routing-selected hit id.
    std::vector<uint32_t> gate_up_addrs;
    gate_up_addrs.reserve(num_weights);
    for (const auto& w : tensor_args.gate_up_weights) {
        gate_up_addrs.push_back(static_cast<uint32_t>(w.buffer()->address()));
    }
    if (shared_slot) {
        gate_up_addrs.push_back(static_cast<uint32_t>(tensor_args.shared_gate_up_weights->buffer()->address()));
    }
    // down weight base addresses, in expert-id order (indexed by routing-selected hit id).
    std::vector<uint32_t> down_addrs;
    down_addrs.reserve(num_weights);
    for (const auto& w : tensor_args.down_weights) {
        down_addrs.push_back(static_cast<uint32_t>(w.buffer()->address()));
    }
    if (shared_slot) {
        down_addrs.push_back(static_cast<uint32_t>(tensor_args.shared_down_weights->buffer()->address()));
    }
    // The weight addresses are compile-time args: appended (gate_up then down, expert-id order)
    // to each reader kernel's compile_time_args right after its TensorAccessorArgs. The kernels
    // index the resident kernel_compile_time_args array by the runtime-selected expert id.
    //
    // Outside the persistent op they are passed again as common runtime args (L1), bound to the weight buffers,
    // and the kernels read them there (FE_ADDRS_RTA): indexing kernel_compile_time_args at run time places the
    // whole array in the RISC's local memory, which on Wormhole cannot hold hundreds of experts' addresses. The
    // compile-time slots are then zero, which keeps the args layout and lets every layer share one kernel binary.
    const bool addrs_in_rta = persistent == nullptr;
    auto append_addrs_ct = [&](std::vector<uint32_t>& ct_args) -> uint32_t {
        const uint32_t base = static_cast<uint32_t>(ct_args.size());
        for (uint32_t a : gate_up_addrs) {
            ct_args.push_back(addrs_in_rta ? 0u : a);
        }
        for (uint32_t a : down_addrs) {
            ct_args.push_back(addrs_in_rta ? 0u : a);
        }
        return base;
    };
    auto bind_addrs_rta = [&](KernelDescriptor& d, uint32_t ct_base) {
        if (!addrs_in_rta) {
            return;
        }
        TT_FATAL(d.common_runtime_args.empty(), "fused_experts: the weight address table must start at common arg 0");
        KernelDescriptor::RTArgList args;
        args.reserve(2u * num_weights);
        for (const auto& w : tensor_args.gate_up_weights) {
            args.push_back(w.buffer());
        }
        if (shared_slot) {
            args.push_back(tensor_args.shared_gate_up_weights->buffer());
        }
        for (const auto& w : tensor_args.down_weights) {
            args.push_back(w.buffer());
        }
        if (shared_slot) {
            args.push_back(tensor_args.shared_down_weights->buffer());
        }
        d.emplace_common_runtime_args(args);
        if (shared_slot) {
            d.defines.emplace_back("FE_SHARED_SLOT", "1");
        }
        d.defines.emplace_back("FE_ADDRS_RTA", "1");
        d.defines.emplace_back("FE_ADDR_CT_BASE", std::to_string(ct_base) + "u");
    };

    // Hub0 of the 64-core path (== the 6-expert path's group 0): the low-I gather scatter target for
    // core {1,0}, and the home of the down-phase semaphores. Core {0,0}'s own hub0 comes from the
    // multicast rectangle's corners (`group0_rect`), the same as every other core's.
    const uint32_t hub0_noc_x = corner_a.x;
    const uint32_t hub0_noc_y = corner_a.y;

    // How the readers come by cb_input: restriped rows are the writer's to publish, an aliased
    // replica is published as it sits, and otherwise the {1,0} broadcast delivers it.
    auto add_reader_input_define = [&](KernelDescriptor& d) {
        if (rm_rows) {
            d.defines.emplace_back("INPUT_RM_ROWS", "1");
        } else if (input_replicated) {
            d.defines.emplace_back("INPUT_REPLICATED", "1");
        }
    };

    // ---- Expert-id sender kernel on {0,0} (NoC 0). ----
    std::vector<uint32_t> sender_ct_args = {
        num_weights,
        num_active,
        sentinel,
        cb_routing,
        cb_bcast,
        routing_page_bytes,
        bcast_page_bytes,
        sem_id,
        cb_weights,
        k_tiles,
        i_tiles,
        weight_tile_bytes,
        sem_input_id,
        cb_input,
        cb_down_weights,
        cb_act,
        down_slice_tiles,
        down_tile_bytes,
        act_tile_bytes,
        num_producers,
        sem_gather_id,
        sem_bcast_id,
        cb_rscalar,
        down_prefetch,
        batch,
        experts_block,
        gate_up_reserve_tiles,
        down_reserve_tiles,
        // ---- routing ----
        top_k,
        index_is_bf16 ? 1u : 0u,
        std::bit_cast<uint32_t>(operation_attributes.routed_scaling_factor),
        std::bit_cast<uint32_t>(operation_attributes.routing_eps),
        score_pages,
        score_page_bytes,
        score_page_stride,
        score_l1_offset,
        scratch_l1_offset,
        bitmap_bytes,
        rank_bytes,
        // Routing-scalar tile geometry (bf16, width 32, height == input tile height).
        input_tile_h,
        face_r_dim,
        num_face_rows,
        scalar_tile_bytes,
        cores_per_expert,
        shards_per_core,
        i_shards_per_core,
        num_expert_groups,
        sem_reduce_id,
        cb_reduce,
        tensor_args.routing_scores.has_value() && tensor_args.routing_scores->layout() == Layout::ROW_MAJOR ? 1u : 0u,
        // Two-hub gather/broadcast geometry (see fetch_gate_up.h).
        split_col,
        num_hubs,
        // ---- on-device top-k over the ranking row ----
        // When set, the leader derives each token's ids by scanning the ranking score row itself
        // instead of decoding them out of a routing-id tile. `ranking_is_scores` says the ranking
        // row is the score row (same buffer): it is then already resident and read once, and the
        // scan walks the score region rather than a region of its own.
        rank_from_scores ? 1u : 0u,
        ranking_is_scores ? 1u : 0u,
        rank_pages,
        rank_page_bytes,
        rank_page_stride,
        rank_l1_offset,
        ranking_is_rm ? 1u : 0u,
    };
    // The routing accessor is emitted from a null buffer (config None, page size 0) when the ids
    // tensor does not exist; that accessor is compiled out of the ranking path, so it can never be
    // dereferenced.
    TensorAccessorArgs(routing_buffer).append_to(sender_ct_args);
    TensorAccessorArgs(score_buffer).append_to(sender_ct_args);
    TensorAccessorArgs(ranking_buffer).append_to(sender_ct_args);
    TensorAccessorArgs(*gate_up0_buffer).append_to(sender_ct_args);
    TensorAccessorArgs(*down0_buffer).append_to(sender_ct_args);
    const uint32_t sender_addr_ct_base = append_addrs_ct(sender_ct_args);
    append_shared_ct(sender_ct_args);
    append_gate_up_layout_ct(sender_ct_args);
    // The in-op router's merge: how many candidate slots to wait for, and where they sit.
    for (uint32_t a :
         {run_router ? 1u : 0u, num_router_cores, router_cand_offset, router_cand_slot_bytes, sem_router_id}) {
        sender_ct_args.push_back(a);
    }
    Buffer* layer_table_buffer = persistent != nullptr ? tensor_args.layer_table->buffer() : nullptr;
    if (persistent != nullptr) {
        sender_ct_args.push_back(addr_table_offset);
        TensorAccessorArgs(*layer_table_buffer).append_to(sender_ct_args);
    }

    // The framework resolves every bound Buffer to an address, so the routing / score / ranking slots
    // each need a real buffer even when their accessor is compiled out. The score buffer backs the
    // unused ones, or the router weight when the op runs the router and there is no score buffer.
    Buffer* score_binding = score_buffer ? score_buffer : router_weight_buffer;
    Buffer* routing_binding = routing_buffer ? routing_buffer : (ranking_buffer ? ranking_buffer : score_binding);
    Buffer* ranking_binding = ranking_buffer ? ranking_buffer : score_binding;

    // The persistent route merge sits outside the grid, on the router core's RISCV_1 and NoC 1 (router_topk
    // has RISCV_0 and NoC 0), so it multicasts to every grid core, from the far corner.
    const CoreCoord ids_sender = persistent != nullptr ? route_merge : sender;
    const auto ids_rect = mcast_rect(0, 0, GRID_X - 1, GRID_Y - 1);
    KernelDescriptor sender_desc;
    sender_desc.kernel_source = std::string(kKernelDir) + "/dataflow/compute_expert_ids.cpp";
    sender_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    sender_desc.core_ranges = CoreRangeSet{CoreRange{ids_sender, ids_sender}};
    sender_desc.compile_time_args = sender_ct_args;
    bind_addrs_rta(sender_desc, sender_addr_ct_base);
    sender_desc.config = DataMovementConfigDescriptor{
        .processor = persistent != nullptr ? DataMovementProcessor::RISCV_1 : DataMovementProcessor::RISCV_0,
        .noc = persistent != nullptr ? NOC::NOC_1 : NOC::NOC_0,
    };
    add_reader_input_define(sender_desc);
    if (persistent != nullptr) {
        sender_desc.defines.emplace_back("FE_ROUTE_STAGE", "1");
        sender_desc.defines.emplace_back("FE_SEM_EXPERT_GO", std::to_string(sem_expert_go_id));
        sender_desc.defines.emplace_back("FE_SEM_MERGE_GO", std::to_string(sem_merge_go_id));
    }
    // Pass the routing buffers as BufferBindings (not raw addresses) so the framework
    // patches the addresses on program-cache hits instead of rebuilding the descriptor.
    std::vector<std::variant<uint32_t, Buffer*>> sender_rt_args = {
        routing_binding,
        persistent != nullptr ? ids_rect[2] : mcast_start_x,
        persistent != nullptr ? ids_rect[3] : mcast_start_y,
        persistent != nullptr ? ids_rect[0] : mcast_end_x,
        persistent != nullptr ? ids_rect[1] : mcast_end_y,
        persistent != nullptr ? ids_rect[4] + 1u : num_dests,
        core_index_for(sender),
        score_binding,
        group0_rect[0],
        group0_rect[1],
        group0_rect[2],
        group0_rect[3],
        group0_rect[4],
        // hub0 / hub1 of this sender's group (the rectangle's ascending corners). {0,0} is always
        // hub0, and both hubs' coordinates are passed explicitly so a NoC-1 kernel does not have to
        // un-swap the rectangle bounds.
        group0_rect[0],
        group0_rect[1],
        group0_rect[2],
        group0_rect[3],
        // The ranking row (read only when the leader top-k's on it; the score buffer stands in
        // otherwise, and the accessor is compiled out).
        ranking_binding,
        down_local_for(sender),
        shared_gate_up_binding,
        shared_down_binding};
    if (persistent != nullptr) {
        sender_rt_args.push_back(layer_table_buffer);
    }
    sender_desc.emplace_runtime_args(ids_sender, sender_rt_args);
    desc.kernels.push_back(std::move(sender_desc));

    // ---- Input-broadcaster kernel on {1,0} (NoC 1). ----
    std::vector<uint32_t> input_ct_args = {
        cb_input,
        input_page_size,
        input_num_pages,
        sem_input_id,
        sem_id,
        num_active,
        cb_weights,
        k_tiles,
        i_tiles,
        weight_tile_bytes,
        cb_bcast,
        cb_down_weights,
        cb_act,
        down_slice_tiles,
        down_tile_bytes,
        act_tile_bytes,
        num_producers,
        sem_gather_id,
        sem_bcast_id,
        num_weights,
        cb_rscalar,
        down_prefetch,
        batch,
        experts_block,
        gate_up_reserve_tiles,
        down_reserve_tiles,
        // Routing-scalar tile geometry (bf16, width 32, height == input tile height).
        input_tile_h,
        face_r_dim,
        num_face_rows,
        scalar_tile_bytes,
        cores_per_expert,
        shards_per_core,
        i_shards_per_core,
        num_expert_groups,
        sem_reduce_id,
        cb_reduce,
        src_tiles_per_page,
        // Two-hub gather/broadcast geometry (see fetch_gate_up.h).
        split_col,
        num_hubs,
    };
    TensorAccessorArgs(*input_buffer).append_to(input_ct_args);
    TensorAccessorArgs(*gate_up0_buffer).append_to(input_ct_args);
    TensorAccessorArgs(*down0_buffer).append_to(input_ct_args);
    const uint32_t input_addr_ct_base = append_addrs_ct(input_ct_args);
    append_shared_ct(input_ct_args);
    append_gate_up_layout_ct(input_ct_args);

    KernelDescriptor input_sender_desc;
    input_sender_desc.kernel_source = std::string(kKernelDir) + "/dataflow/broadcast_input.cpp";
    input_sender_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    input_sender_desc.core_ranges = input_sender_set;
    input_sender_desc.compile_time_args = input_ct_args;
    bind_addrs_rta(input_sender_desc, input_addr_ct_base);
    input_sender_desc.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = NOC::NOC_1,
    };
    add_reader_input_define(input_sender_desc);
    // NoC 1 multicasts traverse from high to low coordinates, so swap start/end.
    // input_buffer is a BufferBinding so the framework patches its address on cache hits.
    // The rectangle only carries the input broadcast here ({1,0} is never a hub, so its reader loop
    // never multicasts), which is what lets it reach down to the router row.
    const auto input_rect = mcast_rect(0, 0, GRID_X - 1, router_bcast_input ? GRID_Y : GRID_Y - 1);
    input_sender_desc.emplace_runtime_args(
        input_sender,
        {input_buffer,
         input_rect[2],
         input_rect[3],
         input_rect[0],
         input_rect[1],
         input_rect[4],
         core_index_for(input_sender),
         hub0_noc_x,
         hub0_noc_y,
         // hub1 of this core's group: the rectangle's far corner (hub0 is leader_noc above).
         group0_rect[2],
         group0_rect[3],
         down_local_for(input_sender),
         shared_gate_up_binding,
         shared_down_binding});
    if (!banked) {  // the banked reader is the receiver on every grid core
        desc.kernels.push_back(std::move(input_sender_desc));
    }

    // ---- Receiver reader kernel on the other 62 cores (NoC 0). ----
    std::vector<uint32_t> receiver_ct_args = {
        sem_id,
        sem_input_id,
        num_active,
        cb_input,
        cb_weights,
        k_tiles,
        i_tiles,
        weight_tile_bytes,
        cb_bcast,
        cb_down_weights,
        cb_act,
        down_slice_tiles,
        down_tile_bytes,
        act_tile_bytes,
        num_producers,
        sem_gather_id,
        sem_bcast_id,
        num_weights,
        cb_rscalar,
        down_prefetch,
        batch,
        experts_block,
        gate_up_reserve_tiles,
        down_reserve_tiles,
        // Routing-scalar tile geometry (bf16, width 32, height == input tile height).
        input_tile_h,
        face_r_dim,
        num_face_rows,
        scalar_tile_bytes,
        cores_per_expert,
        shards_per_core,
        i_shards_per_core,
        num_expert_groups,
        sem_reduce_id,
        cb_reduce,
        // Two-hub gather/broadcast geometry (see fetch_gate_up.h).
        split_col,
        num_hubs,
    };
    TensorAccessorArgs(*gate_up0_buffer).append_to(receiver_ct_args);
    TensorAccessorArgs(*down0_buffer).append_to(receiver_ct_args);
    const uint32_t receiver_addr_ct_base = append_addrs_ct(receiver_ct_args);
    append_shared_ct(receiver_ct_args);
    append_gate_up_layout_ct(receiver_ct_args);

    // The receiver reader comes in two NOC flavours. Hub1 runs on NOC 1 -- that is what keeps the
    // two hubs' activation multicasts on separate NoCs -- and every other core stays on NOC 0. On a
    // core, the writer is always the other DM processor on the other NoC, so hub1's writer moves to
    // NOC 0 (see the writer groups below).
    auto build_receiver = [&](const CoreRangeSet& cores, NOC noc) {
        KernelDescriptor d;
        d.kernel_source = std::string(kKernelDir) + "/dataflow/wait_expert_ids.cpp";
        d.source_type = KernelDescriptor::SourceType::FILE_PATH;
        d.core_ranges = cores;
        d.compile_time_args = receiver_ct_args;
        bind_addrs_rta(d, receiver_addr_ct_base);
        d.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = noc,
        };
        add_reader_input_define(d);
        for (const auto& cr : cores.ranges()) {
            for (const auto& core : cr) {
                const uint32_t idx = core_index_for(core);
                const uint32_t g = parallel_experts ? idx / cores_per_expert : 0u;
                const auto g_rect = group_rect(g);
                const auto g_leader = group_leader_noc(g);
                d.emplace_runtime_args(
                    core,
                    {idx,
                     // hub0 (== this group's leader) and hub1 (== the rectangle's far corner).
                     g_leader.first,
                     g_leader.second,
                     g_rect[0],
                     g_rect[1],
                     g_rect[2],
                     g_rect[3],
                     g_rect[4],
                     hub_role_of(core),
                     g_rect[2],
                     g_rect[3],
                     down_local_for(core),
                     shared_gate_up_binding,
                     shared_down_binding});
            }
        }
        desc.kernels.push_back(std::move(d));
    };
    // Receivers minus hub1 (which, when active, is its own NOC-1 kernel instance).
    if (!banked) {
        build_receiver(receiver_noc0_cores, NOC::NOC_0);
        if (!receiver_hub1_cores.empty()) {
            build_receiver(receiver_hub1_cores, NOC::NOC_1);
        }
    }

    // ---- Fused TP all-reduce (MultiCoreAllReduce only). ----
    // Group 0's down cores -- the output cores -- write their partial into this chip's slot of the
    // scratch and into their place in their link's sender's staging, then bump that sender; each
    // sender (outside the expert grid) multicasts its cores' slots to every other reduced chip in
    // one pass (ar_sender.cpp). The group-0 writer then waits for the other ring_size - 1 slots and
    // the group-0 compute sums all of them into the output.
    const bool fuse_ar = all_reduce != nullptr;
    constexpr uint32_t sem_ar_ready_id = 6;  // senders: one bump per output core of the link
    constexpr uint32_t cb_ar_scratch = CBIndex::c_19;
    constexpr uint32_t cb_ar_out = CBIndex::c_20;
    // The output cores in width_sharded_all_reduce's (row-wise) order, split into num_links runs of
    // ar_cores_per_link, one run per sender.
    std::vector<CoreCoord> ar_out_cores;
    uint32_t ar_cores_per_link = 0;
    std::vector<CoreCoord> ar_senders;
    if (fuse_ar) {
        ar_out_cores = corerange_to_cores(
            operation_attributes.output_memory_config.shard_spec()->grid, std::nullopt, /*row_wise=*/true);
        ar_cores_per_link = tt::div_up(static_cast<uint32_t>(ar_out_cores.size()), all_reduce->num_links);
        const auto sub_device_cores =
            device->worker_cores(HalProgrammableCoreType::TENSIX, device->get_sub_device_ids().at(0));
        // A sender takes one DM processor: preferably a free worker core, from the bottom row up (which
        // starts next to the output cores at x 0-1), else a router core, whose RISCV_1 the router leaves
        // free and whose routing is long done by the time the down projections finish.
        CoreRangeSet taken = run_router ? all_cores.merge(router_cores) : all_cores;
        if (persistent != nullptr) {
            const CoreCoord ctrl = operation_attributes.persistent->socket_core;
            taken = taken.merge(CoreRangeSet(CoreRange(ctrl, ctrl)));
        }
        for (uint32_t y = grid.y; y-- > 0 && ar_senders.size() < all_reduce->num_links;) {
            for (uint32_t x = 0; x < grid.x && ar_senders.size() < all_reduce->num_links; ++x) {
                const CoreCoord c{x, y};
                if (sub_device_cores.contains(c) && !taken.contains(c)) {
                    ar_senders.push_back(c);
                }
            }
        }
        if (run_router) {
            for (uint32_t x = 0; x < router_row_cores && ar_senders.size() < all_reduce->num_links; ++x) {
                ar_senders.push_back(CoreCoord{x, GRID_Y});
            }
        }
        TT_FATAL(
            ar_senders.size() == all_reduce->num_links,
            "fused_experts: all_reduce needs {} sender cores outside the {}x{} expert grid on a {}x{} grid, found {}",
            all_reduce->num_links,
            GRID_X,
            GRID_Y,
            grid.x,
            grid.y,
            ar_senders.size());
    }
    // NoC coordinates of the sender an output core reports to and the core's place in that link's run
    // (its staging slot there); {0, 0} and 0 on every other core.
    // The persistent op sends each link's part of the row as one run of columns (fe_reduce_sender.cpp), so there
    // an output core's place is its down slot, which picks its columns: link down_local / ar_cores_per_link, slot
    // down_local % ar_cores_per_link.
    auto ar_sender_for = [&](const CoreCoord& core) -> std::pair<CoreCoord, uint32_t> {
        const auto it = std::find(ar_out_cores.begin(), ar_out_cores.end(), core);
        if (it == ar_out_cores.end()) {
            return {CoreCoord{0, 0}, 0u};
        }
        const auto pos =
            persistent != nullptr ? down_local_for(core) : static_cast<uint32_t>(it - ar_out_cores.begin());
        return {device->worker_core_from_logical_core(ar_senders[pos / ar_cores_per_link]), pos % ar_cores_per_link};
    };

    // ---- Compute (gate_up matmul) kernel on all 64 cores. ----
    std::vector<uint32_t> compute_ct_args = {
        num_active,
        k_tiles,
        i_tiles,
        cb_input,
        cb_weights,
        cb_mm,
        cb_out,
        limit_bits,
        cb_act,
        cb_down_weights,
        cb_down_out,
        cb_rscalar,
        cb_acc,
        cb_wtmp,
        num_producers,
        experts_block,
        gate_up_reserve_tiles,
        down_reserve_tiles,
        cores_per_expert,
        shards_per_core,
        i_shards_per_core,
        num_expert_groups,
        cb_reduce,
        shared_i_tiles,
        shared_slots,
        cb_shared_gate_up,
        cb_shared_down,
        shared_chunk_k,
        shared_limit_bits,
        shared_first_local,
    };
    if (fuse_ar) {
        compute_ct_args.insert(compute_ct_args.end(), {cb_ar_scratch, cb_ar_out, all_reduce->ring_size});
    }
    KernelDescriptor compute_desc;
    compute_desc.kernel_source = std::string(kKernelDir) + "/compute/matmul_gate_up.cpp";
    compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_desc.core_ranges = all_cores;
    compute_desc.compile_time_args = compute_ct_args;
    // custom_mm is LoFi only and its split_acc finalization assumes a 16-bit DEST.
    // Without custom_mm (Wormhole, or tall batch tiles) the expert matmuls are matmul_tiles at HiFi4 by default;
    // TT_FUSED_EXPERTS_FIDELITY=lofi|hifi2|hifi3 lowers it (the weights are bf4, whose 3-bit mantissa LoFi already
    // covers on the weight operand).
    MathFidelity tile_mm_fidelity = MathFidelity::HiFi4;
    if (const char* f = std::getenv("TT_FUSED_EXPERTS_FIDELITY")) {
        const std::string_view v(f);
        tile_mm_fidelity = v == "lofi"    ? MathFidelity::LoFi
                           : v == "hifi2" ? MathFidelity::HiFi2
                           : v == "hifi3" ? MathFidelity::HiFi3
                                          : MathFidelity::HiFi4;
    }
    compute_desc.config = ComputeConfigDescriptor{
        .math_fidelity = expert_custom_mm ? MathFidelity::LoFi : tile_mm_fidelity,
        .fp32_dest_acc_en = fp32_mm,
    };
    if (expert_custom_mm) {
        compute_desc.defines.emplace_back("FE_CUSTOM_MM", "1");
    }
    // Tile matmuls (Wormhole): a full 32x32 input tile runs each gate_up K-run as one matmul_block_k over the
    // [gate | up] tile row -- the input tile unpacked once per K step, not once per output tile.
    // TT_FUSED_EXPERTS_GU_BLOCK=0 keeps the per-tile loop.
    if (!expert_custom_mm && input_tile_h == tt::constants::TILE_HEIGHT) {
        const char* env = std::getenv("TT_FUSED_EXPERTS_GU_BLOCK");
        if (env == nullptr || env[0] != '0') {
            compute_desc.defines.emplace_back("FE_GU_BLOCK", "1");
        }
    }
    if (fuse_ar) {
        compute_desc.defines.emplace_back("FE_ALL_REDUCE", "1");
    }
    for (uint32_t y = 0; y < GRID_Y; ++y) {
        for (uint32_t x = 0; x < GRID_X; ++x) {
            const CoreCoord core{x, y};
            compute_desc.runtime_args.emplace_back(
                core, KernelDescriptor::CoreRuntimeArgs{core_index_for(core), down_local_for(core)});
        }
    }
    if (!banked) {
        desc.kernels.push_back(std::move(compute_desc));
    }

    // ---- Writer kernel on all 64 cores (two processor groups). ----
    std::vector<uint32_t> writer_ct_args = {
        num_active,
        i_tiles,  // I/32: activation stride between experts in the gathered block
        cb_out,
        cb_down_out,
        cb_act,
        act_tile_bytes,
        out_tile_bytes,
        sem_gather_id,
        num_producers,  // SwiGLU-core guard for the gather scatter
        experts_block,
        cores_per_expert,
        shards_per_core,
        i_shards_per_core,
        num_expert_groups,
        cb_reduce,
        sem_reduce_id,
        dst_tiles_per_page,
        // Two-hub gather/broadcast geometry: which hub each producer's I chunk belongs to.
        split_col,
        num_hubs,
    };
    TensorAccessorArgs(*out_buffer).append_to(writer_ct_args);
    writer_ct_args.push_back(shared_i_tiles);
    writer_ct_args.push_back(shared_first_local);
    // ROW_MAJOR rows restriped into cb_input on the way in and scattered back to rows on the way out.
    for (uint32_t a :
         {batch,
          k_tiles,
          static_cast<uint32_t>(cb_input),
          input_page_size,
          face_r_dim,
          input_row_stride,
          static_cast<uint32_t>(cb_rm_stage),
          stage_chunk_tiles}) {
        writer_ct_args.push_back(a);
    }
    TensorAccessorArgs(*input_buffer).append_to(writer_ct_args);
    if (fuse_ar) {
        writer_ct_args.insert(writer_ct_args.end(), {sem_ar_ready_id, cb_ar_scratch, all_reduce->ring_size});
        if (persistent != nullptr) {
            writer_ct_args.insert(writer_ct_args.end(), {cb_ar_out, ar_cores_per_link});
        }
    }

    // The routed split's partner of producer c (local core c, the even column) is local core partner_base + c: the
    // odd column's same row, or -- several experts per group, where gate_up dominates -- two rows down, so the
    // gate_up readers span all 8 rows (rows 6-7 held only down and shared reads) and their NoC rows share the load.
    const uint32_t partner_base = cores_per_expert / 2u;
    // Several experts per group: the writer builds the weight tiles (FE_RSCALAR_CT: where these start).
    const uint32_t writer_rscalar_ct = static_cast<uint32_t>(writer_ct_args.size());
    writer_ct_args.insert(
        writer_ct_args.end(),
        {static_cast<uint32_t>(cb_bcast),
         static_cast<uint32_t>(cb_rscalar),
         num_weights,
         batch,
         input_tile_h,
         face_r_dim,
         num_face_rows,
         scalar_tile_bytes});
    auto make_writer = [&](const CoreRangeSet& cores, DataMovementProcessor proc, NOC noc) {
        KernelDescriptor writer_desc;
        writer_desc.kernel_source = std::string(kKernelDir) + "/dataflow/write_gate_up.cpp";
        writer_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
        writer_desc.core_ranges = cores;
        writer_desc.compile_time_args = writer_ct_args;
        writer_desc.config = DataMovementConfigDescriptor{.processor = proc, .noc = noc};
        if (rm_rows) {
            writer_desc.defines.emplace_back("INPUT_RM_ROWS", "1");
            if (input_replicated) {
                writer_desc.defines.emplace_back("INPUT_REPLICATED", "1");
            }
        }
        if (fuse_ar) {
            writer_desc.defines.emplace_back("FE_ALL_REDUCE", "1");
        }
        writer_desc.defines.emplace_back("FE_RSCALAR_CT", std::to_string(writer_rscalar_ct));
        for (const auto& cr : cores.ranges()) {
            for (const auto& core : cr) {
                const uint32_t idx = core_index_for(core);
                const uint32_t g = parallel_experts ? idx / cores_per_expert : 0u;
                const auto g_rect = group_rect(g);
                const auto g_leader = group_leader_noc(g);
                // Group-0 counterpart: same local index in columns 0-1 (or {0,0} on the 64-core path).
                const CoreCoord reduce_logical{parallel_experts ? (core.x % 2) : 0u, parallel_experts ? core.y : 0u};
                const auto reduce_noc = device->worker_core_from_logical_core(reduce_logical);
                std::vector<std::variant<uint32_t, Buffer*>> writer_args = {
                    out_buffer,
                    idx,
                    g_leader.first,
                    g_leader.second,
                    static_cast<uint32_t>(reduce_noc.x),
                    static_cast<uint32_t>(reduce_noc.y),
                    // hub1 of this core's group: the rectangle's far corner.
                    g_rect[2],
                    g_rect[3],
                    down_local_for(core),
                    input_buffer};
                if (fuse_ar) {
                    // Several experts per group: a slice's folder writes its sum into its down slot's place, so it
                    // reports to the sender of that slot's group-0 core.
                    const auto [ar_sender, ar_staging_slot] =
                        ar_sender_for(group_experts > 1u ? CoreCoord{core.x % 2u, core.y} : core);
                    writer_args.insert(
                        writer_args.end(),
                        {all_reduce->scratch,
                         all_reduce->device_index,
                         static_cast<uint32_t>(ar_sender.x),
                         static_cast<uint32_t>(ar_sender.y),
                         all_reduce->out_ready_sem_addr,
                         ar_staging_slot});
                    if (persistent != nullptr) {
                        writer_args.insert(
                            writer_args.end(), {persistent->out_ready1_sem_addr, persistent->out_staging});
                    }
                }
                // The group's shared aggregator (see shared_split), last.
                const uint32_t agg_idx = g * cores_per_expert + shared_first_local;
                const auto agg_noc =
                    device->worker_core_from_logical_core(CoreCoord{agg_idx / GRID_Y, agg_idx % GRID_Y});
                writer_args.push_back(static_cast<uint32_t>(agg_noc.x));
                writer_args.push_back(static_cast<uint32_t>(agg_noc.y));
                // The routed split's peer: a producer's partner, or a partner's producer (the other column, same row).
                const uint32_t local = parallel_experts ? idx % cores_per_expert : 0u;
                // Only the 6-expert grid has partners; elsewhere idx + partner_base can fall off the grid (the serial
                // grid's 80 cores: idx + 40 up to (14, 7)), so a core is its own (unused) peer.
                const uint32_t peer_idx = !parallel_experts       ? idx
                                          : local < num_producers ? idx + partner_base
                                                                  : (local >= partner_base ? idx - partner_base : idx);
                const auto peer_noc =
                    device->worker_core_from_logical_core(CoreCoord{peer_idx / GRID_Y, peer_idx % GRID_Y});
                writer_args.push_back(static_cast<uint32_t>(peer_noc.x));
                writer_args.push_back(static_cast<uint32_t>(peer_noc.y));
                // The gate_up K-split's peers (see kspl): a producer's kspl - 1 helpers, or a helper's producer.
                if (kspl > 1u) {
                    for (uint32_t q = 1; q < kspl; ++q) {
                        const uint32_t peer =
                            idx < num_producers ? idx + q * num_producers : (q == 1u ? idx % num_producers : idx);
                        const auto noc = device->worker_core_from_logical_core(core_of_index.at(peer));
                        writer_args.push_back(static_cast<uint32_t>(noc.x));
                        writer_args.push_back(static_cast<uint32_t>(noc.y));
                    }
                }
                // Several experts per group: the folder of each of this down slot's H-slices s, group s's core of the
                // slot (same row, the group's same column).
                if (group_experts > 1u) {
                    for (uint32_t sl = 0; sl < shards_per_core; ++sl) {
                        // slice sl's folder: group sl % groups (with more slices than groups, a group folds several)
                        const auto fold_noc = device->worker_core_from_logical_core(
                            CoreCoord{2u * (sl % num_expert_groups) + core.x % 2u, core.y});
                        writer_args.push_back(static_cast<uint32_t>(fold_noc.x));
                        writer_args.push_back(static_cast<uint32_t>(fold_noc.y));
                    }
                }
                writer_desc.emplace_runtime_args(core, writer_args);
            }
        }
        desc.kernels.push_back(std::move(writer_desc));
    };
    // The writer always takes the other DM processor on the other NoC, so hub1 -- whose reader is on
    // NOC 1 -- is the one core set whose writer runs on NOC 0 and keeps RISCV_1.
    if (!banked) {
        if (!writer_hub1_cores.empty()) {
            make_writer(writer_hub1_cores, DataMovementProcessor::RISCV_1, NOC::NOC_0);
        }
        make_writer(writer_noc1_cores, DataMovementProcessor::RISCV_1, NOC::NOC_1);
        make_writer(writer_noc0_cores, DataMovementProcessor::RISCV_0, NOC::NOC_0);
    } else {
        // ---- Banked path: reader (RISCV_0, NoC 0), compute and writer (RISCV_1, NoC 1) on every grid core. ----
        TT_FATAL(
            persistent != nullptr && fuse_ar && banked_waves <= 9u && k_tiles == kBankedBanks * 16u && i_tiles == 4u &&
                num_routed == 8u * batch && group_experts > 1u && input_tile_h == batch &&
                kBankedBanks % all_reduce->num_links == 0u &&
                static_cast<uint32_t>(device->num_dram_channels()) == kBankedBanks,
            "fused_experts banked: needs the persistent op with the reduce, up to 8 rows in (rows x 32) tiles, 12 DRAM "
            "banks, K = 192 tiles, I = 4 tiles, 8 routed experts a row");
        TT_FATAL(
            down_tile_bytes == weight_tile_bytes && weights_cb_bytes % (32u * weight_tile_bytes) == 0u &&
                weights_cb_bytes >= 8u * 32u * weight_tile_bytes,
            "fused_experts banked: routed gate/up and down share a dtype and cb_weights holds whole 32-tile chunks");
        const uint32_t banks_per_link = kBankedBanks / all_reduce->num_links;
        const uint32_t bank_out_tile_bytes = input_tile.get_tile_size(tt::DataFormat::Float16_b);
        const uint32_t bank_part_tile_bytes = input_tile.get_tile_size(tt::DataFormat::Float32);
        const uint32_t half_bytes = ar_cores_per_link *
                                    (operation_attributes.output_memory_config.shard_spec()->shape[1] / TILE_DIM) *
                                    out_tile_bytes;
        TT_FATAL(
            half_bytes == banks_per_link * 16u * bank_out_tile_bytes && out_tile_bytes == bank_out_tile_bytes,
            "fused_experts banked: a link's staging half ({} B) must hold its {} banks' 16 output tiles",
            half_bytes,
            banks_per_link);
        // Every grid core but the router's partial cores (their own kernels) runs the banked kernels.
        std::vector<CoreRange> banked_ranges;
        for (uint32_t y = 0; y < GRID_Y; ++y) {
            for (uint32_t x = 0; x < GRID_X; ++x) {
                const CoreCoord c{x, y};
                if (std::find(router_part_list.begin(), router_part_list.end(), c) == router_part_list.end() &&
                    !(col_router &&
                      std::find(router_reducers.begin(), router_reducers.end(), c) != router_reducers.end())) {
                    banked_ranges.emplace_back(c, c);
                }
            }
        }
        const CoreRangeSet banked_cores(banked_ranges);
        auto xy_of = [&](const CoreCoord& c) {
            const auto n = device->worker_core_from_logical_core(c);
            return static_cast<uint32_t>((n.x << 16) | n.y);
        };
        const uint32_t hit_gu_addrs = num_weights + num_active * batch;
        const uint32_t hit_dn_addrs = hit_gu_addrs + num_active;

        std::vector<uint32_t> b_reader_ct = {
            sem_id,
            static_cast<uint32_t>(cb_input),
            k_tiles,
            static_cast<uint32_t>(cb_bcast),
            hit_gu_addrs,
            hit_dn_addrs,
            static_cast<uint32_t>(cb_weights),
            static_cast<uint32_t>(cb_bws),
            weight_tile_bytes,
            shared_gate_up_tile_bytes,
            num_routed,
            static_cast<uint32_t>(cb_bhin),
            static_cast<uint32_t>(cb_bhw),
            num_weights,
            batch,
            sem_weights_id,
            kBankedBanks};
        TensorAccessorArgs(*gate_up0_buffer).append_to(b_reader_ct);
        TensorAccessorArgs(*down0_buffer).append_to(b_reader_ct);
        TensorAccessorArgs(*shared_gate_up_buffer).append_to(b_reader_ct);
        TensorAccessorArgs(*shared_down_buffer).append_to(b_reader_ct);
        const char* pf_env = std::getenv("TT_FUSED_EXPERTS_BANKED_PREFETCH");
        const bool b_prefetch = pf_env == nullptr || std::string(pf_env) != "0";
        if (b_prefetch) {
            TensorAccessorArgs(*layer_table_buffer).append_to(b_reader_ct);
            b_reader_ct.push_back(operation_attributes.persistent->num_layers);
        }
        KernelDescriptor b_reader;
        b_reader.kernel_source = std::string(kKernelDir) + "/dataflow/banked_reader.cpp";
        b_reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
        b_reader.core_ranges = banked_cores;
        b_reader.compile_time_args = b_reader_ct;
        b_reader.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
        if (sharded_router) {
            b_reader.defines.emplace_back("FE_B_ROUTER_PARTS", std::to_string(router_parts) + "u");
            if (std::getenv("TT_FUSED_EXPERTS_BANKED_NO_IDS_WAIT") != nullptr) {
                b_reader.defines.emplace_back("FE_B_NO_IDS_WAIT", "1");
            }
            b_reader.defines.emplace_back("FE_B_ROUTER_SEM", std::to_string(sem_reduce_id));
        }
        if (b_prefetch) {
            b_reader.defines.emplace_back("FE_B_PREFETCH", "1");
            if (sharded_router) {
                b_reader.defines.emplace_back("FE_B_PART_NOTIFY", std::to_string(router_parts) + "u");
            }
        }

        KernelDescriptor b_compute;
        b_compute.kernel_source = std::string(kKernelDir) + "/compute/banked_compute.cpp";
        b_compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
        b_compute.core_ranges = banked_cores;
        b_compute.compile_time_args = {
            static_cast<uint32_t>(cb_input),
            static_cast<uint32_t>(cb_weights),
            static_cast<uint32_t>(cb_bws),
            static_cast<uint32_t>(cb_bpart),
            static_cast<uint32_t>(cb_bact),
            static_cast<uint32_t>(cb_bout),
            static_cast<uint32_t>(cb_bhin),
            static_cast<uint32_t>(cb_bhw),
            k_tiles,
            num_routed,
            limit_bits,
            shared_limit_bits,
            kBankedBanks,
            batch};
        if (const char* dbg = std::getenv("TT_FUSED_EXPERTS_BANKED_DEBUG")) {
            b_compute.defines.emplace_back("FE_B_DEBUG", dbg);
        }
        if (const char* dbg = std::getenv("TT_FUSED_EXPERTS_BANKED_OUT_ACT")) {
            b_compute.defines.emplace_back("FE_B_DEBUG_OUT_ACT", std::string(dbg) + "u");
        }
        b_compute.config = ComputeConfigDescriptor{
            .math_fidelity = MathFidelity::LoFi,
            .fp32_dest_acc_en = true,
            .dst_full_sync_en = true,  // the down's 16 one-row output tiles in one fp32 DEST
        };

        KernelDescriptor b_writer;
        b_writer.kernel_source = std::string(kKernelDir) + "/dataflow/banked_writer.cpp";
        b_writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
        b_writer.core_ranges = banked_cores;
        b_writer.compile_time_args = {
            static_cast<uint32_t>(cb_bpart),
            static_cast<uint32_t>(cb_bact),
            sem_bcast_id,
            static_cast<uint32_t>(cb_bout),
            static_cast<uint32_t>(cb_bhin),
            batch,
            sem_ar_ready_id,
            num_routed,
            half_bytes,
            kBankedBanks,
            banks_per_link,
            bank_part_tile_bytes,
            bank_out_tile_bytes};
        b_writer.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};

        for (uint32_t y = 0; y < GRID_Y; ++y) {
            for (uint32_t x = 0; x < GRID_X; ++x) {
                const CoreCoord core{x, y};
                if (!banked_cores.contains(core)) {
                    continue;
                }
                const auto bit = std::find(bank_cores.begin(), bank_cores.end(), core);
                const auto hit = std::find(helper_cores.begin(), helper_cores.end(), core);
                std::vector<uint32_t> rd_args;
                std::vector<std::variant<uint32_t, Buffer*>> wr_args;
                if (bit != bank_cores.end()) {
                    const uint32_t b = static_cast<uint32_t>(bit - bank_cores.begin());
                    rd_args = {1u, b};
                    wr_args = {1u, b, all_reduce->scratch};
                    for (uint32_t link = 0; link < all_reduce->num_links; ++link) {
                        const auto n = device->worker_core_from_logical_core(ar_senders[link]);
                        wr_args.push_back(static_cast<uint32_t>(n.x));
                        wr_args.push_back(static_cast<uint32_t>(n.y));
                    }
                    for (const auto& h : helper_cores) {
                        wr_args.push_back(xy_of(h));
                    }
                } else if (hit != helper_cores.end()) {
                    const uint32_t slot = static_cast<uint32_t>(hit - helper_cores.begin());
                    rd_args = {2u, slot};
                    wr_args = {2u, slot};
                    for (const auto& bc : bank_cores) {
                        wr_args.push_back(xy_of(bc));
                    }
                } else {
                    rd_args = {0u, 0u};
                    wr_args = {0u, 0u};
                }
                std::vector<uint32_t> b_rd_args = {
                    rd_args[0], rd_args[1], static_cast<uint32_t>(layer_table_buffer->address())};
                for (const auto& pc : router_part_list) {
                    b_rd_args.push_back(xy_of(pc));
                }
                b_reader.runtime_args.emplace_back(
                    core, KernelDescriptor::CoreRuntimeArgs(b_rd_args.begin(), b_rd_args.end()));
                b_compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{rd_args[0], rd_args[1]});
                b_writer.emplace_runtime_args(core, wr_args);
            }
        }
        for (KernelDescriptor* kernel : {&b_reader, &b_compute, &b_writer}) {
            kernel->defines.emplace_back("FE_BANK_SPLIT", std::to_string(bank_split) + "u");
            kernel->defines.emplace_back("FE_HELPER_SETS", std::to_string(kBankedHelperSets) + "u");
        }
        desc.kernels.push_back(std::move(b_reader));
        desc.kernels.push_back(std::move(b_compute));
        desc.kernels.push_back(std::move(b_writer));
    }

    // ---- In-op router on the router cores: bias reader + top-k (NoC 0) and the gate compute. ----
    // The persistent op's candidate slots (one slot per chip for each requester, whose one row in flight they hold),
    // in the reduce scratch past a sender's staging and source ring, at the same address on every core: the route
    // merge's, the reducer's own copy, and the exchange sender's (router_reduce.cpp, fe_reduce_sender.cpp). Then the
    // route merge's ring of the routed rows' headers (persistent.h kFeMergeRingBytes).
    const uint32_t cand_sets =
        persistent != nullptr
            ? static_cast<uint32_t>(operation_attributes.persistent->input_socket_config_addresses.size())
            : 0u;
    constexpr uint32_t kMergeRingBytes = 16u * 64u;
    auto cand_slots_addr = [&]() -> uint32_t {
        const uint32_t ar_core_bytes =
            (operation_attributes.output_memory_config.shard_spec()->shape[1] / TILE_DIM) * out_tile_bytes;
        const uint32_t offset = tt::align(2u * ar_cores_per_link * ar_core_bytes + kFeSourceRingBytes, 64u);
        const uint32_t end = offset + cand_sets * num_router_cores * router_cand_slot_bytes + kMergeRingBytes;
        TT_FATAL(
            end <= all_reduce->scratch->aligned_size_per_bank(),
            "fused_experts: the sharded router's candidate slots and merge ring end at {} B, past the {} B scratch",
            end,
            all_reduce->scratch->aligned_size_per_bank());
        return static_cast<uint32_t>(all_reduce->scratch->address()) + offset;
    };
    auto merge_ring_addr = [&]() -> uint32_t {
        return cand_slots_addr() + cand_sets * num_router_cores * router_cand_slot_bytes;
    };
    if (sharded_router) {
        TT_FATAL(fuse_ar && !ar_senders.empty(), "fused_experts: the sharded router exchanges through link 0's sender");
        const auto merge_noc = device->worker_core_from_logical_core(route_merge);
        [[maybe_unused]] const auto reducer_noc = device->worker_core_from_logical_core(router_reducer);
        const auto exchange_noc = device->worker_core_from_logical_core(ar_senders[0]);

        std::vector<uint32_t> part_reader_ct_args = {
            cb_rin,
            k_tiles,
            cb_rw,
            router_k_slice,
            router_tile_bytes,
            cb_rpart,
            cb_rparts,
            router_part_tile_bytes,
        };
        TensorAccessorArgs(*router_weight_buffer).append_to(part_reader_ct_args);
        const char* rp_pf_env = std::getenv("TT_FUSED_EXPERTS_BANKED_PREFETCH");
        const bool rp_prefetch = banked && (rp_pf_env == nullptr || std::string(rp_pf_env) != "0");
        if (rp_prefetch) {
            TensorAccessorArgs(*layer_table_buffer).append_to(part_reader_ct_args);
            part_reader_ct_args.push_back(operation_attributes.persistent->num_layers);
        }
        KernelDescriptor part_reader;
        part_reader.kernel_source = std::string(kKernelDir) + "/dataflow/router_partial.cpp";
        part_reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
        part_reader.core_ranges = router_part_cores;
        part_reader.compile_time_args = part_reader_ct_args;
        part_reader.config =
            DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
        if (banked) {
            part_reader.defines.emplace_back("FE_RP_NOTIFY", std::to_string(bank_cores.size()) + "u");
            part_reader.defines.emplace_back("FE_RP_NOTIFY_SEM", std::to_string(sem_reduce_id));
            if (rp_prefetch) {
                part_reader.defines.emplace_back("FE_RP_PREFETCH", "1");
            }
        }
        if (parts_route) {
            part_reader.defines.emplace_back("FE_RP_ROUTE_MAILBOX", std::to_string(kPartsRouteMailboxSem));
        }
        if (col_router) {
            TT_FATAL(rp_prefetch, "fused_experts: the column router needs the banked prefetch");
            part_reader.defines.emplace_back("FE_RP_COLS", std::to_string(kColRouterCols) + "u");
        }
        // TT_FUSED_EXPERTS_ROUTER_SLOTS: a chip whose slots are all padding (every merge skips them) reads no gate.
        if (const char* active = std::getenv("TT_FUSED_EXPERTS_ROUTER_SLOTS");
            active != nullptr && banked && std::getenv("TT_FE_IDLE_PARTS_READ") == nullptr) {
            const uint32_t n = static_cast<uint32_t>(std::atoi(active));
            const uint32_t first_vc =
                col_router ? kColRouterCols * (all_reduce->device_index / kColRouterCols) : all_reduce->device_index;
            if (first_vc >= n) {
                part_reader.defines.emplace_back("FE_RP_IDLE", "1");
            }
        }
        KernelDescriptor part_compute;
        part_compute.kernel_source = std::string(kKernelDir) + "/compute/router_partial.cpp";
        part_compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
        part_compute.core_ranges = router_part_cores;
        part_compute.compile_time_args = {cb_rin, k_tiles, cb_rw, cb_rpart, router_k_slice};
        // custom_mm, as in matmul_decode: LoFi and a 16-bit DEST; sharded_precise: HiFi4 and an fp32 DEST, as the
        // unsharded router_precise (Wormhole's custom_mm at ct_dim 1), its partial packed fp32.
        MathFidelity part_fidelity = sharded_precise ? MathFidelity::HiFi4 : MathFidelity::LoFi;
        if (const char* f = std::getenv("TT_FE_ROUTER_FIDELITY"); f != nullptr) {  // TEMP experiment: 2 / 3 / 4
            part_fidelity = f[0] == '2' ? MathFidelity::HiFi2 : f[0] == '3' ? MathFidelity::HiFi3 : MathFidelity::HiFi4;
        }
        part_compute.config =
            ComputeConfigDescriptor{.math_fidelity = part_fidelity, .fp32_dest_acc_en = sharded_precise};
        for (uint32_t p = 0; p < router_parts; ++p) {
            const CoreCoord core = router_part_list[p];
            // Part p: K slice p % parts_per_reducer of gate column p / parts_per_reducer, into that column's reducer.
            const uint32_t slice = p % parts_per_reducer;
            const uint32_t column = p / parts_per_reducer;
            const auto rnoc = device->worker_core_from_logical_core(router_reducers[column]);
            std::vector<uint32_t> part_args = {
                slice * router_k_slice,
                slice,
                static_cast<uint32_t>(rnoc.x),
                static_cast<uint32_t>(rnoc.y),
                persistent->parts_sem_addr};
            if (banked) {
                for (const auto& bc : bank_cores) {
                    const auto n = device->worker_core_from_logical_core(bc);
                    part_args.push_back(static_cast<uint32_t>((n.x << 16) | n.y));
                }
                // The persistent op launches once and holds its layer table for its life.
                const auto layer_table_addr = static_cast<uint32_t>(layer_table_buffer->address());  // smuggled-rta-ok
                part_args.push_back(layer_table_addr);
                part_args.push_back(column);
            }
            part_reader.runtime_args.emplace_back(
                core, KernelDescriptor::CoreRuntimeArgs(part_args.begin(), part_args.end()));
            part_compute.runtime_args.emplace_back(core, KernelDescriptor::CoreRuntimeArgs{slice * router_k_slice});
        }
        desc.kernels.push_back(std::move(part_reader));
        desc.kernels.push_back(std::move(part_compute));

        TT_FATAL(!col_router || batch == 1u, "fused_experts: the column router takes one-row blocks");
        for (uint32_t j = 0; j < num_reducers; ++j) {
            const CoreCoord rcore = router_reducers[j];
            // The candidate slot this reducer fills: the chip's own, or (column router) virtual chip 4 r + j of the
            // chip's mesh row r -- its bias tile and its slot on every merge of the column.
            const uint32_t vc = col_router ? kColRouterCols * (all_reduce->device_index / kColRouterCols) + j
                                           : all_reduce->device_index;
            std::vector<uint32_t> reducer_reader_ct_args = {
                cb_rparts,
                parts_per_reducer,
                cb_rbias,
                cb_rout,
                top_k,
                vc,
                router_cand_slot_bytes,
                num_router_cores,
                sem_router_id,
                router_tiles,
                static_cast<uint32_t>(router_bias_buffer->page_size()),
            };
            TensorAccessorArgs(*router_bias_buffer).append_to(reducer_reader_ct_args);
            reducer_reader_ct_args.push_back(batch);
            KernelDescriptor reducer_reader;
            reducer_reader.kernel_source = std::string(kKernelDir) + "/dataflow/router_reduce.cpp";
            reducer_reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
            reducer_reader.core_ranges = CoreRangeSet(CoreRange(rcore, rcore));
            reducer_reader.compile_time_args = reducer_reader_ct_args;
            reducer_reader.config =
                DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
            if (const char* d = std::getenv("TT_FE_DEBUG_TOPK_DELAY"); d != nullptr) {  // TEMP sensitivity test
                reducer_reader.defines.emplace_back("FE_DEBUG_TOPK_DELAY", std::string(d) + "u");
            }
            reducer_reader.emplace_runtime_args(
                rcore,
                {cand_slots_addr(),
                 static_cast<uint32_t>(merge_noc.x),
                 static_cast<uint32_t>(merge_noc.y),
                 static_cast<uint32_t>(exchange_noc.x),
                 static_cast<uint32_t>(exchange_noc.y),
                 persistent->parts_sem_addr,
                 persistent->cand_ready_sem_addr,
                 persistent->forwarded_sem_addr});
            KernelDescriptor reducer_compute;
            reducer_compute.kernel_source = std::string(kKernelDir) + "/compute/router_reduce.cpp";
            reducer_compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
            reducer_compute.core_ranges = CoreRangeSet(CoreRange(rcore, rcore));
            reducer_compute.compile_time_args = {
                cb_rparts, parts_per_reducer, cb_rbias, cb_rout, router_tiles, vc, batch};
            // fp32 DEST, so the partials add without a 16-bit rounding per step.
            ComputeConfigDescriptor reducer_config{.math_fidelity = MathFidelity::HiFi4, .fp32_dest_acc_en = true};
            if (sharded_precise) {
                // fp32 partials unpacked straight to DEST and added on the SFPU (exact), sigmoid scores, and fp32
                // [score, ranking] tiles for the reader's top-k.
                reducer_config.unpack_to_dest_mode.assign(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
                for (uint32_t cb : {cb_rparts, cb_rparts + kOneRowCbOffset}) {
                    if (cb < NUM_CIRCULAR_BUFFERS) {
                        reducer_config.unpack_to_dest_mode[cb] = UnpackToDestMode::UnpackToDestFp32;
                    }
                }
            }
            reducer_compute.config = reducer_config;
            if (sharded_precise) {
                reducer_compute.defines.emplace_back("FE_ROUTER_SIGMOID", "1");
                reducer_compute.defines.emplace_back("FE_ROUTER_FP32_OUT", "1");
                reducer_reader.defines.emplace_back("FE_ROUTER_FP32_OUT", "1");
            }
            // Several rows: the reducer's RISCV_1 (FE_TOPK_HELPER) takes the second half of the rows' top-k, handed
            // over through four semaphores of the reducer core. 11-13 are the control core's elsewhere; 14 is the route
            // merge's expert-go, unused on the reducer. The slot semaphore is the address the reader will copy, so the
            // helper writes that slot instead of recomputing it from the header.
            // TT_FE_TOPK_SPLIT (default on, =0 for off; one-row fp32 router): the helper takes experts 16-31 of the
            // row's top-k instead.
            const char* split_env = std::getenv("TT_FE_TOPK_SPLIT");
            const bool topk_split1 = batch == 1u && sharded_precise && !(split_env != nullptr && split_env[0] == '0');
            if (batch > 1u || topk_split1) {
                constexpr uint32_t sem_topk_go_id = 11;
                constexpr uint32_t sem_topk_addr_id = 12;
                constexpr uint32_t sem_topk_done_id = 13;
                constexpr uint32_t sem_topk_slot_id = 14;
                for (uint32_t id : {sem_topk_go_id, sem_topk_addr_id, sem_topk_done_id, sem_topk_slot_id}) {
                    desc.semaphores.push_back(SemaphoreDescriptor{
                        .id = id,
                        .core_type = CoreType::WORKER,
                        .core_ranges = CoreRangeSet(CoreRange(rcore, rcore)),
                        .initial_value = 0,
                    });
                }
                KernelDescriptor helper = reducer_reader;
                helper.config =
                    DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
                helper.defines.emplace_back("FE_TOPK_HELPER", "1");
                for (KernelDescriptor* k : {&reducer_reader, &helper}) {
                    k->defines.emplace_back("FE_TOPK_SEM_GO", std::to_string(sem_topk_go_id));
                    k->defines.emplace_back("FE_TOPK_SEM_ADDR", std::to_string(sem_topk_addr_id));
                    k->defines.emplace_back("FE_TOPK_SEM_DONE", std::to_string(sem_topk_done_id));
                    k->defines.emplace_back("FE_TOPK_SEM_SLOT", std::to_string(sem_topk_slot_id));
                    if (topk_split1) {
                        k->defines.emplace_back("FE_TOPK_SPLIT1", "1");
                    }
                }
                desc.kernels.push_back(std::move(helper));
            }
            desc.kernels.push_back(std::move(reducer_reader));
            desc.kernels.push_back(std::move(reducer_compute));
        }
        // The route merge takes every chip's candidates from the slots.
        for (auto& kernel : desc.kernels) {
            if (kernel.kernel_source.ends_with("/dataflow/compute_expert_ids.cpp") &&
                kernel.core_ranges.contains(CoreRangeSet(CoreRange(route_merge, route_merge)))) {
                kernel.defines.emplace_back("FE_ROUTER_SHARDED", "1");
                if (const char* v = std::getenv("TT_FE_IDS_LINKED"); !(v != nullptr && v[0] == '0')) {
                    kernel.defines.emplace_back("FE_IDS_LINKED", "1");
                }
                if (const char* v = std::getenv("TT_FE_MERGE_FAST1"); !(v != nullptr && v[0] == '0')) {
                    kernel.defines.emplace_back("FE_MERGE_FAST1", "1");
                }
                kernel.defines.emplace_back("FE_CAND_ADDR", std::to_string(cand_slots_addr()) + "u");
                kernel.defines.emplace_back("FE_NUM_REQUESTERS", std::to_string(cand_sets) + "u");
                kernel.defines.emplace_back("FE_MERGE_RING_ADDR", std::to_string(merge_ring_addr()) + "u");
            }
        }
    } else if (run_router) {
        std::vector<uint32_t> router_reader_ct_args = {
            cb_rin,
            k_tiles,
            cb_rw,
            cb_rbias,
            static_cast<uint32_t>(router_bias_buffer->page_size()),
            router_tiles,
            cb_rout,
            cb_routing,
            router_cand_offset,
            router_cand_slot_bytes,
            sem_router_id,
            top_k,
            num_router_cores,
            router_gate_in_dram ? 1u : 0u,
            router_piece_tiles,
            router_tile_bytes,
            sem_input_id,
            batch,  // token rows: each scored, ranked and top-k'd on its own ((batch x 32) tiles)
        };
        TensorAccessorArgs(*router_bias_buffer).append_to(router_reader_ct_args);
        TensorAccessorArgs(*router_weight_buffer).append_to(router_reader_ct_args);

        KernelDescriptor router_reader_desc;
        router_reader_desc.kernel_source = std::string(kKernelDir) + "/dataflow/router_topk.cpp";
        router_reader_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
        router_reader_desc.core_ranges = router_cores;
        router_reader_desc.compile_time_args = router_reader_ct_args;
        router_reader_desc.config = DataMovementConfigDescriptor{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::NOC_0,
        };
        add_reader_input_define(router_reader_desc);

        KernelDescriptor router_compute_desc;
        router_compute_desc.kernel_source = std::string(kKernelDir) + "/compute/router_scores.cpp";
        router_compute_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
        router_compute_desc.core_ranges = router_cores;
        router_compute_desc.compile_time_args = {
            cb_rin, k_tiles, cb_rw, cb_rbias, router_tiles, cb_rout, num_router_cores, router_piece_tiles, batch};
        // custom_mm, as in matmul_decode: LoFi only, and its split_acc finalization assumes a 16-bit DEST.
        // router_precise: HiFi4 and an fp32 DEST (see its definition).
        router_compute_desc.config = ComputeConfigDescriptor{
            .math_fidelity = router_precise ? MathFidelity::HiFi4 : MathFidelity::LoFi,
            .fp32_dest_acc_en = router_precise,
        };
        if (router_precise) {
            router_reader_desc.defines.emplace_back("FE_ROUTER_FP32_OUT", "1");
        }
        if (operation_attributes.router_sigmoid) {
            router_compute_desc.defines.emplace_back("FE_ROUTER_SIGMOID", "1");
        }

        const auto merge_noc = device->worker_core_from_logical_core(ids_sender);
        for (uint32_t c = 0; c < num_router_cores; ++c) {
            const CoreCoord core{c, GRID_Y};
            // The bias and gate are bound as buffers so a program-cache hit patches their addresses (an L1
            // gate's cb_rw alias follows it the same way).
            router_reader_desc.emplace_runtime_args(
                core,
                {router_bias_buffer,
                 router_weight_buffer,
                 router_tile_count(c),
                 c,
                 static_cast<uint32_t>(merge_noc.x),
                 static_cast<uint32_t>(merge_noc.y)});
            router_compute_desc.runtime_args.emplace_back(
                core, KernelDescriptor::CoreRuntimeArgs{c, router_tile_count(c)});
        }
        desc.kernels.push_back(std::move(router_reader_desc));
        desc.kernels.push_back(std::move(router_compute_desc));
    }

    // ---- Fused TP all-reduce: the senders, and the CBs the output cores exchange slots through. ----
    if (fuse_ar) {
        const CoreRangeSet ar_out_set = operation_attributes.output_memory_config.shard_spec()->grid;
        // One slot is an output shard: kLocalTiles 1x32 faces, the writer's out_tile_bytes pages.
        const uint32_t shard_pages = operation_attributes.output_memory_config.shard_spec()->shape[1] / TILE_DIM;
        CoreRangeSet ar_sender_set;
        for (const auto& c : ar_senders) {
            ar_sender_set = ar_sender_set.merge(CoreRangeSet(CoreRange(c, c)));
        }

        // Before the fabric connections below, which take the first semaphore ids still free on a sender.
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_ar_ready_id,
            .core_type = CoreType::WORKER,
            .core_ranges = ar_sender_set,
            .initial_value = 0,
        });
        // The persistent op's (see persistent.h): the writers' iteration count, read by their own core's
        // reader; the senders' go; and the control core's ready count and output handshake.
        constexpr uint32_t sem_writer_done_id = 7;
        constexpr uint32_t sem_go_id = 8;
        constexpr uint32_t sem_ready_id = 9;
        constexpr uint32_t sem_out_count_id = 10;
        constexpr uint32_t sem_out_done_id = 11;
        constexpr uint32_t sem_out_stop_id = 12;
        const CoreCoord ctrl_core = persistent != nullptr ? operation_attributes.persistent->socket_core : CoreCoord{};
        const CoreRangeSet ctrl_set{CoreRange(ctrl_core, ctrl_core)};
        if (persistent != nullptr) {
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = sem_writer_done_id,
                .core_type = CoreType::WORKER,
                .core_ranges = all_cores,
                .initial_value = 0,
            });
            desc.semaphores.push_back(SemaphoreDescriptor{
                .id = sem_go_id,
                .core_type = CoreType::WORKER,
                .core_ranges = ar_sender_set,
                .initial_value = 0,
            });
            for (uint32_t s :
                 {sem_ready_id,
                  sem_out_count_id,
                  sem_out_done_id,
                  sem_out_stop_id,
                  sem_route_ready_id,
                  sem_reduce_ready_id}) {
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = s,
                    .core_type = CoreType::WORKER,
                    .core_ranges = ctrl_set,
                    .initial_value = 0,
                });
            }
            if (parts_route) {
                // The partial cores' cb_rin address, from part 0 at launch.
                desc.semaphores.push_back(SemaphoreDescriptor{
                    .id = kPartsRouteMailboxSem,
                    .core_type = CoreType::WORKER,
                    .core_ranges = ctrl_set,
                    .initial_value = 0,
                });
            }
        }
        // The output cores push exactly their ring_size slots, which the compute pops in one go. The
        // senders take the scratch base -- their staging -- from their own cb_ar_scratch, so they
        // declare it too, over their link's run of slots.
        // The persistent root sums the two halves of the scratch in alternate iterations, and the persistent
        // senders stage them in two halves of their run.
        const uint32_t core_bytes = shard_pages * out_tile_bytes;
        desc.cbs.push_back(CBDescriptor{
            .total_size = (persistent != nullptr ? 2u : 1u) * all_reduce->ring_size * core_bytes,
            .core_ranges = ar_out_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_ar_scratch,
                .data_format = out_df,
                .page_size = out_tile_bytes,
                .tile = input_tile_desc,
            }}},
            .buffer = all_reduce->scratch,
        });
        desc.cbs.push_back(CBDescriptor{
            .total_size = (persistent != nullptr ? 2u : 1u) * ar_cores_per_link * core_bytes,
            .core_ranges = ar_sender_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_ar_scratch,
                .data_format = out_df,
                .page_size = out_tile_bytes,
                .tile = input_tile_desc,
            }}},
            .buffer = all_reduce->scratch,
        });
        desc.cbs.push_back(CBDescriptor{
            .total_size = shard_pages * out_tile_bytes,
            .core_ranges = ar_out_set,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = cb_ar_out,
                .data_format = out_df,
                .page_size = out_tile_bytes,
                .tile = input_tile_desc,
            }}},
            .buffer = out_buffer,
        });
        // Each output core's slot goes out as a single packet.
        // (The persistent op's sender splits its sends into packets itself.)
        TT_FATAL(
            persistent != nullptr || core_bytes <= tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*device),
            "fused_experts: an all_reduce slot of {} B exceeds the {} B fabric packet",
            core_bytes,
            tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*device));

        // RISCV_1: the one DM processor a router core leaves free (its router_topk reader is RISCV_0).
        // Pushed before its runtime args, which the fabric connections append to it by kernel index.
        // The persistent op does no cross-chip reduce (fe_reduce_sender.cpp): each sender sends its link's part
        // of this chip's partial row to every chip of the iteration's requester, which sums the chips' partials.
        KernelDescriptor ar_sender;
        ar_sender.source_type = KernelDescriptor::SourceType::FILE_PATH;
        ar_sender.core_ranges = ar_sender_set;
        if (const char* div = std::getenv("TT_FUSED_EXPERTS_DEBUG_RED_DIV")) {
            ar_sender.defines.emplace_back("FE_RED_DEBUG_DIV", std::string(div) + "u");
        }
        // On a sender, past its staging's two halves: the source ring the control core writes each iteration's
        // requester into.
        const uint32_t part_bytes = ar_cores_per_link * core_bytes;
        const uint32_t sender_ring_addr = static_cast<uint32_t>(all_reduce->scratch->address()) + 2u * part_bytes;
        if (persistent != nullptr) {
            const auto& params = *operation_attributes.persistent;
            TT_FATAL(
                ar_out_cores.size() == ar_cores_per_link * all_reduce->num_links &&
                    params.row_bytes == part_bytes * all_reduce->num_links,
                "fused_experts: the persistent op sends a row as {} parts of {} output cores each, but the output has "
                "{} cores and a {} B row",
                all_reduce->num_links,
                ar_cores_per_link,
                ar_out_cores.size(),
                params.row_bytes);
            TT_FATAL(
                (2u * part_bytes + kFeSourceRingBytes) <= all_reduce->scratch->aligned_size_per_bank(),
                "fused_experts: a sender's staging and source ring take {} B of the {} B scratch",
                2u * part_bytes + kFeSourceRingBytes,
                all_reduce->scratch->aligned_size_per_bank());
            ar_sender.kernel_source = std::string(kKernelDir) + "/dataflow/fe_reduce_sender.cpp";
            ar_sender.compile_time_args = {
                all_reduce->device_index,
                part_bytes,
                sem_ar_ready_id,
                sem_go_id,
                cb_ar_scratch,
                static_cast<uint32_t>(params.partials_addresses.size()),
                static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes()),
                params.num_chips,
                router_cand_slot_bytes,
                sem_router_id,
                params.sub_parts,
                // The block rows: a one-row request's partial is row 0 of them (see persistent.h kFeHdrRows).
                batch,
            };
            TT_FATAL(
                batch == 1u || (part_bytes / params.sub_parts) % (32u * batch) == 0u,
                "fused_experts: a sum core's part of a {}-row block ({} B) is not whole (rows x 32) tile faces",
                batch,
                part_bytes / params.sub_parts);
        } else {
            ar_sender.kernel_source = std::string(kKernelDir) + "/dataflow/ar_sender.cpp";
            ar_sender.compile_time_args = {
                all_reduce->device_index,
                static_cast<uint32_t>(all_reduce->branches.size()),
                core_bytes,
                sem_ar_ready_id,
                cb_ar_scratch,
            };
            ar_sender.common_runtime_args = {all_reduce->out_ready_sem_addr};
        }
        ar_sender.config = DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::NOC_1};
        tt::tt_metal::KernelHandle ar_sender_id = desc.kernels.size();
        desc.kernels.push_back(std::move(ar_sender));

        const auto src_node = device->get_fabric_node_id(all_reduce->coord);
        const auto api_type = tt::tt_fabric::is_2d_fabric_config(tt::tt_fabric::GetFabricConfig())
                                  ? tt::tt_fabric::FabricApiType::Mesh
                                  : tt::tt_fabric::FabricApiType::Linear;
        for (uint32_t link = 0; link < all_reduce->num_links; ++link) {
            const uint32_t first = link * ar_cores_per_link;
            const uint32_t count =
                std::min<uint32_t>(ar_cores_per_link, static_cast<uint32_t>(ar_out_cores.size()) - first);
            // Several experts per group: each output core's H-slices arrive one by one, from their folders.
            std::vector<uint32_t> sender_args = {
                banked ? static_cast<uint32_t>(bank_cores.size()) / all_reduce->num_links
                       : (group_experts > 1u ? count * shards_per_core : count)};
            std::vector<tt::tt_fabric::FabricNodeId> dst_nodes;
            if (persistent != nullptr) {
                const auto& params = *operation_attributes.persistent;
                sender_args.push_back(sender_ring_addr);
                const auto& routes = params.partials_route_args.at(all_reduce->device_index);
                const auto& connection_index = params.partials_connection_index.at(all_reduce->device_index);
                for (size_t k = 0; k < params.partials_addresses.size(); ++k) {
                    sender_args.push_back(connection_index.at(k));
                    sender_args.push_back(params.partials_addresses[k]);
                    for (uint32_t sp = 0; sp < params.sub_parts; ++sp) {
                        sender_args.push_back(params.sum_core_noc_xs[k].at(link * params.sub_parts + sp));
                    }
                    for (uint32_t sp = 0; sp < params.sub_parts; ++sp) {
                        sender_args.push_back(params.sum_core_noc_ys[k].at(link * params.sub_parts + sp));
                    }
                    sender_args.push_back(static_cast<uint32_t>(routes[k].size() / kD2DRouteArgs));
                    sender_args.insert(sender_args.end(), routes[k].begin(), routes[k].end());
                }
                const auto& mesh_ids = params.partials_connection_mesh_ids.at(all_reduce->device_index);
                const auto& chip_ids = params.partials_connection_chip_ids.at(all_reduce->device_index);
                for (size_t c = 0; c < chip_ids.size(); ++c) {
                    dst_nodes.push_back(tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{mesh_ids[c]}, chip_ids[c]));
                }
                // Link 0 also carries the sharded router's candidate exchange, along the whole-mesh branches, each
                // on the connection in its first hop's direction (shared with the partials' when they go there).
                const bool exchange = sharded_router && link == 0u;
                // The spine branches (N / S legs, the farther chips) first.
                auto exchange_branches = col_router ? all_reduce->col_branches : all_reduce->branches;
                if (std::getenv("TT_FE_EXCHANGE_LINE_FIRST") == nullptr) {
                    std::stable_sort(
                        exchange_branches.begin(), exchange_branches.end(), [](const auto& a, const auto& b) {
                            const auto ns = [](const auto& br) {
                                return br.hops[tt::tt_fabric::eth_chan_directions::NORTH] +
                                       br.hops[tt::tt_fabric::eth_chan_directions::SOUTH];
                            };
                            return ns(a) > ns(b);
                        });
                }
                sender_args.push_back(exchange ? static_cast<uint32_t>(exchange_branches.size()) : 0u);
                if (exchange) {
                    TT_FATAL(
                        exchange_branches.size() <= kMaxExchangeRoutes,
                        "fused_experts: the candidate exchange takes {} branches, more than the sender's {}",
                        exchange_branches.size(),
                        kMaxExchangeRoutes);
                    const auto merge_noc = device->worker_core_from_logical_core(route_merge);
                    const auto reducer_noc = device->worker_core_from_logical_core(router_reducer);
                    sender_args.insert(
                        sender_args.end(),
                        {cand_slots_addr(),
                         static_cast<uint32_t>(merge_noc.x),
                         static_cast<uint32_t>(merge_noc.y),
                         static_cast<uint32_t>(reducer_noc.x),
                         static_cast<uint32_t>(reducer_noc.y),
                         persistent->cand_ready_sem_addr,
                         persistent->forwarded_sem_addr});
                    if (col_router) {
                        // The column router: this chip's first virtual chip and its reducers (x << 16 | y), whose
                        // slots it forwards (FE_COL_ROUTER).
                        sender_args.push_back(kColRouterCols * (all_reduce->device_index / kColRouterCols));
                        for (const auto& rc : router_reducers) {
                            const auto n = device->worker_core_from_logical_core(rc);
                            sender_args.push_back(static_cast<uint32_t>((n.x << 16) | n.y));
                        }
                    }
                    for (const auto& branch : exchange_branches) {
                        const auto first_hop = device->get_fabric_node_id(branch.first_hop);
                        auto it = std::find(dst_nodes.begin(), dst_nodes.end(), first_hop);
                        if (it == dst_nodes.end()) {
                            dst_nodes.push_back(first_hop);
                            it = dst_nodes.end() - 1;
                        }
                        sender_args.push_back(static_cast<uint32_t>(it - dst_nodes.begin()));
                        append_d2d_route_args(
                            D2DRoute{.dst = first_hop, .hops = branch.hops, .next = first_hop, .steer = kD2DNoSteer},
                            sender_args);
                    }
                }
                sender_args.push_back(static_cast<uint32_t>(dst_nodes.size()));
            } else {
                for (uint32_t i = first; i < first + count; ++i) {
                    sender_args.push_back(device->worker_core_from_logical_core(ar_out_cores[i]).x);
                }
                for (uint32_t i = first; i < first + count; ++i) {
                    sender_args.push_back(device->worker_core_from_logical_core(ar_out_cores[i]).y);
                }
                for (const auto& branch : all_reduce->branches) {
                    sender_args.insert(sender_args.end(), branch.hops.begin(), branch.hops.end());
                    dst_nodes.push_back(device->get_fabric_node_id(branch.first_hop));
                }
            }
            tt::tt_fabric::append_routing_plane_connection_manager_rt_args(
                *device, src_node, dst_nodes, {link}, desc, ar_sender_id, ar_senders[link], sender_args, api_type);
            desc.kernels[ar_sender_id].runtime_args.emplace_back(
                ar_senders[link], KernelDescriptor::CoreRuntimeArgs(sender_args.begin(), sender_args.end()));
        }

        // ---- Persistent op: the control core's socket kernels, and every kernel's protocol defines. ----
        if (persistent != nullptr) {
            const auto& params = *operation_attributes.persistent;
            // The header, the go words and the row are multicast over the worker grid and the router row's
            // router_row_cores (two rectangles; on Wormhole's 8-wide grid the control core and a link sender sit on
            // the router row past them).
            const CoreRangeSet ctrl_rect =
                CoreRangeSet(CoreRange({0, 0}, {GRID_X - 1, GRID_Y - 1})).merge(router_cores);
            const auto& in_grid = input_tensor.memory_config().shard_spec().value().grid;
            TT_FATAL(
                in_grid.contains(ctrl_rect),
                "fused_experts: the persistent op multicasts each row over {}, which the input replica's grid {} must "
                "cover",
                ctrl_rect.str(),
                in_grid.str());
            TT_FATAL(
                !ctrl_rect.contains(CoreRangeSet(CoreRange(ctrl_core, ctrl_core))) &&
                    !ar_sender_set.contains(CoreRangeSet(CoreRange(ctrl_core, ctrl_core))) && grid.x > ctrl_core.x &&
                    grid.y > ctrl_core.y,
                "fused_experts: the socket core {} must be a worker core outside {} and the reduce senders",
                ctrl_core.str(),
                ctrl_rect.str());
            TT_FATAL(
                sharded_router && input_replicated && !rm_rows,
                "fused_experts: the persistent op needs the router (sharded over its chips, each layer's gate column "
                "from the layer table) and the one-row input replica");

            // Native one-row requests (persistent_moe_native_one_row, an op built for several-row blocks): every
            // tile-shaped CB gets a 1x32 alias, buffer index + kOneRowCbOffset, over the same memory -- the compute
            // LLKs take a CB's tile shape from its index, so a one-row request's iteration runs on the aliases
            // (kernels/persistent.h kFeOneRowCbOffset).
            if (native_one_row) {
                const tt::tt_metal::Tile one_row_tile({1u, tt::constants::TILE_WIDTH});
                const TileDescriptor one_row_tile_desc(one_row_tile);
                const std::array<uint32_t, 14> tile_cbs = {
                    cb_input,
                    cb_out,
                    cb_mm,
                    cb_act,
                    cb_rscalar,
                    cb_down_out,
                    cb_acc,
                    cb_wtmp,
                    cb_reduce,
                    cb_rin,
                    cb_rbias,
                    cb_rout,
                    cb_rpart,
                    cb_rparts};
                for (auto& cb : desc.cbs) {
                    std::vector<CBFormatDescriptor> aliases;
                    for (const auto& f : cb.format_descriptors) {
                        if (std::find(tile_cbs.begin(), tile_cbs.end(), f.buffer_index) == tile_cbs.end()) {
                            continue;
                        }
                        TT_FATAL(
                            f.buffer_index < kOneRowCbOffset && f.buffer_index + kOneRowCbOffset < 64u,
                            "fused_experts: CB {} has no one-row alias index",
                            f.buffer_index);
                        CBFormatDescriptor alias = f;
                        alias.buffer_index = f.buffer_index + kOneRowCbOffset;
                        alias.page_size = one_row_tile.get_tile_size(f.data_format);
                        alias.tile = one_row_tile_desc;
                        TT_FATAL(
                            cb.total_size % alias.page_size == 0 && alias.page_size * batch == f.page_size,
                            "fused_experts: CB {} ({} B, {} B pages) does not hold whole one-row {} B tiles, {} to a "
                            "{}-row one",
                            f.buffer_index,
                            cb.total_size,
                            f.page_size,
                            alias.page_size,
                            batch,
                            batch);
                        aliases.push_back(alias);
                    }
                    cb.format_descriptors.insert(cb.format_descriptors.end(), aliases.begin(), aliases.end());
                }
            }
            uint64_t rewind_cbs = 0;
            for (const auto& cb : desc.cbs) {
                for (const auto& f : cb.format_descriptors) {
                    if (f.buffer_index != cb_ar_scratch) {
                        rewind_cbs |= uint64_t{1} << f.buffer_index;
                    }
                }
            }
            const auto ctrl_noc = device->worker_core_from_logical_core(ctrl_core);
            for (auto& kernel : desc.kernels) {
                // TT_FE_PARTS_ROUTE: the partial cores keep their own header (and go words) past the grid's.
                const bool part_kernel = parts_route && kernel.kernel_source.ends_with("/router_partial.cpp");
                kernel.defines.emplace_back("FE_PERSISTENT", "1");
                kernel.defines.emplace_back(
                    "FE_HDR_ADDR",
                    std::to_string(persistent->header->address() + (part_kernel ? kPartHeaderOffset : 0u)));
                kernel.defines.emplace_back("FE_REWIND_CBS", std::to_string(rewind_cbs & 0xFFFFFFFFu) + "u");
                kernel.defines.emplace_back("FE_REWIND_CBS_HI", std::to_string(rewind_cbs >> 32) + "u");
                if (native_one_row) {
                    add_native_one_row_defines(kernel);
                }
                kernel.defines.emplace_back("FE_SEM_WRITER_DONE", std::to_string(sem_writer_done_id));
                // Each stage reports to its own count: the router row (router cores and route merge) runs a
                // row ahead of the worker grid, the reduce senders a row behind it.
                const uint32_t ready_id = part_kernel || router_cores.contains(kernel.core_ranges) ? sem_route_ready_id
                                          : ar_sender_set.contains(kernel.core_ranges)             ? sem_reduce_ready_id
                                                                                                   : sem_ready_id;
                kernel.defines.emplace_back("FE_SEM_READY", std::to_string(ready_id));
                kernel.defines.emplace_back("FE_SEM_OUT_COUNT", std::to_string(sem_out_count_id));
                kernel.defines.emplace_back("FE_CTRL_X", std::to_string(ctrl_noc.x));
                kernel.defines.emplace_back("FE_CTRL_Y", std::to_string(ctrl_noc.y));
            }

            constexpr uint32_t kHeaderBytes = 64;
            const uint32_t row_bytes = k_tiles * out_tile_bytes;
            constexpr uint32_t cb_ctrl = CBIndex::c_21;
            // The preloaded headers, the go words, then the ring of each iteration's requester.
            const uint32_t source_ring_offset = (params.num_layers + 1u) * kHeaderBytes;
            const uint32_t ctrl_cb_bytes = source_ring_offset + kHeaderBytes;
            desc.cbs.push_back(CBDescriptor{
                .total_size = ctrl_cb_bytes,
                .core_ranges = ctrl_set,
                .format_descriptors = {{CBFormatDescriptor{
                    .buffer_index = cb_ctrl,
                    .data_format = tt::DataFormat::UInt32,
                    .page_size = ctrl_cb_bytes,
                }}},
            });

            const auto rect = mcast_rect(0, 0, GRID_X - 1, GRID_Y - 1);
            const auto route_rect = mcast_rect(0, GRID_Y, router_row_cores - 1u, GRID_Y);
            TT_FATAL(
                !router_cores.intersects(ar_sender_set),
                "fused_experts: the persistent op's reduce senders {} must not take a router core {}, which is in "
                "the router stage",
                ar_sender_set.str(),
                router_cores.str());
            const auto route_merge_noc = device->worker_core_from_logical_core(route_merge);
            const auto num_requesters = static_cast<uint32_t>(params.input_socket_config_addresses.size());
            std::vector<uint32_t> ctrl_ct_args = {
                num_requesters,
                kHeaderBytes + row_bytes,
                row_bytes,
                params.num_layers,
                cb_ctrl,
                GRID_X * GRID_Y - (parts_route ? router_parts : 0u),
                0u,  // is_root: no chip reduces, so no chip has an output to wait for
                sem_out_done_id,
                sem_out_stop_id,
                sem_go_id,
                rect[0],
                rect[1],
                rect[2],
                rect[3],
                rect[4] + 1u,
                static_cast<uint32_t>(ar_senders.size()),
                route_rect[0],
                route_rect[1],
                route_rect[2],
                route_rect[3],
                route_rect[4] + 1u,
                // The router stage's ready reports: the partial cores' and the reducer's (the route merge reports
                // none: it runs on its own count, see fe_ctrl.cpp).
                router_row_parts + row_reducers + (parts_route ? router_parts : 0u),
                sem_route_ready_id,
                static_cast<uint32_t>(route_merge_noc.x),
                static_cast<uint32_t>(route_merge_noc.y),
                sem_expert_go_id,
                sem_reduce_ready_id,
                merge_ring_addr(),
                sem_merge_go_id,
                // TT_FE_FIXED_ORDER=1: every chip takes the requesters in strict turn (with on-demand ones), as the
                // op did before taking them in any order; for A/B checks.
                std::getenv("TT_FE_FIXED_ORDER") != nullptr && std::string_view{std::getenv("TT_FE_FIXED_ORDER")} == "1"
                    ? 0u
                    : 1u,
            };
            TensorAccessorArgs(*layer_table_buffer).append_to(ctrl_ct_args);
            KernelDescriptor ctrl_desc;
            ctrl_desc.kernel_source = std::string(kKernelDir) + "/dataflow/fe_ctrl.cpp";
            ctrl_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
            ctrl_desc.core_ranges = ctrl_set;
            ctrl_desc.compile_time_args = ctrl_ct_args;
            ctrl_desc.config =
                DataMovementConfigDescriptor{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::NOC_0};
            ctrl_desc.defines = {
                {"FE_HDR_ADDR", std::to_string(persistent->header->address())},
                {"FE_SEM_READY", std::to_string(sem_ready_id)}};
            if (native_one_row) {
                add_native_one_row_defines(ctrl_desc);
            }
            if (banked && router_row_parts == 0u) {
                ctrl_desc.defines.emplace_back("FE_CTRL_NO_ROUTE_ROW", "1");
            }
            std::vector<std::variant<uint32_t, Buffer*>> ctrl_rt_args = {layer_table_buffer, input_buffer};
            for (const auto& s : ar_senders) {
                ctrl_rt_args.push_back(static_cast<uint32_t>(device->worker_core_from_logical_core(s).x));
            }
            for (const auto& s : ar_senders) {
                ctrl_rt_args.push_back(static_cast<uint32_t>(device->worker_core_from_logical_core(s).y));
            }
            ctrl_rt_args.insert(
                ctrl_rt_args.end(),
                params.input_socket_config_addresses.begin(),
                params.input_socket_config_addresses.end());
            ctrl_rt_args.push_back(sender_ring_addr);
            if (parts_route) {
                // The partial cores: the row's tiles and a part's, then each part's NoC x << 16 | y and first tile.
                ctrl_desc.defines.emplace_back("FE_CTRL_PARTS_ROUTE", std::to_string(router_parts) + "u");
                ctrl_desc.defines.emplace_back("FE_CTRL_PART_MAILBOX", std::to_string(kPartsRouteMailboxSem));
                ctrl_desc.defines.emplace_back(
                    "FE_CTRL_PART_HDR_ADDR", std::to_string(persistent->header->address() + kPartHeaderOffset));
                ctrl_rt_args.push_back(k_tiles);
                ctrl_rt_args.push_back(router_k_slice);
                for (uint32_t p = 0; p < router_parts; ++p) {
                    const auto n = device->worker_core_from_logical_core(router_part_list[p]);
                    ctrl_rt_args.push_back(static_cast<uint32_t>((n.x << 16) | n.y));
                    ctrl_rt_args.push_back((p % parts_per_reducer) * router_k_slice);
                }
            }
            ctrl_desc.emplace_runtime_args(ctrl_core, ctrl_rt_args);
            desc.kernels.push_back(std::move(ctrl_desc));
        }
    }

    for (auto& kernel : desc.kernels) {
        kernel.defines.emplace_back("FE_SHARED_SPLIT", std::to_string(shared_split) + "u");
        kernel.defines.emplace_back("FE_SEM_SHARED_PART", std::to_string(sem_shared_part_id));
        kernel.defines.emplace_back("FE_CB_WTMP", std::to_string(static_cast<uint32_t>(cb_wtmp)));
        kernel.defines.emplace_back("FE_CB_ACC", std::to_string(static_cast<uint32_t>(cb_acc)));
        kernel.defines.emplace_back("FE_ROUTED_SPLIT", std::to_string(routed_split) + "u");
        // Profiling aid: the routed gate_up readers push their pieces without reading them (wrong results).
        if (const char* v = std::getenv("TT_FUSED_EXPERTS_DEBUG_NO_WEIGHT_READS"); v != nullptr && v[0] == '1') {
            kernel.defines.emplace_back("FE_DEBUG_NO_WEIGHT_READS", "1");
        }
        // Slice mode (TT_FUSED_EXPERTS_SLICE=1, the persistent op's one-row TP16 shape): group g computes I-tile g of
        // all the hits instead of whole experts, so its gate_up reads stay on the banks the host stores column shard g
        // on (TT_FUSED_EXPERTS_SLICE_BANKS: 12 bank ids, 3 a column; see fetch_gate_up.h).
        if (const char* v = std::getenv("TT_FUSED_EXPERTS_SLICE"); v != nullptr && v[0] == '1') {
            const uint32_t col_shards = i_tiles / swiglu_tiles_per_core;
            TT_FATAL(
                persistent != nullptr && batch == 1u && group_experts * num_producers == num_routed &&
                    num_producers == kParallelGroups && i_tiles == kParallelGroups && routed_split == 2u &&
                    i_shards_per_core == 1u && col_shards == 4u && gate_up_k_shards == 6u,
                "fused_experts: slice mode needs the persistent one-row TP16 shape (groups {}, producers {}, i_tiles "
                "{}, group experts {}, routed {}, routed split {}, K shards {})",
                kParallelGroups,
                num_producers,
                i_tiles,
                group_experts,
                num_routed,
                routed_split,
                gate_up_k_shards);
            kernel.defines.emplace_back("FE_SLICE", "1");
            if (const char* b = std::getenv("TT_FUSED_EXPERTS_SLICE_BANKS"); b != nullptr && b[0] != '\0') {
                kernel.defines.emplace_back("FE_SLICE_BANKS", b);
            }
        }
        kernel.defines.emplace_back("FE_KSPLIT", std::to_string(kspl) + "u");
        kernel.defines.emplace_back("FE_CB_KPART", std::to_string(static_cast<uint32_t>(cb_kpart)));
        kernel.defines.emplace_back("FE_CB_MM", std::to_string(static_cast<uint32_t>(cb_mm)));
        kernel.defines.emplace_back("FE_CB_KSEND", std::to_string(static_cast<uint32_t>(cb_ksend)));
        kernel.defines.emplace_back("FE_SEM_KPART", std::to_string(sem_kpart_id));
        kernel.defines.emplace_back("FE_SEM_KFREE", std::to_string(sem_kfree_id));
        kernel.defines.emplace_back("FE_GROUP_EXPERTS", std::to_string(group_experts) + "u");
        kernel.defines.emplace_back("FE_SEM_WEIGHTS", std::to_string(sem_weights_id));
        kernel.defines.emplace_back("FE_PARTNER_BASE", std::to_string(partner_base) + "u");
    }
    // The sharded router's candidate slots with room past their candidates: the slot's last word is its completion
    // flag (FE_CAND_FLAG, its word index), which the slot's write bumps once landed (the reducer's NoC increment
    // here, the exchange's fused fabric increment elsewhere), so the merge takes each slot as it lands.
    if (sharded_router && router_cand_slot_bytes / 4u > batch * top_k * 3u &&
        std::getenv("TT_FUSED_EXPERTS_CAND_COUNTED") == nullptr) {
        const std::string flag_word = std::to_string(router_cand_slot_bytes / 4u - 1u) + "u";
        for (auto& kernel : desc.kernels) {
            if (kernel.kernel_source.ends_with("/dataflow/router_reduce.cpp") ||
                kernel.kernel_source.ends_with("/dataflow/fe_reduce_sender.cpp") ||
                kernel.kernel_source.ends_with("/dataflow/compute_expert_ids.cpp")) {
                kernel.defines.emplace_back("FE_CAND_FLAG", flag_word);
            }
        }
        // TT_FUSED_EXPERTS_ROUTER_SLOTS=n: only the first n slots hold experts that can be picked (the rest score
        // padding columns, zero gate and a -1e9 bias), so the merge takes just those and waits for no other chip.
        if (const char* active = std::getenv("TT_FUSED_EXPERTS_ROUTER_SLOTS"); active != nullptr) {
            const uint32_t n = static_cast<uint32_t>(std::atoi(active));
            TT_FATAL(
                n >= 1u && n <= num_router_cores,
                "fused_experts: TT_FUSED_EXPERTS_ROUTER_SLOTS {} out of 1..{}",
                n,
                num_router_cores);
            for (auto& kernel : desc.kernels) {
                if (kernel.kernel_source.ends_with("/dataflow/compute_expert_ids.cpp")) {
                    kernel.defines.emplace_back("FE_CAND_ACTIVE", std::to_string(n) + "u");
                    if (std::getenv("TT_FE_CAND_LOG") != nullptr) {  // TEMP profiling
                        kernel.defines.emplace_back("FE_CAND_LOG", "1");
                    }
                }
                // A chip whose slots are all padding forwards none of them: no merge reads them.
                const uint32_t first_vc = col_router ? kColRouterCols * (all_reduce->device_index / kColRouterCols)
                                                     : all_reduce->device_index;
                if (kernel.kernel_source.ends_with("/dataflow/fe_reduce_sender.cpp") && first_vc >= n &&
                    std::getenv("TT_FE_IDLE_EXCHANGE") == nullptr) {
                    kernel.defines.emplace_back("FE_EXCHANGE_IDLE", "1");
                }
            }
        }
    }
    if (col_router) {
        for (auto& kernel : desc.kernels) {
            if (kernel.kernel_source.ends_with("/dataflow/fe_reduce_sender.cpp")) {
                kernel.defines.emplace_back("FE_COL_ROUTER", std::to_string(kColRouterCols) + "u");
            }
        }
    }
    return desc;
}
}  // namespace

ProgramDescriptor FusedExpertsDeviceOperation::MultiCore::create_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value) {
    return build_program_descriptor(operation_attributes, tensor_args, tensor_return_value, nullptr);
}

tt::tt_metal::WorkloadDescriptor FusedExpertsDeviceOperation::MultiCoreAllReduce::create_workload_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& ar = *operation_attributes.all_reduce;
    const auto& input = tensor_args.input_tensor;
    const auto& output = tensor_return_value;
    auto* mesh_device = input.device();
    tt::tt_metal::WorkloadDescriptor workload;

    // The scratch: ring_size slots of the output shard on every output core. Its address range is
    // reserved in every L1 bank, and a sender stages its link's run of output shards in it, so it
    // has at least that many slots. It lives as long as the cached workload, so it goes in L1_SMALL
    // when it fits there and, like the semaphore, does not fragment L1.
    // The persistent root reduces into the two halves of it in alternate iterations, and a persistent
    // sender stages alternate iterations in two halves too.
    const auto& persistent = operation_attributes.persistent;
    const auto& shard = output.shard_spec().value();
    const uint32_t halves = persistent.has_value() ? 2u : 1u;
    uint32_t scratch_slots =
        halves * std::max(ar.ring_size, tt::div_up(static_cast<uint32_t>(shard.grid.num_cores()), ar.num_links));
    if (persistent.has_value()) {
        // Past the staging, the sharded router's candidate slots -- one per chip for each requester -- and the route
        // merge's ring (see cand_slots_addr): whole slots more for them, and one for the source ring and alignment.
        const uint32_t slot_bytes = static_cast<uint32_t>(shard.shape[0] * shard.shape[1] * output.element_size());
        const uint32_t cand_slot_bytes =
            fused_experts_cand_slot_bytes(fused_experts_input_rows(input), operation_attributes.top_k);
        const uint32_t cand_bytes = static_cast<uint32_t>(persistent->input_socket_config_addresses.size()) *
                                        persistent->num_chips * cand_slot_bytes +
                                    16u * 64u;
        scratch_slots += tt::div_up(cand_bytes, slot_bytes) + 1u;
    }
    auto scratch_shape = output.logical_shape();
    scratch_shape[-2] *= scratch_slots;
    const ShardSpec scratch_shard{shard.grid, {shard.shape[0] * scratch_slots, shard.shape[1]}, shard.orientation};
    const auto& allocator = mesh_device->allocator();
    const uint64_t bytes_per_bank = tt::align(
        static_cast<uint64_t>(scratch_shard.shape[0]) * scratch_shard.shape[1] * output.element_size(),
        allocator->get_alignment(BufferType::L1_SMALL));
    const auto scratch_type =
        allocator->get_bank_size(BufferType::L1_SMALL) > 0 &&
                allocator->get_statistics(BufferType::L1_SMALL).largest_free_block_bytes >= bytes_per_bank
            ? BufferType::L1_SMALL
            : BufferType::L1;
    auto scratch = std::make_shared<Tensor>(create_device_tensor(
        TensorSpec(
            scratch_shape,
            TensorLayout(
                output.dtype(),
                PageConfig(Layout::ROW_MAJOR),
                MemoryConfig{TensorMemoryLayout::WIDTH_SHARDED, scratch_type, scratch_shard})),
        mesh_device));
    workload.buffers.push_back({scratch, scratch->buffer()});

    const ttsl::SmallVector<SubDeviceId> sub_devices = {mesh_device->get_sub_device_ids().at(0)};
    const auto sem_type = allocator->get_bank_size(BufferType::L1_SMALL) > 0 ? BufferType::L1_SMALL : BufferType::L1;
    // out_ready (the even iterations' when persistent), then the persistent op's odd iterations' out_ready
    // and its credit.
    // Then the sharded router's parts, forwarded and ready counts.
    const uint32_t num_semaphores = persistent.has_value() ? 6u : 1u;
    for (uint32_t s = 0; s < num_semaphores; ++s) {
        workload.semaphores.push_back(ttnn::global_semaphore::create_global_semaphore(
            mesh_device, mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, sub_devices[0]), 0, sem_type));
    }

    // The persistent op's header words on every core of the input replica's grid, which have to start out
    // zero (no go), and the root's two-row output staging on the control core.
    std::shared_ptr<Tensor> header;
    std::shared_ptr<Tensor> out_staging;
    if (persistent.has_value()) {
        // 64: the grid's header and go words, then (TT_FE_PARTS_ROUTE) the partial cores' at kPartHeaderOffset.
        constexpr uint32_t kHeaderWords = 64;
        const auto& in_grid = input.memory_config().shard_spec().value().grid;
        const uint32_t num_header_cores = in_grid.num_cores();
        header = std::make_shared<Tensor>(Tensor::from_vector(
            std::vector<uint32_t>(num_header_cores * kHeaderWords, 0u),
            TensorSpec(
                ttnn::Shape({num_header_cores, kHeaderWords}),
                TensorLayout(
                    DataType::UINT32,
                    PageConfig(Layout::ROW_MAJOR),
                    MemoryConfig{
                        TensorMemoryLayout::HEIGHT_SHARDED,
                        BufferType::L1,
                        ShardSpec{in_grid, {1, kHeaderWords}, ShardOrientation::ROW_MAJOR}})),
            mesh_device));
        workload.buffers.push_back({header, header->buffer()});
        const CoreCoord ctrl = persistent->socket_core;
        const uint32_t hidden = static_cast<uint32_t>(input.logical_shape()[-1]);
        out_staging = std::make_shared<Tensor>(create_device_tensor(
            TensorSpec(
                ttnn::Shape({2, hidden}),
                TensorLayout(
                    DataType::BFLOAT16,
                    PageConfig(Layout::ROW_MAJOR),
                    MemoryConfig{
                        TensorMemoryLayout::HEIGHT_SHARDED,
                        BufferType::L1,
                        ShardSpec{CoreRangeSet(CoreRange(ctrl, ctrl)), {2, hidden}, ShardOrientation::ROW_MAJOR}})),
            mesh_device));
        workload.buffers.push_back({out_staging, out_staging->buffer()});
    }
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, sub_devices);

    // The branches out of each chip: a line both ways along `line_axis` and, over a 2D mesh, a spine
    // both ways along axis 0 whose teeth repeat the line on every row it passes.
    const uint32_t line_axis = ar.cluster_axis.value_or(1);
    const bool whole_mesh = !ar.cluster_axis.has_value();
    workload.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        const auto fabric_node = mesh_device->get_fabric_node_id(coord);
        // Toward the +1 and the -1 neighbour on `axis`: the neighbour, the chips past it (it included)
        // and the physical direction it lies in.
        struct Leg {
            std::optional<ttnn::MeshCoordinate> neighbour;
            uint32_t hops;
            uint32_t dir;
        };
        auto legs = [&](uint32_t axis) {
            const auto topology = ttnn::ccl::get_usable_topology(input, ar.topology, axis);
            const auto [forward_hops, backward_hops] = ttnn::ccl::get_forward_backward_line_mcast_distance(
                ttnn::ccl::get_topological_dimension(input, axis), coord[axis], topology, false);
            std::array<Leg, 2> result{
                Leg{ttnn::ccl::get_physical_neighbor_from_physical_coord(input, coord, 1, topology, axis),
                    forward_hops,
                    0},
                Leg{ttnn::ccl::get_physical_neighbor_from_physical_coord(input, coord, -1, topology, axis),
                    backward_hops,
                    0}};
            for (auto& leg : result) {
                if (leg.hops == 0 || !leg.neighbour.has_value()) {
                    leg.hops = 0;
                    continue;
                }
                const auto dir = tt::tt_fabric::get_eth_forwarding_direction(
                    fabric_node, mesh_device->get_fabric_node_id(*leg.neighbour));
                TT_FATAL(
                    dir.has_value() && static_cast<uint32_t>(*dir) < tt::tt_fabric::eth_chan_directions::Z,
                    "fused_experts: all_reduce expected a cardinal fabric direction from {} to {}",
                    coord,
                    *leg.neighbour);
                leg.dir = static_cast<uint32_t>(*dir);
            }
            return result;
        };
        const auto line = legs(line_axis);
        std::vector<AllReduceBranch> branches;
        for (const auto& leg : line) {
            if (leg.hops > 0) {
                AllReduceBranch branch{*leg.neighbour, {}};
                branch.hops[leg.dir] = leg.hops;
                branches.push_back(branch);
            }
        }
        std::vector<AllReduceBranch> col_branches;
        if (whole_mesh) {
            for (const auto& leg : legs(0)) {
                if (leg.hops > 0) {
                    AllReduceBranch col{*leg.neighbour, {}};
                    col.hops[leg.dir] = leg.hops;
                    col_branches.push_back(col);
                }
            }
            for (const auto& leg : legs(0)) {
                if (leg.hops > 0) {
                    AllReduceBranch branch{*leg.neighbour, {}};
                    for (const auto& tooth : line) {
                        if (tooth.hops > 0) {
                            branch.hops[tooth.dir] = tooth.hops;
                        }
                    }
                    branch.hops[leg.dir] = leg.hops;
                    branches.push_back(branch);
                }
            }
        }
        AllReduceEpilogue epilogue{
            .device_index = ttnn::ccl::get_linearized_index_from_physical_coord(input, coord, ar.cluster_axis),
            .ring_size = ar.ring_size,
            .num_links = ar.num_links,
            .scratch = scratch->buffer(),
            .out_ready_sem_addr = static_cast<uint32_t>(workload.semaphores[0].address()),
            .coord = coord,
            .branches = std::move(branches),
            .col_branches = std::move(col_branches),
        };
        if (persistent.has_value()) {
            epilogue.persistent = PersistentEpilogue{
                .out_ready1_sem_addr = static_cast<uint32_t>(workload.semaphores[1].address()),
                .parts_sem_addr = static_cast<uint32_t>(workload.semaphores[3].address()),
                .forwarded_sem_addr = static_cast<uint32_t>(workload.semaphores[4].address()),
                .cand_ready_sem_addr = static_cast<uint32_t>(workload.semaphores[5].address()),
                .header = header->buffer(),
                .out_staging = out_staging->buffer(),
            };
        }
        workload.programs.push_back(
            {ttnn::MeshCoordinateRange(coord),
             build_program_descriptor(operation_attributes, tensor_args, tensor_return_value, &epilogue)});
    }
    return workload;
}

}  // namespace ttnn::operations::experimental::deepseek::moe::fused_experts
