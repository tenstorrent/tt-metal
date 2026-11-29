// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/distributed/types.hpp"
#include "all_gather_rms_norm_device_operation_types.hpp"
#include "kernels/all_gather_rms_norm_args.hpp"

// The C++ form of the Python planner (all_gather_rms_norm_program_descriptor.py): geometry, work split, the
// per-mesh plan (groups, ports, links), the persistent global semaphores, the chunk walk and the per-call plan.
// Knobs the source only ever ran at one value are collapsed: SPLIT_RUNS=0, OWN_SRC_DST=1, OWN_BANDS=1 (so
// own_bands is always 1), EAGER_PUSH=1, XG_PRE=0, OWN_PULL=0, STAGE_DIRECT=1 with STAGE_DIRECT_PACKETS=0,
// STAGE_DIRECT_SPLIT_NOC=1, STATS_DIRECT_FAR=1, STATS_FAR_LINK=1, STATS_PKT_BYTES=0, STATS_MC_ACTIVE=1,
// BULK_FAR=1, GF=1 with GF_PACK=4, LANE_BLOCK=1, MERGE_RUNS=1. The AGRN_* environment overrides,
// AGRN_FORCE_STAGED, the profile zones and the ablation defines are not carried over.
namespace ttnn::operations::all_gather_rms_norm::planner {

// ---- tunables (from the source) ----
constexpr uint32_t P_CAP = 128;                       // stats partitions per row (G * k), <= 4 gather tiles
constexpr uint32_t COMB_TILE_COST_FUSED = 1;          // select_split cost model
constexpr uint32_t STATS_TABLE_CAP = 256 * 1024;      // bytes of the stats table per hub
constexpr uint32_t ROW_CHUNK_L1_BUDGET = 320 * 1024;  // pre_combine: bytes of the row-chunked per-row CBs
constexpr uint32_t BATCH_CHUNKS = 4;                  // port CB batch (packets)
constexpr uint32_t INC_EVERY = 8;                     // arrival increment every N packets (+ each entry's last)
constexpr uint32_t BALANCE_MIN_TILES = 64;            // balance an even ring's far slot from this many tiles
constexpr uint32_t SCATTER_RUNS = 4;                  // destination runs per bulk packet
constexpr uint32_t READ_DEPTH = 4;                    // port reader packets in flight (<= BATCH_CHUNKS)
constexpr uint32_t STAGE_L1_BUDGET = 128 * 1024;      // own-entry staging bytes per core
constexpr uint32_t STAGE_DIRECT_MAX_PAGES = 64;       // direct-table cap (pages of the own slot)
constexpr uint32_t L1I_BANK_WALK_MAX_NB = 16;         // interleaved destinations with more banks walk row-major
constexpr uint32_t CB_ALIGN = 64;                     // static CB placement alignment (bytes)
constexpr uint32_t GF_PACK = 4;                       // gather_first raw tiles per packet (AGRN_GF_PACK define)

// ---- geometry and work split ----
struct Geometry {
    uint32_t W_local = 0;
    uint32_t M = 0;
    uint32_t num_images = 0;
    uint32_t R = 0;    // tile-rows of the slice (leading dims folded)
    uint32_t Wlt = 0;  // tile-columns of the local slice
    uint32_t G = 0;
    uint32_t W = 0;
    uint32_t Wt = 0;            // tile-columns of the gathered output
    uint32_t w_valid_last = 0;  // valid columns of the last local tile (TILE_WIDTH when aligned)
    bool aligned = true;        // W_local % TILE_WIDTH == 0
};
Geometry derive_geometry(const ttnn::Shape& logical_shape, uint32_t G);

struct Split {
    uint32_t k = 1;
    uint32_t n_groups = 1;
    uint32_t rows_hi = 1;
    uint32_t big = 1;
    uint32_t cw_nom = 1;
    uint32_t last_crt = 0;  // 0: by rows_hi / big
    uint32_t last_rows() const;
    uint32_t n_active() const { return n_groups * k; }
    uint32_t member_width(uint32_t m, uint32_t Wlt) const;
    uint32_t row_group(uint32_t rr) const;  // row-group of tile-row rr (worker_from_idx's row split)
};
uint32_t stats_k_cap(uint32_t R, uint32_t G, uint32_t nstats);
Split select_split(uint32_t R, uint32_t Wlt, uint32_t Nw, uint32_t G, uint32_t k_cap);
// HEIGHT / WIDTH_SHARDED input: the shard spec is the split; the worker cores in worker-index order.
std::pair<Split, std::vector<CoreCoord>> select_sharded_split(const Geometry& geo, const Tensor& input);
// Cores of a shard grid in shard-assignment order.
std::vector<CoreCoord> ordered_shard_cores(const CoreRangeSet& grid, bool row_major);

// ---- per-mesh plan (Python build_plan, _PLAN_CACHE): computed on the mesh's first call, kept per key ----
enum Direction : uint32_t { FWD = 0, BWD = 1 };
// fabric_all_gather _schedule: per direction the (slot q, part) entries a chip at position p sends, own slot first
// (part 0: the whole slot; 1 / 2: the first / second half of the lane's banks, an even ring's balanced far slot).
using SliceEntry = std::pair<uint32_t, uint32_t>;
using SliceSchedule = std::array<std::vector<SliceEntry>, 2>;  // [Direction]
SliceSchedule slice_schedule(uint32_t p, uint32_t G, bool ring, bool balance);
struct ChipPlan {
    uint32_t p = 0;                               // position in its group
    std::optional<ttnn::MeshCoordinate> next;     // fwd peer
    std::optional<ttnn::MeshCoordinate> prev;     // bwd peer
    std::array<std::vector<uint32_t>, 2> links;   // [direction] forwarding link indices (first num_links)
    std::array<std::vector<CoreCoord>, 2> ports;  // [direction][link] logical port core
};
struct MeshPlan {
    uint32_t G = 0;
    bool ring = false;  // Ring topology and G > 2
    uint32_t num_links = 1;
    CoreCoord grid;  // compute_with_storage_grid_size
    std::map<ttnn::MeshCoordinate, ChipPlan> chips;
};
// Kept in the mesh's record (keyed by mesh id and shape; the fabric node ids are read once, when the record is
// created), per cluster_axis, ring, num_links and the excluded cores (the input shard grid). Throws
// std::invalid_argument where the Python raised ValueError.
const MeshPlan& mesh_plan(
    tt::tt_metal::distributed::MeshDevice& mesh,
    uint32_t cluster_axis,
    tt::tt_fabric::Topology topology,
    uint32_t num_links,
    const std::vector<CoreCoord>& excluded);
// min over the group hops of the forwarding links (nullopt: a needed hop has none); kept in the mesh's record.
std::optional<uint32_t> usable_links(tt::tt_metal::distributed::MeshDevice& mesh, uint32_t cluster_axis, bool ring);

// Persistent global semaphores on the port cores (agrn_args::gsem order), created once per mesh / port set,
// before the call allocates any L1 tensor. Kept in a ttsl::Indestructible map.
struct MeshResources {
    std::vector<tt::tt_metal::GlobalSemaphore> semaphores;  // agrn_args::gsem::COUNT
    std::array<uint32_t, agrn_args::gsem::COUNT> addresses{};
};
const MeshResources& mesh_resources(tt::tt_metal::distributed::MeshDevice& mesh, const MeshPlan& plan);
// Whether the plan's resources exist already (so a call can tell whether it created them).
bool has_mesh_resources(tt::tt_metal::distributed::MeshDevice& mesh, const MeshPlan& plan);
// Frees the plan's resources (its global semaphores' L1 buffers). For a call that created them and was then refused:
// they were allocated below that call's L1 tensors, and left cached they would sit low in L1 and refuse every later
// call's circular buffers on this mesh.
void release_mesh_resources(tt::tt_metal::distributed::MeshDevice& mesh, const MeshPlan& plan);

// STATS_DIRECT_FAR (4-chip 2D ring): per chip (far coord, direction of the far send, direction of the far ready).
struct FarRoute {
    ttnn::MeshCoordinate far;
    Direction send;
    Direction ready;
};
std::optional<std::map<ttnn::MeshCoordinate, FarRoute>> stats_direct_far_plan(
    tt::tt_metal::distributed::MeshDevice& mesh, const MeshPlan& plan);

// ---- chunk walk (host replica of agrn_port_common.hpp for_each_packet) ----
struct Walk {
    uint32_t nb = 0;
    uint32_t rows_eff = 0;
    uint32_t cols_eff = 0;
    uint32_t row_stride = 0;
    uint32_t slot_stride = 0;
    uint32_t run_pages = 1;
    uint32_t scatter_runs = SCATTER_RUNS;
    uint32_t shard_w = 0;
    uint32_t merge = 0;
    // lane = (first bank, stride | lane bank count << 16)
    uint32_t chunks(uint32_t q, uint32_t part, uint32_t first_bank, uint32_t stride) const;
    // packets of slot q, each the list of its pages (rr, jj)
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> packet_pages(
        uint32_t q, uint32_t part, uint32_t first_bank, uint32_t stride) const;
};

// ---- the per-call plan ----
// Everything the descriptor depends on beyond the tensor specs and attributes: the free-L1 room (the staging
// budget) is the only device state. compute_program_hash solves it and hashes it; create_descriptor and the hit
// path look it up by const&.
struct PlanInputs {
    // tensor geometry and placement come from the specs; the device state:
    uint64_t l1_base = 0;    // allocator L1 base
    uint64_t l1_lowest = 0;  // lowest allocated L1 buffer (or l1_size_per_core when none)
};
struct StagePlan {
    std::array<uint32_t, agrn_args::STAGE_MAX_LANES> n_st{};   // staged units per lane
    std::array<uint32_t, agrn_args::STAGE_MAX_LANES> tot{};    // staged pages per lane
    std::array<uint32_t, agrn_args::STAGE_MAX_NB> unit_off{};  // per bank: first page in its lane walk
    uint32_t max_pages = 0;
    uint32_t nch_max = 1;
};
struct DirectPlan {
    std::vector<uint32_t> table;    // own-slot page rr * Wlt + jj -> lane << 16 | port-CB page
    std::vector<uint32_t> writers;  // per lane
    bool all_direct = false;
};
struct ProgramPlan {
    Geometry geo;
    Split split;
    uint32_t num_links = 1;              // L: links (lanes) per direction, the mesh plan's
    std::vector<CoreCoord> shard_order;  // sharded input: worker cores in worker-index order
    bool is_ln = false, x_sharded = false, pre_combine = false, is_ru = false, fp32_dest = true;
    bool drop_k = false, mask_tail = false, out_in_place = false, gf = false, balance = false;
    bool stage_on = false, st_direct = false, st_all_direct = false, bulk_far = false, lane_block = false;
    uint32_t nstats = 1, nstats_t = 1, kt = 1, gather_tiles = 1, gt_pc = 0, gt_max = 1;
    uint32_t rpo = 0, n_owners = 0, nfinal = 1, row_chunk = 1, slot_bytes = 0, table_bytes = 0;
    uint32_t nb = 0, run_pages = 1, read_depth = READ_DEPTH, stats_payload = 0, stats_pkt = 0;
    uint32_t src_max = 1, stage_max_pages = 0, n_direct = 0;
    Walk walk;
    std::vector<uint32_t> band_need, band_row_end;  // own_bands (= 1) entries
    std::optional<std::map<ttnn::MeshCoordinate, FarRoute>> stats_far;
    std::map<ttnn::MeshCoordinate, std::optional<StagePlan>> stage_plans;
    std::map<ttnn::MeshCoordinate, DirectPlan> direct_plans;
    uint32_t fixed_cb_bytes = 0;  // static CB bytes without cb_stage (L1 fit check)
    // lane of link l: (first bank, stride word)
    std::pair<uint32_t, uint32_t> lane(uint32_t l) const;
};
// The plan's identity for the program key: the solved integers (never the raw free-L1 bytes).
struct PlanKey {
    uint32_t stage_max_pages = 0;
    bool st_direct = false, st_all_direct = false, lane_block = false;
    std::vector<uint32_t> stage_signature;  // per chip: present, n_st, tot, unit_off, nch_max
};

// Own-entry staging units of one chip, independent of free L1.
struct ChipLanes {
    ttnn::MeshCoordinate coord;
    std::vector<std::vector<uint32_t>> pages;                  // per lane: pages of each unit (stage_on only)
    std::array<uint32_t, agrn_args::STAGE_MAX_NB> unit_off{};  // per bank: first page in its lane walk
};
// Direct own-entry tables of every chip, solved as if every chip stages its own entry.
struct StagedDirect {
    std::map<ttnn::MeshCoordinate, DirectPlan> plans;
    bool st_direct = false;
    bool all_direct = false;
};
// Everything of the plan that does not depend on free L1 (work split, walks, far route, gather_first).
struct StaticPlan {
    ProgramPlan base;  // stage_plans, direct_plans, lane_block, st_direct, st_all_direct, stage_max_pages unset
    uint32_t out_page = 0;
    std::vector<ChipLanes> chip_lanes;          // mesh-plan chip order, every chip
    bool lane_block_candidate = false;          // lane-block walk shorter than the stride walk
    std::array<StagedDirect, 2> staged_direct;  // [lane_block]
};
// The free-L1-dependent part: the fit check and the staging integers.
struct FitPlan {
    std::vector<std::optional<StagePlan>> stage;  // StaticPlan::chip_lanes order
    uint32_t stage_max_pages = 0;
    bool st_direct = false, st_all_direct = false, lane_block = false;
};

// Memoized on attributes, tensor specs and mesh-plan identity only (never on device state); built on the first
// call of a program key. TT_FATAL on the planner's asserts (stats table cap, shard geometry).
const StaticPlan& static_plan(
    const AllGatherRmsNormParams& attrs,
    const AllGatherRmsNormInputs& tensors,
    const Tensor& output,
    const MeshPlan& mesh_plan);
// Integer arithmetic on the static plan and the free L1. Refuses with UnsupportedAxisValue when the CBs do not fit
// below the lowest L1 buffer.
FitPlan solve_fit(const StaticPlan& plan, const PlanInputs& inputs, const Tensor& output);
PlanKey plan_key(const FitPlan& fit);
// The full plan (create_descriptor), memoized on the static plan and the fit's key.
const ProgramPlan& solve_program_plan(const StaticPlan& plan, const FitPlan& fit);
// Free-L1 room of the device (the PlanInputs) from the allocator: base and lowest occupied compute L1 address.
PlanInputs read_plan_inputs(tt::tt_metal::distributed::MeshDevice& mesh);

// Bytes of one datum of a supported input / weight dtype (bfloat8_b: one byte, its shared exponent aside).
uint32_t datum_bytes(tt::tt_metal::DataType dtype);
// The program's circular buffers, in the generic op's order, on `full`. The one CB list: create_descriptor builds
// the program from it and the static plan sizes the L1 fit check from it (stage_max_pages 0: no cb_stage).
void add_circular_buffers(
    tt::tt_metal::ProgramDescriptor::CBDescriptors& cbs,
    const ProgramPlan& plan,
    const AllGatherRmsNormInputs& tensors,
    const Tensor& output,
    uint32_t p,
    const CoreRangeSet& full);

// fp32 bits of a Python float (double), rounded to float like struct.pack("<f").
uint32_t f32_bits(double value);

}  // namespace ttnn::operations::all_gather_rms_norm::planner
