// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The planner of indexer_fused: geometry of one call shape,
// every block extent and core assignment. Memoized: the solve runs once per distinct input and the factory, the
// hit hook and the entry read it by const&.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>

#include "kernels/indexer_fused_args.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::indexer_fused::planner {

// ---- Fixed blocking constants ----
// Shared with the kernels (kernels/indexer_fused_args.hpp).
using ::indexer_fused::kHeadDim;  // D
using ::indexer_fused::kMetaStride;
using ::indexer_fused::kRopeCsTiles;
using ::indexer_fused::kRopeDim;
using ::indexer_fused::kRopeExtTiles;
using ::indexer_fused::kRopeK;
using ::indexer_fused::kRopeTiles;
using ::indexer_fused::kTileDim;
using ::indexer_fused::kTileRowTiles;
static_assert(kTileDim == tt::constants::TILE_HEIGHT && kTileDim == tt::constants::TILE_WIDTH);
constexpr uint32_t kQGridX = 8;  // Q rectangle width, at logical (0, 1)
constexpr uint32_t kQGridYMax = 8;
constexpr uint32_t kMaxMatmulCores = 110;  // Blackhole matmul di/dt cap: Q cores + A cells
static_assert(kQGridX * kQGridYMax < kMaxMatmulCores);
constexpr uint32_t kKbQMax = 4;
constexpr uint32_t kKbAMax = 14;
constexpr uint32_t kDepthQ = 2;
constexpr uint32_t kDepthA = 2;
constexpr uint32_t kDepthWpMax = 4;
constexpr uint32_t kDepthPort = 8;
constexpr uint32_t kWqbNoc1Bank = 4;  // half of this bank's Q cores read wq_b on NOC1 (bank-strided columns only)
constexpr uint32_t kRopeRowsMax = 2;
constexpr uint32_t kDepthRope = 2;
constexpr uint32_t kDescBytes = 32;
constexpr uint32_t kL1Reserve = 64 * 1024;
constexpr uint32_t kQSubblockDestLimit =
    4;  // fp32 DEST tiles of a q subblock (the Q matmul always accumulates in fp32)
// Exchange entries travel as bf16 (EXCHANGE_DTYPE); qr and [wk | wp] multicasts and their senders on NoC1.
constexpr tt::tt_metal::DataType kExchangeDtype = tt::tt_metal::DataType::BFLOAT16;
constexpr tt::tt_metal::NOC kQrMcastNoc = tt::tt_metal::NOC::NOC_1;
constexpr tt::tt_metal::NOC kKwMcastNoc = tt::tt_metal::NOC::NOC_1;

constexpr uint32_t FWD = 0;
constexpr uint32_t BWD = 1;

// Dtypes the CB sizes read (call_dtypes).
struct CallDtypes {
    tt::tt_metal::DataType act;
    tt::tt_metal::DataType qr;
    tt::tt_metal::DataType weight;
    tt::tt_metal::DataType wp;
    tt::tt_metal::DataType affine;
    tt::tt_metal::DataType cache;
};

// Inputs of the geometry: everything it depends on, without the L1 budget.
struct PlanInputs {
    uint32_t mesh_rows, mesh_cols;
    uint32_t grid_x, grid_y;  // compute_with_storage_grid_size()
    uint32_t dram_banks;      // allocator()->get_num_banks(BufferType::DRAM)
    uint32_t S, Hs, Q, H;
    uint32_t sp_axis;
    bool ring;
    uint32_t num_links;
    CallDtypes dtypes;
    bool rope;
    bool ssmax;
};

// The values solved against free L1; they go into the attributes and the key. row_blocks: the call runs its rows in
// that many passes (it divides Rb): an A cell holds rows_per_block(R, row_blocks) rows at a time, a Q core
// Rb / row_blocks.
struct Blocking {
    uint32_t kb_q;
    uint32_t rope_rows;
    uint32_t depth_wp;
    uint32_t row_blocks = 1;
};

// One Q reader / writer pair per NoC group (q_noc_groups): reader NoC `noc`, writer the other NoC.
struct QNocGroup {
    std::vector<tt::tt_metal::CoreCoord> cores;  // in Q-core order
    tt::tt_metal::CoreRangeSet crs;              // merged rectangles
    tt::tt_metal::NOC noc;
};

struct Plan {
    PlanInputs in;
    Blocking blocking;
    uint32_t sp, G;
    bool ring;  // in.ring && G >= 3
    uint32_t L;
    uint32_t S_t, Rb, Kt_a, Kt_q, Nq_t, Hw, E;
    uint32_t gx, gy;
    uint32_t num_q, C, col_stride;
    std::vector<tt::tt_metal::CoreCoord> q_cores;
    std::vector<uint32_t> q_n0;  // per Q core
    tt::tt_metal::CoreRangeSet q_crs;
    std::vector<QNocGroup> q_noc_groups;  // 1 or 2
    uint32_t kb_a;
    uint32_t R;
    std::vector<tt::tt_metal::CoreCoord> cells;  // A cells, column-major
    tt::tt_metal::CoreRangeSet cells_crs;
    uint32_t num_cells;
    std::vector<tt::tt_metal::CoreCoord> qr_senders;
    std::vector<tt::tt_metal::CoreCoord> kw_senders;
    std::vector<tt::tt_metal::CoreCoord> ports;  // index port_index(d, l) = 2 * l + d
    tt::tt_metal::CoreRangeSet ports_crs;
    uint32_t mailbox_slots, slot_tiles;  // mailbox_slots: cells one port serves at most (its cb_sync mailbox)
    // (rows per chunk, chunks in flight) of cb_q_out / the cos-sin stream (q_out_chunks)
    uint32_t q_out_rows, q_out_depth;

    // (first tile-row, rows) of A cell c.
    std::array<uint32_t, 2> rows_of(uint32_t c) const;
};

constexpr uint32_t port_index(uint32_t dir, uint32_t link) { return (2 * link) + dir; }

// One locally allocated CB of a group: id, dtype, pages and page size (0: one tile of dtype). The single source of
// the CB sizes, read by the L1 budget (solve_blocking) and by the program factory (q_cbs / a_cbs).
struct CbSpec {
    uint32_t id;
    tt::tt_metal::DataType dtype;
    uint32_t pages;
    uint32_t page_size;
};

// How the q heads split over the Q cores: num_q cores (whole rows of kQGridX), each holding C q tiles of a row (under
// RoPE whole heads). Depends on H and the mode only, so the entry checks it before the fabric and L1 work. Throws
// std::invalid_argument when H has no split.
struct QSplit {
    uint32_t num_q;
    uint32_t C;
};
QSplit q_split(uint32_t H, bool rope);

// Every field of a PlanInputs, as a cache key.
std::vector<uint32_t> inputs_key(const PlanInputs& in);

// Bytes of one tile of dt.
uint32_t dtype_tile_bytes(tt::tt_metal::DataType dt);

// A CbSpec's page size: its page_size, else one tile of its dtype. The L1 budget and the program factory both size
// CBs with it.
uint32_t cb_page_size(const CbSpec& c);

// Every Q-group CB at (kb_q, rope_rows, row_blocks); rope_rows is read under rope_hadamard only.
std::vector<CbSpec> q_cbs(const Plan& plan, uint32_t kb_q, uint32_t rope_rows, uint32_t row_blocks);

// Every A-group CB at (depth_wp, row_blocks), the exchange CBs aside.
std::vector<CbSpec> a_cbs(const Plan& plan, uint32_t depth_wp, uint32_t row_blocks);

// The exchange CBs (cb_kw_send, the landing zones LAND_K_FWD .. LAND_W_BWD, then cb_sync: the A cells' arrival
// counters and the ports' mailbox), the program's first CBs on the A group and the ports: they sit at the same L1
// address on every core of every chip, so a port reads a cell's send entries, writes a neighbour's landing zone and
// bumps its arrival counter at its own CB's address.
std::vector<CbSpec> exchange_cbs(const Plan& plan, uint32_t row_blocks);

// The port CBs (stage, descriptors, per-block tables), after the exchange CBs on the ports.
std::vector<CbSpec> port_cbs(const Plan& plan, uint32_t row_blocks);

// Blocking solved against `free_l1` (largest contiguous free L1 bytes per bank, below everything allocated), in
// `row_blocks` row blocks when given (it must divide Rb), else in the fewest that fit: throws std::invalid_argument
// when the Q block or the A band does not fit.
Blocking solve_blocking(const PlanInputs& inputs, uint64_t free_l1, std::optional<uint32_t> row_blocks);

// Whether a solved blocking still fits `free_l1`.
bool blocking_fits(const PlanInputs& inputs, const Blocking& blocking, uint64_t free_l1);

// The memoized plan of (inputs, blocking), shared: an eviction does not free a plan a call still holds.
std::shared_ptr<const Plan> plan_for(const PlanInputs& inputs, const Blocking& blocking);

// The op's process-wide caches (plans, blockings, TP fabrics) hold at most kCacheCapacity entries each: past it the
// least recently used goes, so a long-lived process stays bounded. Not thread-safe: callers hold their own lock.
inline constexpr size_t kCacheCapacity = 256;

template <typename Value>
class LruCache {
public:
    explicit LruCache(size_t capacity) : capacity_(capacity) {}

    // The value under key, now the most recently used, or nullptr.
    Value* find(const std::vector<uint32_t>& key) {
        const auto it = index_.find(key);
        if (it == index_.end()) {
            return nullptr;
        }
        order_.splice(order_.begin(), order_, it->second);
        return &it->second->second;
    }

    // Stores value under key as the most recently used; past capacity the least recently used entry goes.
    Value& insert(const std::vector<uint32_t>& key, Value value) {
        if (Value* held = find(key)) {
            *held = std::move(value);
            return *held;
        }
        order_.emplace_front(key, std::move(value));
        index_.emplace(key, order_.begin());
        if (order_.size() > capacity_) {
            index_.erase(order_.back().first);
            order_.pop_back();
        }
        return order_.front().second;
    }

private:
    using Entry = std::pair<std::vector<uint32_t>, Value>;
    size_t capacity_;
    std::list<Entry> order_;
    std::map<std::vector<uint32_t>, typename std::list<Entry>::iterator> index_;
};

// The largest divisor of n at most cap (1 when none larger); TT_FATALs on a zero argument.
uint32_t largest_divisor_le(uint32_t n, uint32_t cap);

// The cores as merged rectangles.
tt::tt_metal::CoreRangeSet merged(const std::vector<tt::tt_metal::CoreCoord>& cores);

// The TP groups' fabric: ring when the open fabric wraps the TP axis with its closing link wired
// (ccl::get_axis_topology; a group of 2 never rings), and the links usable on every hop of every group.
struct TpFabric {
    bool ring = false;
    uint32_t links = 0;
};
// Memoized per (mesh id, shape, sp_axis) (an LruCache). Throws std::invalid_argument when a needed hop has no route or
// no link.
TpFabric discover_tp_fabric(const tt::tt_metal::distributed::MeshDevice& mesh, uint32_t sp_axis);

// (s, t) of a mesh coordinate (row, col) for this sp_axis.
std::array<uint32_t, 2> st_of(uint32_t row, uint32_t col, uint32_t sp_axis);

}  // namespace ttnn::operations::experimental::indexer_fused::planner
