// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TODO(saturn-mock): TEMPORARY TT-SIM-ONLY KLUDGE, see tt_fabric_test_saturn_mock.hpp. Replace with a real
// FabricConfig::FABRIC_ALL_TO_ALL and a persistent per-device DE router, then delete.

#include "tt_fabric_test_saturn_mock.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <fmt/ranges.h>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/utils/math.hpp>

#include "impl/context/metal_context.hpp"
#include "tt_fabric_test_config.hpp"
#include "tt_fabric_test_interfaces.hpp"
#include "kernels/tt_fabric_saturn_mock_common.hpp"
#include "tt_metal/fabric/saturn/saturn_router_builder.hpp"
#include "hostdev/saturn_packet_header.hpp"

namespace tt::tt_fabric::fabric_tests {

namespace {

using namespace tt::tt_metal;
using tt::tt_fabric::saturn::MockModuleAxis;
using tt::tt_fabric::saturn::RouterStatus;
using tt::tt_fabric::saturn::SaturnRouterBuildResult;
namespace mock = tt::tt_fabric::fabric_tests::saturn_mock;

constexpr const char* kProducerKernel =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_saturn_mock_producer.cpp";
constexpr const char* kSenderKernel = "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_saturn_mock_sender.cpp";
constexpr const char* kReceiverKernel =
    "tests/tt_metal/tt_fabric/test_infra/kernels/tt_fabric_saturn_mock_receiver.cpp";

// Traffic configs one sender or receiver core runs (the kernels keep per-config state on the stack).
constexpr uint32_t kMaxConfigsPerCore = 32;
// Largest packet: the Saturn header carries a 16-bit payload size; the router splits a packet into 4352 B chunks.
constexpr uint32_t kMaxPayloadBytes = 16384;
constexpr uint32_t kPayloadDfbEntries = 4;
// Top of every worker's L1: config table, then done word / receiver result words. Far above the DFBs and scratchpads
// a program allocates from the bottom of unreserved L1.
constexpr uint32_t kScratchBytes = 64 * 1024;
constexpr uint32_t kTableOffset = 0;
constexpr uint32_t kResultOffset = 32 * 1024;
// Flow-control credit counters of a sender core: kMaxCreditReceivers 16 B counters per config on the core.
constexpr uint32_t kCreditOffset = 40 * 1024;
constexpr uint32_t kCreditBytesPerConfig = mock::kMaxCreditReceivers * mock::kCreditStride;
static_assert(kCreditOffset + kMaxConfigsPerCore * kCreditBytesPerConfig <= kScratchBytes);
// Receive ring bytes per config under flow control when the YAML sets no allocation_policies.default_payload_chunk_size
// (the infra then fills the receiver's L1; the mock uses a fixed size instead).
constexpr uint32_t kDefaultFlowControlRingBytes = 16 * 1024;
static_assert(mock::table_bytes(kMaxConfigsPerCore) <= kResultOffset - kTableOffset);
// Untouched bytes after each receive region; must still read kUntouchedByte after the run.
constexpr uint32_t kGuardBytes = 64;
constexpr uint8_t kUntouchedByte = 0xEE;
constexpr uint32_t kSemBytes = 16;

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// How long the host waits for every worker to report done before giving up on a test. Overridable for slow hosts.
double done_timeout_seconds() {
    const char* env = std::getenv("TT_FABRIC_SATURN_MOCK_TIMEOUT_S");
    return env != nullptr ? std::stod(env) : 600.0;
}

MockModuleAxis parse_axis(const std::string& axis) {
    return axis == "Row" ? MockModuleAxis::Row : MockModuleAxis::Column;
}

// Logical core of position i of module m (i = 0 is the pretend DE), as saturn_router_builder.cpp lays them out.
CoreCoord module_core(MockModuleAxis axis, uint32_t module, uint32_t i) {
    return axis == MockModuleAxis::Column ? CoreCoord{module, i} : CoreCoord{i, module};
}

// ------------------------------------------------------------------------------------------------------------------
// The infra's device / route interfaces over mocked modules: module m = fabric node (MeshId 0, m).
//
// AllToAll: mesh 1 x N, every node a direct peer; multicast hop maps name peer sets (see peers_from_hops).
// Linear / Ring / Mesh / Torus: the modules arranged as a rows x cols grid, node = row * cols + col (row-major, the
// mesh API's chip id); Linear and Ring are 1 x N, Ring wraps along it, Torus wraps the axes torus_config names (both by
// default). Routes are what they would be on a real fabric of that shape (hops along a direction, multicast branches
// with teeth), and the workers send them through the linear / mesh fabric APIs, which name the same nodes to the
// Saturn router as peer masks. Nothing forwards underneath: every node is still one router hop away.
// ------------------------------------------------------------------------------------------------------------------
class SaturnMockTopology final : public IDeviceInfoProvider, public IRouteManager {
public:
    SaturnMockTopology(
        distributed::MeshDevice& mesh,
        MockModuleAxis axis,
        Topology topology,
        uint32_t rows,
        uint32_t cols,
        uint32_t wrap) :
        mesh_(mesh),
        device_(mesh.get_devices()[0]),
        axis_(axis),
        topology_(topology),
        rows_(rows),
        cols_(cols),
        num_modules_(rows * cols),
        wrap_(wrap) {
        const CoreCoord grid = device_->compute_with_storage_grid_size();
        workers_per_module_ = (axis == MockModuleAxis::Column ? grid.y : grid.x) - 1;
    }

    uint32_t num_modules() const { return num_modules_; }
    uint32_t workers_per_module() const { return workers_per_module_; }
    MockModuleAxis axis() const { return axis_; }
    Topology topology() const { return topology_; }
    bool is_all_to_all() const { return topology_ == Topology::AllToAll; }
    bool is_1d() const { return topology_ == Topology::Linear || topology_ == Topology::Ring; }
    bool is_2d() const { return topology_ == Topology::Mesh || topology_ == Topology::Torus; }
    uint32_t rows() const { return rows_; }
    uint32_t cols() const { return cols_; }
    static FabricNodeId node(uint32_t module) { return FabricNodeId(MeshId{0}, module); }

    // The logical shape the linear / mesh APIs translate routes on (written into every worker connection record).
    tt::tt_fabric::saturn::LogicalTopology logical() const {
        return {num_modules_, static_cast<uint16_t>(cols_), static_cast<uint16_t>(rows_), wrap_};
    }

    // Destination modules of a pattern sent from `src`: unicast names the device, multicast hops name a peer set.
    std::vector<uint32_t> peers_from_hops(
        uint32_t src, const std::unordered_map<RoutingDirection, uint32_t>& hops) const {
        std::set<uint32_t> peers;
        for (const auto& [dir, count] : hops) {
            if (count == 0) {
                continue;
            }
            TT_FATAL(
                dir == RoutingDirection::E || dir == RoutingDirection::W,
                "saturn_mock: multicast hops name peers with E (next nodes) or W (previous nodes) only");
            TT_FATAL(count < num_modules_, "saturn_mock: {} hops exceed the {} other nodes", count, num_modules_ - 1);
            for (uint32_t k = 1; k <= count; k++) {
                peers.insert(
                    dir == RoutingDirection::E ? (src + k) % num_modules_ : (src + num_modules_ - k) % num_modules_);
            }
        }
        return {peers.begin(), peers.end()};
    }

    // The node k steps from `from` along `dir` on the grid; nullopt off an edge that does not wrap.
    std::optional<uint32_t> step(uint32_t from, RoutingDirection dir, uint32_t k) const {
        int64_t row = from / cols_;
        int64_t col = from % cols_;
        switch (dir) {
            case RoutingDirection::N: row -= k; break;
            case RoutingDirection::S: row += k; break;
            case RoutingDirection::E: col += k; break;
            case RoutingDirection::W: col -= k; break;
            default: return std::nullopt;
        }
        if ((wrap_ & tt::tt_fabric::saturn::kWrapNorthSouth) != 0) {
            row = ((row % rows_) + rows_) % rows_;
        }
        if ((wrap_ & tt::tt_fabric::saturn::kWrapEastWest) != 0) {
            col = ((col % cols_) + cols_) % cols_;
        }
        if (row < 0 || row >= rows_ || col < 0 || col >= cols_) {
            return std::nullopt;
        }
        return static_cast<uint32_t>(row * cols_ + col);
    }

    uint32_t step_or_throw(uint32_t from, RoutingDirection dir, uint32_t k) const {
        const auto to = step(from, dir, k);
        TT_FATAL(
            to.has_value(), "saturn_mock: {} hops {} from node {} leave the {}x{} grid", k, dir, from, rows_, cols_);
        return *to;
    }

    // One multicast branch (as split_multicast_hops gives it) from `src`: the rectangle the 2D action-map encoder
    // delivers to (rows: the sender's, or the N/S trunk's; columns: the sender's plus E/W teeth), without the sender.
    std::set<uint32_t> branch_nodes(uint32_t src, const std::unordered_map<RoutingDirection, uint32_t>& branch) const {
        auto hops_in = [&](RoutingDirection d) { return branch.contains(d) ? branch.at(d) : 0u; };
        std::vector<uint32_t> rows;  // nodes in src's column, one per target row
        if (hops_in(RoutingDirection::N) == 0 && hops_in(RoutingDirection::S) == 0) {
            rows.push_back(src);
        }
        for (RoutingDirection d : {RoutingDirection::N, RoutingDirection::S}) {
            for (uint32_t k = 1; k <= hops_in(d); k++) {
                rows.push_back(step_or_throw(src, d, k));
            }
        }
        std::set<uint32_t> nodes;
        for (uint32_t r : rows) {
            nodes.insert(r);
            for (RoutingDirection d : {RoutingDirection::E, RoutingDirection::W}) {
                for (uint32_t k = 1; k <= hops_in(d); k++) {
                    nodes.insert(step_or_throw(r, d, k));
                }
            }
        }
        nodes.erase(src);
        return nodes;
    }

    // Destinations of a pattern from `src`. 1D multicast covers start .. start + hops - 1 along its direction; 2D
    // multicast is the union of its branches; unicast walks every direction's hops.
    std::vector<uint32_t> dsts_from_hops(
        uint32_t src,
        const std::unordered_map<RoutingDirection, uint32_t>& hops,
        ChipSendType type,
        uint32_t start = 1) const {
        if (is_all_to_all()) {
            return peers_from_hops(src, hops);
        }
        std::set<uint32_t> out;
        if (type == ChipSendType::CHIP_UNICAST) {
            uint32_t at = src;
            for (RoutingDirection d :
                 {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W}) {
                if (hops.contains(d) && hops.at(d) != 0) {
                    at = step_or_throw(at, d, hops.at(d));
                }
            }
            out.insert(at);
        } else if (is_1d()) {
            for (const auto& [d, count] : hops) {
                for (uint32_t k = start; k < start + count; k++) {
                    out.insert(step_or_throw(src, d, k));
                }
            }
        } else {
            for (const auto& branch : split_multicast_hops(hops)) {
                const auto nodes = branch_nodes(src, branch);
                out.insert(nodes.begin(), nodes.end());
            }
        }
        return {out.begin(), out.end()};
    }

    // ---- IDeviceInfoProvider ----
    FabricNodeId get_fabric_node_id(ChipId physical_chip_id) const override {
        return node(static_cast<uint32_t>(physical_chip_id));
    }
    FabricNodeId get_fabric_node_id(const MeshCoordinate& device_coord) const override {
        return node(device_coord[0] * cols_ + device_coord[1]);
    }
    FabricNodeId get_fabric_node_id(MeshId mesh_id, const MeshCoordinate& device_coord) const override {
        TT_FATAL(*mesh_id == 0, "saturn_mock has a single mesh");
        return get_fabric_node_id(device_coord);
    }
    MeshCoordinate get_device_coord(const FabricNodeId& node_id) const override {
        return MeshCoordinate(node_id.chip_id / cols_, node_id.chip_id % cols_);
    }
    uint32_t get_worker_noc_encoding(CoreCoord) const override { unsupported("get_worker_noc_encoding"); }
    CoreCoord get_virtual_core_from_logical_core(CoreCoord logical_core) const override {
        return device_->worker_core_from_logical_core(logical_core);
    }
    CoreCoord get_worker_grid_size() const override { return device_->compute_with_storage_grid_size(); }
    // Module 0's worker cores (only core sweeps ask; saturn_mock places workers itself).
    std::vector<CoreCoord> get_available_worker_cores() const override {
        std::vector<CoreCoord> cores;
        for (uint32_t w = 0; w < workers_per_module_; w++) {
            cores.push_back(module_core(axis_, 0, w + 1));
        }
        return cores;
    }
    uint32_t get_worker_id(const FabricNodeId&, CoreCoord) const override { unsupported("get_worker_id"); }
    std::vector<FabricNodeId> get_local_node_ids() const override { return get_global_node_ids(); }
    std::vector<FabricNodeId> get_global_node_ids() const override {
        std::vector<FabricNodeId> nodes;
        for (uint32_t m = 0; m < num_modules_; m++) {
            nodes.push_back(node(m));
        }
        return nodes;
    }
    bool is_local_fabric_node_id(const FabricNodeId& id) const override {
        return *id.mesh_id == 0 && id.chip_id < num_modules_;
    }
    uint32_t get_l1_unreserved_base() const override {
        return MetalContext::instance().hal().get_dev_addr(
            HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    }
    uint32_t get_l1_unreserved_size() const override { return device_->l1_size_per_core() - get_l1_unreserved_base(); }
    uint32_t get_l1_alignment() const override { return mock::kSlotAlign; }
    uint32_t get_max_payload_size_bytes() const override { return kMaxPayloadBytes; }
    const distributed::MeshDevice& get_mesh_device() const override { return mesh_; }
    size_t get_channel_buffer_size_bytes() const override { return kMaxPayloadBytes; }
    Topology get_fabric_topology() const override { return topology_; }
    bool is_2D_routing_enabled() const override { return is_2d(); }
    uint32_t get_device_frequency_mhz(const FabricNodeId&) const override { unsupported("get_device_frequency_mhz"); }
    bool is_multi_mesh() const override { return false; }
    std::unordered_map<MeshId, std::unordered_set<MeshId>> get_mesh_adjacency_map() const override { return {}; }
    std::vector<MeshId> get_ordered_mesh_ids() const override { return {MeshId{0}}; }
    uint32_t get_max_connections_per_device() const override { return workers_per_module_; }
    std::unordered_map<CoreCoord, std::vector<uint32_t>> read_buffer_from_cores(
        const MeshCoordinate&, const std::vector<CoreCoord>&, uint32_t, uint32_t) const override {
        unsupported("read_buffer_from_cores");
    }
    void zero_out_buffer_on_cores(
        const MeshCoordinate&, const std::vector<CoreCoord>&, uint32_t, uint32_t) const override {
        unsupported("zero_out_buffer_on_cores");
    }
    void write_data_to_core(
        const MeshCoordinate&, const CoreCoord&, uint32_t, const std::vector<uint32_t>&) const override {
        unsupported("write_data_to_core");
    }

    // ---- IRouteManager ----
    MeshShape get_mesh_shape() const override { return MeshShape(rows_, cols_); }
    uint32_t get_num_mesh_dims() const override { return 2; }
    bool is_degenerate_torus_axis(uint32_t) const override { return false; }
    // "Wrap-around mesh" is a 2D mesh run as one perimeter ring; the mock's rings are 1 x N.
    bool wrap_around_mesh(FabricNodeId) const override { return false; }
    std::vector<FabricNodeId> get_dst_node_ids_from_hops(
        FabricNodeId src_node_id,
        std::unordered_map<RoutingDirection, uint32_t>& hops,
        ChipSendType type) const override {
        std::vector<FabricNodeId> nodes;
        for (uint32_t m : dsts_from_hops(src_node_id.chip_id, hops, type)) {
            nodes.push_back(node(m));
        }
        return nodes;
    }
    std::unordered_map<RoutingDirection, uint32_t> get_hops_to_chip(
        FabricNodeId src_node_id, FabricNodeId dst_node_id) const override {
        if (is_all_to_all()) {
            return {{RoutingDirection::E, (dst_node_id.chip_id + num_modules_ - src_node_id.chip_id) % num_modules_}};
        }
        // Along a wrapping axis the shorter way round (ties go forward), as a ring / torus route would.
        auto displacement = [&](uint32_t from, uint32_t to, uint32_t len, bool wrap) {
            int32_t d = static_cast<int32_t>(to) - static_cast<int32_t>(from);
            if (wrap) {
                const int32_t l = static_cast<int32_t>(len);
                d = ((d % l) + l) % l;
                if (d > l / 2) {
                    d -= l;
                }
            }
            return d;
        };
        const int32_t dr = displacement(
            src_node_id.chip_id / cols_,
            dst_node_id.chip_id / cols_,
            rows_,
            (wrap_ & tt::tt_fabric::saturn::kWrapNorthSouth) != 0);
        const int32_t dc = displacement(
            src_node_id.chip_id % cols_,
            dst_node_id.chip_id % cols_,
            cols_,
            (wrap_ & tt::tt_fabric::saturn::kWrapEastWest) != 0);
        std::unordered_map<RoutingDirection, uint32_t> hops;
        if (dr != 0) {
            hops[dr < 0 ? RoutingDirection::N : RoutingDirection::S] = static_cast<uint32_t>(std::abs(dr));
        }
        if (dc != 0) {
            hops[dc < 0 ? RoutingDirection::W : RoutingDirection::E] = static_cast<uint32_t>(std::abs(dc));
        }
        return hops;
    }
    bool are_devices_linear(const std::vector<FabricNodeId>& ids) const override {
        if (ids.size() <= 1) {
            return true;
        }
        bool same_row = true;
        bool same_col = true;
        for (const auto& id : ids) {
            same_row &= id.chip_id / cols_ == ids[0].chip_id / cols_;
            same_col &= id.chip_id % cols_ == ids[0].chip_id % cols_;
        }
        return same_row || same_col;
    }
    bool pair_allowed(uint32_t s, uint32_t d) const {
        return s != d && (topology_ != Topology::Linear || are_devices_linear({node(s), node(d)}));
    }
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_all_to_all_unicast_pairs() const override {
        std::vector<std::pair<FabricNodeId, FabricNodeId>> pairs;
        for (uint32_t s = 0; s < num_modules_; s++) {
            for (uint32_t d = 0; d < num_modules_; d++) {
                if (pair_allowed(s, d)) {
                    pairs.emplace_back(node(s), node(d));
                }
            }
        }
        return pairs;
    }
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_all_to_one_unicast_pairs(
        uint32_t device_idx) const override {
        const uint32_t dst = device_idx % num_modules_;
        std::vector<std::pair<FabricNodeId, FabricNodeId>> pairs;
        for (uint32_t s = 0; s < num_modules_; s++) {
            if (pair_allowed(s, dst)) {
                pairs.emplace_back(node(s), node(dst));
            }
        }
        return pairs;
    }
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_full_device_random_pairs(std::mt19937& gen) const override {
        auto nodes = get_global_node_ids();
        std::shuffle(nodes.begin(), nodes.end(), gen);
        std::vector<std::pair<FabricNodeId, FabricNodeId>> pairs;
        while (nodes.size() >= 2) {
            const FabricNodeId src = nodes.back();
            nodes.pop_back();
            auto it = std::find_if(nodes.begin(), nodes.end(), [&](const FabricNodeId& d) {
                return pair_allowed(src.chip_id, d.chip_id);
            });
            if (it == nodes.end()) {
                break;
            }
            pairs.emplace_back(src, *it);
            nodes.erase(it);
        }
        return pairs;
    }
    // AllToAll: every other node, E:(N-1). Otherwise to the edges (to each side; split across a wrapping axis).
    std::unordered_map<RoutingDirection, uint32_t> get_full_mcast_hops(const FabricNodeId& src) const override {
        if (is_all_to_all()) {
            return {{RoutingDirection::E, num_modules_ - 1}};
        }
        std::unordered_map<RoutingDirection, uint32_t> hops = {
            {RoutingDirection::N, 0}, {RoutingDirection::S, 0}, {RoutingDirection::E, 0}, {RoutingDirection::W, 0}};
        const uint32_t row = src.chip_id / cols_;
        const uint32_t col = src.chip_id % cols_;
        if ((wrap_ & tt::tt_fabric::saturn::kWrapEastWest) != 0) {
            hops[RoutingDirection::E] = (cols_ - 1) / 2;
            hops[RoutingDirection::W] = (cols_ - 1) - (cols_ - 1) / 2;
        } else {
            hops[RoutingDirection::E] = cols_ - col - 1;
            hops[RoutingDirection::W] = col;
        }
        if ((wrap_ & tt::tt_fabric::saturn::kWrapNorthSouth) != 0) {
            hops[RoutingDirection::N] = (rows_ - 1) / 2;
            hops[RoutingDirection::S] = (rows_ - 1) - (rows_ - 1) / 2;
        } else {
            hops[RoutingDirection::N] = row;
            hops[RoutingDirection::S] = rows_ - row - 1;
        }
        return hops;
    }
    uint32_t get_full_line_mcast_hops(RoutingDirection direction) const override {
        if (is_all_to_all()) {
            return num_modules_ - 1;
        }
        return direction == RoutingDirection::N || direction == RoutingDirection::S ? rows_ - 1 : cols_ - 1;
    }
    // The infra's split: the low half of an axis multicasts toward the high half, the high half toward the low.
    std::unordered_map<RoutingDirection, uint32_t> get_unidirectional_linear_mcast_hops(
        const FabricNodeId& src, uint32_t dim) const override {
        require_routed("unidirectional_linear");
        std::unordered_map<RoutingDirection, uint32_t> hops = {
            {RoutingDirection::N, 0}, {RoutingDirection::S, 0}, {RoutingDirection::E, 0}, {RoutingDirection::W, 0}};
        const uint32_t row = src.chip_id / cols_;
        const uint32_t col = src.chip_id % cols_;
        if (dim == 0) {
            if (row < rows_ / 2) {
                hops[RoutingDirection::S] = rows_ - row - 1;
            } else {
                hops[RoutingDirection::N] = row;
            }
        } else {
            if (col < cols_ / 2) {
                hops[RoutingDirection::E] = cols_ - col - 1;
            } else {
                hops[RoutingDirection::W] = col;
            }
        }
        return hops;
    }
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_neighbor_exchange_pairs() const override {
        require_routed("neighbor exchange");
        if (topology_ == Topology::Ring) {
            return get_non_wrap_around_ring_pairs(get_global_node_ids());
        }
        return get_directional_neighbor_pairs(get_global_node_ids(), false);
    }
    // The ring's forward (East, wrapping) and backward (West) neighbors of every node of a 1 x N ring.
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_non_wrap_around_ring_pairs(
        const std::vector<FabricNodeId>& device_ids) const override {
        std::vector<std::pair<FabricNodeId, FabricNodeId>> pairs;
        for (const auto& src : device_ids) {
            const auto ring = get_wrap_around_mesh_ring_neighbors(src, device_ids);
            if (!ring.has_value()) {
                continue;
            }
            const auto [fwd, bwd] = *ring;
            if (fwd != src) {
                pairs.emplace_back(src, fwd);
            }
            if (bwd != src && bwd != fwd) {
                pairs.emplace_back(src, bwd);
            }
        }
        return pairs;
    }
    std::vector<std::pair<FabricNodeId, FabricNodeId>> get_directional_neighbor_pairs(
        const std::vector<FabricNodeId>& device_ids, bool) const override {
        std::vector<std::pair<FabricNodeId, FabricNodeId>> pairs;
        for (const auto& src : device_ids) {
            std::set<uint32_t> seen;
            for (RoutingDirection d :
                 {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
                const auto n = step(src.chip_id, d, 1);
                if (n.has_value() && *n != src.chip_id && seen.insert(*n).second) {
                    pairs.emplace_back(src, node(*n));
                }
            }
        }
        return pairs;
    }
    std::optional<std::pair<FabricNodeId, FabricNodeId>> get_wrap_around_mesh_ring_neighbors(
        const FabricNodeId& src, const std::vector<FabricNodeId>&) const override {
        TT_FATAL(topology_ == Topology::Ring && rows_ == 1, "saturn_mock rings are 1 x N");
        return std::make_pair(
            node(step_or_throw(src.chip_id, RoutingDirection::E, 1)),
            node(step_or_throw(src.chip_id, RoutingDirection::W, 1)));
    }
    std::unordered_map<RoutingDirection, uint32_t> get_wrap_around_mesh_full_or_half_ring_mcast_hops(
        const FabricNodeId&, const FabricNodeId&, const FabricNodeId&, HighLevelTrafficPattern) const override {
        unsupported("wrap-around-mesh (perimeter) rings: the mock's rings are 1 x N");
    }
    // The infra's full / half ring: the whole axis both ways (full), or half of it each way (half; even chips swap).
    std::unordered_map<RoutingDirection, uint32_t> get_full_or_half_ring_mcast_hops(
        const FabricNodeId& src, HighLevelTrafficPattern pattern, uint32_t dim) const override {
        require_routed("rings");
        std::unordered_map<RoutingDirection, uint32_t> hops = {
            {RoutingDirection::N, 0}, {RoutingDirection::S, 0}, {RoutingDirection::E, 0}, {RoutingDirection::W, 0}};
        const uint32_t full = (dim == 0 ? rows_ : cols_) - 1;
        const RoutingDirection fwd = dim == 0 ? RoutingDirection::N : RoutingDirection::E;
        const RoutingDirection bwd = dim == 0 ? RoutingDirection::S : RoutingDirection::W;
        uint32_t f = full;
        uint32_t b = full;
        if (pattern == HighLevelTrafficPattern::HalfRing) {
            f = tt::div_up(full, 2);
            b = full - f;
            if (src.chip_id % 2 == 0) {
                std::swap(f, b);
            }
        } else {
            TT_FATAL(pattern == HighLevelTrafficPattern::FullRing, "saturn_mock: rings are full or half");
        }
        hops[fwd] = f;
        hops[bwd] = b;
        return hops;
    }
    // As the infra: 1D one map per direction; 2D pure E, pure W, N trunk with E/W teeth, S trunk with E/W teeth.
    std::vector<std::unordered_map<RoutingDirection, uint32_t>> split_multicast_hops(
        const std::unordered_map<RoutingDirection, uint32_t>& hops) const override {
        if (is_all_to_all()) {
            return {hops};
        }
        std::vector<std::unordered_map<RoutingDirection, uint32_t>> out;
        auto get = [&](RoutingDirection d) { return hops.contains(d) ? hops.at(d) : 0u; };
        if (is_1d()) {
            for (const auto& [d, count] : hops) {
                if (count > 0) {
                    out.push_back({{d, count}});
                }
            }
            return out;
        }
        const uint32_t n = get(RoutingDirection::N);
        const uint32_t s = get(RoutingDirection::S);
        const uint32_t e = get(RoutingDirection::E);
        const uint32_t w = get(RoutingDirection::W);
        if (e > 0) {
            out.push_back({{RoutingDirection::E, e}});
        }
        if (w > 0) {
            out.push_back({{RoutingDirection::W, w}});
        }
        if (n > 0) {
            out.push_back({{RoutingDirection::N, n}, {RoutingDirection::E, e}, {RoutingDirection::W, w}});
        }
        if (s > 0) {
            out.push_back({{RoutingDirection::S, s}, {RoutingDirection::E, e}, {RoutingDirection::W, w}});
        }
        return out;
    }
    FabricNodeId get_random_unicast_destination(FabricNodeId src_node_id, std::mt19937& gen) const override {
        std::vector<uint32_t> options;
        for (uint32_t d = 0; d < num_modules_; d++) {
            if (pair_allowed(src_node_id.chip_id, d)) {
                options.push_back(d);
            }
        }
        TT_FATAL(!options.empty(), "saturn_mock: no unicast destination for node {}", src_node_id.chip_id);
        std::uniform_int_distribution<size_t> dist(0, options.size() - 1);
        return node(options[dist(gen)]);
    }
    RoutingDirection get_forwarding_direction(const FabricNodeId& src, const FabricNodeId& dst) const override {
        return get_forwarding_direction(get_hops_to_chip(src, dst));
    }
    RoutingDirection get_forwarding_direction(
        const std::unordered_map<RoutingDirection, uint32_t>& hops) const override {
        for (RoutingDirection d :
             {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W}) {
            if (hops.contains(d) && hops.at(d) != 0) {
                return d;
            }
        }
        return RoutingDirection::E;
    }
    std::vector<uint32_t> get_forwarding_link_indices_in_direction(
        const FabricNodeId&, const RoutingDirection&) const override {
        return {0};
    }
    FabricNodeId get_mcast_start_node_id(
        const FabricNodeId& src_node_id, const std::unordered_map<RoutingDirection, uint32_t>& hops) const override {
        if (is_all_to_all()) {
            return node((src_node_id.chip_id + 1) % num_modules_);
        }
        return node(step_or_throw(src_node_id.chip_id, get_forwarding_direction(hops), 1));
    }
    std::pair<std::unordered_map<RoutingDirection, uint32_t>, uint32_t> get_sync_hops_and_val(
        const FabricNodeId&, const std::vector<FabricNodeId>&) const override {
        unsupported("sync");
    }
    std::vector<uint32_t> get_forwarding_link_indices_in_direction(
        const FabricNodeId&, const FabricNodeId&, const RoutingDirection&) const override {
        return {0};
    }
    std::optional<FabricNodeId> get_neighbor_node_id_or_nullopt(
        const FabricNodeId& src, const RoutingDirection& direction) const override {
        if (is_all_to_all()) {
            return std::nullopt;
        }
        const auto n = step(src.chip_id, direction, 1);
        return n.has_value() && *n != src.chip_id ? std::optional<FabricNodeId>(node(*n)) : std::nullopt;
    }
    FabricNodeId get_neighbor_node_id(const FabricNodeId& src, const RoutingDirection& direction) const override {
        const auto n = get_neighbor_node_id_or_nullopt(src, direction);
        TT_FATAL(n.has_value(), "saturn_mock: node {} has no {} neighbor", src.chip_id, direction);
        return *n;
    }
    std::vector<FabricNodeId> get_all_neighbor_node_ids(
        const FabricNodeId& src, const RoutingDirection& direction) const override {
        const auto n = get_neighbor_node_id_or_nullopt(src, direction);
        return n.has_value() ? std::vector<FabricNodeId>{*n} : std::vector<FabricNodeId>{};
    }
    std::unordered_map<RoutingDirection, uint32_t> get_hops_to_nearest_neighbors(
        const FabricNodeId& src) const override {
        require_routed("neighbors");
        std::unordered_map<RoutingDirection, uint32_t> hops;
        for (RoutingDirection d :
             {RoutingDirection::N, RoutingDirection::S, RoutingDirection::E, RoutingDirection::W}) {
            hops[d] = get_neighbor_node_id_or_nullopt(src, d).has_value() ? 1 : 0;
        }
        return hops;
    }
    uint32_t get_max_num_links() const override { return 1; }
    bool validate_num_links_supported(uint32_t num_links) const override { return num_links == 1; }
    void validate_single_hop(const std::unordered_map<RoutingDirection, uint32_t>&) const override {}
    std::map<FabricNodeId, std::map<RoutingDirection, uint32_t>> trace_traffic_per_boundary(
        const FabricNodeId&, const std::unordered_map<RoutingDirection, uint32_t>&, ChipSendType) const override {
        return {};
    }

private:
    [[noreturn]] static void unsupported(const char* what) {
        TT_THROW("saturn_mock (TT-sim Saturn kludge) does not support {}", what);
    }
    void require_routed(const char* what) const {
        if (is_all_to_all()) {
            TT_THROW("saturn_mock: {} needs a Linear / Ring / Mesh / Torus arrangement (AllToAll has none)", what);
        }
    }

    distributed::MeshDevice& mesh_;
    IDevice* device_;
    MockModuleAxis axis_;
    Topology topology_;
    uint32_t rows_;
    uint32_t cols_;
    uint32_t num_modules_;
    uint32_t wrap_;
    uint32_t workers_per_module_ = 0;
};

// ------------------------------------------------------------------------------------------------------------------
// One built test on the mock: flows, placement, expected memory image.
// ------------------------------------------------------------------------------------------------------------------

// One traffic pattern of one sender: a stream of packets from module `src` to every module in `dsts`.
struct Flow {
    std::string label;
    uint32_t src = 0;
    uint32_t sender_key = 0;  // index of its SenderConfig among the module's sender configs
    std::vector<uint32_t> dsts;
    uint32_t op = mock::kOpWrite;
    uint32_t bytes = 0;  // payload bytes per packet (payload ops)
    uint32_t packets = 0;
    uint32_t seed = 0;
    uint32_t inc = 0;
    std::vector<uint32_t> chunk_sizes;    // scatter, payload order
    std::vector<uint32_t> chunk_offsets;  // scatter, offset in the slot
    uint32_t stride = 0;                  // slot stride
    uint32_t ring_slots = 0;              // == packets without flow control; the ring wraps with it
    // Flow control (the infra's enable_flow_control): initial credits and receiver credit batch, as the infra sizes
    // them (calculate_credit_config): the ring's capacity in packets, and half of it.
    bool flow_control = false;
    uint32_t initial_credits = 0;
    uint32_t credit_batch = 0;
    uint32_t credit_base = 0;  // sender L1: counter of destination i at + 16 i
    // How the sender names the destinations (mock::Route; see tt_fabric_saturn_mock_common.hpp).
    uint32_t route = mock::kRouteA2a;
    bool unicast = false;
    uint32_t route_dir = 0;
    uint32_t route_start = 0;
    uint32_t route_range = 0;
    uint32_t route_dst_dev = 0;
    std::vector<uint32_t> route_branches;  // packed MeshMcastRange per branch
    // Placement.
    uint32_t sender_worker = 0;
    uint32_t recv_worker = 0;
    uint32_t region_base = 0;  // ring, then semaphore, then guard
    uint32_t ring_bytes = 0;
    uint32_t sem_addr = 0;  // 0 = none
    uint32_t region_bytes = 0;
};

uint32_t to_op(const NocSendTypeSpec& spec) {
    switch (spec.type) {
        case NocSendType::NOC_UNICAST_WRITE: return mock::kOpWrite;
        case NocSendType::NOC_UNICAST_INLINE_WRITE: return mock::kOpInline;
        case NocSendType::NOC_UNICAST_ATOMIC_INC: return mock::kOpAtomic;
        case NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC: return mock::kOpFused;
        case NocSendType::NOC_UNICAST_SCATTER_WRITE: return mock::kOpScatter;
        default: TT_THROW("saturn_mock: ntype {} is not supported", static_cast<uint32_t>(spec.type));
    }
}

uint8_t payload_byte(uint32_t seed, uint32_t byte) {
    return static_cast<uint8_t>(mock::payload_word(seed, byte / 4) >> (8 * (byte % 4)));
}

// Expected image of a flow's region on a destination module, and the prefill written before the run: every byte a
// packet writes is prefilled with its inverse; every other byte (gaps, guard) holds kUntouchedByte before and after.
struct RegionImage {
    std::vector<uint8_t> prefill;
    std::vector<uint8_t> expected;
};

RegionImage make_region_image(const Flow& f) {
    RegionImage img{
        std::vector<uint8_t>(f.region_bytes, kUntouchedByte), std::vector<uint8_t>(f.region_bytes, kUntouchedByte)};
    // With a wrapping ring (flow control) a slot is written once per lap: the prefill is the inverse of the first
    // lap's bytes (what the first poll compares against), the expected image is the last lap's.
    std::vector<bool> written(f.region_bytes, false);
    auto put = [&](uint32_t at, uint8_t value) {
        img.expected[at] = value;
        if (!written[at]) {
            img.prefill[at] = static_cast<uint8_t>(~value);
            written[at] = true;
        }
    };
    uint32_t seed = f.seed;
    for (uint32_t p = 0; p < f.packets; p++) {
        const uint32_t slot = (p % f.ring_slots) * f.stride;
        switch (f.op) {
            case mock::kOpWrite:
            case mock::kOpFused:
                for (uint32_t b = 0; b < f.bytes; b++) {
                    put(slot + b, payload_byte(seed, b));
                }
                break;
            case mock::kOpScatter: {
                uint32_t src_off = 0;
                for (size_t i = 0; i < f.chunk_sizes.size(); i++) {
                    for (uint32_t b = 0; b < f.chunk_sizes[i]; b++) {
                        put(slot + f.chunk_offsets[i] + b, payload_byte(seed, src_off + b));
                    }
                    src_off += f.chunk_sizes[i];
                }
                break;
            }
            case mock::kOpInline:
                for (uint32_t b = 0; b < 4; b++) {
                    put(slot + b, static_cast<uint8_t>(seed >> (8 * b)));
                }
                break;
            default: break;
        }
        seed = prng_next(seed);
    }
    if (f.sem_addr != 0) {
        const uint32_t at = f.sem_addr - f.region_base;
        const uint32_t total = f.inc * f.packets;
        std::fill(img.prefill.begin() + at, img.prefill.begin() + at + kSemBytes, 0);
        std::fill(img.expected.begin() + at, img.expected.begin() + at + kSemBytes, 0);
        for (uint32_t b = 0; b < 4; b++) {
            img.expected[at + b] = static_cast<uint8_t>(total >> (8 * b));
        }
    }
    return img;
}

// Config table entry of `f`: for its sender core (receiver_module < 0), or for its receiver core in destination module
// `receiver_module`.
std::vector<uint32_t> cfg_words(const Flow& f, const SaturnMockTopology& topo, IDevice* dev, int receiver_module) {
    std::vector<uint32_t> w(mock::kCfgWords, 0);
    w[mock::kCfgOp] = f.op;
    uint32_t mask = 0;
    for (uint32_t d : f.dsts) {
        mask |= 1u << d;
    }
    w[mock::kCfgPeerMask] = mask;
    w[mock::kCfgSelfNode] = f.src;
    // Unicast: the destination module's receiver core. Multicast: the first destination's; the mock DMA moves a
    // module-relative core into each destination module (SaturnMockOptions::module_relative_cores).
    const CoreCoord noc =
        dev->worker_core_from_logical_core(module_core(topo.axis(), f.dsts.front(), f.recv_worker + 1));
    w[mock::kCfgDstNocX] = noc.x;
    w[mock::kCfgDstNocY] = noc.y;
    w[mock::kCfgRingBase] = f.region_base;
    w[mock::kCfgSlotStride] = f.stride;
    w[mock::kCfgPayloadBytes] = f.bytes;
    w[mock::kCfgNumPackets] = f.packets;
    w[mock::kCfgSeed] = f.seed;
    w[mock::kCfgSemAddr] = f.sem_addr;
    w[mock::kCfgAtomicInc] = f.inc;
    w[mock::kCfgChunkCount] = static_cast<uint32_t>(f.chunk_sizes.size());
    for (size_t i = 0; i < f.chunk_sizes.size(); i++) {
        w[mock::kCfgChunkSize + i] = f.chunk_sizes[i];
        w[mock::kCfgChunkOffset + i] = f.chunk_offsets[i];
    }
    w[mock::kCfgRingSlots] = f.ring_slots;
    w[mock::kCfgRouteKind] = f.route;
    w[mock::kCfgRouteDir] = f.route_dir;
    w[mock::kCfgRouteStart] = f.route_start;
    w[mock::kCfgRouteRange] = f.route_range;
    w[mock::kCfgRouteUnicast] = f.unicast ? 1 : 0;
    w[mock::kCfgRouteDstDev] = f.route_dst_dev;
    w[mock::kCfgRouteNumBranches] = static_cast<uint32_t>(f.route_branches.size());
    for (size_t i = 0; i < f.route_branches.size(); i++) {
        w[mock::kCfgRouteBranch + i] = f.route_branches[i];
    }
    if (f.flow_control) {
        if (receiver_module < 0) {
            w[mock::kCfgCreditBase] = f.credit_base;
            w[mock::kCfgNumReceivers] = static_cast<uint32_t>(f.dsts.size());
            w[mock::kCfgInitialCredits] = f.initial_credits;
        } else {
            const auto it = std::find(f.dsts.begin(), f.dsts.end(), static_cast<uint32_t>(receiver_module));
            const auto index = static_cast<uint32_t>(it - f.dsts.begin());
            const CoreCoord sender =
                dev->worker_core_from_logical_core(module_core(topo.axis(), f.src, f.sender_worker + 1));
            w[mock::kCfgCreditAddr] = f.credit_base + index * mock::kCreditStride;
            w[mock::kCfgCreditNocX] = sender.x;
            w[mock::kCfgCreditNocY] = sender.y;
            w[mock::kCfgCreditNode] = f.src;
            w[mock::kCfgCreditBatch] = f.credit_batch;
            w[mock::kCfgRecvNode] = static_cast<uint32_t>(receiver_module);
        }
    }
    return w;
}

void write_l1(IDevice* dev, const CoreCoord& core, uint32_t addr, std::span<const uint8_t> bytes) {
    TT_FATAL(tt::tt_metal::detail::WriteToDeviceL1(dev, core, addr, bytes), "saturn_mock: L1 write failed");
}

void write_words(IDevice* dev, const CoreCoord& core, uint32_t addr, const std::vector<uint32_t>& words) {
    write_l1(
        dev,
        core,
        addr,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()), words.size() * sizeof(uint32_t)));
}

std::vector<uint8_t> read_bytes(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    std::vector<uint8_t> out(bytes);
    TT_FATAL(
        tt::tt_metal::detail::ReadFromDeviceL1(dev, core, addr, std::span<uint8_t>(out)),
        "saturn_mock: L1 read failed");
    return out;
}

uint32_t read_word(IDevice* dev, const CoreCoord& core, uint32_t addr) {
    const auto b = read_bytes(dev, core, addr, 4);
    return b[0] | (b[1] << 8) | (b[2] << 16) | (static_cast<uint32_t>(b[3]) << 24);
}

enum class Outcome { Pass, Fail, Skip };

struct TestResult {
    std::string name;
    Outcome outcome = Outcome::Pass;
    std::string detail;
    double seconds = 0;
};

// eth_chan_directions numbering (the linear API's sender direction).
uint32_t eth_direction(RoutingDirection d) {
    switch (d) {
        case RoutingDirection::E: return 0;
        case RoutingDirection::W: return 1;
        case RoutingDirection::N: return 2;
        case RoutingDirection::S: return 3;
        default: TT_THROW("saturn_mock: direction {} has no 1D / 2D route", d);
    }
}

// The flow's destinations and the route its sender names them by. AllToAll: peers through the a2a API. 1D: hops along
// one direction through the linear API (multicast from start_hops, default 1). 2D: a chip id, or one MeshMcastRange per
// multicast branch, through the mesh API.
std::optional<std::string> set_route(
    Flow& f, const SaturnMockTopology& topo, const DestinationConfig& dest, uint32_t start_hops) {
    if (topo.is_all_to_all()) {
        f.route = mock::kRouteA2a;
        f.dsts = f.unicast ? std::vector<uint32_t>{dest.device.value().chip_id}
                           : topo.peers_from_hops(f.src, dest.hops.value());
        return std::nullopt;
    }
    std::unordered_map<RoutingDirection, uint32_t> hops;
    if (dest.hops.has_value()) {
        hops = dest.hops.value();
    } else {
        hops = topo.get_hops_to_chip(SaturnMockTopology::node(f.src), dest.device.value());
    }
    std::erase_if(hops, [](const auto& kv) { return kv.second == 0; });
    if (hops.empty()) {
        return "a route with no hops";
    }
    const ChipSendType type = f.unicast ? ChipSendType::CHIP_UNICAST : ChipSendType::CHIP_MULTICAST;
    const uint32_t start = start_hops == 0 || topo.is_2d() ? 1 : start_hops;
    f.dsts = topo.dsts_from_hops(f.src, hops, type, start);
    if (f.unicast && dest.device.has_value()) {
        TT_FATAL(
            f.dsts == std::vector<uint32_t>{dest.device->chip_id},
            "saturn_mock: hops from node {} miss unicast destination {}",
            f.src,
            dest.device->chip_id);
    }
    if (topo.is_1d()) {
        if (hops.size() != 1) {
            return fmt::format("a 1D route in {} directions", hops.size());
        }
        f.route = mock::kRouteLine;
        f.route_dir = eth_direction(hops.begin()->first);
        f.route_start = f.unicast ? hops.begin()->second : start;
        f.route_range = f.unicast ? 1 : hops.begin()->second;
        return std::nullopt;
    }
    f.route = mock::kRouteMesh;
    if (f.unicast) {
        f.route_dst_dev = f.dsts.front();
        return std::nullopt;
    }
    size_t branch_nodes = 0;
    for (const auto& branch : topo.split_multicast_hops(hops)) {
        branch_nodes += topo.branch_nodes(f.src, branch).size();
        auto get = [&](RoutingDirection d) { return branch.contains(d) ? branch.at(d) : 0u; };
        f.route_branches.push_back(mock::pack_range(
            get(RoutingDirection::E), get(RoutingDirection::W), get(RoutingDirection::N), get(RoutingDirection::S)));
    }
    if (f.route_branches.size() > mock::kMaxRouteBranches) {
        return fmt::format("{} multicast branches", f.route_branches.size());
    }
    if (branch_nodes != f.dsts.size()) {
        // Every destination must get each packet once (its receiver checks one copy per packet).
        return "multicast branches that reach the same nodes (N and S trunks on a 2-row torus)";
    }
    return std::nullopt;
}

// The API call a flow's sender makes, for the log.
std::string route_label(const Flow& f) {
    static constexpr const char* kDir[] = {"E", "W", "N", "S"};
    switch (f.route) {
        case mock::kRouteLine:
            return f.unicast
                       ? fmt::format("linear unicast {} {} hops", kDir[f.route_dir], f.route_start)
                       : fmt::format(
                             "linear mcast {} start {} range {}", kDir[f.route_dir], f.route_start, f.route_range);
        case mock::kRouteMesh: {
            if (f.unicast) {
                return fmt::format("mesh unicast chip {}", f.route_dst_dev);
            }
            std::vector<std::string> branches;
            for (uint32_t b : f.route_branches) {
                branches.push_back(
                    fmt::format("e{}w{}n{}s{}", b & 0xFF, (b >> 8) & 0xFF, (b >> 16) & 0xFF, (b >> 24) & 0xFF));
            }
            return fmt::format("mesh mcast [{}]", fmt::join(branches, " "));
        }
        default: return "a2a";
    }
}

// Flows of a built test, or the reason it cannot run on the mock.
// fc_ring_bytes: receive ring bytes per config under flow control (test.enable_flow_control).
std::optional<std::string> make_flows(
    const TestConfig& test, const SaturnMockTopology& topo, uint32_t fc_ring_bytes, std::vector<Flow>& flows) {
    if (test.performance_test_mode != PerformanceTestMode::NONE) {
        return "bandwidth / latency modes have no meaning on the TT-sim mock";
    }
    std::map<uint32_t, uint32_t> sender_configs_per_module;
    uint32_t flow_idx = 0;
    for (const auto& sender : test.senders) {
        if (sender.is_host_rdma()) {
            return "host_rdma traffic";
        }
        if (sender.link_id != 0) {
            return "num_links > 1";
        }
        const uint32_t src = sender.device.chip_id;
        const uint32_t key = sender_configs_per_module[src]++;
        for (const auto& pattern : sender.patterns) {
            Flow f;
            f.src = src;
            f.sender_key = key;
            const auto& ntype = pattern.ntype.value();
            f.op = to_op(ntype);
            const auto& dest = pattern.destination.value();
            const uint32_t start_hops = pattern.mcast_start_hops.value_or(0);
            if (topo.is_all_to_all() && start_hops != 0) {
                return "mcast_start_hops (nothing forwards in AllToAll)";
            }
            // 2D multicast starts at the sender's neighbors: only the default start hop (1) has a meaning.
            if (topo.is_2d() && start_hops > 1) {
                return "mcast_start_hops > 1 on a 2D mesh (a 1D route field)";
            }
            if (dest.target_address.has_value() || dest.atomic_inc_address.has_value()) {
                log_warning(tt::LogTest, "saturn_mock: ignoring explicit destination addresses (placed by the mock)");
            }
            f.unicast = pattern.ftype.value() == ChipSendType::CHIP_UNICAST;
            if (auto reason = set_route(f, topo, dest, start_hops)) {
                return reason;
            }
            TT_FATAL(!f.dsts.empty(), "saturn_mock: pattern of node {} has no destination", src);
            for (uint32_t d : f.dsts) {
                TT_FATAL(d < topo.num_modules() && d != src, "saturn_mock: bad destination node {} from {}", d, src);
            }
            f.packets = pattern.num_packets.value();
            f.inc = mock::op_has_semaphore(f.op) ? pattern.atomic_inc_val.value_or(1) : 0;
            if (mock::op_has_payload(f.op)) {
                f.bytes = pattern.size.value();
                if (f.bytes == 0) {
                    return "zero-byte payload writes (the Fabric API requires size > 0)";
                }
                if (f.bytes > kMaxPayloadBytes) {
                    return fmt::format("payload {} B exceeds the mock's {} B", f.bytes, kMaxPayloadBytes);
                }
            }
            switch (f.op) {
                case mock::kOpWrite:
                case mock::kOpFused: f.stride = tt::round_up(f.bytes, mock::kSlotAlign); break;
                case mock::kOpInline: f.stride = mock::kInlineSlotBytes; break;
                case mock::kOpAtomic: f.stride = 0; break;
                case mock::kOpScatter: {
                    const auto options = ntype.options_or_default<ScatterWriteOptions>();
                    if (options.atomic_inc) {
                        return "scatter write with atomic_inc (Saturn scatter has no fused atomic chunk)";
                    }
                    f.chunk_sizes = scatter_chunk_sizes(options, f.bytes, mock::kSlotAlign);
                    for (uint32_t size : f.chunk_sizes) {
                        if (size == 0) {
                            return fmt::format("scatter payload {} B leaves an empty chunk", f.bytes);
                        }
                    }
                    // Chunks land in reverse payload order (as the infra places them), each on a 16 B boundary.
                    f.chunk_offsets.assign(f.chunk_sizes.size(), 0);
                    uint32_t off = 0;
                    for (size_t i = f.chunk_sizes.size(); i-- > 0;) {
                        f.chunk_offsets[i] = off;
                        off = tt::round_up(off + f.chunk_sizes[i], mock::kSlotAlign);
                    }
                    f.stride = off;
                    break;
                }
                default: break;
            }
            f.ring_slots = f.packets;
            if (test.enable_flow_control) {
                // The infra's credit sizing (calculate_credit_config): the ring holds ring_bytes / packet size packets,
                // the sender starts with that many credits (at most num_packets) and receivers return half of it at a
                // time. A ring smaller than one packet still gets one slot.
                if (f.dsts.size() > mock::kMaxCreditReceivers) {
                    return fmt::format(
                        "flow control with {} receivers (max {})", f.dsts.size(), mock::kMaxCreditReceivers);
                }
                const uint32_t packet_bytes = f.stride != 0 ? f.stride : pattern.size.value_or(0);
                const uint32_t capacity = packet_bytes != 0 ? std::max(1u, fc_ring_bytes / packet_bytes) : f.packets;
                f.flow_control = true;
                f.ring_slots = std::min(capacity, f.packets);
                f.initial_credits = f.ring_slots;
                f.credit_batch = std::max(1u, f.initial_credits / 2);
            }
            // A deterministic, non-zero seed per flow from the test seed.
            f.seed = test.seed ^ (0x9E3779B9u * (flow_idx + 1));
            f.seed = f.seed == 0 ? 1 : f.seed;
            f.label = fmt::format(
                "flow {} node {} -> {{{}}} via {} {} x{} {} B{}",
                flow_idx,
                src,
                fmt::join(f.dsts, ","),
                route_label(f),
                noc_send_type_label(ntype),
                f.packets,
                f.bytes,
                f.flow_control ? fmt::format(" (flow control: {} slots, batch {})", f.ring_slots, f.credit_batch) : "");
            flows.push_back(std::move(f));
            flow_idx++;
        }
    }
    if (flows.empty()) {
        return "no traffic";
    }
    return std::nullopt;
}

class MockRun {
public:
    MockRun(
        distributed::MeshDevice& mesh,
        const SaturnMockTopology& topo,
        const SaturnMockFabricSetup& setup,
        uint32_t fc_ring_bytes) :
        mesh_(mesh), dev_(mesh.get_devices()[0]), topo_(topo), setup_(setup), fc_ring_bytes_(fc_ring_bytes) {
        scratch_base_ = dev_->l1_size_per_core() - kScratchBytes;
    }

    TestResult run(const TestConfig& test, const std::string& name) {
        TestResult result{.name = name};
        const auto t0 = std::chrono::steady_clock::now();
        std::optional<std::string> reason;
        try {
            reason = make_flows(test, topo_, fc_ring_bytes_, flows_);
        } catch (const std::exception& e) {
            // A route the arrangement cannot carry (e.g. hops off a grid edge) fails this test only.
            result.outcome = Outcome::Fail;
            result.detail = fmt::format("routes: {}", e.what());
            return result;
        }
        if (reason) {
            result.outcome = Outcome::Skip;
            result.detail = *reason;
            return result;
        }
        if (auto reason = place()) {
            result.outcome = Outcome::Skip;
            result.detail = *reason;
            return result;
        }
        for (const auto& f : flows_) {
            log_info(
                tt::LogTest,
                "  {}: sender worker {}, receiver worker {} @ {:#x} ({} B)",
                f.label,
                f.sender_worker,
                f.recv_worker,
                f.region_base,
                f.region_bytes);
        }
        build_ = tt::tt_fabric::saturn::build_saturn_router(
            dev_, topo_.axis(), topo_.num_modules(), setup_.common_queue, topo_.logical());
        for (uint32_t m = 0; m < topo_.num_modules(); m++) {
            tt::tt_fabric::saturn::set_saturn_mock_options(
                dev_,
                build_,
                m,
                tt::tt_fabric::saturn::SaturnMockOptions{
                    .module_relative_cores = true,
                    .delay_max_steps = setup_.delay_max_steps,
                    .delay_seed = test.seed + m});
        }
        initialize_memory();
        launch();
        std::vector<std::string> errors;
        const bool finished = wait_and_teardown(errors);
        if (finished) {
            validate(errors);
        }
        result.seconds = seconds_since(t0);
        if (!errors.empty()) {
            result.outcome = Outcome::Fail;
            result.detail = errors.front();
            for (const auto& e : errors) {
                log_error(tt::LogTest, "  {}: {}", name, e);
            }
        }
        if (!finished) {
            TT_THROW("saturn_mock: test {} hung (a sender never finished); the simulator is left in a bad state", name);
        }
        return result;
    }

private:
    struct CoreKey {
        uint32_t module;
        uint32_t worker;
        auto operator<=>(const CoreKey&) const = default;
    };

    CoreCoord worker_core(uint32_t module, uint32_t worker) const {
        return module_core(topo_.axis(), module, worker + 1);
    }

    // Sender / receiver workers per module and every flow's region. Returns why the test cannot be placed.
    std::optional<std::string> place() {
        const uint32_t workers = topo_.workers_per_module();
        uint32_t max_sender_configs = 0;
        std::map<uint32_t, uint32_t> configs;
        for (const auto& f : flows_) {
            configs[f.src] = std::max(configs[f.src], f.sender_key + 1);
            max_sender_configs = std::max(max_sender_configs, configs[f.src]);
        }
        // At least one receiver worker; senders take the rest, up to one per sender config.
        num_sender_workers_ = std::max(1u, std::min(max_sender_configs, workers - 1));
        for (auto& f : flows_) {
            f.sender_worker = f.sender_key % num_sender_workers_;
        }

        const uint32_t user_base = tt::round_up(build_user_base(), mock::kSlotAlign);
        std::map<CoreKey, uint32_t> bump;  // next free byte of each receiver worker's L1
        for (auto& f : flows_) {
            f.ring_bytes = f.ring_slots * f.stride;
            const uint32_t sem_bytes = mock::op_has_semaphore(f.op) ? kSemBytes : 0;
            f.region_bytes = tt::round_up(f.ring_bytes, mock::kSlotAlign) + sem_bytes + kGuardBytes;
            // The receiver worker (same index, same address in every destination module) that places it lowest.
            uint32_t best_worker = 0;
            uint32_t best_base = UINT32_MAX;
            for (uint32_t w = num_sender_workers_; w < workers; w++) {
                uint32_t base = user_base;
                for (uint32_t d : f.dsts) {
                    auto it = bump.find({d, w});
                    base = std::max(base, it == bump.end() ? user_base : it->second);
                }
                if (base < best_base) {
                    best_base = base;
                    best_worker = w;
                }
            }
            if (best_base + f.region_bytes > scratch_base_) {
                return fmt::format(
                    "receive rings do not fit receiver L1 ({}: {} B at {:#x}, limit {:#x}); reduce num_packets / size",
                    f.label,
                    f.region_bytes,
                    best_base,
                    scratch_base_);
            }
            f.recv_worker = best_worker;
            f.region_base = best_base;
            f.sem_addr = sem_bytes != 0 ? f.region_base + tt::round_up(f.ring_bytes, mock::kSlotAlign) : 0;
            for (uint32_t d : f.dsts) {
                bump[{d, best_worker}] = best_base + f.region_bytes;
            }
        }

        for (size_t i = 0; i < flows_.size(); i++) {
            const Flow& f = flows_[i];
            auto& on_core = senders_[{f.src, f.sender_worker}];
            flows_[i].credit_base = scratch_base_ + kCreditOffset + on_core.size() * kCreditBytesPerConfig;
            on_core.push_back(i);
            for (uint32_t d : f.dsts) {
                receivers_[{d, f.recv_worker}].push_back(i);
            }
        }
        for (const auto& [key, list] : senders_) {
            if (list.size() > kMaxConfigsPerCore) {
                return fmt::format("{} configs on one sender core (max {})", list.size(), kMaxConfigsPerCore);
            }
        }
        for (const auto& [key, list] : receivers_) {
            if (list.size() > kMaxConfigsPerCore) {
                return fmt::format("{} configs on one receiver core (max {})", list.size(), kMaxConfigsPerCore);
            }
        }
        // Address ranges of every receiver worker that some flow uses, to check that non-destination modules stay
        // untouched where nothing else lives.
        for (const auto& [key, list] : receivers_) {
            for (size_t i : list) {
                used_[key].emplace_back(flows_[i].region_base, flows_[i].region_base + flows_[i].region_bytes);
            }
        }
        return std::nullopt;
    }

    // worker_user_base without building the router (the builder's fixed offset from the unreserved base).
    uint32_t build_user_base() const { return topo_.get_l1_unreserved_base() + 4096; }

    bool range_free(const CoreKey& key, uint32_t lo, uint32_t hi) const {
        auto it = used_.find(key);
        if (it == used_.end()) {
            return true;
        }
        return std::none_of(
            it->second.begin(), it->second.end(), [&](const auto& r) { return lo < r.second && r.first < hi; });
    }

    void initialize_memory() {
        TT_FATAL(build_.worker_user_base <= build_user_base(), "saturn_mock: builder user base moved");
        for (size_t i = 0; i < flows_.size(); i++) {
            const Flow& f = flows_[i];
            images_.push_back(make_region_image(f));
            for (uint32_t m = 0; m < topo_.num_modules(); m++) {
                const bool dst = std::find(f.dsts.begin(), f.dsts.end(), m) != f.dsts.end();
                if (dst) {
                    write_l1(dev_, worker_core(m, f.recv_worker), f.region_base, images_.back().prefill);
                } else if (range_free({m, f.recv_worker}, f.region_base, f.region_base + f.region_bytes)) {
                    // Not a destination: must stay untouched.
                    write_l1(
                        dev_,
                        worker_core(m, f.recv_worker),
                        f.region_base,
                        std::vector<uint8_t>(f.region_bytes, kUntouchedByte));
                }
            }
        }
        auto write_table = [&](const CoreKey& key, const std::vector<size_t>& list, bool receiver) {
            std::vector<uint32_t> table(mock::kHdrWords, 0);
            table[mock::kHdrNumConfigs] = static_cast<uint32_t>(list.size());
            for (size_t i : list) {
                const auto w = cfg_words(flows_[i], topo_, dev_, receiver ? static_cast<int>(key.module) : -1);
                table.insert(table.end(), w.begin(), w.end());
            }
            write_words(dev_, worker_core(key.module, key.worker), scratch_base_ + kTableOffset, table);
            // Done word / result words and the receiver abort word.
            write_l1(
                dev_,
                worker_core(key.module, key.worker),
                scratch_base_ + kResultOffset,
                std::vector<uint8_t>(mock::kResultRegionBytes, 0));
        };
        for (const auto& [key, list] : senders_) {
            write_table(key, list, /*receiver=*/false);
            // Flow-control credit counters start at 0.
            write_l1(
                dev_,
                worker_core(key.module, key.worker),
                scratch_base_ + kCreditOffset,
                std::vector<uint8_t>(list.size() * kCreditBytesPerConfig, 0));
        }
        for (const auto& [key, list] : receivers_) {
            write_table(key, list, /*receiver=*/true);
        }
    }

    void launch() {
        ProgramSpec spec;
        spec.name = "saturn_mock_fabric_test";
        spec.kernels = build_.kernels;
        spec.work_units = build_.work_units;
        ProgramRunArgs params;
        params.kernel_run_args = build_.run_args;

        uint32_t entry_bytes = mock::kSlotAlign;
        for (const auto& f : flows_) {
            if (mock::op_has_payload(f.op)) {
                entry_bytes = std::max(entry_bytes, tt::round_up(f.bytes, mock::kSlotAlign));
            }
        }
        const uint32_t table_addr = scratch_base_ + kTableOffset;
        const uint32_t result_addr = scratch_base_ + kResultOffset;

        const DFBSpecName kPayloadDfb{"payload"};
        const ScratchpadSpecName kRequests{"fabric_requests"};
        const KernelSpec::CompileTimeArgs ct = {{"max_configs", kMaxConfigsPerCore}};
        const bool use_a2a = setup_.api == "a2a";
        KernelSpec::CompileTimeArgs worker_ct = ct;
        worker_ct["use_a2a"] = use_a2a ? 1 : 0;
        KernelSpec producer{
            .unique_id = KernelSpecName{"saturn_mock_producer"},
            .source = std::filesystem::path(kProducerKernel),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        producer.dfb_bindings = {ProducerOf(kPayloadDfb, "payload")};
        producer.compile_time_args = ct;
        producer.advanced_options.num_runtime_varargs = 1;
        KernelSpec sender{
            .unique_id = KernelSpecName{"saturn_mock_sender"},
            .source = std::filesystem::path(kSenderKernel),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        if (!use_a2a) {
            // FabricDataflowBuffer returns each entry's producer credit itself, once the router has read it.
            sender.hw_config = DataMovementHardwareConfig{
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{.disable_dfb_implicit_sync_for = {kPayloadDfb}}};
        }
        sender.dfb_bindings = {ConsumerOf(kPayloadDfb, "payload")};
        sender.scratchpad_bindings = {{.scratchpad_spec_name = kRequests, .accessor_name = "fabric_requests"}};
        sender.compile_time_args = worker_ct;
        for (const auto& [k, v] : tt::tt_fabric::saturn::saturn_worker_defines()) {
            sender.compiler_options.defines[k] = v;
        }
        sender.advanced_options.num_runtime_varargs = 2;
        KernelSpec receiver{
            .unique_id = KernelSpecName{"saturn_mock_receiver"},
            .source = std::filesystem::path(kReceiverKernel),
            .num_threads = 1,
            .hw_config = DataMovementHardwareConfig{},
        };
        receiver.compile_time_args = worker_ct;
        receiver.advanced_options.num_runtime_varargs = 2;
        // Receivers return flow-control credits through the Saturn router like any other worker.
        receiver.scratchpad_bindings = {{.scratchpad_spec_name = kRequests, .accessor_name = "fabric_requests"}};
        for (const auto& [k, v] : tt::tt_fabric::saturn::saturn_worker_defines()) {
            receiver.compiler_options.defines[k] = v;
        }

        spec.dataflow_buffers.push_back({
            .unique_id = kPayloadDfb,
            .entry_size = entry_bytes,
            .num_entries = kPayloadDfbEntries,
            .data_format_metadata = tt::DataFormat::Float16_b,  // raw bytes; the format is only metadata
        });
        spec.scratchpads.push_back({
            .unique_id = kRequests,
            .size_per_node = sizeof(tt::tt_fabric::FabricPullRequestSet<
                                    tt::tt_fabric::SaturnPacketHeader,
                                    tt::tt_fabric::fabric_max_routes<tt::tt_fabric::Topology::AllToAll>>),
        });

        std::set<CoreRange> sender_ranges;
        std::set<CoreRange> receiver_ranges;
        KernelRunArgs producer_args{.kernel = producer.unique_id};
        KernelRunArgs sender_args{.kernel = sender.unique_id};
        KernelRunArgs receiver_args{.kernel = receiver.unique_id};
        for (const auto& [key, list] : senders_) {
            const CoreCoord core = worker_core(key.module, key.worker);
            sender_ranges.insert(CoreRange(core, core));
            producer_args.advanced_options.runtime_varargs[core] = {table_addr};
            sender_args.advanced_options.runtime_varargs[core] = {table_addr, result_addr};
        }
        for (const auto& [key, list] : receivers_) {
            const CoreCoord core = worker_core(key.module, key.worker);
            receiver_ranges.insert(CoreRange(core, core));
            receiver_args.advanced_options.runtime_varargs[core] = {table_addr, result_addr};
        }
        spec.work_units.push_back(WorkUnitSpec{
            .name = "saturn_mock_senders",
            .kernels = {producer.unique_id, sender.unique_id},
            .target_nodes = CoreRangeSet(sender_ranges)});
        spec.work_units.push_back(WorkUnitSpec{
            .name = "saturn_mock_receivers",
            .kernels = {receiver.unique_id},
            .target_nodes = CoreRangeSet(receiver_ranges)});
        params.kernel_run_args.push_back(std::move(producer_args));
        params.kernel_run_args.push_back(std::move(sender_args));
        params.kernel_run_args.push_back(std::move(receiver_args));
        spec.kernels.push_back(std::move(producer));
        spec.kernels.push_back(std::move(sender));
        spec.kernels.push_back(std::move(receiver));

        Program program(mesh_, spec);
        program.set_program_run_args(params);
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_.shape()), std::move(program));
        // Non-blocking: in slow dispatch the program cannot complete while the routers run (host-issued teardown).
        distributed::EnqueueMeshWorkload(mesh_.mesh_command_queue(), workload, /*blocking=*/false);
    }

    // Polls every sender's done word and every receiver's status (each host read also advances the simulator), then
    // raises the router teardown and waits for the program. Receivers still waiting once every sender is done and the
    // timeout passed are aborted. Returns false when a sender never finished (the program cannot complete).
    bool wait_and_teardown(std::vector<std::string>& errors) {
        const uint32_t result_addr = scratch_base_ + kResultOffset;
        const double timeout = done_timeout_seconds();
        const auto t0 = std::chrono::steady_clock::now();
        auto pending_senders = [&] {
            std::vector<CoreKey> pending;
            for (const auto& [key, list] : senders_) {
                if (read_word(dev_, worker_core(key.module, key.worker), result_addr) == 0) {
                    pending.push_back(key);
                }
            }
            return pending;
        };
        auto pending_receivers = [&] {
            std::vector<CoreKey> pending;
            for (const auto& [key, list] : receivers_) {
                if (read_word(dev_, worker_core(key.module, key.worker), result_addr + mock::kResStatus * 4) ==
                    mock::kStatusRunning) {
                    pending.push_back(key);
                }
            }
            return pending;
        };
        std::vector<CoreKey> senders_left = pending_senders();
        std::vector<CoreKey> receivers_left = pending_receivers();
        while ((!senders_left.empty() || !receivers_left.empty()) && seconds_since(t0) < timeout) {
            senders_left = pending_senders();
            receivers_left = pending_receivers();
        }
        if (!senders_left.empty() || !receivers_left.empty()) {
            // Abort whatever still waits: receivers stop polling, senders stop waiting for flow-control credits (they
            // then send the rest without credits). A sender stuck inside the fabric API cannot be aborted.
            for (const auto& key : receivers_left) {
                errors.push_back(fmt::format(
                    "receiver module {} worker {} still waiting after {:.0f} s (packets lost?); aborted",
                    key.module,
                    key.worker,
                    timeout));
                write_words(dev_, worker_core(key.module, key.worker), result_addr + mock::kAbortOffset, {1});
            }
            for (const auto& key : senders_left) {
                errors.push_back(fmt::format(
                    "sender module {} worker {} still waiting after {:.0f} s (credits lost?); aborted",
                    key.module,
                    key.worker,
                    timeout));
                write_words(dev_, worker_core(key.module, key.worker), result_addr + mock::kAbortOffset, {1});
            }
            report_router_state(errors);
            const auto t1 = std::chrono::steady_clock::now();
            while ((!pending_senders().empty() || !pending_receivers().empty()) && seconds_since(t1) < timeout) {
            }
            if (!pending_senders().empty()) {
                errors.push_back("a sender did not respond to the abort (stuck in the fabric API)");
                return false;
            }
        }
        tt::tt_fabric::saturn::raise_saturn_router_teardown(dev_, build_);
        distributed::Finish(mesh_.mesh_command_queue());
        if (setup_.common_queue) {
            // How much backpressure the run saw: descriptors each router spilled into its common queue.
            std::vector<uint32_t> spilled;
            for (const auto& de : build_.modules) {
                spilled.push_back(read_word(
                    dev_, de.logical, build_.shared_addr + offsetof(tt::tt_fabric::saturn::SoftDmaShared, common_wr)));
            }
            log_info(tt::LogTest, "  common queue spills per module: [{}]", fmt::join(spilled, ", "));
        }
        return true;
    }

    void report_router_state(std::vector<std::string>& errors) const {
        for (uint32_t m = 0; m < topo_.num_modules(); m++) {
            const auto status = tt::tt_fabric::saturn::read_saturn_router_status(dev_, build_, m);
            const uint32_t fault = tt::tt_fabric::saturn::read_saturn_mock_fault(dev_, build_, m);
            if (status != RouterStatus::Ok || fault != 0) {
                errors.push_back(fmt::format(
                    "module {}: router status {}, mock DMA fault {:#x}", m, static_cast<uint32_t>(status), fault));
            }
        }
    }

    void validate(std::vector<std::string>& errors) const {
        report_router_state(errors);
        const uint32_t result_addr = scratch_base_ + kResultOffset;
        for (const auto& [key, list] : receivers_) {
            const auto bytes = read_bytes(dev_, worker_core(key.module, key.worker), result_addr, mock::kResWords * 4);
            std::vector<uint32_t> r(mock::kResWords);
            std::memcpy(r.data(), bytes.data(), bytes.size());
            uint32_t want_packets = 0;
            for (size_t i : list) {
                want_packets += flows_[i].packets;
            }
            if (r[mock::kResStatus] == mock::kStatusDataMismatch) {
                const Flow& f = flows_[list.at(r[mock::kResFailConfig])];
                errors.push_back(fmt::format(
                    "receiver module {} worker {}: data mismatch in {} packet {} word {}: got {:#x} want {:#x}",
                    key.module,
                    key.worker,
                    f.label,
                    r[mock::kResFailPacket],
                    r[mock::kResFailWord],
                    r[mock::kResFailGot],
                    r[mock::kResFailWant]));
            } else if (r[mock::kResStatus] != mock::kStatusPass) {
                errors.push_back(fmt::format(
                    "receiver module {} worker {}: status {}", key.module, key.worker, r[mock::kResStatus]));
            }
            if (r[mock::kResPackets] != want_packets && r[mock::kResStatus] != mock::kStatusAborted) {
                errors.push_back(fmt::format(
                    "receiver module {} worker {}: checked {} packets, want {}",
                    key.module,
                    key.worker,
                    r[mock::kResPackets],
                    want_packets));
            }
        }
        // Byte-exact readback of every region on every destination, and of free ranges on the other modules.
        for (size_t i = 0; i < flows_.size(); i++) {
            const Flow& f = flows_[i];
            for (uint32_t m = 0; m < topo_.num_modules(); m++) {
                const bool dst = std::find(f.dsts.begin(), f.dsts.end(), m) != f.dsts.end();
                if (!dst && !range_free({m, f.recv_worker}, f.region_base, f.region_base + f.region_bytes)) {
                    continue;
                }
                const auto got = read_bytes(dev_, worker_core(m, f.recv_worker), f.region_base, f.region_bytes);
                const std::vector<uint8_t> want =
                    dst ? images_[i].expected : std::vector<uint8_t>(f.region_bytes, kUntouchedByte);
                uint32_t bad = 0;
                uint32_t first = 0;
                for (uint32_t b = 0; b < f.region_bytes; b++) {
                    if (got[b] != want[b] && bad++ == 0) {
                        first = b;
                    }
                }
                if (bad != 0) {
                    const char* where = first < f.ring_bytes ? "ring"
                                        : (f.sem_addr != 0 && f.region_base + first >= f.sem_addr &&
                                           f.region_base + first < f.sem_addr + kSemBytes)
                                            ? "semaphore"
                                            : "guard/gap";
                    errors.push_back(fmt::format(
                        "{}: module {} ({}): {} bad bytes, first at +{} ({}, slot {}): got {:#04x} want {:#04x}",
                        f.label,
                        m,
                        dst ? "destination" : "NOT a destination",
                        bad,
                        first,
                        where,
                        f.stride != 0 ? first / f.stride : 0,
                        got[first],
                        want[first]));
                }
            }
        }
    }

    distributed::MeshDevice& mesh_;
    IDevice* dev_;
    const SaturnMockTopology& topo_;
    const SaturnMockFabricSetup& setup_;
    uint32_t fc_ring_bytes_ = 0;
    uint32_t scratch_base_ = 0;
    uint32_t num_sender_workers_ = 1;
    std::vector<Flow> flows_;
    std::vector<RegionImage> images_;
    std::map<CoreKey, std::vector<size_t>> senders_;
    std::map<CoreKey, std::vector<size_t>> receivers_;
    std::map<CoreKey, std::vector<std::pair<uint32_t, uint32_t>>> used_;
    SaturnRouterBuildResult build_{};
};

// Patterns that need neighbors, lines, rings or 2D: meaningless on AllToAll.
std::optional<std::string> unsupported_pattern(const ParsedTestConfig& config) {
    static const std::set<std::string> kSupported = {
        "all_to_all",
        "one_to_all",
        "all_to_one",
        "all_to_one_random",
        "full_device_random_pairing",
        "all_devices_uniform_pattern",
        "sequential_all_to_all"};
    const bool all_to_all = config.fabric_setup.topology == Topology::AllToAll;
    if (config.patterns.has_value() && all_to_all) {
        for (const auto& p : config.patterns.value()) {
            if (!kSupported.contains(p.type)) {
                return fmt::format("pattern '{}' needs neighbors / lines / rings (none in AllToAll)", p.type);
            }
        }
    }
    if (!all_to_all && config.fabric_setup.saturn_mock->api != "a2a") {
        return "the pull API serves AllToAll only (1D / 2D arrangements send through the linear / mesh APIs)";
    }
    if (config.performance_test_mode != PerformanceTestMode::NONE) {
        return "bandwidth / latency modes have no meaning on the TT-sim mock";
    }
    if (config.fabric_setup.host_rdma) {
        return "host_rdma";
    }
    if (config.fabric_setup.num_links > 1 || config.fabric_setup.num_links_max) {
        return "num_links > 1";
    }
    for (const auto& sender : config.senders) {
        if (sender.core.has_value()) {
            return "explicit sender cores (the mock places workers)";
        }
    }
    return std::nullopt;
}

}  // namespace

bool uses_saturn_mock(const std::vector<ParsedTestConfig>& configs) {
    const bool any = std::any_of(
        configs.begin(), configs.end(), [](const auto& c) { return c.fabric_setup.saturn_mock.has_value(); });
    if (any) {
        for (const auto& c : configs) {
            TT_FATAL(
                c.fabric_setup.saturn_mock.has_value(),
                "Test '{}': a YAML with saturn_mock groups must be saturn_mock only (TT-sim kludge)",
                c.name);
        }
    }
    return any;
}

int run_saturn_mock_tests(
    std::vector<ParsedTestConfig> configs, CmdlineParser& cmdline_parser, std::optional<uint32_t> payload_chunk_size) {
    const uint32_t fc_ring_bytes = payload_chunk_size.value_or(kDefaultFlowControlRingBytes);
    log_warning(
        tt::LogTest,
        "saturn_mock: TEMPORARY TT-sim kludge -- Saturn router on mocked modules of one Quasar chip, not a real "
        "fabric");
    auto& rtoptions = MetalContext::instance().rtoptions();
    TT_FATAL(rtoptions.get_simulator_enabled(), "saturn_mock runs only on TT-sim (set TT_METAL_SIMULATOR)");
    const char* variant = std::getenv("TT_METAL_QUASAR_IP_VARIANT");
    TT_FATAL(
        variant != nullptr && std::string(variant) == "saturn",
        "saturn_mock needs TT_METAL_QUASAR_IP_VARIANT=saturn (TT-sim reports GRENDEL)");

    cmdline_parser.apply_overrides(configs);
    const uint32_t master_seed = cmdline_parser.get_master_seed().value_or(std::random_device{}());
    log_info(tt::LogTest, "saturn_mock: master seed {}", master_seed);
    std::mt19937 gen(master_seed);

    const auto& dispatch_core_config = MetalContext::instance().resolve_dispatch_core_config();
    auto mesh = distributed::MeshDevice::create_unit_mesh(
        0, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);
    IDevice* dev = mesh->get_devices()[0];

    std::vector<TestResult> results;
    for (auto& config : configs) {
        if (!cmdline_parser.check_filter(config, true)) {
            log_info(tt::LogTest, "Skipping Test Group: {} due to filter policy", config.name);
            continue;
        }
        const SaturnMockFabricSetup setup = config.fabric_setup.saturn_mock.value();
        if (auto reason = unsupported_pattern(config)) {
            log_warning(tt::LogTest, "saturn_mock: skipping test group {}: {}", config.name, *reason);
            results.push_back({.name = config.name, .outcome = Outcome::Skip, .detail = *reason});
            continue;
        }
        if (config.global_sync) {
            log_info(tt::LogTest, "saturn_mock: {}: ignoring sync (a perf aid; no sync on the mock)", config.name);
            config.global_sync = false;
        }
        for (const auto& axis_name : setup.axes) {
            const MockModuleAxis axis = parse_axis(axis_name);
            const uint32_t max_modules = tt::tt_fabric::saturn::max_mock_modules(dev, axis);
            const Topology topology = config.fabric_setup.topology;
            const bool two_d = topology == Topology::Mesh || topology == Topology::Torus;
            uint32_t num_modules = setup.num_modules == 0 ? max_modules : setup.num_modules;
            uint32_t rows = 1;
            if (!setup.grid.empty()) {
                TT_FATAL(
                    topology != Topology::AllToAll,
                    "Test '{}': saturn_mock grid needs a 1D / 2D topology",
                    config.name);
                rows = setup.grid[0];
                num_modules = setup.grid[0] * setup.grid[1];
            } else if (two_d) {
                rows = 2;
            }
            TT_FATAL(
                num_modules >= 2 && num_modules <= max_modules && num_modules % rows == 0,
                "Test '{}': saturn_mock {} fits 2..{} modules, got {} ({} rows)",
                config.name,
                axis_name,
                max_modules,
                num_modules,
                rows);
            TT_FATAL(two_d || rows == 1, "Test '{}': saturn_mock Linear / Ring arrangements are 1 x N", config.name);
            uint32_t wrap = 0;
            if (topology == Topology::Ring) {
                wrap = tt::tt_fabric::saturn::kWrapEastWest;
            } else if (topology == Topology::Torus) {
                const std::string torus = config.fabric_setup.torus_config.value_or("XY");
                wrap = (torus.find('X') != std::string::npos ? tt::tt_fabric::saturn::kWrapEastWest : 0u) |
                       (torus.find('Y') != std::string::npos ? tt::tt_fabric::saturn::kWrapNorthSouth : 0u);
            }
            SaturnMockTopology topo(*mesh, axis, topology, rows, num_modules / rows, wrap);
            TestConfigBuilder builder(topo, topo, gen);
            log_info(
                tt::LogTest,
                "Running Test Group: {} [{} x{}, {} {}x{}]",
                config.name,
                axis_name,
                num_modules,
                topology,
                topo.rows(),
                topo.cols());
            for (uint32_t iter = 0; iter < config.num_top_level_iterations; iter++) {
                std::vector<TestConfig> built_tests;
                try {
                    built_tests = builder.build_tests({config}, cmdline_parser);
                } catch (const std::exception& e) {
                    log_error(
                        tt::LogTest, "saturn_mock: {}: the test builder rejected the group: {}", config.name, e.what());
                    results.push_back(
                        {.name = fmt::format("{}[{}x{}]", config.name, axis_name, num_modules),
                         .outcome = Outcome::Fail,
                         .detail = fmt::format("test builder: {}", e.what())});
                    continue;
                }
                for (const auto& built : built_tests) {
                    const std::string name = fmt::format(
                        "{}[{}x{}]{}{}",
                        built.parametrized_name,
                        axis_name,
                        num_modules,
                        built.iteration_number != 0 ? fmt::format("#{}", built.iteration_number) : "",
                        config.num_top_level_iterations > 1 ? fmt::format("@{}", iter) : "");
                    log_info(tt::LogTest, "Running Test: {}", name);
                    MockRun run(*mesh, topo, setup, fc_ring_bytes);
                    TestResult r = run.run(built, name);
                    log_info(
                        tt::LogTest,
                        "Test {}: {} ({:.1f} s){}",
                        name,
                        r.outcome == Outcome::Pass   ? "PASS"
                        : r.outcome == Outcome::Fail ? "FAIL"
                                                     : "SKIP",
                        r.seconds,
                        r.detail.empty() ? "" : " -- " + r.detail);
                    results.push_back(std::move(r));
                }
            }
        }
    }

    mesh->close();
    uint32_t passed = 0;
    uint32_t failed = 0;
    uint32_t skipped = 0;
    log_info(tt::LogTest, "=========== SATURN MOCK RUN SUMMARY ===========");
    for (const auto& r : results) {
        const char* tag = r.outcome == Outcome::Pass ? "PASS" : r.outcome == Outcome::Fail ? "FAIL" : "SKIP";
        log_info(
            tt::LogTest, "  [{}] {} ({:.1f} s){}", tag, r.name, r.seconds, r.detail.empty() ? "" : " -- " + r.detail);
        (r.outcome == Outcome::Pass ? passed : r.outcome == Outcome::Fail ? failed : skipped)++;
    }
    log_info(tt::LogTest, "Tests: {} passed, {} failed, {} skipped", passed, failed, skipped);
    log_info(tt::LogTest, "===============================================");
    if (failed != 0) {
        log_error(tt::LogTest, "Result: FAILED");
        return 1;
    }
    if (passed == 0) {
        log_warning(tt::LogTest, "Result: no saturn_mock test ran");
        return 1;
    }
    log_info(tt::LogTest, "All tests completed successfully");
    return 0;
}

}  // namespace tt::tt_fabric::fabric_tests
