// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hardware ordering tests for fabric write + atomic_inc delivery.
//
// Covers two orthogonal router guarantees:
//   1. Flush barrier (`SplitL1`, flush=true): proves that when a fabric packet requests
//      `flush=true`, the receiving ERISC waits for all preceding payload writes to commit
//      to destination memory before issuing the atomic increment.
//   2. Same-NoC / same-VC pairing (`SameCoreL1`, flush=false): proves that for fused and
//      scatter write+atomic_inc packets targeting the same worker core, the receiving ERISC
//      emits payload write(s) and the atomic increment on the same NoC and same VC (which
//      preserves write->atomic ordering at the target L1 without a flush barrier; splitting
//      them across VCs or NoCs can cause the atomic to overtake the write depending on l1
//      contention).
//
// On Wormhole and Blackhole, receiving ERISCs deliver local traffic on NOC_1 (-X, -Y).
// To expose missing or broken flushes deterministically in `SplitL1`, each test places the
// semaphore observer (S) and payload target(s) (P0, plus P1 for scatter) on distinct worker
// cores on Chip 1, choosing (S, P0, P1) to maximize:
//     hops_noc1(E -> P) - (hops_noc1(E -> S) + hops_noc0(S -> P))
// where E is the receiving ERISC:
//
// +-------------------+       +-----------------------------------------------------------------------+
// | Chip 0            |       | Chip 1 (NoC torus: NoC 1 = -X/-Y, NoC 0 = +X/+Y)                      |
// |                   |       |                                                                       |
// |  +-------------+  |  Eth  |                                                                       |
// |  |  TX ERISC   |--+-------+--------------------------------------+                                |
// |  |   Router    |  | 1 hop |                                      |                                |
// |  +-------------+  |       |   (1) payload write (~12-20 hops)    |             (1) wrap-in (-X)   |
// |         ^         |       |<-- (NoC 1, -X) -----------------+    |                   +------------|
// |  packet |         |       | wrap                            |    v                   v            |
// |         |         |       |  +-----------+  (2) 4 B inc  +---------------+   +---------------+    |
// |  +-------------+  |       |  |  Core S   |<--------------|   RX ERISC    |   | Core P0 (/P1) |    |
// |  | Sender core |  |       |  | Observer  |   1-2 hops    | Flush barrier |   |   Payload(s)  |    |
// |  | Write + inc |  |       |  +-----------+    (NoC 1)    +---------------+   +---------------+    |
// |  +-------------+  |       |        |                                                 ^            |
// |                   |       |        +---- (3) Read last 64 B (NoC 0, 2-4 hops) -------+            |
// +-------------------+       +-----------------------------------------------------------------------+
//
//   (1) RX ERISC issues the payload write(s) to Core P0 (and P1 for scatter) over NOC_1,
//       wrapping the long way around the torus.
//   (2) With flush=true, RX ERISC waits for all preceding write ACKs before sending the
//       4 B atomic increment to Core S (1-2 hops away on NOC_1). With flush=false, it fires
//       immediately while the payload write(s) are still in flight.
//   (3) Core S polls its local semaphore and immediately reads the last 64 B of each
//       payload target over NOC_0 (+X, +Y, opposite direction) to probe the tail of every
//       16 B NIU write lane (2 on WH, 4 on BH), then verifies the rest of the payload.
//
// Send modes covered (1D and 2D fixtures):
//   - FusedWriteAtomicInc:     1 fused write+inc packet -> P0 + S.
//   - ScatterWriteAtomicInc:   1 scatter+inc packet splitting payload evenly -> P0, P1 + S.
//   - WriteBurstThenAtomicInc: M=4 back-to-back write packets -> P0 slots 0..3 (distinct RX
//                              completion TRIDs), then 1 standalone atomic_inc packet -> S.
//
// Placements:
//   - SplitL1 (flush=true, all 3 modes): S and P0 (/P1) on distinct cores using the
//     worst-case NOC_1 vs NOC_0 geometry above. If the flush barrier is missing or broken,
//     step (3) overtakes step (1) and reads stale tail words; with flush=true working,
//     every packet's tail and body must already be visible to Core S.
//   - SameCoreL1 (flush=false, FusedWriteAtomicInc & ScatterWriteAtomicInc): payload(s) and
//     semaphore on the same core R (farthest worker from E on NOC_1), verified directly from
//     local L1 with 0 NoC hops. Because flush=false does not wait for write ACKs, ordering
//     depends on the router keeping write(s) and atomic_inc on the same NoC and same VC.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "kernels/test_atomic_flush_ordering_common.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "utils.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using namespace tt::tt_fabric::atomic_flush_ordering;
using tt::tt_metal::CoreCoord;

constexpr const char* kSenderKernelPath =
    "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_atomic_flush_ordering_sender.cpp";
constexpr const char* kObserverKernelPath =
    "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_atomic_flush_ordering_observer.cpp";

struct ConnectedChipPair {
    FabricNodeId src_node{MeshId{0}, 0};
    FabricNodeId dst_node{MeshId{0}, 0};
    ChipId src_chip = 0;
    ChipId dst_chip = 0;
    RoutingDirection forward_dir = RoutingDirection::E;
    uint32_t forward_link_idx = 0;
    uint32_t reverse_link_idx = 0;
    chan_id_t rx_eth_chan = 0;
};

struct PayloadTarget {
    CoreCoord logical;
    CoreCoord noc0;
    int hops_noc1_e_to_p = 0;
    int hops_noc0_s_to_p = 0;
    int advantage = std::numeric_limits<int>::min();
};

struct SplitCoreGeometry {
    CoreCoord sem_logical;
    CoreCoord rx_eth_noc0;
    CoreCoord sem_noc0;
    int hops_noc1_e_to_s = 0;
    PayloadTarget payload0;
    PayloadTarget payload1;
};

struct TestCaseConfig {
    bool is_2d = false;
    bool flush_enabled = true;
    SendMode send_mode = SendMode::FusedWriteAtomicInc;
    TargetPlacement placement = TargetPlacement::SplitL1;
    uint32_t num_packets = kDefaultNumPackets;
};

const char* send_mode_name(SendMode mode) {
    switch (mode) {
        case SendMode::FusedWriteAtomicInc: return "FusedWriteAtomicInc";
        case SendMode::ScatterWriteAtomicInc: return "ScatterWriteAtomicInc";
        case SendMode::WriteBurstThenAtomicInc: return "WriteBurstThenAtomicInc";
    }
    TT_THROW("Unhandled SendMode: {}", static_cast<uint32_t>(mode));
}

const char* placement_name(TargetPlacement placement) {
    switch (placement) {
        case TargetPlacement::SplitL1: return "SplitL1";
        case TargetPlacement::SameCoreL1: return "SameCoreL1";
    }
    TT_THROW("Unhandled TargetPlacement: {}", static_cast<uint32_t>(placement));
}

int hops_noc0(const CoreCoord& from, const CoreCoord& to, uint32_t grid_x, uint32_t grid_y) {
    const int dx = static_cast<int>((to.x + grid_x - from.x) % grid_x);
    const int dy = static_cast<int>((to.y + grid_y - from.y) % grid_y);
    return dx + dy;
}

int hops_noc1(const CoreCoord& from, const CoreCoord& to, uint32_t grid_x, uint32_t grid_y) {
    const int dx = static_cast<int>((from.x + grid_x - to.x) % grid_x);
    const int dy = static_cast<int>((from.y + grid_y - to.y) % grid_y);
    return dx + dy;
}

std::optional<ConnectedChipPair> find_connected_chip_pair(BaseFabricFixture* fixture) {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    for (const auto direction : {RoutingDirection::E, RoutingDirection::W, RoutingDirection::N, RoutingDirection::S}) {
        FabricNodeId src_node(MeshId{0}, 0);
        FabricNodeId dst_node(MeshId{0}, 0);
        ChipId src_chip = 0;
        ChipId dst_chip = 0;
        if (!find_device_with_neighbor_in_direction(fixture, src_node, dst_node, src_chip, dst_chip, direction)) {
            continue;
        }

        const auto& src_device = fixture->get_device(src_chip);
        const auto& dst_device = fixture->get_device(dst_chip);
        const auto forward_links = tt::tt_fabric::get_forwarding_link_indices(*src_device, src_node, dst_node);
        const auto reverse_links = tt::tt_fabric::get_forwarding_link_indices(*dst_device, dst_node, src_node);
        if (forward_links.empty() || reverse_links.empty()) {
            continue;
        }

        const uint32_t forward_link_idx = forward_links.front();
        const auto active_eth_chans = control_plane.get_active_fabric_eth_channels_in_direction(src_node, direction);
        if (forward_link_idx >= active_eth_chans.size()) {
            continue;
        }
        const chan_id_t tx_eth_chan = active_eth_chans.at(forward_link_idx);
        const auto [peer_node, rx_eth_chan] = control_plane.get_connected_mesh_chip_chan_ids(src_node, tx_eth_chan);
        TT_FATAL(
            peer_node == dst_node,
            "Forwarding link {} on node {} connected to unexpected peer {} (expected {})",
            forward_link_idx,
            src_node,
            peer_node,
            dst_node);

        return ConnectedChipPair{
            .src_node = src_node,
            .dst_node = dst_node,
            .src_chip = src_chip,
            .dst_chip = dst_chip,
            .forward_dir = direction,
            .forward_link_idx = forward_link_idx,
            .reverse_link_idx = reverse_links.front(),
            .rx_eth_chan = rx_eth_chan,
        };
    }
    return std::nullopt;
}

struct WorkerEntry {
    CoreCoord logical;
    CoreCoord noc0;
};

struct ChipWorkerGrid {
    uint32_t grid_x = 0;
    uint32_t grid_y = 0;
    CoreCoord rx_eth_noc0;
    std::vector<WorkerEntry> workers;
};

ChipWorkerGrid collect_chip_worker_grid(
    tt::tt_metal::distributed::MeshDevice& dst_device, ChipId dst_chip, chan_id_t rx_eth_chan) {
    const auto& soc_desc = tt::tt_metal::MetalContext::instance().get_cluster().get_soc_desc(dst_chip);
    const auto eth_umd = soc_desc.get_eth_core_for_channel(rx_eth_chan, tt::CoordSystem::NOC0);
    ChipWorkerGrid grid{
        .grid_x = static_cast<uint32_t>(soc_desc.get_grid_size().x),
        .grid_y = static_cast<uint32_t>(soc_desc.get_grid_size().y),
        .rx_eth_noc0 = CoreCoord{eth_umd.x, eth_umd.y},
    };
    const CoreCoord worker_grid = dst_device.compute_with_storage_grid_size();
    grid.workers.reserve(worker_grid.x * worker_grid.y);
    for (uint32_t y = 0; y < worker_grid.y; ++y) {
        for (uint32_t x = 0; x < worker_grid.x; ++x) {
            const CoreCoord logical{x, y};
            const CoreCoord virtual_coord = dst_device.worker_core_from_logical_core(logical);
            const auto noc0_umd =
                soc_desc.translate_coord_to(virtual_coord, tt::CoordSystem::TRANSLATED, tt::CoordSystem::NOC0);
            grid.workers.push_back(WorkerEntry{.logical = logical, .noc0 = CoreCoord{noc0_umd.x, noc0_umd.y}});
        }
    }
    return grid;
}

CoreCoord select_farthest_core_noc1(
    tt::tt_metal::distributed::MeshDevice& dst_device, ChipId dst_chip, chan_id_t rx_eth_chan) {
    const ChipWorkerGrid grid = collect_chip_worker_grid(dst_device, dst_chip, rx_eth_chan);
    TT_FATAL(!grid.workers.empty(), "Need at least 1 worker core on destination chip {}", dst_chip);

    WorkerEntry best = grid.workers.front();
    int best_hops = -1;
    for (const auto& w : grid.workers) {
        const int h = hops_noc1(grid.rx_eth_noc0, w.noc0, grid.grid_x, grid.grid_y);
        if (h > best_hops) {
            best_hops = h;
            best = w;
        }
    }

    log_info(
        tt::LogTest,
        "Same-core geometry on chip {} (grid {}x{}): RX ERISC ch={} noc0=({},{}), "
        "R logical=({},{}) noc0=({},{}) [E->R={} hops on NOC_1]",
        dst_chip,
        grid.grid_x,
        grid.grid_y,
        rx_eth_chan,
        grid.rx_eth_noc0.x,
        grid.rx_eth_noc0.y,
        best.logical.x,
        best.logical.y,
        best.noc0.x,
        best.noc0.y,
        best_hops);
    return best.logical;
}

SplitCoreGeometry select_worst_case_split_cores(
    tt::tt_metal::distributed::MeshDevice& dst_device, ChipId dst_chip, chan_id_t rx_eth_chan) {
    const ChipWorkerGrid grid = collect_chip_worker_grid(dst_device, dst_chip, rx_eth_chan);
    const uint32_t grid_x = grid.grid_x;
    const uint32_t grid_y = grid.grid_y;
    const CoreCoord rx_eth_noc0 = grid.rx_eth_noc0;
    const auto& workers = grid.workers;
    TT_FATAL(workers.size() >= 3, "Need at least 3 worker cores on destination chip {} for split-core tests", dst_chip);

    auto target_better = [](const PayloadTarget& a, const PayloadTarget& b) {
        return (a.advantage > b.advantage) || (a.advantage == b.advantage && a.hops_noc1_e_to_p > b.hops_noc1_e_to_p);
    };

    SplitCoreGeometry best{};
    for (const auto& s : workers) {
        const int h_e_s = hops_noc1(rx_eth_noc0, s.noc0, grid_x, grid_y);
        PayloadTarget top0{};
        PayloadTarget top1{};
        for (const auto& p : workers) {
            if (s.logical == p.logical) {
                continue;
            }
            const int h_e_p = hops_noc1(rx_eth_noc0, p.noc0, grid_x, grid_y);
            const int h_s_p = hops_noc0(s.noc0, p.noc0, grid_x, grid_y);
            const PayloadTarget cand{
                .logical = p.logical,
                .noc0 = p.noc0,
                .hops_noc1_e_to_p = h_e_p,
                .hops_noc0_s_to_p = h_s_p,
                .advantage = h_e_p - (h_e_s + h_s_p),
            };
            if (target_better(cand, top0)) {
                top1 = top0;
                top0 = cand;
            } else if (target_better(cand, top1)) {
                top1 = cand;
            }
        }

        const bool better = (top0.advantage > best.payload0.advantage) ||
                            (top0.advantage == best.payload0.advantage && top1.advantage > best.payload1.advantage) ||
                            (top0.advantage == best.payload0.advantage && top1.advantage == best.payload1.advantage &&
                             top0.hops_noc1_e_to_p > best.payload0.hops_noc1_e_to_p) ||
                            (top0.advantage == best.payload0.advantage && top1.advantage == best.payload1.advantage &&
                             top0.hops_noc1_e_to_p == best.payload0.hops_noc1_e_to_p && h_e_s < best.hops_noc1_e_to_s);
        if (better) {
            best = SplitCoreGeometry{
                .sem_logical = s.logical,
                .rx_eth_noc0 = rx_eth_noc0,
                .sem_noc0 = s.noc0,
                .hops_noc1_e_to_s = h_e_s,
                .payload0 = top0,
                .payload1 = top1,
            };
        }
    }

    log_info(
        tt::LogTest,
        "Split-core geometry on chip {} (grid {}x{}): RX ERISC ch={} noc0=({},{}), "
        "S logical=({},{}) noc0=({},{}) [E->S={}]; "
        "P0 logical=({},{}) noc0=({},{}) [E->P0={}, S->P0={}, adv={}]; "
        "P1 logical=({},{}) noc0=({},{}) [E->P1={}, S->P1={}, adv={}]",
        dst_chip,
        grid_x,
        grid_y,
        rx_eth_chan,
        best.rx_eth_noc0.x,
        best.rx_eth_noc0.y,
        best.sem_logical.x,
        best.sem_logical.y,
        best.sem_noc0.x,
        best.sem_noc0.y,
        best.hops_noc1_e_to_s,
        best.payload0.logical.x,
        best.payload0.logical.y,
        best.payload0.noc0.x,
        best.payload0.noc0.y,
        best.payload0.hops_noc1_e_to_p,
        best.payload0.hops_noc0_s_to_p,
        best.payload0.advantage,
        best.payload1.logical.x,
        best.payload1.logical.y,
        best.payload1.noc0.x,
        best.payload1.noc0.y,
        best.payload1.hops_noc1_e_to_p,
        best.payload1.hops_noc0_s_to_p,
        best.payload1.advantage);

    return best;
}

void write_l1_words(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const CoreCoord& logical_core,
    uint32_t addr,
    const std::vector<uint32_t>& words) {
    tt::tt_metal::IDevice* device = mesh_device.get_devices().at(0);
    const CoreCoord virtual_core = device->worker_core_from_logical_core(logical_core);
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    cluster.write_core(device->id(), virtual_core, words, addr);
    cluster.l1_barrier(device->id(), {virtual_core});
}

ObserverResult read_observer_result(
    tt::tt_metal::distributed::MeshDevice& mesh_device, const CoreCoord& logical_core, uint32_t addr) {
    tt::tt_metal::IDevice* device = mesh_device.get_devices().at(0);
    const CoreCoord virtual_core = device->worker_core_from_logical_core(logical_core);
    const auto words = tt::tt_metal::MetalContext::instance().get_cluster().read_core(
        device->id(), virtual_core, addr, sizeof(ObserverResult));
    TT_FATAL(
        words.size() * sizeof(uint32_t) >= sizeof(ObserverResult),
        "Short read for ObserverResult: got {} bytes, expected {}",
        words.size() * sizeof(uint32_t),
        sizeof(ObserverResult));
    ObserverResult result{};
    std::memcpy(&result, words.data(), sizeof(ObserverResult));
    return result;
}

uint32_t choose_payload_size_bytes() {
    const uint32_t max_payload = static_cast<uint32_t>(tt::tt_fabric::get_tt_fabric_max_payload_size_bytes());
    constexpr uint32_t kMaxPatternPayloadBytes =
        (1u << FUSED_ATOMIC_INC_PATTERN_WORD_IDX_BITS) * static_cast<uint32_t>(sizeof(uint32_t));
    const uint32_t capped = std::min<uint32_t>(max_payload, kMaxPatternPayloadBytes);
    // Align to 2 * kTailCheckBytes (128 B) so half-payload scatter chunks are 64 B-aligned.
    constexpr uint32_t kAlignment = 2u * kTailCheckBytes;
    const uint32_t aligned = capped & ~(kAlignment - 1u);
    TT_FATAL(
        aligned >= kAlignment,
        "Fabric max payload size ({} bytes) is smaller than minimum aligned size ({} bytes)",
        max_payload,
        kAlignment);
    return aligned;
}

struct DestinationLayout {
    CoreCoord observer_logical;
    CoreCoord payload0_logical;
    CoreCoord payload1_logical;
    uint32_t dst_sem_addr = 0;
    uint32_t result_addr = 0;
    uint32_t observer_scratch_addr = 0;
    uint32_t dst_payload0_base_addr = 0;
    uint32_t dst_payload1_base_addr = 0;
};

DestinationLayout build_destination_layout(
    tt::tt_metal::distributed::MeshDevice& dst_device,
    ChipId dst_chip,
    chan_id_t rx_eth_chan,
    const TestCaseConfig& cfg,
    uint32_t payload_size_bytes) {
    const uint32_t dst_l1_base = static_cast<uint32_t>(
        tt::align(dst_device.allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1) + 32 * 1024, 64u));
    const uint32_t dst_sem_addr = dst_l1_base;
    const uint32_t result_addr = tt::align(dst_sem_addr + 64u, 64u);
    const uint32_t after_result_addr = static_cast<uint32_t>(tt::align(result_addr + sizeof(ObserverResult), 64u));

    switch (cfg.placement) {
        case TargetPlacement::SplitL1: {
            const SplitCoreGeometry geom = select_worst_case_split_cores(dst_device, dst_chip, rx_eth_chan);
            return DestinationLayout{
                .observer_logical = geom.sem_logical,
                .payload0_logical = geom.payload0.logical,
                .payload1_logical = geom.payload1.logical,
                .dst_sem_addr = dst_sem_addr,
                .result_addr = result_addr,
                .observer_scratch_addr = after_result_addr,
                .dst_payload0_base_addr = dst_l1_base,
                .dst_payload1_base_addr = dst_l1_base,
            };
        }
        case TargetPlacement::SameCoreL1: {
            const CoreCoord core = select_farthest_core_noc1(dst_device, dst_chip, rx_eth_chan);
            const uint32_t payload0_addr = after_result_addr;
            // For same-core scatter, place chunk 1 in a distinct non-contiguous L1 region separated by a 4 KB gap.
            const uint32_t payload1_addr = cfg.send_mode == SendMode::ScatterWriteAtomicInc
                                               ? tt::align(payload0_addr + (payload_size_bytes / 2u) + 4096u, 64u)
                                               : payload0_addr;
            return DestinationLayout{
                .observer_logical = core,
                .payload0_logical = core,
                .payload1_logical = core,
                .dst_sem_addr = dst_sem_addr,
                .result_addr = result_addr,
                .observer_scratch_addr = 0u,
                .dst_payload0_base_addr = payload0_addr,
                .dst_payload1_base_addr = payload1_addr,
            };
        }
    }
    TT_THROW("Unhandled TargetPlacement: {}", static_cast<uint32_t>(cfg.placement));
}

ObserverResult run_atomic_flush_ordering_test(BaseFabricFixture* fixture, const TestCaseConfig& cfg) {
    // Select neighboring chips and worst-case destination core placement.
    const auto pair_opt = find_connected_chip_pair(fixture);
    if (!pair_opt.has_value()) {
        return ObserverResult{.status = static_cast<uint32_t>(ObserverStatus::NotStarted)};
    }
    const ConnectedChipPair& pair = *pair_opt;
    const auto& src_device = fixture->get_device(pair.src_chip);
    const auto& dst_device = fixture->get_device(pair.dst_chip);

    // Sender set-up and validation
    const CoreCoord sender_logical{0, 0};
    const uint32_t payload_size_bytes = choose_payload_size_bytes();
    const uint32_t payload_slots = payload_slots_for_mode(cfg.send_mode);
    const uint32_t max_pattern_id =
        cfg.send_mode == SendMode::WriteBurstThenAtomicInc ? cfg.num_packets * kBurstWrites : cfg.num_packets;
    TT_FATAL(
        payload_size_bytes / sizeof(uint32_t) <= (1u << FUSED_ATOMIC_INC_PATTERN_WORD_IDX_BITS),
        "Payload word count ({}) exceeds fused_atomic_inc_pattern_word word_idx capacity ({})",
        payload_size_bytes / sizeof(uint32_t),
        1u << FUSED_ATOMIC_INC_PATTERN_WORD_IDX_BITS);
    TT_FATAL(
        max_pattern_id < (kSentinelWord >> FUSED_ATOMIC_INC_PATTERN_WORD_IDX_BITS),
        "max_pattern_id ({}) could collide with sentinel word 0x{:08x}",
        max_pattern_id,
        kSentinelWord);
    const uint32_t payload_buf_bytes = payload_slots * payload_size_bytes;

    // Carve non-overlapping, 64B-aligned L1 regions above the allocator base on each core.
    const uint32_t src_l1_base = static_cast<uint32_t>(
        tt::align(src_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1) + 32 * 1024, 64u));
    const uint32_t credit_sem_addr = src_l1_base;
    const uint32_t src_base_addr = tt::align(credit_sem_addr + 64u, 64u);

    const DestinationLayout dst =
        build_destination_layout(*dst_device, pair.dst_chip, pair.rx_eth_chan, cfg, payload_size_bytes);

    // Initialize semaphores, result buffer, and sentinel-fill the payload target(s).
    write_l1_words(*src_device, sender_logical, credit_sem_addr, std::vector<uint32_t>(4, 0u));
    write_l1_words(*dst_device, dst.observer_logical, dst.dst_sem_addr, std::vector<uint32_t>(4, 0u));
    write_l1_words(
        *dst_device,
        dst.observer_logical,
        dst.result_addr,
        std::vector<uint32_t>(sizeof(ObserverResult) / sizeof(uint32_t), 0u));
    if (cfg.send_mode == SendMode::ScatterWriteAtomicInc) {
        const uint32_t chunk_words = (payload_size_bytes / 2u) / sizeof(uint32_t);
        const std::vector<uint32_t> chunk_sentinel(chunk_words, kSentinelWord);
        write_l1_words(*dst_device, dst.payload0_logical, dst.dst_payload0_base_addr, chunk_sentinel);
        write_l1_words(*dst_device, dst.payload1_logical, dst.dst_payload1_base_addr, chunk_sentinel);
    } else {
        write_l1_words(
            *dst_device,
            dst.payload0_logical,
            dst.dst_payload0_base_addr,
            std::vector<uint32_t>(payload_buf_bytes / sizeof(uint32_t), kSentinelWord));
    }

    std::map<std::string, std::string> defines;
    if (cfg.is_2d) {
        defines.emplace("FABRIC_2D", "1");
    }

    const CoreCoord sender_virtual = src_device->worker_core_from_logical_core(sender_logical);
    const CoreCoord sem_virtual = dst_device->worker_core_from_logical_core(dst.observer_logical);
    const CoreCoord payload0_virtual = dst_device->worker_core_from_logical_core(dst.payload0_logical);
    const CoreCoord payload1_virtual = dst_device->worker_core_from_logical_core(dst.payload1_logical);

    // Build observer program (that receives the semaphore inc) on Chip 1 (explicitly NOC_0)
    auto observer_program = tt::tt_metal::CreateProgram();
    const auto observer_kernel = tt::tt_metal::CreateKernel(
        observer_program,
        kObserverKernelPath,
        dst.observer_logical,
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::NOC_0,
            .compile_args =
                {
                    static_cast<uint32_t>(cfg.is_2d ? 1u : 0u),
                    static_cast<uint32_t>(cfg.send_mode),
                    static_cast<uint32_t>(cfg.placement),
                },
            .defines = defines,
        });
    std::vector<uint32_t> observer_args = {
        dst.dst_sem_addr,
        dst.observer_scratch_addr,
        dst.result_addr,
        static_cast<uint32_t>(payload0_virtual.x),
        static_cast<uint32_t>(payload0_virtual.y),
        dst.dst_payload0_base_addr,
        static_cast<uint32_t>(payload1_virtual.x),
        static_cast<uint32_t>(payload1_virtual.y),
        dst.dst_payload1_base_addr,
        static_cast<uint32_t>(sender_virtual.x),
        static_cast<uint32_t>(sender_virtual.y),
        credit_sem_addr,
        payload_size_bytes,
        cfg.num_packets,
        cfg.is_2d ? pair.src_node.chip_id : 1u,
        cfg.is_2d ? *pair.src_node.mesh_id : 0u,
    };
    append_fabric_connection_rt_args(
        *dst_device,
        pair.dst_node,
        pair.src_node,
        pair.reverse_link_idx,
        observer_program,
        dst.observer_logical,
        observer_args);
    tt::tt_metal::SetRuntimeArgs(observer_program, observer_kernel, dst.observer_logical, observer_args);

    // Build sender program on Chip 0 core (0, 0).
    auto sender_program = tt::tt_metal::CreateProgram();
    const auto sender_kernel = tt::tt_metal::CreateKernel(
        sender_program,
        kSenderKernelPath,
        sender_logical,
        tt::tt_metal::DataMovementConfig{
            .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt::tt_metal::NOC::RISCV_0_default,
            .compile_args =
                {
                    static_cast<uint32_t>(cfg.is_2d ? 1u : 0u),
                    static_cast<uint32_t>(cfg.flush_enabled ? 1u : 0u),
                    static_cast<uint32_t>(cfg.send_mode),
                },
            .defines = defines,
        });
    std::vector<uint32_t> sender_args = {
        src_base_addr,
        credit_sem_addr,
        static_cast<uint32_t>(payload0_virtual.x),
        static_cast<uint32_t>(payload0_virtual.y),
        dst.dst_payload0_base_addr,
        static_cast<uint32_t>(payload1_virtual.x),
        static_cast<uint32_t>(payload1_virtual.y),
        dst.dst_payload1_base_addr,
        static_cast<uint32_t>(sem_virtual.x),
        static_cast<uint32_t>(sem_virtual.y),
        dst.dst_sem_addr,
        payload_size_bytes,
        cfg.num_packets,
        cfg.is_2d ? pair.dst_node.chip_id : 1u,
        cfg.is_2d ? *pair.dst_node.mesh_id : 0u,
    };
    append_fabric_connection_rt_args(
        *src_device, pair.src_node, pair.dst_node, pair.forward_link_idx, sender_program, sender_logical, sender_args);
    tt::tt_metal::SetRuntimeArgs(sender_program, sender_kernel, sender_logical, sender_args);

    // Run programs
    fixture->RunProgramNonblocking(dst_device, std::move(observer_program));
    fixture->RunProgramNonblocking(src_device, std::move(sender_program));
    fixture->WaitForSingleProgramDone(src_device);
    fixture->WaitForSingleProgramDone(dst_device);

    const ObserverResult result = read_observer_result(*dst_device, dst.observer_logical, dst.result_addr);
    log_info(
        tt::LogTest,
        "AtomicFlushOrdering (placement={}, mode={}, is_2d={}, flush={}, payload={}B, iters={}): completed={}, "
        "tail_mismatches={}, body_mismatches={}, first_fail=(iter={}, target={}, word={}, expected=0x{:08x}, "
        "actual=0x{:08x})",
        placement_name(cfg.placement),
        send_mode_name(cfg.send_mode),
        cfg.is_2d,
        cfg.flush_enabled,
        payload_size_bytes,
        cfg.num_packets,
        result.packets_completed,
        result.tail_mismatch_count,
        result.body_mismatch_count,
        result.first_fail_packet,
        result.first_fail_target,
        result.first_fail_word_idx,
        result.first_fail_expected,
        result.first_fail_actual);
    return result;
}

void assert_ordering_passes(BaseFabricFixture* fixture, const TestCaseConfig& cfg) {
    const ObserverResult result = run_atomic_flush_ordering_test(fixture, cfg);
    if (result.status == static_cast<uint32_t>(ObserverStatus::NotStarted)) {
        GTEST_SKIP() << "No pair of neighbouring chips with active bidirectional fabric links found";
    }

    // Verify results
    EXPECT_EQ(result.packets_completed, cfg.num_packets);
    EXPECT_EQ(result.tail_mismatch_count, 0u)
        << "Observed stale tail words (placement=" << placement_name(cfg.placement)
        << ", flush=" << (cfg.flush_enabled ? "true" : "false") << "): first_fail_packet=" << result.first_fail_packet
        << " target=" << result.first_fail_target << " word_idx=" << result.first_fail_word_idx << " expected=0x"
        << std::hex << result.first_fail_expected << " actual=0x" << result.first_fail_actual << std::dec;
    EXPECT_EQ(result.body_mismatch_count, 0u)
        << "Observed stale body words (placement=" << placement_name(cfg.placement)
        << ", flush=" << (cfg.flush_enabled ? "true" : "false") << "): first_fail_packet=" << result.first_fail_packet
        << " target=" << result.first_fail_target << " word_idx=" << result.first_fail_word_idx << " expected=0x"
        << std::hex << result.first_fail_expected << " actual=0x" << result.first_fail_actual << std::dec;
    EXPECT_EQ(result.status, static_cast<uint32_t>(ObserverStatus::Pass));
}

}  // namespace

// 1D / 2D fused write + atomic inc flush
TEST_F(Fabric1DFixture, SplitL1_FusedWriteAtomicInc) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = false,
            .flush_enabled = true,
            .send_mode = SendMode::FusedWriteAtomicInc,
        });
}

TEST_F(Fabric2DFixture, SplitL1_FusedWriteAtomicInc) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = true,
            .flush_enabled = true,
            .send_mode = SendMode::FusedWriteAtomicInc,
        });
}

// 1D / 2D scatter write (2 chunks -> P0, P1) + atomic inc flush
TEST_F(Fabric1DFixture, SplitL1_ScatterWriteAtomicInc) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = false,
            .flush_enabled = true,
            .send_mode = SendMode::ScatterWriteAtomicInc,
        });
}

TEST_F(Fabric2DFixture, SplitL1_ScatterWriteAtomicInc) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = true,
            .flush_enabled = true,
            .send_mode = SendMode::ScatterWriteAtomicInc,
        });
}

// 1D / 2D multi-packet write burst (M = kBurstWrites) + trailing standalone atomic inc flush
TEST_F(Fabric1DFixture, SplitL1_WriteBurstThenAtomicInc) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = false,
            .flush_enabled = true,
            .send_mode = SendMode::WriteBurstThenAtomicInc,
            .num_packets = kDefaultBurstIterations,
        });
}

TEST_F(Fabric2DFixture, SplitL1_WriteBurstThenAtomicInc) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = true,
            .flush_enabled = true,
            .send_mode = SendMode::WriteBurstThenAtomicInc,
            .num_packets = kDefaultBurstIterations,
        });
}

// 1D / 2D same-core L1 NoC/VC pairing tests (flush=false; payload and semaphore on the same worker core R).
// Without a flush barrier, ordering holds iff the router issues payload write(s) and atomic_inc on the
// same NoC and same VC; splitting them across VCs or NoCs can let the atomic overtake the write.
TEST_F(Fabric1DFixture, SameCoreL1_FusedWriteAtomicInc_NoFlush) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = false,
            .flush_enabled = false,
            .send_mode = SendMode::FusedWriteAtomicInc,
            .placement = TargetPlacement::SameCoreL1,
        });
}

TEST_F(Fabric2DFixture, SameCoreL1_FusedWriteAtomicInc_NoFlush) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = true,
            .flush_enabled = false,
            .send_mode = SendMode::FusedWriteAtomicInc,
            .placement = TargetPlacement::SameCoreL1,
        });
}

TEST_F(Fabric1DFixture, SameCoreL1_ScatterWriteAtomicInc_NoFlush) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = false,
            .flush_enabled = false,
            .send_mode = SendMode::ScatterWriteAtomicInc,
            .placement = TargetPlacement::SameCoreL1,
        });
}

TEST_F(Fabric2DFixture, SameCoreL1_ScatterWriteAtomicInc_NoFlush) {
    assert_ordering_passes(
        this,
        TestCaseConfig{
            .is_2d = true,
            .flush_enabled = false,
            .send_mode = SendMode::ScatterWriteAtomicInc,
            .placement = TargetPlacement::SameCoreL1,
        });
}

}  // namespace tt::tt_fabric::fabric_router_tests
