// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::internal {

// EXPERIMENTAL / INTERNAL API. Not part of the stable public surface; signature may change.
//
// The host RDMA service (tt_metal/fabric/host_rdma) on every chip a process holds of a mesh, for another process
// (a KV manager) to post device-to-device writes into over the fabric. Needs TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 set
// before the fabric is configured, and DRAM programmable cores (Blackhole).

// One chip's service and its completion counters: what a client needs to attach to the service with a
// HostRdmaClient, and where the writes it posts are counted. Addresses are plain L1 addresses on the named core (both
// the service's own DRAM core); add service_l1_noc_offset to reach them over the NoC.
struct HostRdmaChipService {
    // Counters per completion slot, one per flow (host_rdma::FLOWS_PER_DOMAIN).
    static constexpr uint32_t FLOWS = 32;

    uint64_t asic_id = 0;
    uint32_t domain = 0;  // the fabric domain the chip is in
    uint32_t mesh_id = 0;
    uint32_t chip_id = 0;

    uint32_t service_x = 0;  // virtual coordinates of the service's core
    uint32_t service_y = 0;
    bool service_on_dram = false;
    uint64_t service_l1_noc_offset = 0;
    uint32_t layout_addr = 0;
    // A source on a DRAM core must be aligned to this (the chip's NoC read alignment for DRAM); dram_cores lists the
    // chip's DRAM cores in virtual coordinates, as (x, y).
    uint32_t dram_read_alignment = 0;
    std::vector<std::pair<uint32_t, uint32_t>> dram_cores;
    // The service channels whose routers forward toward each destination fabric node, keyed "<mesh>:<chip>".
    std::map<std::string, std::vector<uint32_t>> entries;
    // The source domains this chip counts completions for, and the slot of each: only its own, in own_domain_slot.
    std::map<uint32_t, uint32_t> sources;
    // The row that counts the chip's transfers on every chip of its domain, for HostRdmaClient::write_transfer.
    std::optional<uint32_t> link_row;

    // The service's completion counters (service_abi::Layout::completions): row `slot`, one per source domain (see
    // `sources`), holds a 32-bit counter per flow, at completions_addr + (slot * flows_per_slot + flow) * 4 on core
    // (completions_x, completions_y). The last packet of every write adds one to its flow's counter in the writing
    // domain's row. The same core and address on every chip.
    uint32_t completions_x = 0;
    uint32_t completions_y = 0;
    uint32_t completions_addr = 0;
    uint32_t completion_slots = 0;
    uint32_t flows_per_slot = 0;
    uint32_t own_domain_slot = 0;
};

// Launches one service per local chip of `mesh_device`, each on the first DRAM core metal takes whose NIU serves the
// NoC the fabric routers credit the service on, with a channel open toward every fabric node of its domain. Each
// service keeps its completion counters in its own core's L1 and zeroes them as it starts, so the services take no
// Tensix core and no Tensix L1 from the model.
//
// Start it after the mesh opens and before the model allocates; stop it (or destroy it) before the mesh closes, and
// after every client has stopped posting. Each process starts the services on its own chips, with no collective call
// on the mesh. A client combining maps from multiple ranks must verify that completion coordinates and
// addresses agree across the domain before posting. Not thread safe.
class HostRdmaServices {
public:
    // `domain`: the fabric domain the mesh's chips are in.
    static std::unique_ptr<HostRdmaServices> start(
        const std::shared_ptr<distributed::MeshDevice>& mesh_device, uint32_t domain = 0);
    ~HostRdmaServices();

    HostRdmaServices(const HostRdmaServices&) = delete;
    HostRdmaServices& operator=(const HostRdmaServices&) = delete;

    // One per local chip, in the mesh's local device order. Empty once stopped.
    const std::vector<HostRdmaChipService>& chips() const;
    // Every chip's counters for the writes from `source` (a domain it counts, see HostRdmaChipService::sources), one
    // per flow, in chips() order.
    std::vector<std::array<uint32_t, HostRdmaChipService::FLOWS>> read_completions(uint32_t source) const;
    // Zeroes every local chip's counters for transfers (HostRdmaClient::write_transfer). Clients count their transfers
    // from 0, and old counts would report new ones landed too early. So call this in every process of the domain, with
    // no transfer on its way, before a client takes over from another and after any process has restarted its services
    // or a client's write_transfer has timed out. Clients that go on must restart theirs. See
    // host_rdma::HostRdmaService::clear_transfers.
    void clear_transfers();
    // Stops every service; idempotent. Does not wait for posted requests.
    void stop();
    std::string describe() const;

private:
    struct Impl;
    explicit HostRdmaServices(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace tt::tt_metal::internal
