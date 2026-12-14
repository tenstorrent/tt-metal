// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "impl/buffers/tensor_prefetcher_layout.hpp"
#include "impl/buffers/tensor_prefetcher_manager.hpp"
#include "impl/buffers/tensor_prefetcher_transport.hpp"

namespace tt::tt_metal {

class IDevice;
class MeshTensor;
class Program;

namespace distributed {

class MeshDevice;

// The checks every sender kind shares: the streaming profiler is off and the device can run DRAM-sender endpoints.
TensorPrefetcherPreconditions shared_tensor_prefetcher_preconditions(const MeshDevice& mesh_device);

// What differs between the Blackhole DRISC senders and the CCE senders, the two kinds of sender that run on
// their own DRAM cores: config resolution, the carve, the sender Programs and the transport that feeds them, and the
// checks on targets and requests. start(), worker_loop_request_ring() and stop() reach the sender kind only through
// this and that transport. Senders on the dispatch engine have none: fast dispatch runs their kernels, and the
// manager drives them itself (tensor_prefetcher_manager_dispatch_engine.cpp).
class PrefetcherSenderBackend {
public:
    // The Programs, one per device and not yet compiled or launched, and the transport that delivers their request
    // pages.
    struct PreparedSenders {
        std::vector<std::unique_ptr<Program>> programs;
        std::unique_ptr<RequestTransport> transport;
        // `transport` when the worker writes to its sockets directly, batching each socket's pages; null otherwise.
        H2DSocketTransport* sockets = nullptr;
        // `transport` when the worker sends one request at a time through it; null otherwise.
        RequestRingTransport* request_ring = nullptr;
    };

    virtual ~PrefetcherSenderBackend() = default;

    // This sender kind's preconditions, checked once the shared ones hold.
    virtual TensorPrefetcherPreconditions preconditions(const MeshDevice& /*mesh_device*/) const {
        return {.ok = true, .reason = ""};
    }

    // Validates `config` for this sender kind and keeps what the rest of start() reads from it.
    virtual void resolve_config(const experimental::TensorPrefetcherConfig& config) = 0;

    // DRAM banks to provision senders on; empty provisions every bank.
    virtual std::vector<uint32_t> sender_banks() const = 0;

    // Sender roles per DRAM bank, in dram_sender_logical_cores order.
    virtual uint32_t senders_per_bank() const = 0;

    virtual KernelRegionCarve carve(const MeshDevice& mesh_device) const = 0;

    // Also prepares the senders' L1 for their kernels, so it runs before the Programs launch.
    virtual PreparedSenders prepare_senders(
        MeshDevice& mesh_device,
        const std::vector<IDevice*>& devices,
        const std::vector<CoreCoord>& sender_logical_cores,
        const KernelRegionCarve& carve) const = 0;

    // Whether start() times the session for the benchmark tuner.
    virtual bool benchmark_enabled() const = 0;

    // Whether these senders deliver to DRAM-core receivers; otherwise they deliver to worker receivers.
    virtual bool delivers_to_dram_receivers() const = 0;

    // Whether these senders keep op signal slots besides the CQ fence slots.
    virtual bool serves_op_signals() const = 0;

    // Throws unless the receivers in `mapping` can run while the provisioned senders do.
    virtual void require_receivers_off_senders(
        const MeshDevice& /*mesh_device*/,
        const std::vector<IDevice*>& /*devices*/,
        const std::vector<CoreCoord>& /*sender_logical_cores*/,
        const std::vector<std::pair<CoreCoord, CoreRangeSet>>& /*mapping*/) const {}

    // Request checks serialize_request_pages runs at four points: over every tensor before the streaming topology
    // guard, on each tensor before its layout is computed, on each tensor after, and on each tensor's group count.
    virtual void validate_request_tensors(
        const MeshDevice& /*mesh_device*/, const std::vector<experimental::TensorPrefetcherInput>& /*tensors*/) const {}
    virtual void validate_tensor_before_layout(
        const MeshDevice& /*mesh_device*/,
        const experimental::TensorPrefetcherInput& /*input*/,
        uint32_t /*total_receivers*/,
        size_t /*tensor_idx*/) const {}
    virtual void validate_tensor_after_layout(
        const MeshDevice& /*mesh_device*/,
        IDevice* /*reference_device*/,
        const MeshTensor& /*tensor*/,
        const TensorPrefetcherTensorLayout& /*layout*/,
        const std::vector<std::pair<CoreCoord, CoreRangeSet>>& /*mapping*/,
        const std::vector<uint32_t>& /*recv_index_base_per_sender*/,
        size_t /*tensor_idx*/) const {}
    virtual void validate_tensor_groups(
        const MeshDevice& /*mesh_device*/,
        const experimental::TensorPrefetcherInput& /*input*/,
        uint16_t /*num_groups*/,
        size_t /*tensor_idx*/) const {}
};

}  // namespace distributed
}  // namespace tt::tt_metal
