// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensor prefetcher's sender on DRAM cores that are CCEs: its config, entry points and status. The public
// IsTensorPrefetcherSupported reports such a device unsupported and StartTensorPrefetcher rejects it; the internal
// entry points below start it and queue to it. WaitForCqOnTensorPrefetcher and StopTensorPrefetcher serve it as they
// serve the other senders. Its limits:
//   - Start provisions one sender per DRAM bank, fed through a TL1 request ring, and needs slow dispatch, a
//     programmable sender CCE of its own for every DRAM view, and initialized firmware on every sender CCE
//     (cce_tensor_prefetcher_preconditions).
//   - Requests go to a DramReceiverPipeSet through queue_cce_tensor_prefetcher_request. The senders deliver batched,
//     ungrouped tensors only: every tensor is receiver-contiguous, with no rotation and no group selector.
//   - The senders keep no op signal slots: GetTensorPrefetcherSignalAddress and QueueTensorPrefetcherWaitForSignal
//     TT_FATAL, and the senders wait on CQ fence slots only.
//   - StopTensorPrefetcher throws, after releasing the resources, if a sender ended Failed (a credit, drain or CQ wait
//     timed out, or a request it cannot deliver). The message names each such sender, its status, and how many request
//     pages the host dropped because that sender had already exited.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <tt-metalium/experimental/tensor_prefetcher.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt_stl/optional_reference.hpp>

#include "impl/buffers/tensor_prefetcher_cce_abi.hpp"
#include "impl/buffers/tensor_prefetcher_manager.hpp"

namespace tt::tt_metal {

class DramReceiverPipeSet;

namespace distributed {

class MeshDevice;

struct CceSenderConfig {
    // DRAM banks whose CCE runs a prefetch sender; empty provisions every bank. A CCE runs one
    // launch at a time, so receiver Programs need CCEs outside this set.
    std::vector<uint32_t> dram_sender_banks;

    // Cycles a sender waits on credits, a drain or a command-queue signal before it writes a
    // timeout status and exits. 0 waits forever.
    uint64_t wait_budget_cycles = 0;

    // Caps the sender's TL1 staging ring. A multiple of 384 B keeps each third of the ring on
    // whole 64 B lines. The default's third holds one K-row of a UINT32 tensor one tile wide per
    // receiver (4 KiB).
    uint32_t stage_ring_bytes = 12288;
};

// What start_cce_tensor_prefetcher requires of `mesh_device`. It accepts a sender CCE that is running a Program, so it
// holds while receiver Programs and prefetcher sessions run.
TensorPrefetcherPreconditions cce_tensor_prefetcher_preconditions(const MeshDevice& mesh_device);

// StartTensorPrefetcher for CCE senders. TT_FATALs unless cce_tensor_prefetcher_preconditions holds.
void start_cce_tensor_prefetcher(MeshDevice& mesh_device, const CceSenderConfig& cce_config);

// TL1 offset of every CCE sender's control block (tensor_prefetcher_cce_abi.hpp). It depends only on
// the mesh's DRISC L1 arena, so it holds before Start and after Stop.
uint32_t cce_sender_control_base(const MeshDevice& mesh_device);

std::string format_cce_sender_status(const CceSenderStatus& status);

// Queues a request to the CCE senders of `pipe_set`, as QueueTensorPrefetcherRequest does to PrefetcherPipes and with
// its preconditions on the tensors. The caller keeps the tensors and `pipe_set` alive until Stop returns.
void queue_cce_tensor_prefetcher_request(
    MeshDevice& mesh_device,
    const DramReceiverPipeSet& pipe_set,
    ttsl::optional_reference<const MeshCoordinateRangeSet> device_subset,
    const std::vector<experimental::TensorPrefetcherInput>& input_tensors);

}  // namespace distributed
}  // namespace tt::tt_metal
