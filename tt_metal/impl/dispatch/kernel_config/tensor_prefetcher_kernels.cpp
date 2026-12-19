// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <span>

#include "tensor_prefetcher.hpp"

#include "impl/buffers/tensor_prefetcher_fifo.hpp"
#include "impl/buffers/tensor_prefetcher_request.hpp"
#include "hostdev/tensor_prefetcher_worker.h"
#include "llrt/tensor_prefetcher_worker_dm.hpp"

namespace tt::tt_metal {

std::span<const TensorPrefetcherKernelInfo> tensor_prefetcher_kernels() {
    // The reader stages weight blocks from DRAM into the dispatch engine's L1, keeping a group selector's mask
    // in its own state, with up to four passes of reads in flight; the pusher sends them on to the receivers with
    // up to six writes in flight, at most six divided by the tensor's receivers (rounded up) to any one of them.
    // Constant-initialized, so the topology's static node tables may read it.
    static constexpr std::array<TensorPrefetcherKernelInfo, 2> kKernels = {{
        {.file = "tt_metal/impl/buffers/kernels/tensor_prefetcher_reader.cpp",
         .state_bytes = kTensorPrefetcherSelectorScratchBytes,
         .trids = 4},
        {.file = "tt_metal/impl/buffers/kernels/tensor_prefetcher_pusher.cpp", .trids = 6},
    }};
    // Where the worker firmware keeps a DM on every tile to deliver (DramSenderPlacement::ReceiverTile), one
    // coordinator sends those DMs their commands instead. It keeps a group selector's mask and, for each receiver a
    // pipe can have, a command slot and a line to stage that tile's command count and read its counts back in, so one
    // batch of NoC transfers reaches every receiver of a lane.
    static constexpr std::array<TensorPrefetcherKernelInfo, 1> kCoordinator = {{
        {.file = "tt_metal/impl/buffers/kernels/tensor_prefetcher_coordinator.cpp",
         .state_bytes = kTensorPrefetcherSelectorScratchBytes +
                        tensor_prefetcher_fifo::kMaxReceivers *
                            (tensor_prefetcher_worker::kCmdSlotBytes + tensor_prefetcher_fifo::kLineBytes),
         .trids = 2},
    }};
    if (tt::llrt::tensor_prefetcher_worker_dm_enabled()) {
        return kCoordinator;
    }
    return kKernels;
}

}  // namespace tt::tt_metal
