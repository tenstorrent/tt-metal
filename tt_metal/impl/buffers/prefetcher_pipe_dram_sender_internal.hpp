// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Impl-internal DRISC L1 accessor used by the tensor prefetcher manager.

#pragma once

#include <memory>

#include <tt-metalium/vocabulary/hal_types.hpp>

#include <tt-metalium/experimental/prefetcher_pipe.hpp>

namespace tt::tt_metal {
namespace experimental {
// DRISC L1 address of `pipe`'s sender config page. The Tensor prefetcher stamps it into the header
// of every request routed to that pipe's sender, so the DRISC kernel can find its endpoint state.
DeviceAddr sender_state_drisc_l1_base(const PrefetcherPipe& pipe);
// Under DramSenderPlacement::ReceiverTile, the address of the sender page each of `pipe`'s receiver tiles holds
// (sender_state_drisc_l1_base is then its directory on the dispatch engine); 0 otherwise.
DeviceAddr receiver_tile_sender_page(const PrefetcherPipe& pipe);
}  // namespace experimental

class DriscL1Allocation;

namespace experimental {
// The DRISC L1 range holding that config page. It stays allocated for as long as anything that could
// still ack into the page does, so the prefetcher keeps a weak reference to tell whether the page is
// still this pipe's.
std::shared_ptr<DriscL1Allocation> sender_state_drisc_l1_allocation(const PrefetcherPipe& pipe);

}  // namespace experimental
}  // namespace tt::tt_metal
