// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

namespace tt::tt_metal::distributed {

class PrefetcherSenderBackend;

// The Tensor prefetcher's senders on Blackhole: two DRISC senders per bank, each fed by its own H2D socket.
std::unique_ptr<PrefetcherSenderBackend> make_blackhole_sender_backend();

}  // namespace tt::tt_metal::distributed
