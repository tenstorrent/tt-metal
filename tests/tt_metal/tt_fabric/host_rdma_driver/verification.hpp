// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>

#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"

namespace tt::tt_fabric::host_rdma::driver {

struct ExpectedWrites {
    uint32_t before = 0;
    uint32_t count = 0;

    // Counters wrap at 32 bits. Extra completions are failures, even if the payload matches.
    uint32_t landed(uint32_t current) const { return current - before; }
    bool matches(uint32_t current) const { return landed(current) == count; }
};

// A source uses its own completion region for the destination atomic, including on remote chips.
inline bool register_completion_region(
    std::map<DomainId, CompletionRegion>& regions, const ServiceInfo& service, const CompletionRegion& published) {
    if (published != service.completions()) {
        return false;
    }
    const auto it = regions.try_emplace(service.domain, published).first;
    return it->second == published;
}

}  // namespace tt::tt_fabric::host_rdma::driver
