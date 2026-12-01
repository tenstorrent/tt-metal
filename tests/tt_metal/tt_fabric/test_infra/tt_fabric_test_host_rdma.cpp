// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "tt_fabric_test_host_rdma.hpp"

#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::fabric_tests {

void HostRdmaDriver::drive() {
    if (flows_.empty()) {
        return;
    }
    TT_THROW("Host RDMA traffic is not implemented in the fabric test infra");
}

}  // namespace tt::tt_fabric::fabric_tests
