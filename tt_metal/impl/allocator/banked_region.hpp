// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include "impl/allocator/bank_layout.hpp"
#include "impl/allocator/bank_manager.hpp"

namespace tt::tt_metal {

/// One allocatable region of a memory with banks: DRAM, its trace region, L1 or L1_SMALL.
struct BankedRegion {
    std::unique_ptr<BankManager> manager;
    BankLayout layout;
};

}  // namespace tt::tt_metal
