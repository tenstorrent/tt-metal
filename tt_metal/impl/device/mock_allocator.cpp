// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/allocator/l1_banking_allocator.hpp"
#include "impl/device/mock_allocator.hpp"

namespace tt::tt_metal::experimental {

class MockAllocator : public L1BankingAllocator {
public:
    using L1BankingAllocator::L1BankingAllocator;
};

std::unique_ptr<AllocatorImpl> make_mock_allocator(const AllocatorConfig& config) {
    return std::make_unique<MockAllocator>(config);
}

}  // namespace tt::tt_metal::experimental
