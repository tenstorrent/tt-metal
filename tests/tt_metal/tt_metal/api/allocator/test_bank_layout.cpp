// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#include <tt-metalium/vocabulary/node_coord.hpp>

#include "tt_metal/impl/allocator/bank_layout.hpp"

using tt::tt_metal::BankLayout;
using tt::tt_metal::NodeCoord;

TEST(BankLayout, CPU_OneRowPutsBankIOnNodeI0) {
    constexpr uint32_t NUM_BANKS = 4;
    const BankLayout layout = BankLayout::one_row(NUM_BANKS);

    EXPECT_EQ(layout.num_nodes(), NUM_BANKS);
    for (uint32_t bank_id = 0; bank_id < NUM_BANKS; bank_id++) {
        const NodeCoord node{bank_id, 0};
        EXPECT_EQ(layout.node(bank_id), node);
        ASSERT_NE(layout.bank_ids(node), nullptr);
        EXPECT_EQ(*layout.bank_ids(node), std::vector<uint32_t>{bank_id});
    }
}

TEST(BankLayout, CPU_NodeHoldsSeveralBanksInInsertionOrder) {
    BankLayout layout;
    const NodeCoord node{1, 2};
    layout.add_bank(5, node);
    layout.add_bank(3, node);

    EXPECT_EQ(layout.num_nodes(), 1u);
    EXPECT_EQ(layout.node(5), node);
    EXPECT_EQ(layout.node(3), node);
    ASSERT_NE(layout.bank_ids(node), nullptr);
    EXPECT_EQ(*layout.bank_ids(node), (std::vector<uint32_t>{5, 3}));
}

TEST(BankLayout, CPU_LookupsMissForAbsentBankOrNode) {
    const BankLayout layout = BankLayout::one_row(2);

    EXPECT_EQ(layout.node(2), std::nullopt);
    EXPECT_EQ(layout.bank_ids(NodeCoord{0, 1}), nullptr);
}

TEST(BankLayout, CPU_AddingBankTwiceThrows) {
    BankLayout layout;
    layout.add_bank(0, NodeCoord{0, 0});

    EXPECT_THROW(layout.add_bank(0, NodeCoord{1, 0}), std::runtime_error);
    // The failed add leaves the layout unchanged.
    EXPECT_EQ(layout.node(0), (NodeCoord{0, 0}));
    EXPECT_EQ(layout.bank_ids(NodeCoord{1, 0}), nullptr);
}
