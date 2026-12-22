// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include <tt-metalium/vocabulary/node_coord.hpp>

namespace tt::tt_metal {

/// Maps each bank of one region to the node that holds it, and each node to its banks. A node can hold several banks.
/// Not thread-safe: add_bank() must not run concurrently with any other method.
class BankLayout {
public:
    /// Bank i on node {i, 0} for i in [0, num_banks), for a memory whose logical grid is one row, such as DRAM.
    static BankLayout one_row(uint32_t num_banks);

    /// Records that node holds bank_id. Throws std::runtime_error if bank_id is already in the layout.
    void add_bank(uint32_t bank_id, NodeCoord node);

    /// The node that holds bank_id; nullopt if the layout has no such bank.
    std::optional<NodeCoord> node(uint32_t bank_id) const;

    /// The banks on node; nullptr if no bank of the layout is on node.
    const std::vector<uint32_t>* bank_ids(NodeCoord node) const;

    size_t num_nodes() const;

private:
    std::unordered_map<uint32_t, NodeCoord> bank_to_node_;
    std::unordered_map<NodeCoord, std::vector<uint32_t>> node_to_bank_ids_;
};

}  // namespace tt::tt_metal
