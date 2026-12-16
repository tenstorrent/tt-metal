// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/allocator/bank_layout.hpp"

#include <tt_stl/assert.hpp>

namespace tt::tt_metal {

void BankLayout::add_bank(uint32_t bank_id, NodeCoord node) {
    const bool inserted = bank_to_node_.emplace(bank_id, node).second;
    TT_FATAL(inserted, "Bank {} is already on node {}", bank_id, bank_to_node_.at(bank_id).str());
    node_to_bank_ids_[node].push_back(bank_id);
}

std::optional<NodeCoord> BankLayout::node(uint32_t bank_id) const {
    auto it = bank_to_node_.find(bank_id);
    if (it == bank_to_node_.end()) {
        return std::nullopt;
    }
    return it->second;
}

const std::vector<uint32_t>* BankLayout::bank_ids(NodeCoord node) const {
    auto it = node_to_bank_ids_.find(node);
    return it == node_to_bank_ids_.end() ? nullptr : &it->second;
}

size_t BankLayout::num_nodes() const { return node_to_bank_ids_.size(); }

}  // namespace tt::tt_metal
