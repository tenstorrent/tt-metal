// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The model's own helpers.

#include <gtest/gtest.h>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

#include "../support/manifest_test_facts.hpp"

namespace tt::tt_fabric::manifest {
namespace {

// The to_sender arrays count credits for this router's own sender channels, and the receiver arrays for the peer's.
TEST(ManifestModel, CreditCounterArraysSayWhoseSenderChannelsIndexThem) {
    EXPECT_EQ(credit_counter_indexed_by(CreditCounterArray::TO_SENDER_ACK), CreditCounterIndexedBy::OWN_SENDER_CHANNEL);
    EXPECT_EQ(
        credit_counter_indexed_by(CreditCounterArray::TO_SENDER_COMPLETION),
        CreditCounterIndexedBy::OWN_SENDER_CHANNEL);
    EXPECT_EQ(credit_counter_indexed_by(CreditCounterArray::RECEIVER_ACK), CreditCounterIndexedBy::PEER_SENDER_CHANNEL);
    EXPECT_EQ(
        credit_counter_indexed_by(CreditCounterArray::RECEIVER_COMPLETION),
        CreditCounterIndexedBy::PEER_SENDER_CHANNEL);
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
