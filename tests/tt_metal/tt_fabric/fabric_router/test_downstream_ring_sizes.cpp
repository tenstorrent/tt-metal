// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The ring sizes a router's receiver forwards into, one per downstream entry (downstream_ring_sizes.hpp), and the word
// per VC the router reads them from. Tested without a device.

#include <gtest/gtest.h>

#include <cstdint>

#include "tt_metal/fabric/builder/downstream_ring_sizes.hpp"

namespace tt::tt_fabric {
namespace {

constexpr std::uint32_t field(std::size_t entry, std::uint32_t num_buffers) {
    return num_buffers << (entry * downstream_sender_num_buffers_bits);
}

TEST(DownstreamRingSizes, VcWithoutDownstreamEmitsZero) {
    const DownstreamRingSizes rings;
    for (std::uint32_t vc = 0; vc < DownstreamRingSizes::num_vcs; vc++) {
        EXPECT_EQ(rings.packed(vc), 0u);
    }
}

TEST(DownstreamRingSizes, OneRingSizeFillsEveryField) {
    DownstreamRingSizes rings;
    rings.record(0, 0, 16);
    rings.record(0, 1, 16);
    std::uint32_t expected = 0;
    for (std::size_t entry = 0; entry < DownstreamRingSizes::num_entries; entry++) {
        expected |= field(entry, 16);
    }
    EXPECT_EQ(rings.packed(0), expected);
}

// An unused entry beside a connected one takes the VC's largest ring: it is never forwarded to, and a VC whose
// connected rings have one size stays uniform.
TEST(DownstreamRingSizes, UnusedEntryBesideConnectedTakesLargest) {
    DownstreamRingSizes rings;
    rings.record(2, 1, 4);
    std::uint32_t expected = 0;
    for (std::size_t entry = 0; entry < DownstreamRingSizes::num_entries; entry++) {
        expected |= field(entry, 4);
    }
    EXPECT_EQ(rings.packed(2), expected);
}

TEST(DownstreamRingSizes, MixedRingsKeepTheirOwnSizes) {
    DownstreamRingSizes rings;
    rings.record(0, 0, 2);
    rings.record(0, 2, 16);
    const std::uint32_t packed = rings.packed(0);
    EXPECT_EQ(packed & field(0, 0xff), field(0, 2));
    EXPECT_EQ(packed & field(2, 0xff), field(2, 16));
    EXPECT_EQ(packed & field(1, 0xff), field(1, 16));  // unused: the largest
}

// A connected entry of 0 buffers is an error, not an unused entry: it must not be filled with another entry's ring.
TEST(DownstreamRingSizes, ConnectedZeroBesideValidEntryFails) {
    DownstreamRingSizes rings;
    rings.record(0, 0, 16);
    EXPECT_ANY_THROW(rings.record(0, 1, 0));
}

TEST(DownstreamRingSizes, ConnectedZeroAloneFails) {
    DownstreamRingSizes rings;
    EXPECT_ANY_THROW(rings.record(1, 0, 0));
}

TEST(DownstreamRingSizes, OneEntryTakesOneRingSize) {
    DownstreamRingSizes rings;
    rings.record(0, 1, 8);
    rings.record(0, 1, 8);  // the same ring again: fine
    EXPECT_ANY_THROW(rings.record(0, 1, 4));
}

TEST(DownstreamRingSizes, RingTooLargeForItsFieldFails) {
    DownstreamRingSizes rings;
    rings.record(0, 0, std::size_t{1} << downstream_sender_num_buffers_bits);
    EXPECT_ANY_THROW(rings.packed(0));
}

TEST(DownstreamRingSizes, VcsAreIndependent) {
    DownstreamRingSizes rings;
    rings.record(0, 0, 2);
    rings.record(2, 0, 4);
    EXPECT_EQ(rings.packed(0) & field(0, 0xff), field(0, 2));
    EXPECT_EQ(rings.packed(1), 0u);
    EXPECT_EQ(rings.packed(2) & field(0, 0xff), field(0, 4));
}

}  // namespace
}  // namespace tt::tt_fabric
