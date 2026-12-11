// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace llk::perf::noc
{

// 32-bit NoC interface event counters, one set per NoC, shared by the tile; never reset, so a capture is a delta
// modulo 2^32. MST counts what the tile issues, SLV what it serves. Append, never reorder.
enum class NocCounter : std::uint16_t
{
    UNDEF = 0,
    MST_RD_REQ_SENT,
    MST_RD_DATA_WORD_RECEIVED,
    MST_NONPOSTED_WR_REQ_SENT,
    MST_NONPOSTED_WR_DATA_WORD_SENT,
    MST_POSTED_WR_REQ_SENT,
    MST_POSTED_WR_DATA_WORD_SENT,
    MST_NONPOSTED_ATOMIC_SENT,
    MST_POSTED_ATOMIC_SENT,
    SLV_RD_REQ_RECEIVED,
    SLV_RD_DATA_WORD_SENT,
    SLV_NONPOSTED_WR_REQ_RECEIVED,
    SLV_NONPOSTED_WR_DATA_WORD_RECEIVED,
    SLV_POSTED_WR_REQ_RECEIVED,
    SLV_POSTED_WR_DATA_WORD_RECEIVED,
    SLV_NONPOSTED_ATOMIC_RECEIVED,
    SLV_POSTED_ATOMIC_RECEIVED,
};

// Profiler marker ids of one launch's capture: a header, then one marker per pair of counters.
inline constexpr std::uint16_t MARKER_HEADER_ID    = 9100;
inline constexpr std::uint16_t MARKER_PAIR_ID_BASE = 9101;
inline constexpr std::uint16_t MARKER_MAX_PAIRS    = 16;

// Capture groups; the bit of a group is 1 << group in the option mask.
enum class NocGroup : std::uint8_t
{
    MASTER = 0, // requests and data words the tile issues
    SLAVE  = 1, // requests and data words the tile serves
    ATOMIC = 2, // atomic requests, both sides
};

inline constexpr std::uint32_t GROUP_MASTER = 1u << static_cast<unsigned>(NocGroup::MASTER);
inline constexpr std::uint32_t GROUP_SLAVE  = 1u << static_cast<unsigned>(NocGroup::SLAVE);
inline constexpr std::uint32_t GROUP_ATOMIC = 1u << static_cast<unsigned>(NocGroup::ATOMIC);
inline constexpr std::uint32_t GROUP_ALL    = GROUP_MASTER | GROUP_SLAVE | GROUP_ATOMIC;

// reg is the index into the NoC status register file; the register address is
// NIU_STATUS_BASE + noc * NIU_NOC_STRIDE + reg * 4 (noc_counters_<arch>.h). Table order is the order of a capture.
struct Entry
{
    NocCounter counter;
    std::uint8_t reg;
    NocGroup group;
};

// The counters every architecture captures, in capture order; reg is the same index on all of them.
// clang-format off
inline constexpr std::array<Entry, 16> noc_counters = {
    {
    {NocCounter::MST_RD_REQ_SENT, 0x5, NocGroup::MASTER},
    {NocCounter::MST_RD_DATA_WORD_RECEIVED, 0x3, NocGroup::MASTER},
    {NocCounter::MST_NONPOSTED_WR_REQ_SENT, 0xA, NocGroup::MASTER},
    {NocCounter::MST_NONPOSTED_WR_DATA_WORD_SENT, 0x8, NocGroup::MASTER},
    {NocCounter::MST_POSTED_WR_REQ_SENT, 0xB, NocGroup::MASTER},
    {NocCounter::MST_POSTED_WR_DATA_WORD_SENT, 0x9, NocGroup::MASTER},
    {NocCounter::SLV_RD_REQ_RECEIVED, 0x35, NocGroup::SLAVE},
    {NocCounter::SLV_RD_DATA_WORD_SENT, 0x33, NocGroup::SLAVE},
    {NocCounter::SLV_NONPOSTED_WR_REQ_RECEIVED, 0x3A, NocGroup::SLAVE},
    {NocCounter::SLV_NONPOSTED_WR_DATA_WORD_RECEIVED, 0x38, NocGroup::SLAVE},
    {NocCounter::SLV_POSTED_WR_REQ_RECEIVED, 0x3B, NocGroup::SLAVE},
    {NocCounter::SLV_POSTED_WR_DATA_WORD_RECEIVED, 0x39, NocGroup::SLAVE},
    {NocCounter::MST_NONPOSTED_ATOMIC_SENT, 0x6, NocGroup::ATOMIC},
    {NocCounter::MST_POSTED_ATOMIC_SENT, 0x7, NocGroup::ATOMIC},
    {NocCounter::SLV_NONPOSTED_ATOMIC_RECEIVED, 0x36, NocGroup::ATOMIC},
    {NocCounter::SLV_POSTED_ATOMIC_RECEIVED, 0x37, NocGroup::ATOMIC}}};
// clang-format on

} // namespace llk::perf::noc
