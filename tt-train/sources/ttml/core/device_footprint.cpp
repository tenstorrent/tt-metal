// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "device_footprint.hpp"

#include <algorithm>
#include <iterator>
#include <tt-metalium/memory/buffer/buffer.hpp>

namespace ttml::core {

void DeviceResources::Ranges::add(uint64_t begin, uint64_t end) {
    if (begin >= end) {
        return;
    }
    // Absorb every range that overlaps or touches [begin, end).
    auto it = m_ranges.upper_bound(begin);
    if (it != m_ranges.begin() && std::prev(it)->second >= begin) {
        --it;
    }
    while (it != m_ranges.end() && it->first <= end) {
        begin = std::min(begin, it->first);
        end = std::max(end, it->second);
        it = m_ranges.erase(it);
    }
    m_ranges.emplace(begin, end);
}

void DeviceResources::Ranges::add(const Ranges& other) {
    for (const auto& [begin, end] : other.m_ranges) {
        add(begin, end);
    }
}

bool DeviceResources::Ranges::empty() const {
    return m_ranges.empty();
}

bool DeviceResources::Ranges::intersects(const Ranges& other) const {
    const Ranges& fewer = m_ranges.size() <= other.m_ranges.size() ? *this : other;
    const Ranges& more = &fewer == this ? other : *this;
    for (const auto& [begin, end] : fewer.m_ranges) {
        // Only the last range of `more` starting at or before `begin`, and the first starting after it, can overlap.
        const auto after = more.m_ranges.upper_bound(begin);
        if (after != more.m_ranges.begin() && std::prev(after)->second > begin) {
            return true;
        }
        if (after != more.m_ranges.end() && after->first < end) {
            return true;
        }
    }
    return false;
}

DeviceResources DeviceResources::everything() {
    DeviceResources resources;
    resources.m_everything = true;
    return resources;
}

void DeviceResources::add_dram(uint64_t begin, uint64_t end) {
    m_dram.add(begin, end);
}

void DeviceResources::add_l1(const tt::tt_metal::CoreRangeSet& cores) {
    for (const auto& range : cores.ranges()) {
        add_l1_range(range);
    }
}

void DeviceResources::add_l1_range(const tt::tt_metal::CoreRange& cores) {
    if (std::any_of(m_l1.begin(), m_l1.end(), [&](const auto& range) { return range.contains(cores); })) {
        return;
    }
    std::erase_if(m_l1, [&](const auto& range) { return cores.contains(range); });
    m_l1.push_back(cores);
}

void DeviceResources::add_buffer(const tt::tt_metal::Buffer& buffer, const tt::tt_metal::CoreRangeSet& grid) {
    if (!buffer.is_allocated() || buffer.size() == 0) {
        return;
    }
    // Address 0 is never a device allocation's: per-core allocations, for one, keep their addresses elsewhere.
    if (buffer.address() == 0 || !(buffer.is_dram() || buffer.is_l1())) {
        m_everything = true;
        return;
    }
    if (buffer.is_dram()) {
        add_dram(buffer.address(), buffer.address() + buffer.aligned_size_per_bank());
    } else {
        add_l1(buffer.has_shard_spec() ? buffer.shard_spec().tensor_shard_spec.grid : grid);
    }
}

void DeviceResources::add_fabric() {
    m_fabric = true;
}

void DeviceResources::add(const DeviceResources& other) {
    m_everything = m_everything || other.m_everything;
    m_fabric = m_fabric || other.m_fabric;
    m_dram.add(other.m_dram);
    for (const auto& range : other.m_l1) {
        add_l1_range(range);
    }
}

bool DeviceResources::empty() const {
    return !m_everything && !m_fabric && m_dram.empty() && m_l1.empty();
}

bool DeviceResources::intersects(const DeviceResources& other) const {
    if (empty() || other.empty()) {
        return false;
    }
    const auto l1_intersects = [&] {
        return std::any_of(m_l1.begin(), m_l1.end(), [&](const auto& mine) {
            return std::any_of(
                other.m_l1.begin(), other.m_l1.end(), [&](const auto& theirs) { return mine.intersects(theirs); });
        });
    };
    return m_everything || other.m_everything || (m_fabric && other.m_fabric) || m_dram.intersects(other.m_dram) ||
           l1_intersects();
}

DeviceFootprint DeviceFootprint::everything() {
    return {DeviceResources::everything(), DeviceResources::everything()};
}

void DeviceFootprint::add(const DeviceFootprint& other) {
    reads.add(other.reads);
    writes.add(other.writes);
}

bool DeviceFootprint::conflicts_with(const DeviceFootprint& other) const {
    return writes.intersects(other.reads) || writes.intersects(other.writes) || reads.intersects(other.writes);
}

}  // namespace ttml::core
