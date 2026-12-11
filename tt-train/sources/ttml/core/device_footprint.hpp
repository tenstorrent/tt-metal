// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <vector>

namespace tt::tt_metal {
class Buffer;
}  // namespace tt::tt_metal

namespace ttml::core {

// A set of device resources: DRAM, the L1 of some cores, and the fabric links that collectives use.
//
// DRAM is described as byte ranges per bank: a buffer uses the same addresses in every bank it spans, so two buffers
// can only share memory if their ranges overlap. L1 is described only by cores: every program writes the L1 of its own
// cores (circular buffers, semaphores, kernel configs), so where in L1 a buffer lies can't tell two programs apart.
//
// The split adds to these sets and tests them on every launch, so they are kept cheap to update: L1 as a short list
// of core ranges that may overlap, rather than a merged CoreRangeSet.
class DeviceResources {
public:
    // Every resource of the device.
    [[nodiscard]] static DeviceResources everything();

    // Bytes [begin, end) in every DRAM bank.
    void add_dram(uint64_t begin, uint64_t end);
    void add_l1(const tt::tt_metal::CoreRangeSet& cores);
    // The memory of `buffer`. Interleaved L1 buffers span every core of `grid`, the device's Tensix grid, and so do
    // those sharded without a shard grid, such as ND-sharded ones.
    void add_buffer(const tt::tt_metal::Buffer& buffer, const tt::tt_metal::CoreRangeSet& grid);
    void add_fabric();
    void add(const DeviceResources& other);

    [[nodiscard]] bool empty() const;
    [[nodiscard]] bool intersects(const DeviceResources& other) const;

private:
    // Disjoint byte ranges, as begin -> end.
    class Ranges {
    public:
        void add(uint64_t begin, uint64_t end);
        void add(const Ranges& other);
        [[nodiscard]] bool empty() const;
        [[nodiscard]] bool intersects(const Ranges& other) const;

    private:
        std::map<uint64_t, uint64_t> m_ranges;
    };

    void add_l1_range(const tt::tt_metal::CoreRange& cores);

    bool m_everything = false;
    bool m_fabric = false;
    Ranges m_dram;
    // No range lies within another.
    std::vector<tt::tt_metal::CoreRange> m_l1;
};

// What a program may read and what it may write. Two programs can run at the same time, in either order, without
// changing either one's results unless one writes something the other reads or writes.
struct DeviceFootprint {
    DeviceResources reads;
    DeviceResources writes;

    // The footprint of a program nothing is known about.
    [[nodiscard]] static DeviceFootprint everything();

    void add(const DeviceFootprint& other);
    [[nodiscard]] bool conflicts_with(const DeviceFootprint& other) const;
};

}  // namespace ttml::core
