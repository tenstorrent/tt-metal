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

// Device resources a program may touch: DRAM, the L1 of some cores, and the fabric.
//
// DRAM is kept as byte ranges, since a buffer has the same addresses in every bank it spans. L1 is kept as cores only:
// every program writes the L1 of its own cores (circular buffers, semaphores, kernel configs), so addresses within L1
// wouldn't tell programs apart.
//
// The fabric is kept as one resource. Each fabric router takes one worker connection at a time, and two programs
// connected to the same router at once can hang. Collectives on one mesh axis use the same routers. Collectives on
// different axes don't, but this doesn't tell them apart.
//
// The split updates these on every launch, so L1 is a short list of core ranges that may overlap, not a merged
// CoreRangeSet.
class DeviceResources {
public:
    // Every resource of the device.
    [[nodiscard]] static DeviceResources everything();

    // Bytes [begin, end) in every DRAM bank.
    void add_dram(uint64_t begin, uint64_t end);
    void add_l1(const tt::tt_metal::CoreRangeSet& cores);
    // Interleaved L1 buffers, and sharded ones without a shard grid (e.g. ND-sharded), cover all of `grid`, the
    // device's Tensix grid.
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

// What a program may read and write. Two programs can run in either order, or at once, unless one writes what the other
// reads or writes.
struct DeviceFootprint {
    DeviceResources reads;
    DeviceResources writes;

    // The footprint of a program nothing is known about.
    [[nodiscard]] static DeviceFootprint everything();

    void add(const DeviceFootprint& other);
    [[nodiscard]] bool conflicts_with(const DeviceFootprint& other) const;
};

}  // namespace ttml::core
