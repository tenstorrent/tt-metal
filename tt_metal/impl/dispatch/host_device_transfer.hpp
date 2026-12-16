// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt_stl/assert.hpp>
// UMD: CoreType
#include <tt-umd/types/core_coordinates.hpp>
#include <tt_stl/span.hpp>

namespace tt::umd {
class SysmemBuffer;
}  // namespace tt::umd

namespace tt::tt_metal {
class CoreRangeSet;
class Device;
}  // namespace tt::tt_metal

// Host <-> device transfers for a single device that bypass the command queue.
namespace tt::tt_metal::slow_dispatch {

// Copies `host_buffer` into `buffer`. For L1 buffers the data has landed in L1 when this returns, so it is ordered
// before any later write or launch.
void WriteToBuffer(Buffer& buffer, ttsl::Span<const uint8_t> host_buffer);
template <typename DType>
void WriteToBuffer(Buffer& buffer, const std::vector<DType>& host_buffer) {
    WriteToBuffer(
        buffer,
        ttsl::Span<const uint8_t>(
            reinterpret_cast<const uint8_t*>(host_buffer.data()), host_buffer.size() * sizeof(DType)));
}
// Same as above, for a `host_buffer` that lies inside `pinned_src`, a pinned mapping of the buffer's device. Writes
// large enough for DMA read straight from the pinned pages instead of going through the driver's bounce buffer.
void WriteToBuffer(Buffer& buffer, ttsl::Span<const uint8_t> host_buffer, tt::umd::SysmemBuffer& pinned_src);
// Copies `host_buffer` into the shards of a sharded `buffer` that live on `logical_core_filter` cores only.
void WriteToBuffer(Buffer& buffer, ttsl::Span<const uint8_t> host_buffer, const CoreRangeSet& logical_core_filter);

// Copies the whole `buffer` into `host_buffer`, which must hold `buffer.size()` bytes.
void ReadFromBuffer(Buffer& buffer, uint8_t* host_buffer);
template <typename DType>
void ReadFromBuffer(Buffer& buffer, std::vector<DType>& host_buffer) {
    auto buffer_size = buffer.size();
    TT_FATAL(buffer_size % sizeof(DType) == 0, "Buffer size is not divisible by dtype size");
    host_buffer.resize(buffer_size / sizeof(DType));
    ReadFromBuffer(buffer, reinterpret_cast<uint8_t*>(host_buffer.data()));
}

// Copies the shard stored on the `core_id`-th core of a sharded `buffer` into `host_buffer`.
void ReadShard(Buffer& buffer, uint8_t* host_buffer, const uint32_t& core_id);

// Copies `host_buffer` to `address` within DRAM channel `dram_channel`. The address must be outside the reserved DRAM
// region.
bool WriteToDeviceDRAMChannel(
    Device& device,
    int dram_channel,
    uint32_t address,
    std::span<const uint8_t> host_buffer,
    tt::umd::SysmemBuffer* pinned_src = nullptr);
bool WriteToDeviceDRAMChannel(Device& device, int dram_channel, uint32_t address, std::vector<uint32_t>& host_buffer);

// Copies `host_buffer.size()` bytes from `address` within DRAM channel `dram_channel` into `host_buffer`.
bool ReadFromDeviceDRAMChannel(Device& device, int dram_channel, uint32_t address, std::span<uint8_t> host_buffer);
// Resizes `host_buffer` to hold `size` bytes and reads them.
bool ReadFromDeviceDRAMChannel(
    Device& device, int dram_channel, uint32_t address, uint32_t size, std::vector<uint32_t>& host_buffer);

}  // namespace tt::tt_metal::slow_dispatch

namespace tt::tt_metal::detail {

// Copies `host_buffer` into L1 of `logical_core` (of `core_type`) on the single chip `device`, at `address`.
bool WriteToDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    std::span<const uint8_t> host_buffer,
    CoreType core_type = CoreType::WORKER);
bool WriteToDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    std::vector<uint32_t>& host_buffer,
    CoreType core_type = CoreType::WORKER);

// Copies `host_buffer.size()` bytes from L1 of `logical_core` on the single chip `device`, at `address`.
bool ReadFromDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    std::span<uint8_t> host_buffer,
    CoreType core_type = CoreType::WORKER);
// Resizes `host_buffer` to hold `size` bytes and reads them.
bool ReadFromDeviceL1(
    Device* device,
    const CoreCoord& logical_core,
    uint32_t address,
    uint32_t size,
    std::vector<uint32_t>& host_buffer,
    CoreType core_type = CoreType::WORKER);

}  // namespace tt::tt_metal::detail
