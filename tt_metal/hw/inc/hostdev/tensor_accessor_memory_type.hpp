// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <hostdevcommon/memory_type.hpp>
#include <hostdevcommon/tensor_accessor/arg_config.hpp>

// Encoding of the memory type in the args_config word, shared by the host encoders and the device decoder. Internal:
// ops get the word from TensorAccessorArgs instead of building it.
namespace tensor_accessor {

inline constexpr uint32_t MemoryTypeShift = 8;
static_assert(static_cast<uint32_t>(ArgConfig::MemoryTypeBits) == 0xFFu << MemoryTypeShift);

// Returns `config` with its memory type replaced by `memory_type`.
constexpr ArgsConfig set_memory_type(ArgsConfig config, tt::tt_metal::MemoryType memory_type) noexcept {
    const uint32_t other_bits = config.raw() & ~static_cast<uint32_t>(ArgConfig::MemoryTypeBits);
    const uint32_t memory_type_bits = static_cast<uint32_t>(memory_type) << MemoryTypeShift;
    return ArgsConfig(other_bits | memory_type_bits);
}

constexpr tt::tt_metal::MemoryType get_memory_type(ArgsConfig config) noexcept {
    const uint32_t memory_type_bits = (config & ArgConfig::MemoryTypeBits).raw();
    return static_cast<tt::tt_metal::MemoryType>(memory_type_bits >> MemoryTypeShift);
}

}  // namespace tensor_accessor
