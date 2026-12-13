// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include <tt_stl/assert.hpp>

namespace tt::tt_metal {

// RuntimeArgsData provides an indirection to the runtime args
// Prior to generating the cq cmds for the device, this points into a vector within the kernel
// After generation, this points into the cq cmds so that runtime args API calls
// update the data directly in the command
struct RuntimeArgsData {
    RuntimeArgsData() = default;
    RuntimeArgsData(std::uint32_t* data, std::size_t count) : rt_args_data(data), rt_args_count(count) {}

    // The index checked inline, in_bounds (its report) called only when out of bounds: a Release TT_ASSERT still
    // evaluates its condition, and in_bounds (not inlined: it streams to std::cerr) cost a call per runtime arg written.
    // NOLINTNEXTLINE(readability-make-member-function-const)
    std::uint32_t& operator[](std::size_t index) noexcept {
        if (index >= rt_args_count) [[unlikely]] {
            TT_ASSERT(in_bounds(index));
        }
        return this->rt_args_data[index];
    }

    const std::uint32_t& operator[](std::size_t index) const noexcept {
        if (index >= rt_args_count) [[unlikely]] {
            TT_ASSERT(in_bounds(index));
        }
        return this->rt_args_data[index];
    }

    // NOLINTNEXTLINE(readability-make-member-function-const)
    std::uint32_t& at(std::size_t index) {
        if (!in_bounds(index)) {
            throw std::out_of_range(
                "Index " + std::to_string(index) + " is larger than runtime args size " +
                std::to_string(rt_args_count));
        }
        return this->rt_args_data[index];
    }

    const std::uint32_t& at(std::size_t index) const {
        if (!in_bounds(index)) {
            throw std::out_of_range(
                "Index " + std::to_string(index) + " is larger than runtime args size " +
                std::to_string(rt_args_count));
        }
        return this->rt_args_data[index];
    }

    // NOLINTNEXTLINE(readability-make-member-function-const)
    std::uint32_t* data() noexcept { return rt_args_data; }

    const std::uint32_t* data() const noexcept { return rt_args_data; }

    std::size_t size() const noexcept { return rt_args_count; }

private:
    std::uint32_t* rt_args_data = nullptr;
    std::size_t rt_args_count = 0;

    bool in_bounds(std::size_t index) const noexcept {
        if (index >= rt_args_count) {
            std::cerr << "TT_FATAL: Index " << index << " is larger than runtime args size " << rt_args_count << " at "
                      << __FILE__ << ":" << __LINE__ << std::endl;
            return false;
        }
        return true;
    }
};

}  // namespace tt::tt_metal
