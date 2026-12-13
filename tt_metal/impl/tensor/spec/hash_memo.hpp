// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>

namespace tt::tt_metal {

// The memoized ttsl hash of a copy-on-write impl (MemoryConfigImpl, TensorLayoutImpl), which every TensorSpec copy of a
// tensor shares: hashed once, not on every program-cache lookup that keys on the spec. 0 = not computed (a real hash of
// 0 is recomputed each time). A copy starts empty; the owner's non-const impl() resets it before a write. Takes no
// part in the impl's equality.
struct HashMemo {
    HashMemo() = default;
    HashMemo(const HashMemo&) noexcept {}
    HashMemo& operator=(const HashMemo&) noexcept {
        reset();
        return *this;
    }
    bool operator==(const HashMemo&) const noexcept { return true; }

    uint64_t get() const noexcept { return value_.load(std::memory_order_relaxed); }
    void set(uint64_t v) const noexcept { value_.store(v, std::memory_order_relaxed); }
    void reset() const noexcept { value_.store(0, std::memory_order_relaxed); }

private:
    mutable std::atomic<uint64_t> value_{0};
};

}  // namespace tt::tt_metal
