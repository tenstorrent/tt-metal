// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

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

// The memoized canonical encoding (ttsl::hash::detail::append_canonical) of a copy-on-write impl's attribute values,
// for program-cache keys of operations hashed by reflection: encoded once per impl. Filled lazily (the first encoder
// publishes it; a racing one's copy is dropped). A copy starts empty; the owner's non-const impl() resets it (it has
// the impl to itself then). Takes no part in the impl's equality.
struct CanonicalMemo {
    CanonicalMemo() = default;
    CanonicalMemo(const CanonicalMemo&) noexcept {}
    CanonicalMemo& operator=(const CanonicalMemo&) noexcept {
        reset();
        return *this;
    }
    ~CanonicalMemo() { delete bytes_.load(std::memory_order_acquire); }
    bool operator==(const CanonicalMemo&) const noexcept { return true; }

    template <typename Fill>
    const std::string& get(Fill&& fill) const {
        const std::string* bytes = bytes_.load(std::memory_order_acquire);
        if (bytes == nullptr) {
            auto filled = std::make_unique<std::string>();
            fill(*filled);
            const std::string* expected = nullptr;
            if (bytes_.compare_exchange_strong(expected, filled.get(), std::memory_order_acq_rel)) {
                bytes = filled.release();
            } else {
                bytes = expected;
            }
        }
        return *bytes;
    }
    void reset() const noexcept { delete bytes_.exchange(nullptr, std::memory_order_acq_rel); }

private:
    mutable std::atomic<const std::string*> bytes_{nullptr};
};

}  // namespace tt::tt_metal
