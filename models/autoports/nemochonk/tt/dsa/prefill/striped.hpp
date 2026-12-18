// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace pf::stripe {

// One 32-key page per source in rotation. Three groups fit in 384 KiB
// on each source. The final group can have a different size per source.
constexpr uint32_t PORTS = 7;
constexpr uint32_t DEPTH = 3;
constexpr uint32_t RUN = 16;
constexpr uint32_t PAGE = 8192;
constexpr uint32_t SLOT = RUN * PORTS;
constexpr uint32_t ADDRESS_BITS = 22;
constexpr uint32_t MASK = (1u << ADDRESS_BITS) - 1;
constexpr uint32_t status(uint32_t port) { return 768 + 32 * port; }
static_assert(status(0) >= 512 + 32 * 6 && status(PORTS) <= 1024);
constexpr uint32_t pages(uint32_t total, uint32_t port) { return (total + PORTS - 1 - port) / PORTS; }
constexpr uint32_t group_count(uint32_t n) { return (n + RUN - 1) / RUN; }
constexpr uint32_t value(uint32_t group) { return (group + 1) << ADDRESS_BITS; }
constexpr uint32_t address(uint32_t published, uint32_t page) {
    return (published & MASK) + page / PORTS % (RUN * DEPTH) * PAGE;
}
constexpr uint32_t credit(uint32_t group) { return 8 + group % DEPTH; }
constexpr uint32_t generation(uint32_t group) { return 1 + group / DEPTH; }
constexpr bool release(uint32_t page, uint32_t total) { return (page + 1) % SLOT == 0 || page + 1 == total; }
constexpr uint32_t active(uint32_t group, uint32_t total) {
    const auto remaining = total - group * SLOT;
    return remaining < PORTS ? remaining : PORTS;
}

}  // namespace pf::stripe
