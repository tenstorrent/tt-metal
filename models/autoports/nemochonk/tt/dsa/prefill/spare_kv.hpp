// SPDX-License-Identifier: Apache-2.0
// Included inside pf, after the ordinary local K/V stripe mapping.
namespace spare_kv {
constexpr uint32_t peers = 12, depth = 640, capacity = peers * depth;
constexpr uint32_t rows_cb = 56, ready = 7, stride = 32, packet = 1088;
static_assert(WORKERS == 96 && RESIDENT == 12288 && POS_BYTES <= 256);
static_assert(packet + peers * stride <= 1536);  // Keep the four-consumer mailbox free.

// The adjacent 5120 historical rows after the local prefix and 2560
// before the local suffix. For shorter gaps the two pieces join.
constexpr uint32_t first = 5120;
constexpr bool active(uint32_t skip) { return skip && skip <= 32768 - RESIDENT; }
constexpr uint32_t size(uint32_t skip) { return skip < capacity ? skip : capacity; }
constexpr uint32_t token(uint32_t flat, uint32_t skip) {
    return RESIDENT_PREFIX + flat + (flat < first ? 0 : skip - size(skip));
}
// Called only on a local stripe miss, i.e. row in [4096,4096 + skip).
constexpr uint32_t index(uint32_t row, uint32_t skip) {
    if (!active(skip)) {
        return capacity;
    }
    const auto relative = row - RESIDENT_PREFIX;
    const auto gap = skip - size(skip);
    return relative < first ? relative : relative < first + gap ? capacity : relative - gap;
}
inline uint64_t source(uint32_t info, uint32_t flat) {
    const auto descriptor = words(info + packet + (flat % peers) * stride);
    const auto xy = descriptor[0];
    return get_noc_addr(xy >> 16, xy & 65535, descriptor[1] + flat / peers * 1024);
}
}  // namespace spare_kv
