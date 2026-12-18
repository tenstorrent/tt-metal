// SPDX-License-Identifier: Apache-2.0
#pragma once

// Lanes 0..2 begin immediately after routing. The helper lane becomes
// available only once input staging completes. Same assignment in the
// two weight readers, both activation movers and the sum watermarks.
namespace fourth {
constexpr uint32_t cut = NEMO_FOURTH_START;
constexpr uint32_t per_lane = cut / 3;
static_assert(cut % 3 == 0 && cut <= 1152 && cut > 0);

constexpr uint32_t size(uint32_t lane, uint32_t groups) {
    if (groups <= cut) {
        return lane == 3 ? 0 : (groups + 2 - lane) / 3;
    }
    return (lane == 3 ? 0 : per_lane) + (groups - cut + 3 - lane) / 4;
}

constexpr uint32_t index(uint32_t lane, uint32_t g) {
    if (lane == 3) {
        return cut + 4 * g + 3;
    }
    return g < per_lane ? g * 3 + lane : cut + 4 * (g - per_lane) + lane;
}

#ifdef NEMO_FOURTH_128
// The short planner uses the 48-halfword record format. Its first
// record includes one readiness watermark for each of two half sums.
constexpr uint32_t batch = 128, stride = 48, panels = 2;
#else
constexpr uint32_t batch = 4096, stride = 34, panels = 32;
#endif
constexpr uint32_t max_groups = (10 * batch + 31 * 512) / 32;
constexpr uint32_t plan_bytes = ((max_groups + 1) * 2 * stride + 31) / 32 * 32;
static_assert(plan_bytes == (batch == 128 ? 51552 : 120864));
constexpr uint32_t lead = 4, slots = 8;
static_assert(lead < slots && slots * 4 * 2048 == 65536);
}  // namespace fourth
