// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "refine_math.hpp"

namespace pf::refine::team {
// Each row owns 8 KiB in Q_RM until the final IDS publication. At this
// point no scoring kernel still consumes an aliased tile. Each mover
// publishes its list and a private batch of keys in dead ranking scratch.
constexpr uint32_t ROW = 8192, NEAR = 3072, JOB = 3456, GATES = 3584, SPILL = 4096;
constexpr uint32_t LANES = 5, MAX_NEAR = 96;
static_assert(NEAR + MAX_NEAR * 4 <= JOB && JOB + 32 <= GATES && SPILL + LANES * 512 <= ROW);
static_assert(SHARDS == 6 && LOCAL_ROWS == 2 && ALL_HEADS && QUERIES == 8 && EPOCH == TOKENS);
static_assert(2 * SHARDS * TOP * 4 + MAX_NEAR * 256 <= 131072);
inline bool active(uint32_t id, uint32_t first, uint32_t count) {
    return first >= 262144 && count == QUERIES && id % SHARDS < QUERIES / LOCAL_ROWS;
}
inline auto ptr(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }

inline void describe(uint32_t scratch, uint32_t n, uint32_t keys, uint32_t q, uint32_t w, uint32_t batch) {
    auto job = ptr(scratch + JOB);
    job[0] = n;
    job[1] = keys;
    job[2] = q;
    job[3] = w;
    job[4] = batch;
}

// Concatenate the two variable-length lists before dealing keys to the
// five processors. Only the addressed score changes. Keep the candidate
// lists immutable for stable repair, and never share exception scratch.
inline void run(uint32_t base, uint32_t lane) {
    const auto spill = base + SPILL + 512 * lane;
    auto i = lane;
    for (uint32_t h = 0; h < 2; ++h) {
        const auto scratch = base + h * ROW;
        const auto job = ptr(scratch + JOB);
        const auto n = job[0];
        const auto keys = ptr(job[1]);
        const auto q = job[2], w = job[3], batch = job[4];
        const auto near = ptr(scratch + NEAR);
        for (; i < n; i += LANES) {
            const auto index = near[i];
            keys[index] = four_scores(q, batch + i * 256, w, keys[index], scratch, spill);
        }
        i -= n;
    }
}
}  // namespace pf::refine::team
