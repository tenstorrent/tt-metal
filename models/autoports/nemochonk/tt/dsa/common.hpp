// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

namespace dsa {
constexpr uint32_t Q_RM = 20, KV_RM = 21, Q = 22, KV = 23, SCORES = 24;
constexpr uint32_t LOGITS = 25, ONES = 26, MAXIMUM = 27, EXP = 28, INV_SUM = 29;
constexpr uint32_t PROBS = 30, P = 31, PV = 32, PARTIALS = 33, COMBINE = 34, OUT = 35;
constexpr uint32_t INFO = 36, SCRATCH = 37;
constexpr uint32_t N = 64;
}  // namespace dsa
