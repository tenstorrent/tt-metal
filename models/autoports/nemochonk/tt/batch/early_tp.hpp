// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace early_tp {
// Group boundaries are even so a wave is always closed before either
// link reads the first row from the next group. Semaphores are local to
// the two sender cores, where the MoE reader uses only 1 and 7.
constexpr uint32_t splits = NEMO_EARLY_TP;
static_assert(splits > 0 && splits < 8);
constexpr uint32_t ready(uint32_t row) {
    if (row == 8 && (splits & 1)) {
        return 3;
    }
    if (row == 12 && (splits & 2)) {
        return 5;
    }
    if (row == 14 && (splits & 4)) {
        return 6;
    }
    return 0;
}

template <uint32_t begin = 0, uint32_t end = 16, class Deliver, class Notify>
inline void send_columns(Deliver deliver, Notify notify) {
    static_assert(begin < end && end <= 16 && begin % 2 == 0 && end % 2 == 0);
    static_assert((!begin || ready(begin)) && (end == 16 || ready(end)));
    uint32_t sem = ready(begin);
    for (uint32_t row = begin; row < end; row += 2) {
        deliver(row);
        const auto next = ready(row + 2);
        if (next || row == 14) {
            notify(sem);
            sem = next;
        }
    }
}
}  // namespace early_tp
