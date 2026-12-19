// SPDX-License-Identifier: Apache-2.0
#pragma once

// One helper owns two rows per 64-row panel. In the steady state, run
// W2 for n, reduce row 0 of n-1, normalize n+7, then reduce row 1 of n-1.
// First-half TP receipt already requires W1 n-1, so the activation slot
// for n+7 is free. Keep CB3 residuals in the same order on both RISCs.
template <class Entry, class Project, class Reduce>
inline void mix_between_rows(Entry entry, Project project, Reduce reduce) {
    constexpr uint32_t waves = 4096 / 64, lead = 7;
    for (uint32_t step = 0; step < 2 * (waves + lead + 1); ++step) {
        const uint32_t panel = step / 2;
        if (step % 2 == 0 && panel >= lead && panel < waves + lead) {
            project(panel + 1 == waves + lead);
        }
        if (panel > lead) {
            reduce((step - 2 * (lead + 1)) * 32);
        }
        if (step % 2 == 0 && panel < waves) {
            entry(panel * 64);
        }
    }
}
