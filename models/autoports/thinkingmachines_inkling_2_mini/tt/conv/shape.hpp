// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace ink::conv {
struct Input {
    uint32_t pos[16];
    uint32_t pages[16][16];
    float taps[4][32];
    float base[16][32];
    float history[16][3][32];
};
struct Output {
    float raw[16][32];
    float sum[16][32];
};
static_assert(sizeof(Input) <= 3 * 4096 && sizeof(Output) == 4096);
}  // namespace ink::conv
