// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// After a verify step and its draws, on the sampler's hub core: how many drafts of every group equal the draws, and where the next
// cycle goes on. Reads the step's positions, tokens and group leaders (POS of the decode program, on every core) and the draws; writes
// the record SPEC (tt/spec.py): draws | tokens committed (on the leader's row) | next positions | next tokens (the anchor on the
// leader's row, the mask token on the rows the drafter fills), the latter over the draws too; and the positions where the verify and the sampler read them.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    uint32_t a = 0;
    const uint32_t rows = get_arg_val<uint32_t>(a++), pos_addr = get_arg_val<uint32_t>(a++), draws_addr = get_arg_val<uint32_t>(a++);
    const uint32_t spec_addr = get_arg_val<uint32_t>(a++), state_x = get_arg_val<uint32_t>(a++), state_y = get_arg_val<uint32_t>(a++);
    const uint32_t state = get_arg_val<uint32_t>(a++), sampler_pos = get_arg_val<uint32_t>(a++), mask_token = get_arg_val<uint32_t>(a++);
    const uint32_t owners = a;
    invalidate_l1_cache();
    const auto pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_addr);
    const auto fed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_addr + 64), leader = fed + 16;
    const auto draw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(draws_addr), spec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(spec_addr);
    for (uint32_t i = 0; i < 16; ++i) {
        spec[i] = i < rows ? draw[i] : 0;
        spec[16 + i] = 0;
        spec[32 + i] = static_cast<uint32_t>(-1);
        spec[48 + i] = mask_token;
    }
    for (uint32_t r = 0; r < rows;) {
        uint32_t n = 1;
        while (r + n < rows && leader[r + n] == r) {
            ++n;
        }
        if (pos[r] >= 0) {
            uint32_t m = 0;  // drafts that equal the draw before them; an idle row ends the group
            while (m + 1 < n && pos[r + m + 1] >= 0 && fed[r + m + 1] == draw[r + m]) {
                ++m;
            }
            spec[16 + r] = m + 1;
            spec[48 + r] = draw[r + m];
            for (uint32_t i = 0; i < n; ++i) {
                spec[32 + r + i] = pos[r] + m + 1 + i;
            }
        }
        r += n;
    }
    for (uint32_t r = 0; r < 16; ++r) {  // where the next verify reads them; the drafter then puts its drafts over the mask tokens
        draw[r] = spec[48 + r];
    }
    noc_async_write(spec_addr + 128, get_noc_addr(state_x, state_y, state), 64);
    for (uint32_t r = 0; r < rows; ++r) {
        spec[64 + 4 * r] = spec[32 + r];  // source and target alike aligned to 16 B
        noc_async_write(spec_addr + 256 + 16 * r, get_noc_addr(get_arg_val<uint32_t>(owners + 2 * r), get_arg_val<uint32_t>(owners + 2 * r + 1), sampler_pos), 4);
    }
    noc_async_full_barrier();
}
