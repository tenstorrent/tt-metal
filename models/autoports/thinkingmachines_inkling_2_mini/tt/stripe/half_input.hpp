// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in the stripe PACK namespace.
static __attribute__((noinline)) void save_projection(uint16_t* dst, Vec x, bool tile) {
#ifdef INK_SIX_QKV
    rv::store_pair<6, 13, 4>(dst, x, tile ? 512 : width);
#else
    rv::store_pair<6, 16, 0>(dst, x, tile ? 512 : width);
#endif
}
