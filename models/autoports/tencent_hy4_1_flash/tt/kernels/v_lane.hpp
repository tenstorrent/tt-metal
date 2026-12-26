// lane: passes the user cores' packets on to the same user core and address of the other three chips (v_map.h)
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/fab_ring.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
void item(const Job& J, uint32_t me, fr::Dir& r, fr::Dir& l) {
    const uint32_t L = arg(A_VL);
    uint32_t todo = 0, sent[U / 2];
    for (uint32_t i = 0; i < U / 2; ++i) {
        sent[i] = 0;
        if (batches_of(J.pos[2 * i + me], 0)) todo |= 1u << i;
    }
    [[maybe_unused]] const uint32_t t0 = clock();
    for (uint32_t i = 0; todo; i = (i + 1) % (U / 2)) {
        if (!(todo >> i & 1)) continue;
        const uint32_t k = sent[i] & 1, t = tag(J.seq, sent[i]);
        volatile tt_l1_ptr uint32_t* d = W(L + LDESC + i * 64 + k * 16);
        uint32_t src = L + LSLOT + (i * 2 + k) * 1024;
        invalidate_l1_cache();
        if (d[3] != t) {
            d = W(L + LDESC + i * 64 + 32);
            src = L + LCAND + i * AXS;
            if (d[3] != t) {
                if (V_GIVE_UP(t0, L + LDESC + i * 64 + 44, t)) return;
                continue;
            }
        }
        const uint32_t dst = d[0], len = d[1], xy = arg(A_UXY + 2 * i + me), x = xy & 0xFF, y = xy >> 8;
        if (d[2]) todo &= ~(1u << i);
        ++sent[i];
        (me ? l : r).send(src, len, x, y, dst, 0, 2, 1, false);  // two hops one way, one the other
        (me ? r : l).send(src, len, x, y, dst, 0, 1, 1, false);
    }
}
}  // namespace vs
