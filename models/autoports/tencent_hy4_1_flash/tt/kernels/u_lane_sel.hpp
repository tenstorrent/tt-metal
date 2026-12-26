// lane: v_lane.hpp's packets (histograms and candidates of the selection), a look at a time, so that the lane can send other packets in between
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/fab_ring.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_dm.h"
namespace vs {
struct LaneSel {
    uint32_t seq, me, todo = 0, sent[U / 2];
    LaneSel(const Job& J, uint32_t lane) : seq(J.seq), me(lane) {
        for (uint32_t i = 0; i < U / 2; ++i) {
            sent[i] = 0;
            if (batches_of(J.pos[2 * i + me], 0)) todo |= 1u << i;
        }
    }
    void poll(fr::Dir& r, fr::Dir& l) {
        const uint32_t A = arg(A_VL);
        for (uint32_t i = 0; todo >> i; ++i) {
            if (!(todo >> i & 1)) continue;
            const uint32_t k = sent[i] & 1, t = tag(seq, sent[i]);
            volatile tt_l1_ptr uint32_t* d = W(A + LDESC + i * 64 + k * 16);
            uint32_t src = A + LSLOT + (i * 2 + k) * 1024;
            if (d[3] != t) {
                d = W(A + LDESC + i * 64 + 32);
                src = A + LCAND + i * AXS;
                if (d[3] != t) continue;
            }
            const uint32_t dst = d[0], len = d[1], xy = arg(A_UXY + 2 * i + me), x = xy & 0xFF, y = xy >> 8;
            if (d[2]) todo &= ~(1u << i);
            ++sent[i];
            (me ? l : r).send(src, len, x, y, dst, 0, 2, 1, false);  // two hops one way, one the other
            (me ? r : l).send(src, len, x, y, dst, 0, 1, 1, false);
        }
    }
};
}  // namespace vs
