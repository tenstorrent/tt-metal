// Fabric lane, the five exchanges of a sparse layer (d_map.h) for the rows of a batch (s_d_map.h): a LaneSend and a LaneTake per row, each with
// its own block on the lane, looked at in turns. Per row they are sent in whatever order they become ready: the histogram may be repeated, and
// the qv can come before or after it. A row's last one is always the sums to the owner chips.
#pragma once
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/fab_ring.hpp"
#include "s_d_dm.h"
namespace dsa {
struct LaneSend {
    uint32_t me, chip, L, B, row;
    bool x0, x1, on = false;
    uint32_t since;
    uint32_t n0 = 0, n1 = 0, n2 = 0, n3 = 0, n4 = 0;  // own arrivals used
    uint32_t hub_x, hub_y;
    void init() {
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* s = W(L + L_SAVE);
        n0 = s[0], n1 = s[1], n2 = s[2], n3 = s[3], n4 = s[4];
        const uint64_t a = kat(hub_of(row), 0);
        hub_x = NOC_UNICAST_ADDR_X(a);
        hub_y = NOC_UNICAST_ADDR_Y(a);
    }
    void save() const {
        volatile tt_l1_ptr uint32_t* s = W(L + L_SAVE);
        s[0] = n0, s[1] = n1, s[2] = n2, s[3] = n3, s[4] = n4;
    }
    void begin() { x0 = x1 = false, on = true, since = get_timestamp_32b(); }
    void look(fr::Dir& r, fr::Dir& l) {
        const uint32_t x = my_x[noc_index], y = my_y[noc_index];
        fr::Dir &two = me == 0 ? r : l, &one = me == 0 ? l : r;  // the way that goes two hops
        auto all = [&](uint32_t src, uint32_t len, uint32_t dx, uint32_t dy, uint32_t dst, uint32_t cnt, bool sig) {
            two.send(src, len, dx, dy, dst, cnt, 2, 1, sig);
            one.send(src, len, dx, dy, dst, cnt, 1, 1, sig);
        };
        invalidate_l1_cache();
        if (gave_up(since, L + L_OWN + 64, n4 + N4)) {
            n4 += N4;
            on = false;
            return;
        }
        {
            if (!x0 && reached(L + L_OWN, n0 + N0)) {
                n0 += N0;
                x0 = true;
                all(L + LX0 + chip * 512, 512, x, y, L + LX0 + chip * 512, L + l_fab(0, chip), true);
            }
            if (!x1 && reached(L + L_OWN + 16, n1 + N1)) {
                n1 += N1;
                x1 = true;
                const uint32_t a = L + LX1 + chip * X1;
                all(a, X1 / 2, x, y, a, 0, false);
                all(a + X1 / 2, X1 / 2, x, y, a + X1 / 2, L + l_fab(1, chip), true);
            }
            if (me == 0 && reached(L + L_OWN + 32, n2 + 1)) {
                all(L + lx2(n2 & 1), 1024, hub_x, hub_y, B + YXIN + ((n2 & 1) * 4 + chip) * 1024, B + C_HX + 16 * chip, true);
                ++n2;
            }
            if (me == 1 && reached(L + L_OWN + 48, n3 + 1)) {
                all(L + LX3, 16 + CAP * 4, hub_x, hub_y, B + YAX + ((n3 & 1) * 4 + chip) * AXS, B + C_AX + 16 * chip, true);
                ++n3;
            }
            // a chip without tokens (the first groups of a text) has its sums before its part of the query: not the last then
            if (x0 && x1 && reached(L + L_OWN + 64, n4 + N4)) {
                n4 += N4;
                const uint32_t dst = L + LX4I + chip * X4, cnt = L + l_fab(4, chip);
                two.send(L + LX4O + ((chip + 2) & 3) * X4, X4, x, y, dst, cnt, 1, 2);
                r.send(L + LX4O + ((chip + 1) & 3) * X4, X4, x, y, dst, cnt, 1, 1);
                l.send(L + LX4O + ((chip + 3) & 3) * X4, X4, x, y, dst, cnt, 1, 1);
                on = false;
            }
        }
    }
};
struct LaneTake {
    uint32_t me, chip, L, B, WB, WO, row;
    uint32_t seq = 0, batch = 0, t0 = 0, t1 = 0, t4 = 0, since = 0;  // seq: rows that this block has served; batch: the flags' value
    void init() { invalidate_l1_cache(); seq = *W(L + L_SAVE + 20); }
    void save() const { *W(L + L_SAVE + 20) = seq; }
    inline bool here(uint32_t x, uint32_t c, uint32_t own) const { return c == chip ? reached(L + L_OWN + 16 * x, own * seq) : reached(L + l_fab(x, c), seq); }
    inline void local(uint32_t src, uint32_t dst, uint32_t len) const { noc_async_write_one_packet(src, get_noc_addr(dst), len); }
    void begin(uint32_t b, uint32_t w) { ++seq, batch = b, WB = w, t0 = t1 = t4 = 15, since = get_timestamp_32b(); }
    bool on() const { return t0 | t1 | t4; }
    void look() {
        invalidate_l1_cache();
        if (gave_up(since, L + L_OWN + 16 * (t0 ? 0 : t1 ? 1 : 4), t0 << 16 | t1 << 8 | t4)) {
            t0 = t1 = t4 = 0;
            return;
        }
        {
            for (uint32_t c = 0; c < 4; ++c) {
                const uint32_t bit = 1u << c;
                if ((t0 & bit) && here(0, c, N0)) {
                    t0 &= ~bit;
                    for (uint32_t f = 0; f < 4; ++f) local(L + LX0 + c * 512 + f * 128, L + STG0 + f * 512 + c * 128, 128);
                    if (!t0) {
                        noc_async_write_barrier();
                        to_k(L + STG0, B + fb(row) + FQI + me * 2048, 2048, B + C_QI + 16 * me + 4 * row, batch, L + L_FLAG + 4 * row, false);
                    }
                }
                if ((t1 & bit) && here(1, c, N1)) {
                    t1 &= ~bit;
                    for (uint32_t t = 0; t < 9; ++t) {
                        for (uint32_t f = 0; f < 2; ++f) local(L + LX1 + c * X1 + (t * 2 + f) * 256, L + STG1 + t * 2048 + (c >> 1) * 1024 + f * 512 + (c & 1) * 256, 256);
                    }
                    if (!t1) {
                        noc_async_write_barrier();
                        to_k(L + STG1, B + fb(row) + FQV + me * 9 * 2048, 9 * 2048, B + C_QV + 16 * me + 4 * row, batch, L + L_FLAG + 4 * row, false);
                    }
                }
                if ((t4 & bit) && here(4, c, N4)) {
                    t4 &= ~bit;
                    const uint32_t a = c == chip ? L + LX4O + c * X4 : L + LX4I + c * X4;
                    for (uint32_t h = 0; h < 4; ++h) {
                        for (uint32_t p = 0; p < 4; ++p) {
                            const uint32_t w = arg(A_WXY + (me * 4 + h) * 4 + p);
                            noc_async_write_one_packet(a + h * 1024, at(w, WB + W_NUM + c * 1024), 1024);
                            noc_async_write_one_packet(a + 4096 + h * 64, at(w, WB + W_DEN + c * 64), 64);
                        }
                        noc_async_writes_flushed();  // a count may overtake its data
                        for (uint32_t p = 0; p < 4; ++p) noc_semaphore_inc(at(arg(A_WXY + (me * 4 + h) * 4 + p), WO), 1);
                    }
                }
            }
        }
    }
};
}  // namespace dsa
