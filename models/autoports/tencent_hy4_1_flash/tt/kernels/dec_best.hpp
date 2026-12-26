// the 16 largest of a list of floats on a data-movement RISC, as a min-heap
#pragma once
#include "dec_dm.hpp"
struct Best {
    static constexpr uint32_t N = dec::TOPK;
    int32_t key[N];  // floats as integers in the same order
    uint32_t id[N];
    int32_t lim;     // a raw value above it may belong here
    static int32_t order(int32_t v) { return v ^ (int32_t)((uint32_t)(v >> 31) >> 1); }
    inline void down(uint32_t i, int32_t v, uint32_t n) {
        for (;;) {
            uint32_t c = 2 * i + 1;
            if (c >= N) break;
            if (c + 1 < N && key[c + 1] < key[c]) ++c;
            if (key[c] >= v) break;
            key[i] = key[c]; id[i] = id[c];
            i = c;
        }
        key[i] = v; id[i] = n;
    }
    // negative floats are negative integers in the wrong order: until 16 values >= 0 are in, everything is looked at
    inline void add(int32_t raw, uint32_t n) {
        const int32_t v = order(raw);
        if (v > key[0]) { down(0, v, n); lim = key[0] >= 0 ? key[0] : INT32_MIN; }
    }
    void scan(uint32_t addr, uint32_t from, uint32_t to) {  // loads eight at a time: a load's result takes several cycles
        invalidate_l1_cache();
        const tt_l1_ptr int32_t* s = reinterpret_cast<const tt_l1_ptr int32_t*>(addr);
        for (uint32_t i = 0; i < N; ++i) key[i] = order(s[from + i]), id[i] = from + i;
        for (int32_t i = N / 2 - 1; i >= 0; --i) down(i, key[i], id[i]);
        lim = key[0] >= 0 ? key[0] : INT32_MIN;
        for (uint32_t i = from + N; i < to; i += 8) {
            const int32_t a = s[i], b = s[i + 1], c = s[i + 2], d = s[i + 3], e = s[i + 4], f = s[i + 5], g = s[i + 6], h = s[i + 7];
            if (a > lim) add(a, i);
            if (b > lim) add(b, i + 1);
            if (c > lim) add(c, i + 2);
            if (d > lim) add(d, i + 3);
            if (e > lim) add(e, i + 4);
            if (f > lim) add(f, i + 5);
            if (g > lim) add(g, i + 6);
            if (h > lim) add(h, i + 7);
        }
    }
};
