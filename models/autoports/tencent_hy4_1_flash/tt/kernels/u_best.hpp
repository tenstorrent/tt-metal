// the 16 largest of one user's 512 routing scores on a data-movement RISC
#pragma once
#include "u_dm.hpp"
// Both kernels around it are built for size; this part is on the critical path: 7.2 us with -Os, 5.8 so (counted on golden scores; 7.1 measured)
#pragma GCC push_options
#pragma GCC optimize("O2")
namespace d16 {
// the 16 largest of this user's 512 scores as a min-heap (dec_best.hpp). Scores lie in rows of 16
struct Best {
    int32_t key[TOPK];  // floats as integers in the same order
    uint32_t id[TOPK];
    int32_t lim;        // a raw value above it may belong here
    static int32_t order(int32_t v) { return v ^ (int32_t)((uint32_t)(v >> 31) >> 1); }
    inline void down(uint32_t i, int32_t v, uint32_t n) {
        for (;;) {
            uint32_t c = 2 * i + 1;
            if (c >= TOPK) break;
            if (c + 1 < TOPK && key[c + 1] < key[c]) ++c;
            if (key[c] >= v) break;
            key[i] = key[c]; id[i] = id[c];
            i = c;
        }
        key[i] = v; id[i] = n;
    }
    // negative floats are negative integers in the wrong order: until 16 values >= 0 are in, everything is looked at
    inline void set_lim() { lim = key[0] >= 0 ? key[0] : INT32_MIN; }
    __attribute__((noinline)) void add(int32_t raw, uint32_t n) {  // one copy: eight in the scan would not fit the kernel buffer
        const int32_t v = order(raw);
        if (v > key[0]) { down(0, v, n); set_lim(); }
    }
    // row: address of the user's values 0-15, the next 16 are a face further. Looks at faces f0 to f1 - 1
    void scan(uint32_t row, uint32_t f0, uint32_t f1) {
        const tt_l1_ptr int32_t* s = reinterpret_cast<const tt_l1_ptr int32_t*>(row) + 256 * f0;
        for (uint32_t i = 0; i < TOPK; ++i) key[i] = order(s[i]), id[i] = 16 * f0 + i;
        for (int32_t i = TOPK / 2 - 1; i >= 0; --i) down(i, key[i], id[i]);
        set_lim();
        for (uint32_t f = f0 + 1; f < f1; ++f) {
            s += 256;
            for (uint32_t j = 0; j < 16; j += 8) {  // eight at a time: a load's result takes several cycles
                const uint32_t i = 16 * f + j;
                const int32_t a = s[j], b = s[j + 1], c = s[j + 2], d = s[j + 3], e = s[j + 4], g = s[j + 5], h = s[j + 6], k = s[j + 7];
                if (a > lim) add(a, i);
                if (b > lim) add(b, i + 1);
                if (c > lim) add(c, i + 2);
                if (d > lim) add(d, i + 3);
                if (e > lim) add(e, i + 4);
                if (g > lim) add(g, i + 5);
                if (h > lim) add(h, i + 6);
                if (k > lim) add(k, i + 7);
            }
        }
    }
};
}  // namespace d16
#pragma GCC pop_options
