// Prefill, glue, compute: on the cores of tile rows (G_ROWS) first 48 tiles into 32 rows (p_g_rows.cpp sends them); then each of the
// three threads, as a plain processor, finds the 16 largest keys of every third token. Order: largest first, equal ones in the
// order of the experts; the weights are the scores / their sum * 3.998, added in that order.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/cb_api.h"
#include "p_g_top.hpp"
#if defined(TRISC_UNPACK)
constexpr uint32_t ME = 0;
#elif defined(TRISC_MATH)
constexpr uint32_t ME = 1;
#else
constexpr uint32_t ME = 2;
#endif

// keys above `low` (at least 0, so that floats compare as integers) into v, id; returns how many there are, at most 16
__attribute__((noinline)) uint32_t scan(const volatile int32_t* a, int32_t low, int32_t* v, uint32_t* id) {
    uint32_t have = 0;
    auto put = [&](uint32_t e, int32_t x) {
        uint32_t p = have < TOPK ? have++ : TOPK - 1;
        for (; p > 0 && v[p - 1] < x; --p) v[p] = v[p - 1], id[p] = id[p - 1];
        v[p] = x;
        id[p] = e;
        if (have == TOPK) low = v[TOPK - 1];
    };
    for (uint32_t e = 0; e < NE; e += 4) {
        const int32_t x0 = a[e], x1 = a[e + 1], x2 = a[e + 2], x3 = a[e + 3];
        if (__builtin_expect(x0 > low, 0)) put(e, x0);
        if (__builtin_expect(x1 > low, 0)) put(e + 1, x1);
        if (__builtin_expect(x2 > low, 0)) put(e + 2, x2);
        if (__builtin_expect(x3 > low, 0)) put(e + 3, x3);
    }
    return have;
}
// any keys, also negative ones
__attribute__((noinline)) void scan_all(const volatile int32_t* a, int32_t* v, uint32_t* id) {
    uint32_t have = 0;
    for (uint32_t e = 0; e < NE; ++e) {
        int32_t x = a[e];
        x ^= (x >> 31) & 0x7fffffff;  // the order of floats as integers
        if (have == TOPK && x <= v[TOPK - 1]) continue;
        uint32_t p = have < TOPK ? have++ : TOPK - 1;
        for (; p > 0 && v[p - 1] < x; --p) v[p] = v[p - 1], id[p] = id[p - 1];
        v[p] = x;
        id[p] = e;
    }
}

void kernel_main() {
#ifdef G_ROWS
    constexpr uint32_t IN = 0, OUT = 1;
    compute_kernel_hw_startup(IN, OUT);
    cb_reserve_back(OUT, 48);
    pack_untilize_init<4, 48>(IN, OUT);
    cb_wait_front(IN, 48);
    for (uint32_t c = 0; c < 12; ++c) {
        pack_untilize_block<4, 48>(IN, 1, OUT, c);
        UNPACK((get_local_cb_interface(IN).fifo_rd_ptr += 4 * 2048 >> 4));
    }
    cb_push_back(OUT, 48);
#endif
    const uint32_t X = get_common_arg_val<uint32_t>(0), n = top_tokens(get_arg_val<uint32_t>(0));
    int32_t v[TOPK], low = 0;
    uint32_t id[TOPK];
    for (uint32_t j = ME, k = 0; j < n; j += 3) {
        do invalidate_l1_cache();
        while (*W32(X + TOP_READY) <= j);
        const uint32_t slot = X + G_TOP + j * TOP_SLOT;
        const volatile int32_t* a = reinterpret_cast<volatile int32_t*>(slot + TOP_KEY);
        // The token before gives a first guess: two thirds of its last key. Too high a guess finds fewer than 16; then again from 0.
        if (scan(a, low, v, id) < TOPK && (low == 0 || scan(a, 0, v, id) < TOPK)) scan_all(a, v, id);
        low = v[TOPK - 1] - (1 << 22);
        if (low < 0) low = 0;
        const volatile float* s = reinterpret_cast<volatile float*>(slot);
        float g[TOPK], sum = 0;
        for (uint32_t i = 0; i < TOPK; ++i) g[i] = s[id[i]], sum += g[i];
        const float c = 3.998f / sum;
        volatile uint16_t* ids = W16(slot + TOP_IDS);
        volatile float* w = reinterpret_cast<volatile float*>(slot + TOP_WTS);
        for (uint32_t i = 0; i < TOPK; ++i) ids[i] = id[i], w[i] = g[i] * c;
        (void)w[TOPK - 1];
        *W32(X + TOP_DONE + ME * 16) = ++k;
    }
}
