// Prefill, glue, index core k: the 16 experts of its PT / PNI tokens and their weights. Scores and scores + biases of tile row r lie as
// 16 fp32 tiles each on home core r. The set is what matters, not its order; equal sums are taken in the order of the experts.
#include "p_x.hpp"
void kernel_main() {
    const uint32_t X = get_common_arg_val<uint32_t>(0), key = get_common_arg_val<uint32_t>(1), score = get_common_arg_val<uint32_t>(2), k = get_arg_val<uint32_t>(0);
    constexpr uint32_t N = PT / PNI;
    const uint32_t A = X + SCR, S = A + 2048;
    for (uint32_t n = 0; n < N; ++n) {
        const uint32_t t = k * N + n, r = t / 32, i = t % 32, row = (i >> 4) * 2048 + (i & 15) * 64;
        for (uint32_t j = 0; j < 16; ++j)
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t o = j * 4096 + row + f * 1024, to = (j * 2 + f) * 64;
                noc_async_read(at(X, r, X + key + o), A + to, 64);
                noc_async_read(at(X, r, X + score + o), S + to, 64);
            }
        noc_async_read_barrier();
        invalidate_l1_cache();
        int32_t v[TOPK];
        uint32_t id[TOPK], have = 0;
        const volatile int32_t* a = reinterpret_cast<volatile int32_t*>(A);
        for (uint32_t e = 0; e < NE; ++e) {
            int32_t x = a[e];
            x ^= (x >> 31) & 0x7fffffff;  // the order of floats as integers
            if (have == TOPK && x <= v[TOPK - 1]) continue;
            uint32_t p = have < TOPK ? have++ : TOPK - 1;
            for (; p > 0 && v[p - 1] < x; --p) v[p] = v[p - 1], id[p] = id[p - 1];
            v[p] = x;
            id[p] = e;
        }
        const volatile float* s = reinterpret_cast<volatile float*>(S);
        float sum = 0;
        for (uint32_t j = 0; j < TOPK; ++j) sum += s[id[j]];
        const float c = 3.998f / sum;
        volatile float* w = reinterpret_cast<volatile float*>(X + WTS);
        for (uint32_t j = 0; j < TOPK; ++j) {
            W16(X + IDS)[n * TOPK + j] = id[j];
            w[n * TOPK + j] = s[id[j]] * c;
        }
    }
    (void)W32(X + WTS)[N * TOPK - 1];
}
