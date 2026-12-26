// topk core, data movement: the 16 best of 512 routing scores (score + bias), ids and weights to the root
#include "dec_dm.hpp"
#include "bnd.hpp"
using namespace dec;
using bnd::H_P; using bnd::H_STATS; using bnd::word_of;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    const uint32_t root = get_common_arg_val<uint32_t>(A_ROOT);
    uint32_t& moe = cnt[0];
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, ntab);
        if (e[T_KIND] != MOE) continue;
        ++moe;
        wait_for(B + S_SC, 8 * moe);
        stamp(B, DM0, it, 0);
        const volatile tt_l1_ptr int32_t* s = reinterpret_cast<const volatile tt_l1_ptr int32_t*>(B + SCORES);
        // min-heap of (order key, id); the key orders floats as integers
        int32_t key[TOPK + 1];
        uint16_t id[TOPK + 1];
        auto order = [](int32_t v) { return v ^ (int32_t)((uint32_t)(v >> 31) >> 1); };
        auto down = [&](uint32_t i, int32_t v, uint16_t n) {
            for (;;) {
                uint32_t c = 2 * i + 1;
                if (c >= TOPK) break;
                if (c + 1 < TOPK && key[c + 1] < key[c]) ++c;
                if (key[c] >= v) break;
                key[i] = key[c]; id[i] = id[c];
                i = c;
            }
            key[i] = v; id[i] = n;
        };
        for (uint32_t i = 0; i < TOPK; ++i) key[i] = order(s[i]), id[i] = i;
        for (int32_t i = TOPK / 2 - 1; i >= 0; --i) down(i, key[i], id[i]);
        for (uint32_t i = TOPK; i < 512; ++i) {
            const int32_t v = order(s[i]);
            if (v > key[0]) down(0, v, i);
        }
        stamp(B, DM0, it, 1);
        volatile tt_l1_ptr uint32_t *t = L(B + TB), *o = L(B + TO), *b = L(B + TBIAS + e[T_SUB] * 2048), *w = L(B + TIDS + 32);
        volatile tt_l1_ptr uint16_t* n = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + TIDS);
        for (uint32_t i = 0; i < TOPK; ++i) {
            n[i] = id[i];
            t[word_of(i)] = (uint32_t)s[id[i]];
            t[word_of(16 + i)] = b[id[i]];
        }
        give(H_P);
        take(H_STATS);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < TOPK; ++i) w[i] = o[word_of(i)];
        noc_async_write(B + TIDS, at(root, B + IDSRC), 96);
        noc_semaphore_inc(at(root, B + S_IDS), 1);
        noc_async_writes_flushed();
        stamp(B, DM0, it, 2);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
