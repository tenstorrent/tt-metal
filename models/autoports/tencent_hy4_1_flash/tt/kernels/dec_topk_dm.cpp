// topk core, data movement: the 16 best of 512 routing scores (score + bias), ids and weights to the root
#include "dec_dm.hpp"
#include "bnd.hpp"
#include "dec_best.hpp"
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
        // this RISC takes the first half, the other one (HALF 1) the second; both leave their 16 best as (value, id) lists
        volatile tt_l1_ptr uint32_t* half = L(B + THALF);
        Best best;
        best.scan(B + SCORES, 0, 256);
        wait_for(B + S_HALF, moe);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < TOPK; ++i) best.add((int32_t)half[i], half[TOPK + i]);
        const auto& id = best.id;
        const volatile tt_l1_ptr uint32_t* s = L(B + SCORES);
        stamp(B, DM0, it, 1);
        volatile tt_l1_ptr uint32_t *t = L(B + TB), *o = L(B + TO), *b = L(B + TBIAS + e[T_SUB] * 2048), *w = L(B + TIDS + 32);
        volatile tt_l1_ptr uint16_t* n = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + TIDS);
        for (uint32_t i = 0; i < TOPK; ++i) {
            n[i] = id[i];
            t[word_of(i)] = s[id[i]];
            t[word_of(16 + i)] = b[id[i]];
        }
        give(H_P);
        take(H_STATS);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < TOPK; ++i) w[i] = o[word_of(i)];
#ifdef IDS_HOLD  // tests: what a microsecond here costs the step
        for (const uint32_t t0 = get_timestamp_32b(); get_timestamp_32b() - t0 < IDS_HOLD;);
#endif
        noc_async_write(B + TIDS, at(root, B + IDSRC), 96);
        count_up(at(root, B + S_IDS));
        noc_async_writes_flushed();
        stamp(B, DM0, it, 2);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
