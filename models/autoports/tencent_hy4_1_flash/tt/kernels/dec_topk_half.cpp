// topk core, the other data-movement RISC: the 16 best of the second half of the scores
#include "dec_best.hpp"
using namespace dec;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM1);
    uint32_t& moe = cnt[0];
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (entry(B, it, ntab)[T_KIND] != MOE) continue;
        ++moe;
        wait_for(B + S_SC, 8 * moe);
        Best best;
        best.scan(B + SCORES, 256, 512);
        volatile tt_l1_ptr uint32_t *half = L(B + THALF), *s = L(B + SCORES);
        for (uint32_t i = 0; i < TOPK; ++i) {
            half[i] = s[best.id[i]];
            half[TOPK + i] = best.id[i];
        }
        (void)half[2 * TOPK - 1];
        *L(B + S_HALF) = moe;
    }
    cnt.save(items);
}
