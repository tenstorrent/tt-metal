// owner, second data-movement RISC: one item ahead, lays out the two norm weights of a boundary (output norm, next input
// norm: 64 values each) as the two tiles the compute kernel multiplies with: rows 0-3 and 4-7, the value repeated in 4 rows
#include "dec_dm.hpp"
using namespace dec;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM1);
    for (uint32_t it = item0; it < item0 + items; ++it) {
        wait_for(B + S_ITEM, it);  // items finished, plus one: the buffer of item it - 2 is free
        const volatile tt_l1_ptr uint32_t* n = L(B + CONSTS + entry(B, it, ntab)[T_CONST] * CONST_BYTES + C_N);
        volatile tt_l1_ptr uint32_t* d = L(B + NX + (it & 1) * 8192);
        for (uint32_t h = 0; h < 64; ++h) {
            const uint32_t at = h / 32 * 1024 + h % 32 / 16 * 256 + h % 16, a = n[h], b = n[64 + h];
            for (uint32_t r = 0; r < 64; r += 16) {
                d[at + r] = a;
                d[at + r + 64] = b;
            }
        }
        (void)d[1024 + 256 + 15 + 7 * 16];
        *L(B + S_NX) = it + 1;
    }
    cnt.save(items);
}
