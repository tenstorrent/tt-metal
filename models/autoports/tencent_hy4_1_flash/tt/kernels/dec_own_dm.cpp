// owner, data movement (NoC 1). Args: owner index, its lane
#include "dec_dm.hpp"
#include "bnd.hpp"
using namespace dec;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1), root = get_common_arg_val<uint32_t>(A_ROOT);
    uint32_t &in = cnt[0], &in2 = cnt[1], &ei = cnt[2], &ex = cnt[4], &k = cnt[5];
    auto to_lane = [&](uint32_t from, uint32_t len, uint32_t slot) {
        noc_async_write(B + from, at(lane, B + LS + (ex % GENS * 4 + chip) * PKT + (me >> 1) * slot), len);
        count_up(at(lane, B + S_O));
        ++ex;
    };
    // the four chips' parts of n exchanges ending with the last one sent: waits, then lays them side by side
    auto from_chips = [&](uint32_t n) {
        for (uint32_t c = 0; c < 4; ++c) wait_for(B + FLG + 16 * (me & 1) + 4 * c, ex);
        for (uint32_t e = ex - n; e != ex; ++e)
            for (uint32_t c = 0; c < 4; ++c)
                noc_async_read(get_noc_addr(B + pm_at(e % GENS) + (4 * (me & 1) + c) * PKT + (me >> 1) * PART), B + P + e % GENS * 512 + c * PART, PART);
        noc_async_read_barrier();
    };
    auto group = [&](uint32_t region) { return at(root, B + region + me / 16 * T32 + me % 16 / 4 * 1024 + me % 4 * 256); };  // 256 B of 48
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        *L(B + S_ITEM) = it + 1;
        if (kind == HEAD) {
            ++ex;
            continue;
        }
        wait_for(B + S_NX, it + 1);
        if (kind == START) {
            wait_for(B + S_X, it + 1);  // the token's embedding
            give(H_P);
        } else if (kind == ENG) {
            wait_for(B + S_EI, ei += 10);
            give(H_P);
            take(H_STATS);
            for (uint32_t m = 0; m < 5; ++m) to_lane(ES + 128 * m, 128, 128);
            noc_async_writes_flushed();
            from_chips(5);
            give(H_P);
            take(H_STATS);
            noc_async_write(B + ES + 2048, group(GI), 256);
            noc_async_write(B + ES + 2048 + 256, group(FI), 256);
            count_up(at(root, B + S_G));
            wait_for(B + S_K, ++k);
            give(H_K);
        } else {
            if (kind == MOE) {
                if (me < 8) {
                    wait_for(B + S_IN, in += WS);
                    give(H_P);
                    take(H_STATS);
                    to_lane(PO, me < 6 ? 128 : 256, 256);
                    stamp(B, DM0, it, 0);
                } else {
                    ++ex;
                }
                if (me < 24) {
                    noc_async_writes_flushed();
                    wait_for(B + S_IN, in += WS);
                    stamp(B, DM0, it, 1);
                    give(H_P);
                    take(H_STATS);
                    to_lane(PO, 128, 128);
                    if (me / 6 == chip) {
                        from_chips(1);
                        give(H_P);
                        take(H_STATS);
                        noc_async_write(B + XO, at(root, B + MSG + me % 6 * 128), 128);
                        count_up(at(root, B + S_MSG));
                        stamp(B, DM0, it, 2);
                    }
                } else {
                    ++ex;
                }
                noc_async_writes_flushed();
                wait_for(B + S_IN2, in2 += 10);
            } else {
#ifdef Q_XCHG
                if (kind != DENSE) ++ex;
#endif
                wait_for(B + S_IN, in += WS);
            }
            stamp(B, DM0, it, 3);
            give(H_P);
            take(H_STATS);
            to_lane(PO, 128, 128);
            stamp(B, DM0, it, 4);
            from_chips(1);
            stamp(B, DM0, it, 5);
            give(H_P);
        }
        take(H_STATS);
        stamp(B, DM0, it, 6);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* g = L(B + G);
        g[8] = g[4 * 16 + 4];  // <a, a>
        g[9] = g[8 * 16 + 8];  // <o, o>
        noc_async_write(B + G, group(GI), 256);
        const uint32_t fd = B + FI + me / 16 * T32 + me % 16 / 8 * 2048 + me % 8 * 128;  // 2 rows of 32 per owner
        noc_async_write(B + FO, at(root, fd), 128);
        noc_async_write(B + FO + 1024, at(root, fd + 1024), 128);
        count_up(at(root, B + S_G));
        wait_for(B + S_K, ++k);
        stamp(B, DM0, it, 7);
        give(H_K);
        for (uint32_t j = 0; j < 2; ++j) {
            take(H_STATS);
            noc_async_write(B + XO + 64 * j, at(root, B + X + 128 * me + 64 * j), 64);
        }
        count_up(at(root, B + S_XG));
        stamp(B, DM0, it, 8);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
