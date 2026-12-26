// owner, data movement (NoC 1). Args: owner index, its lane
#include "dec_dm.hpp"
#include "bnd.hpp"
using namespace dec;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1), root = get_common_arg_val<uint32_t>(A_ROOT);
    uint32_t &in = cnt[0], &in2 = cnt[1], &ei = cnt[2], &p = cnt[3], &ex = cnt[4], &k = cnt[5];
    auto to_lane = [&](uint32_t from, uint32_t len, uint32_t slot) {
        noc_async_write(B + from, at(lane, B + LS + (ex % GENS * 4 + chip) * PKT + (me >> 1) * slot), len);
        noc_semaphore_inc(at(lane, B + S_O), 1);
        ++ex;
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
            wait_for(B + S_P, p += 20);
            give(H_P);
            take(H_STATS);
            noc_async_write(B + ES + 2048, group(GI), 256);
            noc_async_write(B + ES + 2048 + 256, group(FI), 256);
            noc_semaphore_inc(at(root, B + S_G), 1);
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
                        wait_for(B + S_P, p += 4);
                        give(H_P);
                        take(H_STATS);
                        noc_async_write(B + XO, at(root, B + MSG + me % 6 * 128), 128);
                        noc_semaphore_inc(at(root, B + S_MSG), 1);
                        stamp(B, DM0, it, 2);
                    }
                } else {
                    ++ex;
                }
                noc_async_writes_flushed();
                wait_for(B + S_IN2, in2 += 10);
            } else {
                wait_for(B + S_IN, in += WS);
            }
            stamp(B, DM0, it, 3);
            give(H_P);
            take(H_STATS);
            to_lane(PO, 128, 128);
            stamp(B, DM0, it, 4);
            wait_for(B + S_P, p += 4);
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
        const uint32_t fd = B + FI + me / 8 * T32 + me % 8 / 4 * 2048 + me % 4 * 256;
        noc_async_write(B + FO, at(root, fd), 256);
        noc_async_write(B + FO + 1024, at(root, fd + 1024), 256);
        noc_semaphore_inc(at(root, B + S_G), 1);
        wait_for(B + S_K, ++k);
        stamp(B, DM0, it, 7);
        give(H_K);
        for (uint32_t j = 0; j < 2; ++j) {
            take(H_STATS);
            noc_async_write(B + XO + 64 * j, at(root, B + X + 128 * me + 64 * j), 64);
        }
        noc_semaphore_inc(at(root, B + S_XG), 1);
        stamp(B, DM0, it, 8);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
