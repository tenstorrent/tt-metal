// owner, data movement (NoC 1). Args: owner index, its lane, the topk core is reached through the lanes
#include "dec_dm.hpp"
#include "bnd.hpp"
using namespace dec;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1), root = get_common_arg_val<uint32_t>(A_ROOT);
    uint32_t in = 0, in2 = 0, p = 0, ex = 0;  // counters waited for
    auto to_lane = [&](uint32_t len, uint32_t slot) {
        noc_async_write(B + PO, at(lane, B + LS + ((ex & 1) * 4 + chip) * PKT + (me >> 1) * slot), len);
        noc_semaphore_inc(at(lane, B + S_O), 1);
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        if (kind == MOE) {
            if (me < 8) {
                wait_for(B + S_IN, in += WS);
                give(H_P);
                take(H_STATS);
                to_lane(me < 6 ? 128 : 256, 256);
                stamp(B, DM0, it, 0);
            }
            ++ex;
            if (me < 24) {
                noc_async_writes_flushed();
                wait_for(B + S_IN, in += WS);
                stamp(B, DM0, it, 1);
                give(H_P);
                take(H_STATS);
                to_lane(128, 128);
                if (me / 6 == chip) {
                    wait_for(B + S_P, p += 4);
                    give(H_P);
                    take(H_STATS);
                    noc_async_write(B + XO, at(root, B + MSG + me % 6 * 128), 128);
                    noc_semaphore_inc(at(root, B + S_MSG), 1);
                    stamp(B, DM0, it, 2);
                }
            }
            ++ex;
            noc_async_writes_flushed();
            wait_for(B + S_IN2, in2 += 10);
        } else {
            wait_for(B + S_IN, in += WS);
        }
        stamp(B, DM0, it, 3);
        give(H_P);
        take(H_STATS);
        to_lane(128, 128);
        stamp(B, DM0, it, 4);
        wait_for(B + S_P, p += 4);
        stamp(B, DM0, it, 5);
        give(H_P);
        take(H_STATS);
        stamp(B, DM0, it, 6);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* g = L(B + G);
        g[8] = g[4 * 16 + 4];  // <a, a>
        g[9] = g[8 * 16 + 8];  // <o, o>
        noc_async_write(B + G, at(root, B + GI + me / 16 * T32 + me % 16 / 4 * 1024 + me % 4 * 256), 256);
        const uint32_t fd = B + FI + me / 8 * T32 + me % 8 / 4 * 2048 + me % 4 * 256;
        noc_async_write(B + FO, at(root, fd), 256);
        noc_async_write(B + FO + 1024, at(root, fd + 1024), 256);
        noc_semaphore_inc(at(root, B + S_G), 1);
        wait_for(B + S_K, it + 1);
        stamp(B, DM0, it, 7);
        give(H_K);
        for (uint32_t j = 0; j < 2; ++j) {
            take(H_STATS);
            noc_async_write(B + XO + 64 * j, at(root, B + X + 128 * me + 64 * j), 64);
        }
        noc_semaphore_inc(at(root, B + S_XG), 1);
        stamp(B, DM0, it, 8);
        ++ex;
    }
    noc_async_full_barrier();
}
