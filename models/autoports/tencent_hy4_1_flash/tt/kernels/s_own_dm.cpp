// owner of 96 hidden values, data movement (NoC 1). Args: owner index, its lane, the user cores
#include "s_dm.hpp"
#include "bnd.hpp"
using namespace sv;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS;
void kernel_main() {
    U_ARGS;
    U_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), lane = get_arg_val<uint32_t>(1), hub = get_common_arg_val<uint32_t>(A_HUB);
    uint32_t &in = cnt[0], &in2 = cnt[1], &ei = cnt[2], &k = cnt[4];
    const uint32_t slot = me >> 1;
    auto to_lane = [&](uint32_t from, uint32_t len, uint32_t to) {
        noc_async_write(B + from, at(lane, B + to), len);
        count_up(at(lane, B + LCNT + 16 * slot));
    };
#ifdef DFLY
    auto copy = [](uint32_t from, uint32_t to, uint32_t words) {
        const volatile tt_l1_ptr uint32_t* s = L(from);
        volatile tt_l1_ptr uint32_t* d = L(to);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < words; ++i) d[i] = s[i];
        (void)d[words - 1];
    };
#endif
    auto to_users = [&]() {  // this owner's part of every user's scalars
        write_and_count(
            U, [&](uint32_t i) { const uint32_t u = (i + me) % U; noc_async_write(B + SO + u * 1024, at(get_arg_val<uint32_t>(2 + u), B + GI + me * 1024), 1024); },
            [&](uint32_t i) { return at(get_arg_val<uint32_t>(2 + (i + me) % U), B + S_G); });
    };
    // packets of the four chips lie `step` apart from `base`; behind `len` bytes of data the item's number
    auto to_peers = [&](uint32_t it, uint32_t base, uint32_t step, uint32_t len, uint32_t to) {
        const uint32_t a = base + chip * step;
        *L(B + a + len) = it + 1;
        (void)*L(B + a + len);
        to_lane(a, len + TAIL, to);
    };
    auto from_peers = [&](uint32_t it, uint32_t base, uint32_t step, uint32_t len) { for (uint32_t c = 0; c < 4; ++c) if (c != chip) wait_for(B + base + c * step + len, it + 1); };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* t = entry(B, it, tab0);
        const uint32_t kind = t[T_KIND];
        *L(B + S_ITEM) = it + 1;
        if (is_head(kind)) continue;
        wait_for(B + S_NX, it + 1);
        if (kind == START || kind == FSTART) {
            wait_for(B + S_H, 2 * it + 1);  // the header: every user's token
            const volatile tt_l1_ptr uint32_t* tok = L(B + HDR + 4 * H_TOKEN);
#ifdef DFLY
            const uint32_t used = FROWS;
#else
            constexpr uint32_t used = U;
#endif
            for (uint32_t u = 0; u < used; ++u) noc_async_read(get_noc_addr_from_bank_id<true>(tok[u] & 7, t[T_EXPERTS] + (tok[u] >> 3) * 6144 + 192 * me), B + XO + 192 * u, 192);
            noc_async_read_barrier();
            noc_async_write_one_packet_set_state(get_noc_addr(B + PO), 32);
            for (uint32_t u = 0; u < used; ++u)
                for (uint32_t f = 0; f < 6; ++f) noc_async_write_one_packet_with_state(B + XO + 192 * u + 32 * f, B + PO + H16 / 2 * f + 32 * u);
            noc_async_write_barrier();
#ifdef DFLY
            // the hidden state behind the last right token, still in X of the pass before
            for (uint32_t f = 0; f < 6; ++f) copy(B + X + 3 * me * H16 + f * (H16 / 2) + 32 * L(B + HDR)[H_ACC], B + PO + f * (H16 / 2) + 32 * FHID, 8);
#endif
            give(H_P);
#ifdef DFLY
        } else if (kind == FNORM) {  // this item's rows are its input's
            wait_for(B + S_X, it);
            copy(B + X + 3 * me * H16, B + PO, 3 * H16 / 4);
            give(H_P);
#endif
        } else if (!IS_DFLY && kind == ENG) {
            wait_for(B + S_EI, ei += 15);
            give(H_P);
            for (uint32_t m = 0; m < 5; ++m) {
                take(H_STATS);
                to_peers(it, PE + m * 4 * PST, PST, 3 * H16, LSE + (m * 16 + slot) * PST);
            }
            for (uint32_t m = 0; m < 5; ++m) from_peers(it, PE + m * 4 * PST, PST, 3 * H16);
            give(H_P);
            take(H_STATS);
            to_users();
            wait_for(B + S_K, ++k);
            give(H_K);
        } else {
            give(H_P);  // the constants
            if (!IS_DFLY && kind == MOE) {
                if (me < LATO) {
                    wait_for(B + S_IN, in += WS);
                    give(H_P);
                    take(H_STATS);
                    const bool lat = me < 12;
                    const uint32_t len = lat ? H16 : H32;
                    noc_async_write(B + PO, at(hub, B + (lat ? MX + (12 * chip + me) * H16 : SCORES + (4 * chip + me - 12) * H32)), len);
                    count_up(at(hub, B + S_LX + 16 * chip));
                    to_lane(PO, len, LS1 + slot * H32);
                    stamp(B, DM0, it, 0);
                }
                if (me < EXO) {
                    noc_async_writes_flushed();
                    wait_for(B + S_IN, in += WS);
                    stamp(B, DM0, it, 1);
                    give(H_P);
                    take(H_STATS);
                    if (me / 6 == chip) {
                        from_peers(it, P2, P2ST, 2 * H16);
                        give(H_P);
                        take(H_STATS);
                        noc_async_write(B + XO, at(hub, B + MS + me % 6 * 2 * H16), 2 * H16);
                        count_up(at(hub, B + S_MSG));
                        stamp(B, DM0, it, 2);
                    } else {
                        *L(B + PO + 2 * H16) = it + 1;
                        (void)*L(B + PO + 2 * H16);
                        to_lane(PO, 2 * H16 + TAIL, LS2 + slot * P2ST);
                    }
                }
                noc_async_writes_flushed();
                wait_for(B + S_IN2, in2 += 9);
            } else {
                if (!IS_DFLY && kind == SWA && me < LATS) {  // 32 values of the token's latent: to every user's core
                    wait_for(B + S_IN, in += WS);
                    give(H_P);
                    take(H_STATS);
                    write_and_count(
                        U, [&](uint32_t u) { for (uint32_t f = 0; f < 2; ++f) noc_async_write(B + PO + f * (H32 / 2) + 64 * u, at(get_arg_val<uint32_t>(2 + u), B + ULAT + 128 * me + 64 * f), 64); },
                        [&](uint32_t u) { return at(get_arg_val<uint32_t>(2 + u), B + S_KV); });
                    stamp(B, DM0, it, 0);
                }
                wait_for(B + S_IN, in += WS);
            }
            stamp(B, DM0, it, 3);
            give(H_P);
            take(H_STATS);
            to_peers(it, P + (it & 1) * 4 * PST, PST, 3 * H16, LS3 + ((it & 1) * 16 + slot) * PST);
            stamp(B, DM0, it, 4);
            from_peers(it, P + (it & 1) * 4 * PST, PST, 3 * H16);
            stamp(B, DM0, it, 5);
            give(H_P);
        }
        take(H_STATS);
        stamp(B, DM0, it, 6);
        to_users();
        wait_for(B + S_K, ++k);
        stamp(B, DM0, it, 7);
        give(H_K);
        for (uint32_t j = 0; j < 3; ++j) {
            take(H_STATS);
            noc_async_write(B + XO + j * H16, at(hub, B + X + (3 * me + j) * H16), H16);
        }
        count_up(at(hub, B + S_XG));
        stamp(B, DM0, it, 8);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
