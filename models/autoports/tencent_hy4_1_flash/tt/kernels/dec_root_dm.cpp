// root, data movement (NoC 1): the only sender of multicasts on the chip. Args: grid corners, number of cores
#include "dec_dm.hpp"
#include "bnd.hpp"
#include "engram_loop.hpp"
using namespace dec;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS; using bnd::word_of;
using bnd::PL_AA; using bnd::PL_BASE; using bnd::PL_FD; using bnd::PL_K; using bnd::PL_M; using bnd::PL_OO; using bnd::PL_POST; using bnd::PL_POST2; using bnd::PL_SA; using bnd::PL_SCALE; using bnd::PL_U;
// n consecutive words to the first values of planes p...: all loads first, a load's result takes several cycles
template <uint32_t... p>
inline void lay(volatile tt_l1_ptr uint32_t* t, const volatile tt_l1_ptr uint32_t* s) {
    constexpr uint32_t n = sizeof...(p), at[n] = {word_of(p)...};
    const uint32_t v0 = s[0], v1 = s[1], v2 = n > 2 ? s[2] : 0, v3 = n > 3 ? s[3] : 0, v4 = n > 4 ? s[4] : 0;
    t[at[0]] = v0; t[at[1]] = v1;
    if constexpr (n > 2) t[at[2]] = v2;
    if constexpr (n > 3) t[at[3]] = v3;
    if constexpr (n > 4) t[at[4]] = v4;
}
template <uint32_t p>
inline void lay8(volatile tt_l1_ptr uint32_t* t, const volatile tt_l1_ptr uint32_t* s) {
    lay<p, p + 1, p + 2, p + 3>(t, s);
    lay<p + 4, p + 5, p + 6, p + 7>(t, s + 4);
}
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    const uint32_t x0 = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2), y1 = get_arg_val<uint32_t>(3), nd = get_arg_val<uint32_t>(4);
    const uint64_t box = get_noc_multicast_addr(x1, y1, x0, y0, 0);  // NoC 1: from the far corner
    auto bcast = [&](uint32_t from, uint32_t to, uint32_t len, uint32_t sem, uint32_t v) {
        volatile tt_l1_ptr uint32_t* s = L(B + S_SRC);
        noc_async_writes_flushed();
        *s = v;
        (void)*s;
        for (uint32_t o = 0; o < len; o += 8192) noc_async_write_multicast_loopback_src(B + from + o, box | (B + to + o), len - o < 8192 ? len - o : 8192, nd, true);
        noc_async_write_multicast_loopback_src(B + S_SRC, box | (B + sem), 4, nd, false);
        noc_async_writes_flushed();
    };
    // two multicasts back to back as one linked train, both flags = v: the second must not start on its own while the first is under way
    // (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE; table: multicasts.md).
    // Nothing else leaves this NIU in between: this is the core's only RISC on NoC 1 and only issues these commands here
    auto pair = [&](uint32_t a, uint32_t na, uint32_t sa, uint32_t b, uint32_t nb, uint32_t sb, uint32_t v) {
        volatile tt_l1_ptr uint32_t* s = L(B + S_SRC);
        noc_async_writes_flushed();
        *s = v;
        (void)*s;
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_reg_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_at_cmd_buf));
        auto part = [&](uint32_t at, uint32_t len, uint32_t sem, bool more) {
            for (uint32_t o = 0; o < len; o += 8192) noc_async_write_multicast_loopback_src(B + at + o, box | (B + at + o), len - o < 8192 ? len - o : 8192, nd, true);
            noc_async_write_multicast_loopback_src(B + S_SRC, box | (B + sem), 4, nd, more);
        };
        part(a, na, sa, true);
        part(b, nb, sb, false);
        noc_async_writes_flushed();
    };
    // MoE items, attention items, boundaries' sums, messages to the owners, inputs, logits; ex: fabric exchanges
    uint32_t &moe = cnt[0], &att = cnt[1], &g = cnt[2], &km = cnt[3], &xg = cnt[4], &heads = cnt[5], &ex = cnt[6];
#ifdef DEC_LOG  // tests/test_gap.py: when each of the last 96 items had all it waits for (START: began), and its end; in the free 16 KB behind HIST
#define ITEM_LOG(k) L(B + HIST + 4096)[it % 96 * 2 + (k)] = get_timestamp_32b()
#else
#define ITEM_LOG(k) (void)0
#endif
#ifdef ENG_EARLY
    // The rows of an engram layer go to the W cores in the item before, as soon as the host's flag shows them: the projections are then made
    // while that item is summed up. If they are late, they go in the layer's own item. True: item it + 1 still waits for its rows
    uint32_t rows_of = item0;  // the engram item whose rows are out (an item before the next one: none)
    auto early = [&](uint32_t it) {
        if (rows_of == it + 1 || it + 1 >= item0 + items) return false;
        volatile tt_l1_ptr uint32_t* e = entry(B, it + 1, ntab);
        if (e[T_KIND] != ENG) return false;
        const uint32_t reg = EVR + EVS * e[T_SUB], feed = L(B + HDR)[H_FEED];
#ifdef ENG_LATE  // tests: every other step the late way
        if (feed & 1) return false;
#endif
        invalidate_l1_cache();
        if (!reached(B + reg, feed)) return true;
        bcast(reg + 64, evw_at(e[T_SUB]) + 64, 3072, evw_at(e[T_SUB]), *L(B + reg));
        rows_of = it + 1;
        return false;
    };
#endif
    volatile tt_l1_ptr uint32_t *t = L(B + T), *o = L(B + O), *gs = L(B + GS), *fs = L(B + FS);
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, ntab);
        const uint32_t kind = e[T_KIND];
        if (kind != HEAD) ex += kind == START ? 0 : kind == ENG ? 5 : kind == MOE ? 3 : 1;
#ifdef Q_XCHG
        if (kind == SWA || kind == DSA) ++ex;
#endif
#ifdef ENG_EARLY
        early(it);
#endif
        if (kind == START) {  // the token's row of the embedding table, to all owners
            stamp(B, DM0, it, 8);
            ITEM_LOG(0);
#ifdef DEC_LOG
            L(B + HIST + 5120)[it / ntab & 255] = get_timestamp_32b();  // and when each of the last 256 steps began
#endif
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t *h = L(B + HDR), *mb = L(get_common_arg_val<uint32_t>(A_MBOX));
            if (mb[MB_RELOAD] != h[H_RELOAD]) {
                h[H_RELOAD] = mb[MB_RELOAD];
                h[H_POS] = mb[MB_POS]; h[H_FEED] = mb[MB_FEED]; h[H_SLOT] = mb[MB_SLOT];
                h[H_INVT] = mb[MB_INVT]; h[H_NOISE] = mb[MB_NOISE]; h[H_SEED0] = mb[MB_SEED0]; h[H_SEED1] = mb[MB_SEED1];
                *L(B + TOK) = mb[MB_TOKEN];
            } else {
                h[H_POS] = h[H_POS] + 1;
                h[H_FEED] = h[H_FEED] + 1;
            }
            const uint32_t tok = *L(B + TOK), pos = h[H_POS], table = get_common_arg_val<uint32_t>(A_ROPET);
            noc_async_read(get_noc_addr_from_bank_id<true>(tok & 7, e[T_EXPERTS] + (tok >> 3) * 6144), B + X, 6144);
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t pg = j ? 1024 + (pos & 1023) : pos >> 10;
                noc_async_read(get_noc_addr_from_bank_id<true>(pg & 7, table + (pg >> 3) * 1024), B + RT + j * 1024, 1024);
            }
            uint32_t s0, s1;
            seeds(h[H_SEED0], h[H_SEED1], pos + 1, s0, s1);
            h[H_S0] = s0; h[H_S1] = s1;
            noc_async_read_barrier();
            give(H_P);
            take(H_STATS);
            pair(HDR, 64 + 1024, S_H, X, 6144, S_X, it + 1);
            stamp(B, DM0, it, 9);
        } else if (kind == HEAD) {  // best of the chip, then of the four chips
            wait_for(B + S_BW, WS * ++heads);
            ITEM_LOG(0);
            invalidate_l1_cache();
            auto better = [](int32_t v, int32_t w) { return (v ^ (int32_t)((uint32_t)(v >> 31) >> 1)) > (w ^ (int32_t)((uint32_t)(w >> 31) >> 1)); };
            auto pick = [&](uint32_t from, uint32_t n, uint32_t step) {
                uint32_t b = 0;
                for (uint32_t i = 1; i < n; ++i)
                    if (better(L(from + i * step)[0], L(from + b * step)[0])) b = i;
                return from + b * step;
            };
            const uint32_t b = pick(B + BW, WS, 16);
            L(B + BEST)[0] = L(b)[0];
            L(B + BEST)[1] = L(b)[1];
            const uint32_t lane = get_arg_val<uint32_t>(5);
            noc_async_write(B + BEST, at(lane, B + LS + (ex % GENS * 4 + chip) * PKT), 16);
            count_up(at(lane, B + S_O));
            wait_for(B + S_BEST, 4 * heads);
            invalidate_l1_cache();
            *L(B + TOK) = L(pick(B + BESTS, 4, 16))[1];
            L(B + HIST)[L(B + HDR)[H_FEED] & 1023] = *L(B + TOK);
            const uint32_t plo = get_common_arg_val<uint32_t>(A_PLO), phi = get_common_arg_val<uint32_t>(A_PHI);
            if (plo | phi) engram::publish(B + LINE, L(B + TOK), 1, L(B + HDR)[H_FEED] + 1, plo, phi);
            stamp(B, DM0, it, 0);
            ITEM_LOG(1);
            ++ex;
            continue;
        }
        for (uint32_t i = 0; i < 10; ++i) t[word_of((i < 8 ? PL_BASE : PL_SCALE - 8) + i)] = L(B + HCB + e[T_CONST] * 64)[i];
        if (kind == ENG) {
            const uint32_t reg = EVR + EVS * e[T_SUB], feed = L(B + HDR)[H_FEED];
#ifdef ENG_EARLY
            ++L(B + HIST + 8192)[rows_of == it];  // tests/test_one_ab.py: sent here, sent early
            if (rows_of != it)
#endif
            {
            wait_for<true>(B + reg, feed);
            bcast(reg + 64, evw_at(e[T_SUB]) + 64, 3072, evw_at(e[T_SUB]), *L(B + reg));
            }
            wait_for(B + S_G, g += OWNERS);
            give(H_P);
            take(H_STATS);
            bcast(O, K, 1536, S_K, ++km);
            stamp(B, DM0, it, 0);
        } else if (kind == MOE) {
            ++moe;
            wait_for(B + S_LX, 8 * moe);
            bcast(LX, MX, 3072, S_MX, moe);
            stamp(B, DM0, it, 0);
            wait_for(B + S_IDS, moe);
            bcast(IDSRC, ID, 96, S_ID, moe);
#ifdef ENG_EARLY
            early(it);
#endif
            stamp(B, DM0, it, 1);
            wait_for(B + S_MSG, 6 * moe);
            bcast(MSG, MS, 768, S_MS, moe);
            stamp(B, DM0, it, 2);
        } else if (kind == SWA || kind == DSA) {
            ++att;
#ifdef Q_XCHG
            wait_for(B + S_QIN, 4 * att);
#else
            wait_for(B + S_QIN, WS * att);
#endif
            give(H_P);
            take(H_STATS);
            bcast(Q, Q, 2048, S_Q, att);
            stamp(B, DM0, it, 0);
        }
#ifdef ENG_EARLY  // not longer than 100 us in this loop: the wait behind it has the test's limit
        for (const uint32_t t0 = get_timestamp_32b(); early(it) && !reached(B + S_G, g + OWNERS) && get_timestamp_32b() - t0 < 135000;);
#endif
        wait_for(B + S_G, g += OWNERS);
        stamp(B, DM0, it, 3);
        if (kind != START) ITEM_LOG(0);
        give(H_P);
        take(H_STATS);
        stamp(B, DM0, it, 4);
        invalidate_l1_cache();
        lay<0, 1, 2, 3, PL_SA>(t, gs);
        lay<4, 5, 6, 7, PL_SA + 1>(t, gs + 16);
        lay<8, 9, 10, 11, PL_SA + 2>(t, gs + 32);
        lay<12, 13, 14, 15, PL_SA + 3>(t, gs + 48);
        lay<PL_AA, PL_OO>(t, gs + 8);
        lay8<PL_M>(t, fs);
        lay8<PL_M + 8>(t, fs + 8);
        lay8<PL_M + 16>(t, fs + 256);
        lay8<PL_M + 24>(t, fs + 264);
        lay8<PL_FD>(t, fs + 16);
        lay8<PL_FD + 8>(t, fs + 24);
        lay8<PL_FD + 16>(t, fs + 272);
        lay8<PL_FD + 24>(t, fs + 280);
        (void)t[word_of(PL_FD + 31)];
        give(H_K);
        take(H_STATS);
        stamp(B, DM0, it, 5);
        bcast(O, K, 1536, S_K, ++km);
        stamp(B, DM0, it, 6);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) t[word_of(PL_POST + i)] = o[word_of(4 + i)];
        wait_for(B + S_XG, xg += OWNERS);
        bcast(X, X, 6144, S_X, it + 2);
        stamp(B, DM0, it, 7);
        ITEM_LOG(1);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
