// root, data movement (NoC 1): the only sender of multicasts on the chip. Args: grid corners, number of cores
#include "dec_dm.hpp"
#include "bnd.hpp"
#include "engram_loop.hpp"
using namespace dec;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS; using bnd::word_of;
using bnd::PL_AA; using bnd::PL_BASE; using bnd::PL_FD; using bnd::PL_K; using bnd::PL_M; using bnd::PL_OO; using bnd::PL_POST; using bnd::PL_POST2; using bnd::PL_SA; using bnd::PL_SCALE; using bnd::PL_U;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(DM0);
    const uint32_t x0 = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2), y1 = get_arg_val<uint32_t>(3), nd = get_arg_val<uint32_t>(4);
    const uint64_t box = get_noc_multicast_addr(x1, y1, x0, y0, 0);  // NoC 1: from the far corner
    auto bcast = [&](uint32_t from, uint32_t to, uint32_t len, uint32_t sem, uint32_t v) {
        volatile tt_l1_ptr uint32_t* s = L(B + S_SRC);
        noc_async_writes_flushed();
        *s = v;
        for (uint32_t o = 0; o < len; o += 8192) noc_async_write_multicast_loopback_src(B + from + o, box | (B + to + o), len - o < 8192 ? len - o : 8192, nd, true);
        noc_async_write_multicast_loopback_src(B + S_SRC, box | (B + sem), 4, nd, false);
        noc_async_writes_flushed();
    };
    // MoE items, attention items, boundaries' sums, messages to the owners, inputs, logits; ex: fabric exchanges
    uint32_t &moe = cnt[0], &att = cnt[1], &g = cnt[2], &km = cnt[3], &xg = cnt[4], &heads = cnt[5], &ex = cnt[6];
    volatile tt_l1_ptr uint32_t *t = L(B + T), *o = L(B + O), *k = L(B + K), *gs = L(B + GS), *fs = L(B + FS);
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, ntab);
        const uint32_t kind = e[T_KIND];
        if (kind != HEAD) ex += kind == START ? 0 : kind == ENG ? 5 : kind == MOE ? 3 : 1;
        if (kind == START) {  // the token's row of the embedding table, to all owners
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
            bcast(HDR, HDR, 64 + 1024, S_H, it + 1);
            bcast(X, X, 6144, S_X, it + 1);
        } else if (kind == HEAD) {  // best of the chip, then of the four chips
            wait_for(B + S_BW, WS * ++heads);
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
            noc_semaphore_inc(at(lane, B + S_O), 1);
            wait_for(B + S_BEST, 4 * heads);
            invalidate_l1_cache();
            *L(B + TOK) = L(pick(B + BESTS, 4, 16))[1];
            L(B + HIST)[L(B + HDR)[H_FEED] & 1023] = *L(B + TOK);
            const uint32_t plo = get_common_arg_val<uint32_t>(A_PLO), phi = get_common_arg_val<uint32_t>(A_PHI);
            if (plo | phi) engram::publish(B + LINE, L(B + TOK), 1, L(B + HDR)[H_FEED] + 1, plo, phi);
            stamp(B, DM0, it, 0);
            ++ex;
            continue;
        }
        for (uint32_t i = 0; i < 10; ++i) t[word_of((i < 8 ? PL_BASE : PL_SCALE - 8) + i)] = L(B + HCB + e[T_CONST] * 64)[i];
        if (kind == ENG) {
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
            stamp(B, DM0, it, 1);
            wait_for(B + S_MSG, 6 * moe);
            bcast(MSG, MS, 768, S_MS, moe);
            stamp(B, DM0, it, 2);
        } else if (kind == SWA || kind == DSA) {
            ++att;
            wait_for(B + S_QIN, WS * att);
            give(H_P);
            take(H_STATS);
            bcast(Q, Q, 2048, S_Q, att);
            stamp(B, DM0, it, 0);
        }
        wait_for(B + S_G, g += OWNERS);
        stamp(B, DM0, it, 3);
        give(H_P);
        take(H_STATS);
        stamp(B, DM0, it, 4);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) {
            for (uint32_t j = 0; j < 4; ++j) t[word_of(4 * i + j)] = gs[16 * i + j];
            t[word_of(PL_SA + i)] = gs[16 * i + 4];
        }
        t[word_of(PL_AA)] = gs[8];
        t[word_of(PL_OO)] = gs[9];
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t w = c < 16 ? c : 256 + c - 16;
            t[word_of(PL_M + c)] = fs[w];
            t[word_of(PL_FD + c)] = fs[w + 16];
        }
        give(H_K);
        take(H_STATS);
        stamp(B, DM0, it, 5);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t u = o[word_of(PL_U + i - 96)], q = o[word_of(PL_K + i - 96)];
            for (uint32_t c = 0; c < 16; ++c) {
                k[16 * i + c] = u;
                k[256 + 16 * i + c] = u;
                k[64 + 16 * i + c] = q;
                k[320 + 16 * i + c] = q;
            }
        }
        bcast(K, K, 1536, S_K, ++km);
        stamp(B, DM0, it, 6);
        for (uint32_t i = 0; i < 4; ++i) t[word_of(PL_POST + i)] = o[word_of(PL_POST2 + i - 96)];
        wait_for(B + S_XG, xg += OWNERS);
        bcast(X, X, 6144, S_X, it + 2);
        stamp(B, DM0, it, 7);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
