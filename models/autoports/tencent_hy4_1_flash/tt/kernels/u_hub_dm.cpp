// hub, data movement (NoC 1): the only sender of multicasts on the chip, the step header, the last stage of sampling.
// Args: grid corners, number of cores, lane 0
#include "u_dm.hpp"
#if HAS_DSA == 2
#include "u_dsa.hpp"
#endif
#include "u_guess.hpp"
#include "bnd.hpp"
#include "engram_loop.hpp"
using namespace d16;
using bnd::H_P; using bnd::H_STATS;
void kernel_main() {
    U_ARGS;
    U_WHO(DM0);
    const uint32_t x0 = get_arg_val<uint32_t>(0), y0 = get_arg_val<uint32_t>(1), x1 = get_arg_val<uint32_t>(2), y1 = get_arg_val<uint32_t>(3), nd = get_arg_val<uint32_t>(4),
                   lane = get_arg_val<uint32_t>(5);
    const uint64_t box = get_noc_multicast_addr(x1, y1, x0, y0, 0);  // NoC 1: from the far corner
    auto bcast = [&](uint32_t at, uint32_t len, uint32_t sem, uint32_t v, uint32_t from = 0) {  // from this core's copy (or `from`) to everyone's
        if (!from) from = at;
        volatile tt_l1_ptr uint32_t* s = L(B + S_SRC);
        noc_async_writes_flushed();
        *s = v;
        (void)*s;
        for (uint32_t o = 0; o < len; o += 8192) noc_async_write_multicast_loopback_src(B + from + o, box | (B + at + o), len - o < 8192 ? len - o : 8192, nd, true);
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
    // MoE items, attention items, messages to the owners, users' messages, inputs, logits
    uint32_t &moe = cnt[0], &att = cnt[1], &km = cnt[2], &g = cnt[3], &xg = cnt[4], &heads = cnt[5], &eng = cnt[6];
    volatile tt_l1_ptr uint32_t *h = L(B + HDR), *parm = L(B + PARM), *toks = L(B + TOK);
    auto better = [](int32_t v, int32_t w) { return (v ^ (int32_t)((uint32_t)(v >> 31) >> 1)) > (w ^ (int32_t)((uint32_t)(w >> 31) >> 1)); };
    auto pick = [&](uint32_t from, uint32_t n, uint32_t step) {  // address of the best (value, index) of n
        uint32_t b = from;
        int32_t v = L(from)[0];
        for (uint32_t i = 1; i < n; ++i) {
            const int32_t w = L(from + i * step)[0];
            if (better(w, v)) b = from + i * step, v = w;
        }
        return b;
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, ntab);
        const uint32_t kind = e[T_KIND];
        if (kind == START) {
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* mb = L(get_common_arg_val<uint32_t>(A_MBOX));
            if (mb[MB_RELOAD] != h[H_RELOAD]) {
                h[H_RELOAD] = mb[MB_RELOAD];
                h[H_FEED] = mb[MB_FEED];
                uint32_t any = 0;
                for (uint32_t u = 0; u < U; ++u) {
                    h[H_POS + u] = mb[MB_POS + u]; h[H_SLOT + u] = mb[MB_SLOT + u];
                    h[H_SEED0 + u] = mb[MB_SEED0 + u]; h[H_SEED1 + u] = mb[MB_SEED1 + u];
                    toks[u] = mb[MB_TOKEN + u];
                    const uint32_t inv = mb[MB_INVT + u], noise = mb[MB_NOISE + u];  // floats
                    any |= noise;
                    for (uint32_t c = 0; c < 16; ++c) parm[16 * u + c] = inv, parm[256 + 16 * u + c] = noise;
                }
                h[H_NOISE] = any;
            } else {
                for (uint32_t u = 0; u < U; ++u)
                    if ((int32_t)h[H_POS + u] >= 0) h[H_POS + u] = h[H_POS + u] + 1;
                h[H_FEED] = h[H_FEED] + 1;
            }
            for (uint32_t u = 0; u < U; ++u) h[H_TOKEN + u] = toks[u];
            bcast(HDR, HDR_BYTES, S_H, 2 * it + 1);
            // rotary values: a page holds [theta][cos, sin][64], which is 16 rows of faces; and the sampler's seeds
            const uint32_t table = get_common_arg_val<uint32_t>(A_ROPET);
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t pos = (int32_t)h[H_POS + u] >= 0 ? h[H_POS + u] : 0;
                for (uint32_t j = 0; j < 2; ++j) {
                    const uint32_t pg = j ? 1024 + (pos & 1023) : pos >> 10;
                    const uint64_t a = get_noc_addr_from_bank_id<true>(pg & 7, table + (pg >> 3) * 1024);
                    noc_async_read_one_packet_set_state(a, 64);
                    for (uint32_t f = 0; f < 16; ++f) noc_async_read_one_packet_with_state(a + 64 * f, B + (j ? RLO : RHI) + 1024 * f + 64 * u);
                }
                uint32_t s0, s1;
                seeds(h[H_SEED0 + u], h[H_SEED1 + u], pos + 1, s0, s1);
                for (uint32_t c = 0; c < 16; ++c) parm[512 + 16 * u + c] = s0, parm[768 + 16 * u + c] = s1;
            }
            noc_async_read_barrier();
            give(H_P);
            take(H_STATS);
            bcast(ROPE, PARM + T32 - ROPE, S_H, 2 * it + 2);
        } else if (kind == HEAD) {  // best of the chip, then of the four chips
            wait_for(B + S_BW, WS * ++heads);
            invalidate_l1_cache();
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t b = pick(B + BW + 8 * u, WS, 128);
                L(B + BEST)[2 * u] = L(b)[0];
                L(B + BEST)[2 * u + 1] = L(b)[1];
                L(B + BESTS + 128 * chip)[2 * u] = L(b)[0];
                L(B + BESTS + 128 * chip)[2 * u + 1] = L(b)[1];
            }
            (void)L(B + BEST)[31];
            noc_async_write(B + BEST, at(lane, B + LSB), 128);
            count_up(at(lane, B + LCNT + 16 * 16));
            for (uint32_t c = 0; c < 4; ++c) if (c != chip) wait_for(B + S_BEST + 16 * c, heads);
            invalidate_l1_cache();
            for (uint32_t u = 0; u < U; ++u) {
                toks[u] = L(pick(B + BESTS + 8 * u, 4, 128))[1];
                L(B + HIST)[(h[H_FEED] & 255) * U + u] = toks[u];
            }
            // unused rows go to the host as "none", and stay at a token that exists for the embedding
            for (uint32_t u = 0; u < U; ++u) L(B + TOK + 64)[u] = (int32_t)h[H_POS + u] >= 0 ? toks[u] : engram::NONE;
            const uint32_t plo = get_common_arg_val<uint32_t>(A_PLO), phi = get_common_arg_val<uint32_t>(A_PHI);
            if (plo | phi) engram::publish(B + LINE, L(B + TOK + 64), U, h[H_FEED] + 1, plo, phi);
            stamp(B, DM0, it, 0);
            continue;
        } else if (kind == ENG) {
            const uint32_t reg = EVR + EVS * e[T_SUB];
            wait_for<true>(B + reg, h[H_FEED]);
            bcast(EVB, 3072 * U, S_EV, ++eng, reg + 64);
            stamp(B, DM0, it, 1);
            wait_for(B + S_KM, g += U);
            bcast(K, 512 * U, S_K, ++km);
            stamp(B, DM0, it, 0);
        } else if (kind == MOE) {
            ++moe;
            for (uint32_t c = 0; c < 4; ++c) wait_for(B + S_LX + 16 * c, (c == chip ? 16 : 2) * moe);  // own owners, or the last packet of each lane
            stamp(B, DM0, it, 8);
            pair(SCORES, 16 * H32, S_SC, MX, 48 * H16, S_MX, moe);
            stamp(B, DM0, it, 0);
            wait_for(B + S_IDS, U * moe);
            {
                invalidate_l1_cache();
                volatile tt_l1_ptr uint32_t *uni = L(B + UNI), *b = L(B + UBITS);
                uint32_t n = 0;
                for (uint32_t j = 0; j < 16; ++j) {
                    uint32_t v = 0;
                    for (uint32_t u = 0; u < U; u += 4) v |= b[16 * u + j] | b[16 * u + 16 + j] | b[16 * u + 32 + j] | b[16 * u + 48 + j];
                    uni[j] = v;
                    uni[16 + j] = n;
                    n += bits_in(v);
                }
                uni[32] = n;
                (void)uni[32];
#if HAS_DSA == 2
                L(B + ULOG)[it % ntab] = n;  // for the tests: distinct experts of every layer in the last step
#endif
#if U_GUESS
                {
                    uint32_t j = it + 1;
                    while (entry(B, j, ntab)[T_KIND] != MOE) ++j;
                    volatile tt_l1_ptr uint16_t *to = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + guess_at(moe)),
                                                *best = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + GBEST + entry(B, j, ntab)[T_SUB] * 32);
                    for (uint32_t i = 0; i < GPLACE / 2; ++i) { const uint32_t v = best[i]; to[i] = v == 0 || v > 512 ? 0 : U_GWRONG ? ((v - 1) ^ 256) + 1 : v; }  // bounded here, so for readers and compute kernels alike
                    (void)to[GPLACE / 2 - 1];
                }
                bcast(UNI, UNI_BYTES + 2 * GPLACE, S_ID, moe);
#else
                bcast(UNI, UNI_BYTES, S_ID, moe);
#endif
                stamp(B, DM0, it, 1);
                wait_for(B + S_WTS, U * moe);
                if (n) bcast(TW, 64 * n, S_TW, moe, TWH); else bcast(TW, 64, S_TW, moe, TWH);
                stamp(B, DM0, it, 5);
                for (uint32_t i = 0; i < 16 * n; ++i) L(B + TWH)[i] = 0;
#if U_GUESS
                {  // the experts take 200 us and more: time to count
                    const uint32_t sub = entry(B, it, ntab)[T_SUB];
                    volatile tt_l1_ptr uint16_t *s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + GSCORE + sub * 1024),
                                                *g = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + guess_at(moe - 1)), *to = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + GBEST + sub * 32);
                    uint32_t hits = 0, given = 0;
                    for (uint32_t k = 0; k < GN; ++k) given += g[k] != 0, hits += g[k] && (uni[(g[k] - 1u) >> 5] >> ((g[k] - 1u) & 31) & 1);
                    L(B + GHITS)[it % ntab] = hits;
                    volatile tt_l1_ptr uint32_t* sum = L(B + GSUM);
                    sum[0] = sum[0] + hits; sum[1] = sum[1] + given - hits; sum[2] = sum[2] + (given == 0); sum[3] = sum[3] + 1;
                    for (uint32_t i = 0; i < 512; ++i) { const uint32_t v = s[i]; s[i] = v - (v >> 4); }
                    for (uint32_t u = 0; u < U; ++u)
                        for (uint32_t j = 0; j < 16; ++j)
                            for (uint32_t v = b[16 * u + j]; v; v &= v - 1) { const uint32_t i = 32 * j + __builtin_ctz(v); s[i] = s[i] + 128; }
                    uint32_t best[GN], m = 0;  // score << 16 | id + 1, falling
                    for (uint32_t i = 0; i < 512; ++i) {
                        const uint32_t v = s[i];
                        if (v == 0 || (m == GN && v <= best[GN - 1] >> 16)) continue;
                        uint32_t k = m < GN ? m++ : GN - 1;
                        for (; k && best[k - 1] >> 16 < v; --k) best[k] = best[k - 1];
                        best[k] = v << 16 | (i + 1);
                    }
                    for (uint32_t k = 0; k < GN; ++k) to[k] = k < m ? best[k] & 0xFFFF : 0;
                }
#endif
            }
            wait_for(B + S_MSG, 6 * moe);
            bcast(MS, 12 * H16, S_MS, moe);
            stamp(B, DM0, it, 2);
        } else if (kind == SWA || kind == DSA) {
            ++att;
            wait_for(B + S_QIN, WS * att);
            if (kind == DSA) {  // the W cores norm the query themselves: scores of the index need it before they are compared
                wait_for(B + S_QF, U);
                *L(B + S_QF) = 0;
                pair(QF, 1024, S_NONE, Q, 32 * H16, S_Q, att);  // QF arrives before the query, whose count tells of both
            } else {
                bcast(Q, 32 * H16, S_Q, att);
            }
            stamp(B, DM0, it, 0);
        }
        wait_for(B + S_KM, g += U);
        stamp(B, DM0, it, 3);
        bcast(K, 512 * U, S_K, ++km);
        stamp(B, DM0, it, 6);
        wait_for(B + S_XG, xg += OWN);
        stamp(B, DM0, it, 4);
        bcast(X, 96 * H16, S_X, it + 2);
#if HAS_DSA == 2
        L(B + ULOG + 512)[it % ntab] = get_timestamp_32b();  // and when the next item could start
#endif
        stamp(B, DM0, it, 7);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
