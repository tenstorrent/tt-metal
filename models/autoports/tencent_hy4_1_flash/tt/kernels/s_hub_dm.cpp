// hub, data movement (NoC 1): the only sender of multicasts on the chip, the step header, the last stage of sampling.
// Args: grid corners, number of cores, lane 0
#include "s_dm.hpp"
#include "bnd.hpp"
#include "engram_loop.hpp"
using namespace sv;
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
    // rows [first, last): the best of the chip, then of the four chips, to toks
    auto choose = [&](uint32_t first, uint32_t last) {
        wait_for(B + S_BW, WS * ++heads);
        invalidate_l1_cache();
        for (uint32_t u = first; u < last; ++u) {
            const uint32_t b = pick(B + BW + 8 * u, WS, 128);
            L(B + BEST)[2 * u] = L(b)[0];
            L(B + BEST)[2 * u + 1] = L(b)[1];
            L(B + BESTS + 128 * chip)[2 * u] = L(b)[0];
            L(B + BESTS + 128 * chip)[2 * u + 1] = L(b)[1];
        }
        (void)L(B + BEST)[2 * last - 1];
        noc_async_write(B + BEST, at(lane, B + LSB), 128);
        count_up(at(lane, B + LCNT + 16 * 16));
        for (uint32_t c = 0; c < 4; ++c) if (c != chip) wait_for(B + S_BEST + 16 * c, heads);
        invalidate_l1_cache();
        for (uint32_t u = first; u < last; ++u) toks[u] = L(pick(B + BESTS + 8 * u, 4, 128))[1];
    };
#ifdef DFLY
    uint32_t fl = L(B + FCN)[0], fe = L(B + FCN)[1];  // times that all W cores have reported to S_FLI, steps of the chain
#endif
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, tab0);
        const uint32_t kind = e[T_KIND];
        if (kind == START || kind == FSTART) {
#ifdef DFLY
            // accept: row i of the pass has read the right tokens if its token is the result of the row before it. The last such row's result is the anchor
            uint32_t acc = 0;
            while (acc + 1 < U && (int32_t)h[H_POS + acc + 1] >= 0 && h[H_TOKEN + acc + 1] == toks[acc]) ++acc;
            const uint32_t p = h[H_POS + acc] + 1;
            toks[0] = toks[acc];
            for (uint32_t u = 0; u < U; ++u) {
                h[H_POS + u] = u < FROWS ? p + u : 0xFFFFFFFF;
                h[H_SLOT + u] = h[H_SLOT]; h[H_SEED0 + u] = h[H_SEED0]; h[H_SEED1 + u] = h[H_SEED1];
                if (u) toks[u] = MASK_ID;
                const uint32_t inv = parm[0], noise = parm[256];
                for (uint32_t c = 0; c < 16; ++c) parm[16 * u + c] = inv, parm[256 + 16 * u + c] = noise;
            }
            h[H_ACC] = acc;
            h[H_PREV2] = acc ? h[H_TOKEN + acc - 1] : h[H_PREV];
            h[H_PREV] = h[H_TOKEN + acc];
#else
            noc_async_read(get_noc_addr_from_bank_id<true>(0, get_common_arg_val<uint32_t>(A_MBOX)), B + MBL, 4 * MB_WORDS);
            noc_async_read_barrier();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* mb = L(B + MBL);
            if (mb[MB_RELOAD] != h[H_RELOAD]) {
                h[H_RELOAD] = mb[MB_RELOAD];
                h[H_FEED] = mb[MB_FEED];
                h[H_PREV] = mb[MB_PREV];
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
            } else if (h[H_NEXT]) {  // the drafter has laid out the rows
                for (uint32_t u = 0; u < U; ++u) toks[u] = h[H_TOKEN + u];
                h[H_FEED] = h[H_FEED] + 1;
            } else {
                for (uint32_t u = 0; u < U; ++u)
                    if ((int32_t)h[H_POS + u] >= 0) h[H_POS + u] = h[H_POS + u] + 1;
                h[H_FEED] = h[H_FEED] + 1;
            }
            h[H_NEXT] = 0;
            h[H_DRAFTS] = mb[MB_DRAFTS];
            if (mb[MB_LIMIT])
                for (uint32_t u = 0; u < U; ++u) if ((int32_t)h[H_POS + u] >= (int32_t)mb[MB_LIMIT]) h[H_POS + u] = 0xFFFFFFFF;
#endif
            for (uint32_t u = 0; u < U; ++u) h[H_TOKEN + u] = toks[u];
            bcast(HDR, HDR_BYTES, S_H, 2 * it + 1);
            // rotary values: a page holds [theta][cos, sin][64], which is a row in each of 16 faces of 8 x 16; and the sampler's seeds
            const uint32_t table = get_common_arg_val<uint32_t>(A_ROPET);
            for (uint32_t u = 0; u < U; ++u) {
                const uint32_t pos = (int32_t)h[H_POS + u] >= 0 ? h[H_POS + u] : 0;
                for (uint32_t j = 0; j < 2; ++j) {
                    const uint32_t pg = j ? 1024 + (pos & 1023) : pos >> 10;
                    const uint64_t a = get_noc_addr_from_bank_id<true>(pg & 7, table + (pg >> 3) * 1024);
                    noc_async_read_one_packet_set_state(a, 64);
                    for (uint32_t f = 0; f < 16; ++f) noc_async_read_one_packet_with_state(a + 64 * f, B + (j ? RLO : RHI) + 512 * f + 64 * u);
                }
                uint32_t s0, s1;
                seeds(h[H_SEED0 + u], h[H_SEED1 + u], pos + 1, s0, s1);
                for (uint32_t c = 0; c < 16; ++c) parm[512 + 16 * u + c] = s0, parm[768 + 16 * u + c] = s1;
            }
            noc_async_read_barrier();
            give(H_P);
            take(H_STATS);
            bcast(ROPE, PARM + T32 - ROPE, S_H, 2 * it + 2);
        } else if (!IS_DFLY && kind == HEAD) {  // best of the chip, then of the four chips
            choose(0, U);
            for (uint32_t u = 0; u < U; ++u) L(B + HIST)[(h[H_FEED] & 255) * 16 + u] = toks[u];
            // unused rows go to the host as "none", and stay at a token that exists for the embedding
            for (uint32_t u = 0; u < U; ++u) L(B + TOK + 64)[u] = (int32_t)h[H_POS + u] >= 0 ? toks[u] : engram::NONE;
            const uint32_t plo = get_common_arg_val<uint32_t>(A_PLO), phi = get_common_arg_val<uint32_t>(A_PHI);
            if ((plo | phi) && !h[H_DRAFTS]) engram::publish(B + LINE, L(B + TOK + 64), U, h[H_FEED] + 1, plo, phi);
            stamp(B, DM0, it, 0);
            continue;
#ifdef DFLY
        } else if (kind == FHEAD) {
            wait_for(B + S_FLI, WS * ++fl);  // the W cores have used X
            continue;
        } else if (kind == FCHAIN) {
            const uint32_t drafts = h[H_DRAFTS], p = h[H_POS];
            uint32_t last = h[H_TOKEN];
            for (uint32_t i = 0; i < drafts; ++i) {
                // the last token's embedding, a page of 192 pieces of 16 values, as row i of 96 row tiles, and its 1 / rms behind them
                noc_async_read(get_noc_addr_from_bank_id<true>(last & 7, e[T_EXPERTS] + (last >> 3) * 6144), B + FEM, 6144);
                const uint32_t pg = last >> 10;
                const uint64_t rt = get_noc_addr_from_bank_id<true>(pg & 7, e[T_BIG] + (pg >> 3) * 4096);
                const uint32_t in = (last & 1023) * 4;
                noc_async_read(rt + (in & ~63u), B + FRC, 64);
                noc_async_read_barrier();
                invalidate_l1_cache();
                noc_async_write_one_packet_set_state(get_noc_addr(B + FEB), 32);
                for (uint32_t c = 0; c < 192; ++c) noc_async_write_one_packet_with_state(B + FEM + 32 * c, B + FEB + H16 / 2 * c + 32 * i);
                noc_async_write_barrier();
                volatile tt_l1_ptr uint32_t* fr = L(B + FEB + 96 * H16 + 64 * i);
                const uint32_t v = L(B + FRC)[(in & 63) >> 2];
                for (uint32_t c = 0; c < 16; ++c) fr[c] = v;
                (void)fr[15];
                bcast(FE, 96 * H16 + H32, S_FE, ++fe, FEB);
                wait_for(B + S_FLI, WS * ++fl);
                give(H_P);
                take(H_STATS);  // the chip's sum of the 128 values
                noc_async_write(B + FLS, at(lane, B + FLL), 512);
                noc_async_write(B + FLS, get_noc_addr(B + FL4 + 512 * chip), 512);
                noc_async_write_barrier();
                count_up(at(lane, B + LCNT + 16 * 16));
                for (uint32_t c = 0; c < 4; ++c) if (c != chip) wait_for(B + S_FLO + 16 * c, fe);
                give(H_P);
                take(H_STATS);  // the chips' sum times the scale
                invalidate_l1_cache();
                volatile tt_l1_ptr uint16_t* lp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + FLP);
                for (uint32_t k = 0; k < 8; ++k) {  // row i of four row tiles bf16; the other rows add nothing to the logits
                    for (uint32_t c = 0; c < 16; ++c) {
                        if (i) lp[k * 128 + (i - 1) * 16 + c] = 0;
                        lp[k * 128 + i * 16 + c] = (L(B + FLT)[k * 16 + c] + 0x8000) >> 16;
                    }
                }
                (void)lp[7 * 128 + i * 16 + 15];
                bcast(FLB, 4 * H16, S_FLB, fe, FLP);
                if (i + 1 == drafts)
                    for (uint32_t k = 0; k < 8; ++k)
                        for (uint32_t c = 0; c < 16; ++c) lp[k * 128 + i * 16 + c] = 0;
                choose(i, i + 1);
                last = toks[i];
                stamp(B, DM0, it, i);
            }
            // the rows of the next pass: the anchor and its drafts
            for (uint32_t u = 1; u < U; ++u) {
                h[H_POS + u] = u <= drafts ? p + u : 0xFFFFFFFF;
                h[H_TOKEN + u] = u <= drafts ? toks[u - 1] : 0;
            }
            h[H_NEXT] = 1;
            volatile tt_l1_ptr uint32_t* t = L(B + TOK + 64);
            for (uint32_t u = 0; u < 16; ++u) t[u] = engram::NONE;
            t[0] = h[H_PREV2], t[1] = h[H_PREV], t[2] = h[H_TOKEN];
            for (uint32_t u = 0; u < drafts; ++u) t[3 + u] = toks[u];
            t[L_ACC] = h[H_ACC], t[L_POS] = p & 0xFFFF;
            const uint32_t plo = get_common_arg_val<uint32_t>(A_PLO), phi = get_common_arg_val<uint32_t>(A_PHI);
            if (plo | phi) engram::publish(B + LINE, t, 16, h[H_FEED] + 1, plo, phi);
            continue;
#endif
        } else if (!IS_DFLY && kind == ENG) {
            const uint32_t reg = EVR + EVS * e[T_SUB];
            wait_for<true>(B + reg, h[H_FEED]);
            bcast(EVB, 3072 * 16, S_EV, ++eng, reg + 64);
            stamp(B, DM0, it, 1);
            wait_for(B + S_KM, g += U);
            bcast(K, 512 * U, S_K, ++km);
            stamp(B, DM0, it, 0);
        } else if (!IS_DFLY && kind == MOE) {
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
                bcast(UNI, UNI_BYTES, S_ID, moe);
                stamp(B, DM0, it, 1);
                wait_for(B + S_WTS, U * moe);
                if (n) bcast(TW, 64 * n, S_TW, moe, TWH); else bcast(TW, 64, S_TW, moe, TWH);
                stamp(B, DM0, it, 5);
                for (uint32_t i = 0; i < 16 * n; ++i) L(B + TWH)[i] = 0;
            }
            wait_for(B + S_MSG, 6 * moe);
            bcast(MS, 12 * H16, S_MS, moe);
            stamp(B, DM0, it, 2);
        } else if (kind == SWA || is_sparse(kind)) {
            ++att;
            wait_for(B + S_QIN, WS * att);
            if (is_sparse(kind)) {  // the W cores norm the query themselves: scores of the index need it before they are compared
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
        stamp(B, DM0, it, 7);
    }
    noc_async_full_barrier();
#ifdef DFLY
    L(B + FCN)[0] = fl, L(B + FCN)[1] = fe;
#endif
    cnt.save(items);
}
