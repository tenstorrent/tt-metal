// user core, data movement (NoC 1): one user's routing (the 16 best of 512 scores) and scalars of every boundary. Args: user, its K core
#if HAS_DSA == 2
#pragma GCC optimize("Os")  // the core's kernels must fit the kernel buffer (70,704 B)
#endif
#include "u_best.hpp"
#include "bnd.hpp"
#if HAS_DSA == 2
#include "u_att_in.hpp"
#endif
using namespace d16;
using bnd::H_K; using bnd::H_P; using bnd::H_STATS; using bnd::word_of;
using bnd::PL_AA; using bnd::PL_BASE; using bnd::PL_FD;  using bnd::PL_M; using bnd::PL_OO; using bnd::PL_POST; using bnd::PL_SA; using bnd::PL_SCALE;
// n consecutive words to the first values of planes p...: all loads first, a load's result takes several cycles
template <uint32_t... p>
inline void lay(volatile tt_l1_ptr uint32_t* t, const volatile tt_l1_ptr uint32_t* s) {
    constexpr uint32_t at[4] = {word_of(p)...};
    const uint32_t v0 = s[0], v1 = s[1], v2 = s[2], v3 = s[3];
    t[at[0]] = v0; t[at[1]] = v1; t[at[2]] = v2; t[at[3]] = v3;
}
template <uint32_t p>
inline void lay8(volatile tt_l1_ptr uint32_t* t, const volatile tt_l1_ptr uint32_t* s) {
    lay<p, p + 1, p + 2, p + 3>(t, s);
    lay<p + 4, p + 5, p + 6, p + 7>(t, s + 4);
}
void kernel_main() {
    U_ARGS;
    U_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), hub = get_common_arg_val<uint32_t>(A_HUB);
    uint32_t &moe = cnt[0], &g = cnt[1], &kv = cnt[2], &qs = cnt[3], &sparse = cnt[4];
    (void)sparse;
    volatile tt_l1_ptr uint32_t *t = L(B + UT), *o = L(B + UO), *gs = L(B + GS);
    auto send_k = [&](uint32_t from) {  // 512 B of the owners' message
        noc_async_write(B + from, at(hub, B + K + 512 * me), 512);
        count_up(at(hub, B + S_KM));
    };
#if HAS_DSA == 2
    auto sub_of = [&](uint32_t it) {  // number of a sparse layer among them
        uint32_t n = 0;
        for (uint32_t i = 0; i < it % ntab; ++i) n += entry(B, i, ntab)[T_KIND] == DSA;
        return n;
    };
#endif
#if HAS_DSA == 2
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
#endif
    for (uint32_t it = item0; it < item0 + items; ++it) {
        volatile tt_l1_ptr uint32_t* e = entry(B, it, ntab);
        const uint32_t kind = e[T_KIND];
        if (kind == HEAD) continue;
        for (uint32_t i = 0; i < 10; ++i) t[word_of((i < 8 ? PL_BASE : PL_SCALE - 8) + i)] = L(B + HCB + e[T_CONST] * 64)[i];
        if (kind == ENG) {
            wait_for(B + S_G, g += OWN);
            give(H_P);
            take(H_STATS);
            send_k(UO);
        } else if (kind == SWA) {  // the token's row for the K core
            for (uint32_t j = 0; j < 2; ++j)
                for (uint32_t f = 0; f < 4; ++f) noc_async_write(B + ROPE + j * T32 + f * 1024 + 64 * me, get_noc_addr(B + UROT + 256 * j + 64 * f), 64);
            noc_async_write_barrier();
            wait_for(B + S_KV, kv += LATS);
            wait_for(B + S_QS, WS * ++qs);
            stamp(B, DM0, it, 0);
            give(H_P);
            take(H_STATS);
            const uint32_t k = get_arg_val<uint32_t>(1);
            noc_async_write(B + UTOK, at(k, B + KTOK), KTOKEN);
            noc_async_write(B + UQK, at(k, B + KTOK + KTOKEN), 16);
            count_up(at(k, B + S_KTOK));
            stamp(B, DM0, it, 1);
        } else if (kind == DSA) {  // 1 / rms of the query, a row of equal values
            wait_for(B + S_QS, WS * ++qs);
            give(H_P);
            take(H_STATS);
            noc_async_write(B + UQK, at(hub, B + QF + 64 * me), 64);
            count_up(at(hub, B + S_QF));
#if HAS_DSA == 2
            ++sparse;
            kv += LATD;
            auto wcore = [](uint32_t h) { return get_arg_val<uint32_t>(4 + h); };
            const uint32_t lanes[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
            const uint32_t pos = L(B + HDR + 4 * H_POS)[me];
            if ((int32_t)pos < 0) {  // only the counts, and only after this layer's query, else they could complete those of the layer before
                wait_for(B + S_UQV, WS * sparse);
                for (uint32_t h = 0; h < 8; ++h) noc_semaphore_inc(at(wcore(h), B + S_KO), 2);
            } else {
                for (uint32_t j = 0; j < 2; ++j)  // cos, sin of the position
                    for (uint32_t f = 0; f < 4; ++f) noc_async_write_one_packet(B + ROPE + (2 + j) * T32 + f * 1024 + 64 * me, get_noc_addr(B + UROT + 256 * j + 64 * f), 64);
                noc_async_write_barrier();
                const Attend a{B, me, chip, it, sparse, get_common_arg_val<uint32_t>(V_ARG0 + vs::A_END) + sub_of(it) * get_common_arg_val<uint32_t>(V_ARG0 + vs::A_END + 1), 0, pos};
                Attend::Ahead ahead;
                const AttendIn in{a, lanes, ahead};
                wait_for(B + S_KV, kv);
                stamp(B, DM0, it, 5);
                give(H_P);
                take(H_STATS);
                in.token(U_SEL_JOB(sparse, sub_of(it)));
                in.reached_ahead(B + S_UIQ, WS * sparse);
                give(H_P);
                take(H_STATS);
                in.index();
                stamp(B, DM0, it, 6);
                in.reached_ahead(B + S_UQV, WS * sparse);
                stamp(B, DM0, it, 7);
                in.query();
                stamp(B, DM0, it, 8);
                give(QRD);
                a.run(ahead, RD_A, FR_A);
                stamp(B, DM0, it, 9);
                a.parts(lanes, FR_A);
                stamp(B, DM0, it, 10);
                a.gather(L(B + USINK + sub_of(it) * 64), RD_A);
                stamp(B, DM0, it, 11);
                a.rows(wcore, FR_A);
                stamp(B, DM0, it, 12);
            }
#endif
        } else if (kind == MOE) {
            wait_for(B + S_SC, ++moe);
            stamp(B, DM0, it, 0);
            volatile tt_l1_ptr uint16_t* n = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(B + TIDS);
            volatile tt_l1_ptr uint32_t* w = L(B + TIDS + 32);
            volatile tt_l1_ptr uint32_t* bits = L(B + TIDS + 128);
            const bool used = (int32_t)L(B + HDR + 4 * H_POS)[me] >= 0;  // a row that is not in use chooses nothing
            const uint32_t row = B + SCORES + me * 64;
            for (uint32_t j = 0; j < 16; ++j) bits[j] = 0;
            Best best;
            if (used) {
                best.scan(row, 0, 16);
                wait_for(B + S_HALF, moe);  // the other RISC's 16 best of the second half
                invalidate_l1_cache();
                for (uint32_t i = 0; i < TOPK; ++i) best.add((int32_t)L(B + THALF)[i], L(B + THALF)[TOPK + i]);
                for (uint32_t i = 0; i < TOPK; ++i) bits[best.id[i] >> 5] |= 1u << (best.id[i] & 31);
            }
            (void)bits[15];
            noc_async_write(B + TIDS + 128, at(hub, B + UBITS + 64 * me), 64);
            count_up(at(hub, B + S_IDS));
            stamp(B, DM0, it, 1);
            if (used) {
                volatile tt_l1_ptr uint32_t *b = L(B + TBIAS + e[T_SUB] * 2048), *q = L(B + TB), *r = L(B + TO);
                for (uint32_t i = 0; i < TOPK; ++i) {
                    const uint32_t id = best.id[i];
                    n[i] = id;
                    q[word_of(i)] = L(row)[id / 16 * 256 + id % 16];
                    q[word_of(16 + i)] = b[id];
                }
                give(H_P);
                take(H_STATS);
                invalidate_l1_cache();
                const uint32_t uw = B + UW + 4 * (me & 3);  // a NoC write keeps the place within 16 B
                for (uint32_t i = 0; i < TOPK; ++i) L(uw + 16 * i)[0] = w[i] = r[word_of(i)];
                (void)L(uw + 16 * (TOPK - 1))[0];
                wait_for(B + S_ID, moe);
                invalidate_l1_cache();
                const volatile tt_l1_ptr uint32_t* uni = L(B + UNI);
                Tx tx;
                tx.begin(4);
                const uint32_t to = Tx::core(hub);
                for (uint32_t i = 0; i < TOPK; ++i) {
                    const uint32_t id = best.id[i], j = id >> 5;
                    tx.send(to, uw + 16 * i, B + TWH + 64 * (uni[16 + j] + bits_in(uni[j] & ((1u << (id & 31)) - 1))) + 4 * me);
                }
                tx.end();
            } else {
                give(H_P);
                take(H_STATS);
                for (uint32_t i = 0; i < TOPK; ++i) n[i] = 0xFFFF, w[i] = 0;
                wait_for(B + S_ID, moe);
            }
            count_up(at(hub, B + S_WTS));
            stamp(B, DM0, it, 2);
        }
        wait_for(B + S_G, g += OWN);
        stamp(B, DM0, it, 3);
        give(H_P);
        take(H_STATS);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* q = gs + 4 * (me % 4);  // see u_stats
        lay<0, 1, 2, 3>(t, q);
        lay<4, 5, 6, 7>(t, q + 16);
        lay<8, 9, 10, 11>(t, q + 32);
        lay<12, 13, 14, 15>(t, q + 48);
        for (uint32_t i = 0; i < 4; ++i) t[word_of(PL_SA + i)] = q[16 * (4 + i)];
        t[word_of(PL_AA)] = q[16 * 10];
        t[word_of(PL_OO)] = q[16 * 11 + 1];
        lay8<PL_M>(t, gs + 128);
        lay8<PL_M + 8>(t, gs + 136);
        lay8<PL_M + 16>(t, gs + 192);
        lay8<PL_M + 24>(t, gs + 200);
        lay8<PL_FD>(t, gs + 144);
        lay8<PL_FD + 8>(t, gs + 152);
        lay8<PL_FD + 16>(t, gs + 208);
        lay8<PL_FD + 24>(t, gs + 216);
        (void)t[word_of(PL_FD + 31)];
        give(H_K);
        take(H_STATS);
        send_k(UO);  // root_message (bnd.hpp): rows 0-3 u_i, rows 4-7 k_i, below them the next post weights
        stamp(B, DM0, it, 4);
        invalidate_l1_cache();
        for (uint32_t i = 0; i < 4; ++i) t[word_of(PL_POST + i)] = o[word_of(4 + i)];
    }
    noc_async_full_barrier();
    cnt.save(items);
}
