// W core, the other data-movement RISC (on the NoC its reader does not use): sends every result of the compute kernel to
// where it is summed or used, in the order the compute kernel produces them. Args: core index, 32 owners, 4 cores of the bank, K core of each row, user cores
// For size: the five kernels of a W core share 69 KB, and this one mostly waits. Saves 2 KB
#pragma GCC optimize("Os")
#include "s_dm.hpp"
#if HAS_DSA
#include "s_d_dm.h"
#endif
using namespace sv;
constexpr uint32_t H = 16, HE = 7;
void kernel_main() {
    U_ARGS;
    U_WHO(DM1);
    const uint32_t w = get_arg_val<uint32_t>(0), r = w & 3, bank = w >> 2;
    const uint32_t hub = get_common_arg_val<uint32_t>(A_HUB);
    uint32_t &eng = cnt[0], &swa = cnt[1], &jobs = cnt[2], &rows = cnt[3];  // jobs: batches of rows of the sparse layers
    (void)jobs, (void)rows;
    const uint32_t users = 1 + OWN + 4 + U;
    auto kcore = [&](uint32_t u) { return get_arg_val<uint32_t>(1 + OWN + 4 + u); };
    auto owner = [&](uint32_t o, uint32_t addr) { return at(get_arg_val<uint32_t>(1 + o), B + addr); };
    auto peer = [&](uint32_t q, uint32_t addr) { return at(get_arg_val<uint32_t>(1 + OWN + q), B + addr); };
    // `per` half tiles (fp32) to each of n owners: this core's partial sums
    auto to_owners = [&](uint32_t n, uint32_t per, uint32_t src) {
        auto o = [&](uint32_t i) { return (i + w) % n; };  // start at different owners
        write_and_count(
            n, [&](uint32_t i) { for (uint32_t j = 0; j < per; ++j) noc_async_write(B + src + (per * o(i) + j) * H32, owner(o(i), IN + (j * WS + w) * H32), H32); },
            [&](uint32_t i) { return owner(o(i), S_IN); });
    };
    // the same as the compute kernel gets it done, four owners at a time
    auto stream_owners = [&](uint32_t n, uint32_t per, uint32_t src) {
        for (uint32_t o = 0; o < n; o += 4) {
            take(H);
            write_and_count(
                4, [&](uint32_t i) { for (uint32_t j = 0; j < per; ++j) noc_async_write(B + src + (per * (o + i) + j) * H32, owner(o + i, IN + (j * WS + w) * H32), H32); },
                [&](uint32_t i) { return owner(o + i, S_IN); });
        }
    };
    // n half tiles bf16, rows = users: every user's row to its K core or cores, there row `head` of the query tiles q.., then a count
    auto to_k = [&](uint32_t src, uint32_t q, uint32_t n, uint32_t sem) {
        Tx tx;
        tx.begin(32);
        const uint32_t rows = halved(L(B + HDR)) ? 3 : 7;
        for (uint32_t i = 0; i < U; ++i) {
            const uint32_t u = (i + w) % U, core = Tx::core(kcore(u));
            uint32_t s = B + src + (u & rows) * 32, d = B + KQ + q * KSLOT + (w >> 1) * 32;
            for (uint32_t t = 0; t < n; ++t, s += H16, d += KSLOT) {
                tx.send(core, s, d);
                tx.send(core, s + H16 / 2, d + 512);
            }
        }
        tx.end();
        noc_async_writes_flushed();
        for (uint32_t u = 0; u < U; ++u) noc_semaphore_inc(at(kcore(u), B + sem), 1);
    };
    // every row's best of this core, eight candidates (value in the even columns, index in the odd ones), to the hub
    auto send_best = [&]() {
        invalidate_l1_cache();
        auto key = [](int32_t v) { return v ^ (int32_t)((uint32_t)(v >> 31) >> 1); };
        volatile tt_l1_ptr uint32_t *b = L(B + OBEST), *o = L(B + BESTW);
        for (uint32_t u = 0; u < U; ++u, b += 16) {
            uint32_t best = 0;
            for (uint32_t i = 2; i < 16; i += 2)
                if (key(b[i]) > key(b[best])) best = i;
            o[2 * u] = b[best];
            o[2 * u + 1] = chip * 30208 + w * 960 + (uint32_t) reinterpret_cast<volatile tt_l1_ptr float*>(b)[best + 1];
        }
        (void)o[31];
        noc_async_write(B + BESTW, at(hub, B + BW + 128 * w), 128);
        count_up(at(hub, B + S_BW));
    };
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        if (is_start(kind)) continue;
#ifdef DFLY
        if (kind == FUSE) {  // this core's 48 of [anchor's embedding | hidden state], rows 0 and FHID of X, to rows 0-2
            wait_for(B + S_X, it + 1);
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t v = 48 * (32 * chip + w) + 16 * k, c = v % 3072, row = v < 3072 ? 0 : FHID;
                const volatile tt_l1_ptr uint32_t* x = L(B + X + c / 32 * H16 + c % 32 / 16 * (H16 / 2) + row * 32);
                volatile tt_l1_ptr uint32_t* d = L(B + FIN + k * H16);
                for (uint32_t i = 0; i < 8; ++i) { const uint32_t a = x[i]; d[i] = a; d[8 + i] = a; d[16 + i] = a; }
                for (uint32_t i = 24; i < 64; ++i) d[i] = 0;
            }
            (void)L(B + FIN + 2 * H16)[63];
            give(HE);
            stream_owners(OWN, 3, OOP);
            noc_async_writes_flushed();
            wait_for(B + S_X, it + 2);
            continue;
        }
        if (kind == FHEAD) {
            take(H);
            count_up(at(hub, B + S_FLI));
            continue;
        }
        if (kind == FCHAIN) {
            const uint32_t drafts = L(B + HDR)[H_DRAFTS];
            for (uint32_t i = 0; i < drafts; ++i) {
                take(H);  // this core's part of the 128 values: row i of four row tiles
                for (uint32_t k = 0; k < 8; ++k) noc_async_write(B + FOL + k * (H32 / 2) + i * 64, at(hub, B + FLI + w * 512 + k * 64), 64);
                count_up(at(hub, B + S_FLI));
                take(H);
                send_best();
            }
            // the logits of all rows, as the pass leaves them (tests)
            noc_async_write(B + OHD, get_noc_addr_from_bank_id<true>(w & 7, get_common_arg_val<uint32_t>(A_LOGITS) + (w >> 3) * 30 * H32), 30 * H32);
            noc_async_writes_flushed();
            continue;
        }
#endif
        if (!IS_DFLY && kind == ENG) {
            wait_for(B + S_EV, ++eng);
            // this chip's 384 values of every user: the host writes half tiles (engram.cpp, tiles of height 16)
            for (uint32_t f = 0; f < 24; ++f) noc_async_write(B + EVB + 12 * 1024 * chip + 512 * f, get_noc_addr(B + TEV + H16 / 2 * f), H16 / 2);  // the upper 8 of 16 rows
            noc_async_write_barrier();
            give(HE);
            take(H);
            write_and_count(
                15,
                [&](uint32_t j) {  // tile t of 5 matrices x 96 hidden tiles
                    const uint32_t n = 15 * w + j, m = n / 96, h = n % 96;
                    noc_async_write(B + OEG + H32 * j, owner(h / 3, EI + (3 * m + h % 3) * H32), H32);
                },
                [&](uint32_t j) { return owner((15 * w + j) % 96 / 3, S_EI); });
        } else if (!IS_DFLY && kind == HEAD) {
            take(H);
            stamp(B, DM1, it, 0);
            send_best();
            // the host reads the logits only when it samples itself. 30 half tiles
            noc_async_write(B + OHD, get_noc_addr_from_bank_id<true>(w & 7, get_common_arg_val<uint32_t>(A_LOGITS) + (w >> 3) * 30 * H32), 30 * H32);
            noc_async_writes_flushed();
            continue;
        } else if (!IS_DFLY && kind == MOE) {
            take(H);
            to_owners(LATO, 1, OPR);  // latent in (12 owners) and router logits (4)
            stamp(B, DM1, it, 0);
            take(H);
            write_and_count(  // shared expert: gate and up are split over the bank's readers
                4, [&](uint32_t q) { noc_async_write(B + OGU, peer(q, GUIN + 3 * H32 * r), 3 * H32); }, [&](uint32_t q) { return peer(q, S_GU); });
            take(H);
            write_and_count(
                8, [&](uint32_t j) { for (uint32_t i = 0; i < 3; ++i) noc_async_write(B + OSD + (3 * j + i) * H32, owner(8 * r + j, IN2 + (NB * i + bank) * H32), H32); },
                [&](uint32_t j) { return owner(8 * r + j, S_IN2); });
            stamp(B, DM1, it, 1);
            stream_owners(EXO, 2, OEX);
            stamp(B, DM1, it, 2);
            take(H);
            for (uint32_t i = 0; i < 3; ++i) noc_async_write(B + OPO + i * H32, owner(w, IN2 + (NB * i + 8) * H32), H32);
            count_up(owner(w, S_IN2));
            stamp(B, DM1, it, 3);
        } else if (kind == DENSE || kind == FMLP) {
            stream_owners(OWN, 3, OOP);
        } else {
            {
                const volatile tt_l1_ptr uint32_t* n = L(B + WQN + entry(B, it, ntab)[T_SUB] * 128);
                volatile tt_l1_ptr uint32_t* x = L(B + WQX);
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t v = n[i], at = i / 16 * 256 + i % 16;
                    x[at] = v; x[at + 16] = v; x[at + 32] = v; x[at + 48] = v;
                }
                (void)x[256 + 63];
                give(HE);
            }
            take(H);
            noc_async_write(B + OQN, at(hub, B + Q + H16 * w), H16);
            count_up(at(hub, B + S_QIN));
            {
                Tx tx;
                tx.begin(4);  // a NoC write keeps the place within 16 B: the sum stands in every column
                for (uint32_t u = 0; u < U; ++u) tx.send(Tx::core(get_arg_val<uint32_t>(users + u)), B + OQS + 64 * u + 4 * (w & 3), B + UQS + 4 * w);
                tx.end();
                noc_async_writes_flushed();
                for (uint32_t u = 0; u < U; ++u) noc_semaphore_inc(at(get_arg_val<uint32_t>(users + u), B + S_QS), 1);
            }
#if HAS_DSA
            if (IS_DFLY || is_sparse(kind)) {  // the sparse layers' kernels take up to 4 rows at a time (s_d_map.h), each in a block of its own
                using namespace dsa;
                const uint32_t K0 = dsa::arg(A_B);
                sv::take(H);  // kv_a
                sv::take(H);  // index query
                sv::take(H);  // the head's query: its plain part goes to the bank
                if (r < 3)
                    write_and_count(4, [&](uint32_t q) { noc_async_write(B + AO, peer(q, QP + r * 2 * H16), 2 * H16); }, [&](uint32_t q) { return peer(q, S_PAIR); });
                sv::take(H);  // query on the latents
                stamp(B, DM1, it, 0);
                const volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(B + HDR + 4 * H_POS);
                auto one = [](uint32_t src, uint64_t dst, uint32_t len) { noc_async_write_one_packet(src, dst, len); };
                auto job = [&](uint32_t u, uint32_t i4) {  // row i4 of the batch
                    const uint32_t sum = K0 + fb(i4) + FSUM, LB = dsa::arg(A_L) + i4 * L_SIZE;
                    auto row = [&](uint32_t base, uint32_t t, uint32_t f, uint32_t size) { return B + base + t * size + f * (size >> 1) + u * (size >> 4); };
                    for (uint32_t i = 0; i < 12; ++i) {  // 64 values each: latent 8, rotary part, token key 2, head weights
                        const uint32_t p = (i + 11 + w) % 12;
                        for (uint32_t f = 0; f < 4; ++f) one(row(DKV, 2 * p + (f >> 1), f & 1, H32), kat(8 + p, sum + w * 256 + f * 64), 64);
                    }
                    for (uint32_t f = 0; f < 4; ++f) one(row(DIQ, f >> 1, f & 1, H32), kat(bank, sum + r * 256 + f * 64), 64);
                    noc_async_writes_flushed();
                    for (uint32_t p = 0; p < 12; ++p) noc_semaphore_inc(kat(8 + p, K0 + C_SUM), 1);
                    noc_semaphore_inc(kat(bank, K0 + C_SUM), 1);
                    const uint32_t dst = LB + LX1 + chip * X1 + bank * 32, lane = dsa::arg(A_LXY + (r >> 1));
                    if (r == 3)
                        for (uint32_t f = 0; f < 4; ++f) one(row(OQR, f >> 1, f & 1, H16), dsa::at(dsa::arg(A_LXY + (f >> 1)), dst + (16 + (f & 1)) * 256), 32);
                    for (uint32_t i = 0; i < 8; ++i) one(row(OQV, i >> 1, i & 1, H16), dsa::at(lane, dst + ((r & 1) * 8 + i) * 256), 32);
                    noc_async_writes_flushed();
                    if (r == 3)
                        for (uint32_t l = 0; l < 2; ++l) noc_semaphore_inc(dsa::at(dsa::arg(A_LXY + l), LB + L_OWN + 16), 1);
                    noc_semaphore_inc(dsa::at(lane, LB + L_OWN + 16), 1);
                };
                auto result = [&](uint32_t u) {  // a user's o, 32 pieces of 16 values, to row u of the next product's input
                    sv::take(H);
                    for (uint32_t f = 0; f < 32; ++f) one(B + OLU + u * 1024 + f * 32, get_noc_addr(B + OL + f * (H16 / 2) + u * 32), 32);
                };
                for (uint32_t u = 0; u < U && pos[u] >= 0; u += dsa::NB) {
                    uint32_t n = 0;
                    while (n < dsa::NB && pos[u + n] >= 0) ++n;
                    sv::wait_for(B + S_GO, jobs);      // the K cores are done with the batch before,
                    sv::wait_for(B + S_DO, 4 * rows);  // and so are the other chips: they have sent its sums
                    ++jobs;
                    rows += n;
                    for (uint32_t i = 0; i < n; ++i) job(u + i, i);
                    if (u) for (uint32_t i = 0; i < dsa::NB; ++i) result(i);
                    if (u + dsa::NB >= U || pos[u + dsa::NB] < 0) {
                        stamp(B, DM1, it, 1);
                        for (uint32_t i = 0; i < n; ++i) result(u + i);
                    }
                }
                noc_async_write_barrier();
                give(HE);
                stream_owners(OWN, 3, OOP);
                stamp(B, DM1, it, 3);
                noc_async_writes_flushed();
                sv::wait_for(B + S_X, it + 2);
                stamp(B, DM1, it, 4);
                continue;
            }
#endif
            take(H);
            to_owners(LATS, 1, OKV);  // the token's latent and rotary part
            take(H);
            {
                const uint32_t part = w & 1;  // the head's plain query: 4 tiles from part 0, 2 from part 1
                write_and_count(
                    2, [&](uint32_t q) { noc_async_write(B + AO, peer((r & 2) + q, QP + 4 * H16 * part), part ? 2 * H16 : 4 * H16); },
                    [&](uint32_t q) { return peer((r & 2) + q, S_PAIR); });
                noc_async_writes_flushed();
            }
            if (w & 1) {
                take(H);
                to_k(OQR, 16, 4, S_KROT);
            }
            take(H);  // query on the latents
            stamp(B, DM1, it, 0);
            to_k(OQV, 8 * (w & 1), 8, S_KQ);
            stamp(B, DM1, it, 1);
            ++swa;
            if (!(w & 1)) {  // o comes to the head's first core, which shares it
                wait_for(B + S_KO, U * swa);
                noc_async_write(B + OL, peer(r + 1, OL), 16 * H16);
                count_up(peer(r + 1, S_OL));
                *L(B + S_OL) = swa;
            }
            stream_owners(OWN, 3, OOP);
            stamp(B, DM1, it, 3);
        }
        noc_async_writes_flushed();
        wait_for(B + S_X, it + 2);
        stamp(B, DM1, it, 4);
    }
    noc_async_full_barrier();
    cnt.save(items);
}
