// fabric lane, one RISC: sends what the owners (or the hub) put into its slots to the core that uses it on the other chips,
// each packet as soon as it is there. Packets to the owners announce themselves by their last words (u.hpp).
// Args: lane index, its 16 owners, the two fabric connections
#include "fab_ring.hpp"
#include "u_dm.hpp"
#if HAS_DSA == 2
#include "u_give_up.hpp"
#include "u_lane_sel.hpp"
#elif HAS_DSA
#include "d_lane.hpp"
#endif
using namespace d16;
void kernel_main() {
    U_ARGS;
    U_WHO(DM0);
    const uint32_t me = get_arg_val<uint32_t>(0), hub = get_common_arg_val<uint32_t>(A_HUB);
    uint32_t xy[16];
    for (uint32_t i = 0; i < 16; ++i) xy[i] = get_arg_val<uint32_t>(1 + i);
    size_t a = 17;
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    uint32_t sent[17];  // packets per slot, kept behind the counters between launches
    for (uint32_t i = 0; i < 17; ++i) sent[i] = L(B + LCNT + 17 * 16)[i];
    const bool right2 = me == 0;  // which way round serves the chip two hops away
    auto all = [&](uint32_t src, uint32_t len, uint32_t to, uint32_t dst, uint32_t cnt_at = 0) {  // cnt_at: also count there
        const uint32_t x = to & 0xFF, y = to >> 8;
        (right2 ? r : l).send(src, len, x, y, dst, cnt_at, 2, 1, cnt_at != 0);
        (right2 ? l : r).send(src, len, x, y, dst, cnt_at, 1, 1, cnt_at != 0);
    };
    // slots [first, first + n): send(slot) once its next packet is there, in the order of arrival
    auto phase = [&](uint32_t first, uint32_t n, auto send) {
        uint32_t todo = ((1u << n) - 1) << first;
#ifdef U_BAIL
        const uint32_t t0 = get_timestamp_32b();
#endif
        while (todo) {
            invalidate_l1_cache();
            for (uint32_t s = first; s < first + n; ++s) {
                if (!(todo >> s & 1) || !reached(B + LCNT + 16 * s, sent[s] + 1)) continue;
                todo &= ~(1u << s);
                ++sent[s];
                send(s);
            }
#ifdef U_BAIL
            if (get_timestamp_32b() - t0 > U_BAIL) {
                for (uint32_t s = first; s < first + n; ++s)
                    if (todo >> s & 1) { wait_for(B + LCNT + 16 * s, sent[s] + 1); ++sent[s]; break; }
                break;
            }
#endif
        }
    };
#if HAS_DSA == 2
    uint32_t& sparse = cnt[0];
#elif HAS_DSA
    dsa::LaneSend sparse{me, chip, dsa::arg(dsa::A_L), dsa::arg(dsa::A_B)};
    sparse.init();
#endif
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        if (kind == START) continue;
        if (kind == HEAD) {
            if (me == 0) phase(16, 1, [&](uint32_t) { all(B + LSB, 128, hub, B + BESTS + 128 * chip, B + S_BEST + 16 * chip); });
            continue;
        }
        if (kind == ENG) {
            for (uint32_t m = 0; m < 5; ++m)
                phase(0, 16, [&](uint32_t s) { all(B + LSE + (m * 16 + s) * PST, 3 * H16 + TAIL, xy[s], B + PE + (m * 4 + chip) * PST); });
            continue;
        }
        if (kind == MOE) {
            uint32_t left = LATO / 2;  // latents and scores: to the hub, which sends them to everyone. The last packet counts
            phase(0, LATO / 2, [&](uint32_t s) {
                const uint32_t c = --left ? 0 : B + S_LX + 16 * chip;
                const uint32_t o = 2 * s + me;
                if (o < 12) all(B + LS1 + s * H32, H16, hub, B + MX + (12 * chip + o) * H16, c);
                else all(B + LS1 + s * H32, H32, hub, B + SCORES + (4 * chip + o - 12) * H32, c);
            });
            stamp(B, DM0, it, 0);
            // experts' sum: owners 6 c.. hold the part that chip c multiplies
            uint32_t todo = 0;
            for (uint32_t s = 0; s < EXO / 2; ++s) if ((2 * s + me) / 6 != chip) todo |= 1u << s;
#ifdef U_BAIL
            const uint32_t t0 = get_timestamp_32b();
#endif
            while (todo) {
                invalidate_l1_cache();
                for (uint32_t s = 0; s < EXO / 2; ++s) {
                    if (!(todo >> s & 1) || !reached(B + LCNT + 16 * s, sent[s] + 1)) continue;
                    todo &= ~(1u << s);
                    ++sent[s];
                    const uint32_t d = ((2 * s + me) / 6 - chip) & 3, src = B + LS2 + s * P2ST, dst = B + P2 + chip * P2ST, x = xy[s] & 0xFF, y = xy[s] >> 8;
                    if (d == 2) (right2 ? r : l).send(src, 2 * H16 + TAIL, x, y, dst, 0, 1, 2, false);
                    else (d == 1 ? r : l).send(src, 2 * H16 + TAIL, x, y, dst, 0, 1, 1, false);
                }
#ifdef U_BAIL
                if (get_timestamp_32b() - t0 > U_BAIL) { wait_for(B + LCNT, sent[0] + 1000000); break; }
#endif
            }
            stamp(B, DM0, it, 1);
        }
#if HAS_DSA == 2
        if (kind == DSA) {  // every packet as soon as it is there
            ++sparse;
            wait_for(B + S_X, it + 1);  // the header is this step's
            const volatile tt_l1_ptr int32_t* pos = reinterpret_cast<volatile tt_l1_ptr int32_t*>(B + HDR + 4 * H_POS);
            auto user = [&](uint32_t u) { return vs::arg(vs::A_UXY + u); };
            uint64_t o = 0;
            uint32_t iq = 0, qv = 0;
            for (uint32_t u = 0; u < U; ++u) {
                if (pos[u] < 0) continue;
                if ((u & 1) == me) iq |= 1u << (u >> 1);
                for (uint32_t q = 3 * u; q < 3 * u + 3; ++q) if ((q & 1) == me) qv |= 1u << (q >> 1);
                o |= 7ull << (3 * u);  // half (u & 1) ^ me of its output, to three chips
            }
            vs::LaneSel sel(U_SEL_JOB(sparse, 0), me);
            auto there = [&](uint32_t a, uint32_t len) { return *L(a + len - 4) == it + 1; };
#ifdef U_BAIL
            const uint32_t t0 = get_timestamp_32b();
#endif
            while (iq || qv || o || sel.todo) {
                invalidate_l1_cache();
                sel.poll(r, l);
                for (uint32_t i = 0; iq >> i; ++i) {
                    const uint32_t a = B + LIQ + i * IPK;
                    if (!(iq >> i & 1) || !there(a, IPK)) continue;
                    iq &= ~(1u << i);
                    all(a, IPK, user(2 * i + me), B + UIP + chip * IPK);
                }
                for (uint32_t i = 0; qv >> i; ++i) {
                    const uint32_t a = B + LQV + i * QPK, q = 2 * i + me;
                    if (!(qv >> i & 1) || !there(a, QPK)) continue;
                    qv &= ~(1u << i);
                    all(a, QPK, user(q / 3), B + UQST + (chip * 3 + q % 3) * QPK);
                }
                for (uint32_t u = 0; u < U; ++u) {
                    uint32_t v = (uint32_t)(o >> (3 * u)) & 7;
                    for (uint32_t d = 0; v; ++d, v >>= 1) {
                        const uint32_t i = 3 * u + d, a = B + LOC + i * OPK, k = (u & 1) ^ me, xy = user(u), x = xy & 0xFF, y = xy >> 8, dst = B + UCH + (chip * 2 + k) * OPK;
                        if (!(v & 1) || !there(a, OPK)) continue;
                        o &= ~(1ull << i);
                        if (d == 1) (u & 2 ? r : l).send(a, OPK, x, y, dst, 0, 1, 2, false);
                        else (d == 0 ? r : l).send(a, OPK, x, y, dst, 0, 1, 1, false);
                    }
                }
#ifdef U_BAIL
                if (gave_up(t0, B + LIQ, iq)) break;
#endif
            }
            stamp(B, DM0, it, 0);
        }
#elif HAS_DSA
        if (kind == DSA) wait_for(B + S_X, it + 1);  // the header is this step's
        if (kind == DSA)
            for (uint32_t u = 0; u < U; ++u) if ((int32_t)L(B + HDR + 4 * H_POS)[u] >= 0) sparse.item(r, l);
#endif
        phase(0, 16, [&](uint32_t s) { all(B + LS3 + ((it & 1) * 16 + s) * PST, 3 * H16 + TAIL, xy[s], B + P + ((it & 1) * 4 + chip) * PST); });
        stamp(B, DM0, it, 2);
    }
    noc_async_writes_flushed();
#if HAS_DSA == 1
    sparse.save();
#endif
    r.close();
    l.close();
    noc_async_full_barrier();
    for (uint32_t i = 0; i < 17; ++i) L(B + LCNT + 17 * 16)[i] = sent[i];
    cnt.save(items);
}
