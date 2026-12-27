// K core, data movement A (NoC 0): reads the window ahead, puts the new token into it and into the ring in DRAM, sends o of
// heads 0-7. Args: user
#include "u_k_dm.hpp"
#if HAS_DSA == 2
#include "u_give_up.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_a.hpp"
#endif
#ifndef K_SPARSE_ONLY
#define K_SPARSE_ONLY 0
#endif
using namespace d16;
static uint32_t ring;
inline uint64_t page(uint32_t p, uint32_t off) { return get_noc_addr_from_bank_id<true>(p & 7, ring + (p >> 3) * KUNIT + off); }
inline uint32_t face_row(uint32_t t, uint32_t f, uint32_t r) { return t * K_LT + (r >> 4) * 1024 + f * 512 + (r & 15) * 32; }
#ifdef KV_PAGE
// the first r rows of a unit, from a copy of the page in L1
inline void copy_rows(uint32_t src, uint32_t dst, uint32_t r) {
    auto copy = [&](uint32_t o, uint32_t n) { noc_async_read(get_noc_addr(src + o), dst + o, n); };
    for (uint32_t t = 0; t < KNQ * K_LT; t += K_LT) {
        if (r >= 16) {
            copy(t, 1024);
        } else {
            copy(t, r * 32), copy(t + 512, r * 32);
        }
        if (r > 16) copy(t + 1024, (r - 16) * 32), copy(t + 1536, (r - 16) * 32);
    }
}
#endif
inline void zero_unit(uint32_t dst) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < 4096; o += MEM_ZEROS_SIZE) noc_async_read(z, dst + o, MEM_ZEROS_SIZE);
    noc_async_read_barrier();
    for (uint32_t o = 4096; o < KUNIT; o += 4096) noc_async_read(get_noc_addr(dst), dst + o, 4096);
    noc_async_read_barrier();
}
void kernel_main() {
    U_ARGS;
    const uint32_t me = get_arg_val<uint32_t>(0);
    stuck_at = B + STUCK + 16 * DM1;
    ring = get_common_arg_val<uint32_t>(KA_RING);
    uint32_t wcore[K_HEADS];
#if HAS_DSA == 2
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
#endif
    for (uint32_t h = 0; h < K_HEADS; ++h) wcore[h] = Tx::core(get_common_arg_val<uint32_t>(KA_W + h));
    k_layers(B, DM1, me, [] { invalidate_l1_cache(); }, [](uint32_t a, uint32_t v) { wait_for(a, v); }, [&](const KLayer& y) {
        if (K_SPARSE_ONLY) return;
        if (y.pos < 0) return skip_out(B, 0, y.seq);
#if HAS_DSA == 2 && K_WHEN
        // Not right behind the window layer before: its output projection still comes from the same banks (20-32 us per item), and then the
        // next layer's weights and the experts. The banks are free behind the last expert: the hub sends the experts' sum, 65 us before this
        // layer's query is here
        if (y.item && entry(B, y.item - 1, ntab)[T_KIND] == MOE) {
            uint32_t n = 0, all = 0;
            for (uint32_t i = 0; i < ntab; ++i) {
                const uint32_t is = entry(B, i, ntab)[T_KIND] == MOE;
                all += is;
                if (i < y.item % ntab) n += is;
            }
            wait_for(B + S_MS, y.item / ntab * all + n);
        }
#endif
        for (uint32_t h = 0; h < 16; ++h) {  // exp(sink) of head h in the even columns of row h
            const uint32_t v = L(B + KSINK + y.sub * 64)[h];
            for (uint32_t c = 0; c < 16; c += 2) L(B + KT)[16 * h + c] = v;
        }
        const uint32_t p = y.pos, ip = (p >> 5) & 15, r = p & 31, pg = y.first + ((p >> 5) & 31), lp = B + kl(ip);
        for (uint32_t k = 0; k < K_UNITS; ++k) {  // users start at different banks. The unit of p: the older page (or zeros)
            const uint32_t i = (me + k) & 15, back = ((p >> 5) - i) & 15;
            const int32_t a = (int32_t)(p >> 5) - (int32_t)(back ? back : 16);
            if (a >= 0) noc_async_read(page(y.first + (a & 31), 0), B + kl(i), KUNIT); else zero_unit(B + kl(i));
        }
#ifdef KV_PAGE
        if (r) noc_async_read(page(pg, 0), B + KPAGE, KUNIT);  // together with the older pages
        noc_async_read_barrier();
        *L(B + STATE + 32 * DM1 + 8 + 4 * (r == 0 ? 0 : r < 16 ? 1 : r == 16 ? 2 : 3)) += 1;  // for the tests
        if (r) {
#ifdef KV_STALE  // tests: the wrong build, takes the rows that are not of the current page too
            copy_rows(B + KPAGE, lp, 32);
#else
            copy_rows(B + KPAGE, lp, r);
#endif
            noc_async_read_barrier();
        }
#else
        noc_async_read_barrier();
        if (r) {  // its rows that are already of the current page
            for (uint32_t t = 0; t < KNQ; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    noc_async_read(page(pg, t * K_LT + f * 512), lp + t * K_LT + f * 512, (r < 16 ? r : 16) * 32);
                    if (r > 16) noc_async_read(page(pg, t * K_LT + 1024 + f * 512), lp + t * K_LT + 1024 + f * 512, (r - 16) * 32);
                }
            }
            noc_async_read_barrier();
        }
#endif
        stamp(B, DM1, y.item, 0);
        wait_for(B + S_KTOK, y.seq);  // the new token: 40 pieces of 16 values, into the window and into the ring
        stamp(B, DM1, y.item, 1);
        for (uint32_t t = 0; t < KNQ; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t src = B + KTOK + t * 64 + f * 32, o = face_row(t, f, r);
                noc_async_write_one_packet(src, get_noc_addr(lp + o), 32);
#ifndef KV_LATE
                noc_async_write_one_packet(src, page(pg, o), 32);
#endif
            }
        }
        noc_async_write_barrier();
        *L(B + S_KWIN) = y.seq;
#ifdef KV_LATE  // the window is complete without the copy in DRAM. Only this RISC reads that one, in the next step, and other programs behind this one: the item ends with a barrier
#ifdef KV_HOLD  // tests: much later than it could be
        for (const uint32_t t = get_timestamp_32b(); get_timestamp_32b() - t < KV_HOLD;);
#endif
        for (uint32_t t = 0; t < KNQ; ++t)
            for (uint32_t f = 0; f < 2; ++f) noc_async_write_one_packet(B + KTOK + t * 64 + f * 32, page(pg, face_row(t, f, r)), 32);
#endif
        for (uint32_t d = 0; d < 16; d += K_CT) {
            cb_wait_front(SIG_A, 1);
#ifdef KV_LATE
            if (d + K_CT == 16) noc_async_writes_flushed();  // KTOK is written again for the next window layer, which needs this output
#endif
            send_out(B, wcore, me, 0, d, d + K_CT == 16);
            cb_pop_front(SIG_A, 1);
        }
        stamp(B, DM1, y.item, 3);
        noc_async_write_barrier();
    }, [&]([[maybe_unused]] const KJob& j) {
#if HAS_DSA == 2
        vs::item(U_SEL_JOB(j.seq, j.layer));
        noc_async_write_barrier();
#endif
    });
    noc_async_full_barrier();
}
