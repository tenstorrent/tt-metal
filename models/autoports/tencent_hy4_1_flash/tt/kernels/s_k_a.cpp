// K core, data movement A (NoC 0): reads the window ahead, puts the new token into it and into the ring in DRAM, sends o of
// heads 0-7. The latents of the rows before it in the same pass go into the window too. Args: core
#include "s_k_dm.hpp"
#if HAS_DSA
#include "s_d_a.hpp"
#endif
#ifndef K_SPARSE_ONLY
#define K_SPARSE_ONLY 0
#endif
using namespace sv;
static uint32_t ring;
inline uint64_t page(uint32_t p, uint32_t off) { return get_noc_addr_from_bank_id<true>(p & 7, ring + (p >> 3) * KUNIT + off); }
inline uint32_t face_row(uint32_t t, uint32_t f, uint32_t r) { return t * K_LT + (r >> 4) * 1024 + f * 512 + (r & 15) * 32; }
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
#if HAS_DSA
    dsa::start();
#endif
    for (uint32_t h = 0; h < K_HEADS; ++h) wcore[h] = Tx::core(get_common_arg_val<uint32_t>(KA_W + h));
    k_layers(B, DM1, me, [] { invalidate_l1_cache(); }, [](uint32_t a, uint32_t v) { wait_for(a, v); }, [&](const KLayer& y) {
        if (K_SPARSE_ONLY) return;
        if (y.pos < 0) return skip_out(B, 0, y.seq);
        wait_for(B + S_GO, y.jobs);  // the sparse layers' kernels share the space, also with what other cores send
        for (uint32_t h = 0; h < 16; ++h) {  // exp(sink) of head h in the even columns of row h
            const uint32_t v = L(B + KSINK + y.sub * 64)[h];
            for (uint32_t c = 0; c < 16; c += 2) L(B + KT)[16 * h + c] = v;
        }
        const uint32_t p = y.pos, ip = (p >> 5) & 15, r = p & 31, pg = y.first + ((p >> 5) & 31), lp = B + kl(ip);
        for (uint32_t k = 0; k < K_UNITS; ++k) {  // users start at different banks. The unit of p: the older page (or zeros)
            const uint32_t i = (me + k) & 15, back = ((p >> 5) - i) & 15;
            const int32_t a = (int32_t)(p >> 5) - (int32_t)(back ? back : 16);
            if (a < 0) {
                zero_unit(B + kl(i));
            } else if (y.whole || i >> 3 == y.half) {
                noc_async_read(page(y.first + (a & 31), 0), B + kl(i), KUNIT);
            } else {  // of the other half's units only the values this half puts out
                noc_async_read(page(y.first + (a & 31), y.from() * K_LT), B + kl(i) + y.from() * K_LT, 8 * K_LT);
            }
        }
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
        stamp(B, DM1, y.item, 0);
        wait_for(B + S_KTOK, y.seq * (me + 1));  // the tokens of rows 0 to me (a half: also of idle rows), 40 pieces of 16 values each
        stamp(B, DM1, y.item, 1);
        const volatile tt_l1_ptr uint32_t* h = L(B + HDR);
        for (uint32_t j = 0; j <= y.row; ++j) {
            const int32_t q = h[H_POS + j];
            if (j != y.row && (h[H_SLOT + j] != h[H_SLOT + y.row] || q < 0 || q >= y.pos || q <= y.pos - 512)) continue;
            const uint32_t to = B + kl(((uint32_t)q >> 5) & 15);
            for (uint32_t t = 0; t < KNQ; ++t) {
                for (uint32_t f = 0; f < 2; ++f) {
                    const uint32_t src = B + KTOKS + j * KTOKEN + t * 64 + f * 32, o = face_row(t, f, q & 31);
                    noc_async_write_one_packet(src, get_noc_addr(to + o), 32);
                    if (j == y.row && y.half == 0) noc_async_write_one_packet(src, page(pg, o), 32);  // the ring: each row its own
                }
            }
        }
        noc_async_write_barrier();
        *L(B + S_KWIN) = y.seq;
        for (uint32_t d = y.from(); d < y.to(); d += K_CT) {
            cb_wait_front(SIG_A, 1);
            send_out(B, wcore, y.row, 0, d, d + K_CT == y.to());
            cb_pop_front(SIG_A, 1);
        }
        stamp(B, DM1, y.item, 3);
        noc_async_write_barrier();
    }, [&]([[maybe_unused]] const KJob& j) {
#if HAS_DSA
        dsa::Batch b{j.seq, j.before, j.first, j.n, j.slot, j.layer, {}};
        for (uint32_t i = 0; i < j.n; ++i) b.pos[i] = j.pos[i];
        dsa::item(b);
        noc_async_write_barrier();
        noc_semaphore_inc(dsa::kat(0, B + S_KJ), 1);
#endif
    });
#if HAS_DSA
    dsa::finish();
#endif
    noc_async_full_barrier();
}
