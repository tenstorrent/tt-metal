// K core, data movement A (NoC 0): reads the window ahead, puts the new token into it and into the ring in DRAM, collects the
// partial sums of the exponentials, sends o of heads 0-7. Args: user
#include "u_k_dm.hpp"
using namespace d16;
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
    for (uint32_t h = 0; h < K_HEADS; ++h) wcore[h] = Tx::core(get_common_arg_val<uint32_t>(KA_W + h));
    k_layers(B, DM1, me, [] { invalidate_l1_cache(); }, [](uint32_t a, uint32_t v) { wait_for(a, v); }, [&](const KLayer& y) {
        if (y.pos < 0) return skip_out(B, 0, y.seq);
        // exp(sink) of the heads goes with the partial sums: third face of the same tile, high and low parts
        for (uint32_t i = 0; i < 16; ++i) L(B + KT + 1024)[i] = L(B + KSINK + y.sub * 64)[i];
        const uint32_t p = y.pos, ip = (p >> 5) & 15, r = p & 31, pg = y.first + ((p >> 5) & 31), lp = B + KL + ip * KUNIT;
        for (uint32_t k = 0; k < K_UNITS; ++k) {  // users start at different banks. The unit of p: the older page (or zeros)
            const uint32_t i = (me + k) & 15, back = ((p >> 5) - i) & 15;
            const int32_t a = (int32_t)(p >> 5) - (int32_t)(back ? back : 16);
            if (a >= 0) noc_async_read(page(y.first + (a & 31), 0), B + KL + i * KUNIT, KUNIT); else zero_unit(B + KL + i * KUNIT);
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
        wait_for(B + S_KTOK, y.seq);  // the new token: 40 pieces of 16 values, into the window and into the ring
        stamp(B, DM1, y.item, 1);
        for (uint32_t t = 0; t < KNQ; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t src = B + KTOK + t * 64 + f * 32, o = face_row(t, f, r);
                noc_async_write_one_packet(src, get_noc_addr(lp + o), 32);
                noc_async_write_one_packet(src, page(pg, o), 32);
            }
        }
        noc_async_write_barrier();
        *L(B + S_KWIN) = y.seq;
        for (uint32_t i = 0; i < K_UNITS; ++i) {  // per unit a row of 16 heads, as bf16 high and low parts
            cb_wait_front(SIG_A, 1);
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t *v = L(B + KSUM + i * 1024), *o = L(B + KT + (i >> 3) * 512 + (i & 7) * 64);
            for (uint32_t h = 0; h < K_HEADS; h += 2) {
                const uint32_t x = v[h * 8], z = v[h * 8 + 8];  // low half: high part, high half: low part
                o[h >> 1] = (x & 0xffff) | (z << 16);
                o[8 + (h >> 1)] = (x >> 16) | (z & 0xffff0000);
            }
            cb_pop_front(SIG_A, 1);
            o[15] |= 0x10000;  // the row's last word is never 0: the mark that it is there
        }
        stamp(B, DM1, y.item, 2);
        for (uint32_t d = 0; d < 16; d += K_CT) {
            cb_wait_front(SIG_A, 1);
            if (d == 0) for (uint32_t i = 0; i < 16; ++i) *L(B + KT + i * 64 + 60) = 0;  // the sums are used up
            send_out(B, wcore, me, 0, d, d + K_CT == 16);
            cb_pop_front(SIG_A, 1);
        }
        stamp(B, DM1, y.item, 3);
        noc_async_write_barrier();
    });
    noc_async_full_barrier();
}
