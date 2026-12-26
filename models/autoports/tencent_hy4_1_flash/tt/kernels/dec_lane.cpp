// fabric lane. SEND 1: this chip's packet to the three peers. SEND 0: every chip's packet (this chip's too, so all chips add
// the same numbers) to the cores that use it, as it arrives. Exchanges of an MLP item: latent and scores, experts' sum,
// output; of an attention item: output. GENS buffers by exchange number: a chip
// can be one exchange ahead, and the engram layer sends five at once.
#include "fab_ring.hpp"
#include "dec_dm.hpp"
using namespace dec;
void kernel_main() {
    DEC_ARGS;
    DEC_WHO(SEND ? DM0 : DM1);
    const uint32_t me = get_arg_val<uint32_t>(0);
    uint32_t &ex = cnt[0], &own = cnt[1], it = 0;
#if SEND
    size_t a = 1;
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    auto exchange = [&](uint32_t n, uint32_t slot) {
        wait_for(B + S_O, own += n);
        fr::to_all(r, l, B + LS + (ex % GENS * 4 + chip) * PKT, n * slot, my_x[noc_index], my_y[noc_index], B + S_FAB + 16 * chip, me == 0);
        ++ex;
    };
#else
    const uint32_t root = get_common_arg_val<uint32_t>(A_ROOT), topk = get_common_arg_val<uint32_t>(A_TOPK);
    // use(c, src): hand out chip c's packet
    auto exchange = [&](uint32_t n, auto use) {
        own += n;
        const uint32_t t0 = get_timestamp_32b();
        for (uint32_t todo = 0xF; todo;) {
            invalidate_l1_cache();
#ifdef DEC_BAIL
            if (get_timestamp_32b() - t0 > DEC_BAIL) { wait_for(B + S_O, own + 1000); todo = 0; break; }
#endif
            for (uint32_t c = 0; c < 4; ++c) {
                if (!(todo >> c & 1) || !(c == chip ? reached(B + S_O, own) : reached(B + S_FAB + 16 * c, ex + 1))) continue;
                todo &= ~(1u << c);
                use(c, B + LS + (ex % GENS * 4 + c) * PKT);
            }
        }
        noc_async_writes_flushed();
        ++ex;
    };
    auto to_owner = [&](uint32_t c, uint32_t src, uint32_t k) {
        const uint32_t xy = get_arg_val<uint32_t>(1 + k);
        noc_async_write(src + k * PART, at(xy, B + P + ex % GENS * 512 + c * PART), PART);
        noc_semaphore_inc(at(xy, B + S_P), 1);
    };
#endif
    for (it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
        if (kind == START) continue;
        if (kind == HEAD) {  // 16 bytes per chip, on lane 0
            if (me != 0) { ++ex; continue; }
#if SEND
            exchange(1, 16);
#else
            exchange(1, [&](uint32_t c, uint32_t src) {
                noc_async_write(src, at(root, B + BESTS + 16 * c), 16);
                noc_semaphore_inc(at(root, B + S_BEST), 1);
            });
#endif
            continue;
        }
        if (kind == ENG) {
            wait_for(B + S_O, own + 5 * OWNERS / LANES);  // the owners send all five at once: 24 counts may be 5 owners' packets
            for (uint32_t m = 0; m < 5; ++m) {
#if SEND
                exchange(OWNERS / LANES, 128);
#else
                exchange(OWNERS / LANES, [&](uint32_t c, uint32_t src) {
                    for (uint32_t k = 0; k < OWNERS / LANES; ++k) to_owner(c, src, k);
                });
#endif
            }
            continue;
        }
        if (kind == MOE) {
#if SEND
            exchange(4, 256);
            exchange(12, 128);
#else
            exchange(4, [&](uint32_t c, uint32_t src) {
                for (uint32_t k = 0; k < 3; ++k) noc_async_write(src + 256 * k, at(root, B + LX + (6 * c + 2 * k + me) * 128), 128);
                noc_semaphore_inc(at(root, B + S_LX), 1);
                noc_async_write(src + 768, at(topk, B + SCORES + 512 * c + 256 * me), 256);
                noc_semaphore_inc(at(topk, B + S_SC), 1);
            });
            stamp(B, DM1, it, 0);
            exchange(12, [&](uint32_t c, uint32_t src) {
                for (uint32_t k = 3 * chip; k < 3 * chip + 3; ++k) to_owner(c, src, k);
            });
            stamp(B, DM1, it, 1);
#endif
        }
#if SEND
        exchange(OWNERS / LANES, 128);
#else
        exchange(OWNERS / LANES, [&](uint32_t c, uint32_t src) {
            for (uint32_t k = 0; k < OWNERS / LANES; ++k) to_owner(c, src, k);
        });
        stamp(B, DM1, it, 2);
#endif
    }
#if SEND
    noc_async_writes_flushed();
    r.close();
    l.close();
#endif
    noc_async_full_barrier();
    cnt.save(items);
}
