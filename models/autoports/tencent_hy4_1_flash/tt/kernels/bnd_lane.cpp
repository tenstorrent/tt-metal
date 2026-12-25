// boundary, fabric lane. SEND 1: this chip's packet to the three peers. SEND 0: every peer's packet to the owners as it
// arrives. The buffers alternate by generation: a chip can only be one exchange ahead of another.
#include "fab_ring.hpp"
#include "bnd.hpp"
using namespace bnd;
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), gen0 = get_common_arg_val<uint32_t>(3), iters = get_common_arg_val<uint32_t>(4), me = get_common_arg_val<uint32_t>(5);
    volatile tt_l1_ptr uint32_t* res = fr::W(B + RES);
    constexpr uint32_t N = OWNERS / LANES;
#if SEND
    size_t a = 0;
    const uint32_t right2 = get_arg_val<uint32_t>(a++);
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    for (uint32_t gen = gen0; gen < gen0 + iters; ++gen) {
        fr::wait_ge(B + SEM_O, gen * N);
        res[0] = get_timestamp_32b();
        fr::to_all(r, l, B + LS + ((gen & 1) * 4 + me) * PKT, PKT, my_x[noc_index], my_y[noc_index], B + SEM_FAB + 16 * me, right2);
        res[1] = get_timestamp_32b();
    }
    noc_async_writes_flushed();
    r.close();
    l.close();
#else
    for (uint32_t gen = gen0; gen < gen0 + iters; ++gen) {
        uint32_t todo = 0xF & ~(1u << me);
        while (todo) {
            invalidate_l1_cache();
            for (uint32_t c = 0; c < 4; ++c) {
                if (!(todo >> c & 1) || (int32_t)(*fr::W(B + SEM_FAB + 16 * c) - gen) < 0) continue;
                todo &= ~(1u << c);
                res[2 + c] = get_timestamp_32b();
                const uint32_t src = B + LS + ((gen & 1) * 4 + c) * PKT, dst = B + P + (gen & 1) * 512 + c * PART;
                for (uint32_t k = 0; k < N; ++k) {
                    const uint32_t xy = get_arg_val<uint32_t>(k);
                    const uint64_t o = get_noc_addr(xy & 0xFF, xy >> 8, 0);
                    noc_async_write(src + k * PART, o + dst, PART);
                    noc_semaphore_inc(o + B + SEM_P, 1);
                }
            }
        }
        res[6] = get_timestamp_32b();
    }
#endif
    noc_async_full_barrier();
}
