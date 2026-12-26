// Prefill, shuffle, lane core: sends the ring's runs over its link, to the right and to the left.
#include "fab_ring.hpp"
#include "p_s.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), C = B + get_common_arg_val<uint32_t>(1), S = B + get_common_arg_val<uint32_t>(2), pages = get_common_arg_val<uint32_t>(4);
    size_t a = 1;
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    // every chip says that it is here, and waits for the other three
    fr::to_all(r, l, C + S_NOTE, 16, my_x[noc_index], my_y[noc_index], C + S_READY, true);
    const uint32_t want = W32(C + S_WANT)[0] + 3;
    W32(C + S_WANT)[0] = want;
    wait_ge(C + S_READY, want);
    W32(C + S_STAMP)[4] = get_timestamp_32b();
    wait_ge(C + S_TABLE + 4, 1);
    W32(C + S_TABLE)[1] = 0;
    const uint32_t ring = S + pages * 16384;
    volatile uint32_t* h = W32(S);
    const uint32_t n = h[0];
    volatile uint32_t* w = h + 4;
    uint32_t mark[S_SLOTS], gone = 0;
    for (uint32_t i = 0; i < n; ++i, w += 4) {
        wait_ge(C + S_HEAD, i + 1);
        const uint32_t len = w[2] & 0xffff, src = ring + i % S_SLOTS * S_PKT, x = w[0] >> 16 & 0xff, y = w[0] >> 24, dst = B + (w[1] >> 16) * 64;
        for (uint32_t d = 0; d < 2; ++d) {
            const uint32_t route = w[2] >> (16 + 8 * d) & 0xff;
            if (route) (d ? l : r).send(src, len, x, y, dst, C + S_ARR, route & 0xf, route >> 4);
        }
        mark[i % S_SLOTS] = noc_nonposted_writes_num_issued[noc_index];
        while (gone <= i && (int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark[gone % S_SLOTS]) >= 0) ++gone;
        W32(C + S_TAIL)[0] = gone;
        // the ring is full: wait until the oldest has left
        while (i + 1 - gone == S_SLOTS) {
            if ((int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark[gone % S_SLOTS]) >= 0) W32(C + S_TAIL)[0] = ++gone;
        }
    }
    noc_async_writes_flushed();
    W32(C + S_TAIL)[0] = n;
    W32(C + S_STAMP)[5] = get_timestamp_32b();
    r.close();
    l.close();
    noc_async_full_barrier();
}
