// Prefill, shuffle, lane core: sends the ring's runs over its link in its direction.
#include "p_fab.hpp"
#include "p_s.hpp"
#ifdef SIDE_ARGS
#include "p_side.hpp"
#endif
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), C = B + get_common_arg_val<uint32_t>(1), S = B + get_common_arg_val<uint32_t>(2), pages = get_common_arg_val<uint32_t>(4);
    size_t a = 1;
    pf::Dir f;
    f.open(a, C + S_HDRS);
    static_assert(pf::PF_HDR * pf::HDR_BYTES <= S_HDRS_END - S_HDRS);
    // every chip says that it is here, and waits for the other three
    f.send(C + S_NOTE, 16, my_x[noc_index], my_y[noc_index], C + S_NOTE, C + S_READY, 3);
    const uint32_t want = W32(C + S_WANT)[0] + 3;
    W32(C + S_WANT)[0] = want;
#ifdef S_TWO
    invalidate_l1_cache();
    if ((int32_t)(W32(C + S_READY)[0] - want) < 0) ++W32(C + S_CNT)[4];
#endif
    wait_ge(C + S_READY, want);
    W32(C + S_STAMP)[4] = get_timestamp_32b();
    wait_ge(C + S_TABLE + 4, 1);
    W32(C + S_TABLE)[1] = 0;
    const uint32_t ring = S + pages * 16384;
    volatile uint32_t* h = W32(S);
    const uint32_t n = h[0];
    volatile uint32_t* w = h + 4;
    uint32_t mark[S_SLOTS], gone = 0;
    uint32_t i = 0;
    for (volatile uint32_t* end = w + 4 * n; w < end; ++i, w += 4) {
        wait_ge(C + S_HEAD, i + 1);
        const uint32_t src = ring + i % S_SLOTS * S_PKT, x = w[0] >> 16 & 0xff, y = w[0] >> 24, dst = B + (w[1] >> 16) * 64;
        uint32_t len = w[2] & 0xffff;
        for (; w[2] & S_MORE; w += 4) len += w[6] & 0xffff;
        const uint32_t route = w[2] >> 16 & 0xff;
#ifdef S_TWO
        const uint32_t count = C + (w[3] ? uint32_t(S_ARR2) : uint32_t(S_ARR));
#else
        const uint32_t count = C + S_ARR;
#endif
        f.send(src, len, x, y, dst, count, route & 0xf, route >> 4, w[2] >> 24 & 1);
        mark[i % S_SLOTS] = noc_nonposted_writes_num_issued[noc_index];
        while (gone <= i && (int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark[gone % S_SLOTS]) >= 0) ++gone;
        W32(C + S_TAIL)[0] = gone;
        // the ring is full: wait until the oldest has left
#ifdef S_TWO
        if (i + 1 - gone == S_SLOTS) ++W32(C + S_CNT)[5];
#endif
        while (i + 1 - gone == S_SLOTS) {
            if ((int32_t)(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT) - mark[gone % S_SLOTS]) >= 0) W32(C + S_TAIL)[0] = ++gone;
        }
    }
    noc_async_writes_flushed();
    W32(C + S_TAIL)[0] = i;
    W32(C + S_STAMP)[5] = get_timestamp_32b();
    f.close();
#ifdef SIDE_ARGS
    side_work(B, get_arg_val<uint32_t>(0));
#endif
    noc_async_full_barrier();
}
