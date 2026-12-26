// K core, data movement B: exchanges the query tiles and the exponentials between the K cores (bucket 1), announces them to
// the unpacker, sends o of heads 8-15.
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_dm.h"

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), base = get_common_arg_val<uint32_t>(A_BASE);
    const uint32_t cnt_o = get_common_arg_val<uint32_t>(A_CNT_O), res = get_common_arg_val<uint32_t>(A_RES);
    const uint32_t Q = base + OFF_Q, P = base + OFF_P, user = SPREAD ? 0 : me;
    uint32_t kcore[K], wcore[2 * H];
    for (uint32_t c = 0; c < K; ++c) kcore[c] = Tx::core(kxy(c));
    for (uint32_t w = 0; w < 2 * H; ++w) wcore[w] = Tx::core(wxy(w >> 1, w & 1));
    if constexpr (SPREAD) clear_q_tile(Q + me * SLOT);
    for (uint32_t s = 0; s < NSEQ; ++s) {
        const uint32_t seq = s + 1, e = get_common_arg_val<uint32_t>(A_TABLE) + s * ENTRY * 4, dst = W(e)[2];
        volatile tt_l1_ptr uint32_t* st = W(res + s * 64);
        if ((int32_t)W(e)[5 + 2 * user] < 0) {
            skip_out(8, cnt_o, seq * 2 * H);
            continue;
        }
        if constexpr (SPREAD) {
            wait_q_tile(Q + me * SLOT);
            st[4] = get_timestamp_32b();  // my q tile gathered
            *W(Q + me * SLOT + 1024) = seq;
            to_others(kcore, me, Q + me * SLOT, SLOT, 1, 8);
            st[5] = get_timestamp_32b();
        } else {
            wait_count(base + CNT_ROT, seq * H);
            wait_count(base + CNT_Q, seq * 2 * H);
            st[4] = get_timestamp_32b();
            for (uint32_t t = 0; t < NQ; ++t) *W(Q + t * SLOT + 1024) = seq;
        }
        for (uint32_t i = 0; i < UNITS; ++i) {
            const uint32_t a = P + (SPREAD ? me : i) * SLOT;
            cb_wait_front(SIG_B, 1);
            *W(a + 1024) = seq;
            if constexpr (SPREAD) {
                st[6] = get_timestamp_32b();  // exponentials packed
                to_groups(kcore, me, a, SLOT, 0, 2);
            }
            cb_pop_front(SIG_B, 1);
        }
        st[7] = get_timestamp_32b();  // exponentials sent
        if constexpr (SPREAD) {  // my q tile is used up here; ready it for the next layer once k_a has sent it too
            wait_count(base + Q_DONE, seq);
            noc_async_writes_flushed();
            clear_q_tile(Q + me * SLOT);
        }
        for (uint32_t d = 0; d < OUT_TILES; d += CT) {
            cb_wait_front(SIG_B, 1);
            if (d == 0) st[8] = get_timestamp_32b();  // first o tiles packed
            send_out(wcore, 8, base + OFF_O, dst, cnt_o, SPREAD ? me : d, CT, user, d + CT == OUT_TILES);
            cb_pop_front(SIG_B, 1);
        }
        st[9] = get_timestamp_32b();
        noc_async_write_barrier();
    }
    noc_async_full_barrier();
}
