// Stand-in for a W core in test_k_attention: delivers q (qv at an agreed time, q_rot LEAD cycles earlier) to the K cores
// and waits for o. Also announces the token rows, which the test has already put on the K cores.
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/k_dm.h"

inline void until(uint32_t t) {
    while ((int32_t)(get_timestamp_32b() - t) < 0) {
    }
}

void kernel_main() {
    constexpr uint32_t PERIOD = get_compile_time_arg_val(8), LEAD = get_compile_time_arg_val(9);
    const uint32_t w = get_arg_val<uint32_t>(0), h = w >> 1, part = w & 1;
    const uint32_t kb = get_common_arg_val<uint32_t>(A_BASE), qin = get_common_arg_val<uint32_t>(A_TABLE), cnt_o = get_common_arg_val<uint32_t>(A_CNT_O);
    const uint32_t res = get_common_arg_val<uint32_t>(A_RES), Q = kb + OFF_Q;  // res: word 0 id, word 4 start time, from word 16 4 per layer
    *W(res) = w;
    if (w == 0) {
        *W(res + 32) = (get_timestamp_32b() + 400000) | 1;
        for (uint32_t i = 0; i < 32; ++i) noc_async_write_one_packet(res + 32, at(wxy(i >> 1, i & 1), res + 16), 4);
        noc_async_write_barrier();
    }
    uint32_t T;
    do {
        invalidate_l1_cache();
        T = *W(res + 16);
    } while (T == 0);
    constexpr uint32_t NONE = ~0u;
    uint32_t xy[K];
    for (uint32_t c = 0; c < K; ++c) xy[c] = kxy(c);
    // n tiles of q ([B x 32] at `src`), row u, to slots q.. of K core c, then its count
    auto send = [&](uint32_t src, uint32_t q, uint32_t n, uint32_t c, uint32_t u, uint32_t cnt) {
        noc_async_write_one_packet_set_state(at(xy[c], 0), 32);
        uint32_t s = src + u * 32, d = Q + q * SLOT + h * 32;
        for (uint32_t t = 0; t < n; ++t) {
            noc_async_write_one_packet_with_state(s, d);
            noc_async_write_one_packet_with_state(s + B * 32, d + 512);
            s += B * 64;
            d += SLOT;
        }
        if (cnt != NONE) count_up(at(xy[c], kb + cnt));
    };
    for (uint32_t s = 0; s < NSEQ; ++s) {
        const uint32_t t0 = T + s * PERIOD, src = qin + s * 12 * B * 64;
        volatile tt_l1_ptr uint32_t* st = W(res + 64 + s * 16);
        if (w < K) noc_semaphore_inc(at(kxy(w), kb + CNT_KV), 1);
        if (part) {
            until(t0 - LEAD);
            if constexpr (SPREAD) {
                for (uint32_t t = 0; t < 4; ++t) send(src + (8 + t) * 64, 16 + t, 1, t, 0, CNT_ROT);
            } else {
                for (uint32_t u = 0; u < B; ++u) send(src + 8 * B * 64, 16, 4, u, u, CNT_ROT);
            }
        }
        until(t0);
        st[0] = get_timestamp_32b();
        if constexpr (SPREAD) {
            for (uint32_t t = 0; t < 8; ++t) send(src + t * 64, 8 * part + t, 1, 8 * part + t, 0, NONE);
        } else {
            for (uint32_t u = 0; u < B; ++u) send(src, 8 * part, 8, u, u, CNT_Q);
        }
        st[1] = get_timestamp_32b();
        const uint32_t o = cnt_o + 16 + s * 16 * 64 * B;
        if constexpr (SPREAD) {
            for (uint32_t d = 0; d < 16; ++d) {
                do {
                    invalidate_l1_cache();
                } while (*W(o + d * 64 + 60) == EMPTY);
            }
        } else if (part == 0) {
            wait_count(cnt_o, (s + 1) * K);
            noc_async_write(o, at(wxy(h, 1), o), 16 * 64 * B);
            count_up(at(wxy(h, 1), cnt_o));
        } else {
            wait_count(cnt_o, s + 1);
        }
        st[2] = get_timestamp_32b();
        st[3] = t0;
    }
    noc_async_full_barrier();
}
