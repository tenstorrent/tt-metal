// Prefill sparse attention, stage 3a, head core, BRISC (NoC 1): weights of the head, queries' inputs. Set 0 reads a head's weights and
// passes them on to the same head's cores of the other sets. See p_d3.hpp.
#include "p_d3.hpp"
void kernel_main() {
    const uint32_t B = carg(A_B);
    const Role me(get_arg_val<uint32_t>(0));
    if (!rows_of(me.set())) return;
    Clock clock(B, 1);  // 0 own work, 1 waiting for reads, 2 for weights of set 0, 3 passing them on, 4 for room (compute)
    volatile uint32_t* o = W32(B + P_ONES);
    for (uint32_t i = 0; i < T16 / 4; ++i) o[i] = 0x3F803F80;
    auto inputs = [&](uint32_t i) {
        const uint32_t r = carg(A_ROW0) + me.set() + i * SETS;
        clock(0);
        cb_reserve_back(H_Q, 1);
        clock(4);
        for (uint32_t t = 0; t < 32; ++t) noc_async_read(page(carg(A_QA), T16, r * 32 + t), B + P_QN + t * T16, T16);
        noc_async_read(page(carg(A_ROPE), KRPAGE, r), B + P_ROPE, KRPAGE);
    };
    inputs(0);
    // four portions: two of q_b, two of kv_b
    constexpr uint32_t from[5] = {0, 8, 16, 23, WP};
    if (me.set() == 0) {
        auto read = [&](uint32_t k) {
            for (uint32_t i = from[k]; i < from[k + 1]; ++i) noc_async_read(page(carg(A_W), WPAGE, me.h() * WP + i), B + P_W + i * WPAGE, WPAGE);
        };
        read(0);
        for (uint32_t k = 0; k < 4; ++k) {
            clock(0);
            noc_async_read_barrier();
            clock(1);
            W32(B + STAMP_B)[2 + k] = get_timestamp_32b();
            if (k == 0) cb_push_back(H_Q, 1);
            if (k & 1) cb_push_back(H_W, 1);
            for (uint32_t s = 1; s < SETS; ++s)
                for (uint32_t i = from[k]; i < from[k + 1]; ++i) noc_async_write(B + P_W + i * WPAGE, at(head_core(s, me.h()), B + P_W + i * WPAGE), WPAGE);
            if (k < 3) read(k + 1);
            noc_async_write_barrier();  // counts may overtake data
            clock(3);
            for (uint32_t s = 1; s < SETS; ++s) noc_semaphore_inc(at(head_core(s, me.h()), B + C_W), 1);
        }
    } else {
        clock(0);
        noc_async_read_barrier();
        clock(1);
        W32(B + STAMP_B)[2] = get_timestamp_32b();
        cb_push_back(H_Q, 1);
        for (uint32_t k = 2; k <= 4; k += 2) {
            clock(0);
            wait_ge(B + C_W, k);
            clock(2);
            W32(B + STAMP_B)[1 + k] = get_timestamp_32b();
            cb_push_back(H_W, 1);
        }
    }
    W32(B + STAMP_B)[0] = get_timestamp_32b();
    for (uint32_t i = 1; i < rows_of(me.set()); ++i) {
        inputs(i);
        clock(0);
        noc_async_read_barrier();
        clock(1);
        cb_push_back(H_Q, 1);
    }
    noc_async_full_barrier();
    clock.end(0);
}
