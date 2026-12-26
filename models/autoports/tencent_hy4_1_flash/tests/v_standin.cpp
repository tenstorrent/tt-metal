// user cores of test_v_sel, second data-movement RISC: gives the items' queries, GAP after all users of the chip are through with the
// item before, and keeps the lists. Per item: query 4096 + 64 B, token key and position's cos and sin 512 + 512 B; result 2176 B: times, HDR2, HDR1, LST
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_kb.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_table.hpp"
using namespace vs;
void kernel_main() {
    constexpr uint32_t GAP = get_compile_time_arg_val(0), KEYS = get_compile_time_arg_val(1);
    const uint32_t me = get_arg_val<uint32_t>(0), qs = get_arg_val<uint32_t>(1), res = get_arg_val<uint32_t>(2), B = arg(A_VU);
    v_items([&](const Job& J) {
        const uint32_t it = J.seq - 1 - get_common_arg_val<uint32_t>(A_END + 3), r = res + 64 + it * 2176;
        noc_async_read(get_noc_addr(qs + it * 5184), B + UQ, 4096);
        noc_async_read(get_noc_addr(qs + it * 5184 + 4096), B + UW, 64);
        noc_async_read_barrier();
        noc_semaphore_inc(at(arg(A_UXY), res), 1);
        if (me == 0) {
            do { invalidate_l1_cache(); } while (*W(res) != (it + 1) * U);
            W(res + 32)[0] = (clock() + (it ? GAP : 400000)) | 1;
            W(res + 32)[3] = J.seq;
            for (uint32_t i = 0; i < U; ++i) noc_async_write_one_packet(res + 32, at(arg(A_UXY + i), res + 16), 16);
            noc_async_writes_flushed();
        }
        wait_eq(res + 28, J.seq);
        const uint32_t t0 = W(res + 16)[0];
        while ((int32_t)(clock() - t0) < 0) {}
        *W(B + V_IN) = J.seq;
        W(r)[0] = t0;
        if (KEYS) send_key(J, me, qs + it * 5184 + 4160, qs + it * 5184 + 4672, res + 48);
        wait_eq(B + C_L1, J.seq);
        W(r)[1] = clock();
        wait_eq(B + C_L2, J.seq);
        W(r)[2] = clock();
        for (uint32_t i = 0; i < 4 + 4 + PRIOR + 1; ++i) W(r + 16)[i] = W(B + HDR2)[i];
        for (uint32_t i = 0; i < 12; ++i) W(res + 64 + 2176 * 16 + it * 48)[i] = W(B + UST + (J.seq & 3) * 64)[i];
        W(B + 0x30)[0] = J.seq;
    });
    noc_async_full_barrier();
}
