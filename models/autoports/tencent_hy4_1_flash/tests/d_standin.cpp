// Stand-in for a W core in test_dsa: GAP after the item before (so the chips start within the skew of its end) delivers its parts of kv_a, of the index query and, LEAD later, of the
// latent queries, then waits for the four chips' sums. Input per item: 736 + 64 fp32, then 128 + 64 bf16.
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_dm.h"
using namespace dsa;
inline void until(uint32_t t) {
    while ((int32_t)(get_timestamp_32b() - t) < 0) {}
}
void kernel_main() {
    constexpr uint32_t GAP = get_compile_time_arg_val(0), LEAD = get_compile_time_arg_val(1), IN = 3584;
    const uint32_t w = get_arg_val<uint32_t>(0), src0 = get_arg_val<uint32_t>(1), res = get_arg_val<uint32_t>(2), bank = w >> 2, r = w & 3;
    const uint32_t B = arg(A_B), L = arg(A_L), WB = arg(A_W), N = arg(A_N), chip = arg(A_CHIP);
    uint32_t t0 = 0;
    for (uint32_t it = 0; it < N; ++it) {
        if (w == 0) {  // common start on this chip
            *W(res + 32) = (get_timestamp_32b() + (it ? GAP : 400000)) | 1;
            for (uint32_t i = 0; i < 32; ++i) noc_async_write_one_packet(res + 32, at(arg(A_WXY + i), res + 16), 4);
            noc_async_write_barrier();
        }
        const uint32_t before = t0;
        do { invalidate_l1_cache(); t0 = *W(res + 16); } while (t0 == before);
        const uint32_t s = src0 + it * IN, q = s + 3200;
        volatile tt_l1_ptr uint32_t* st = W(res + 64 + it * 16);
        until(t0);
        st[0] = get_timestamp_32b();
        noc_async_write_one_packet(s + 2944, kat(bank, B + SUMIN + r * 256), 256);
        noc_semaphore_inc(kat(bank, B + C_SUM), 1);
        for (uint32_t j = 0; j < 12; ++j) {
            const uint32_t i = (j + 11 + w) % 12;
            noc_async_write_one_packet(s + i * 256, kat(8 + i, B + SUMIN + w * 256), i == 11 ? 128 : 256);
            noc_semaphore_inc(kat(8 + i, B + C_SUM), 1);
        }
        until(t0 + LEAD);
        const uint32_t dst = L + LX1 + chip * X1 + bank * 32;
        {
            const uint32_t lane = arg(A_LXY + (r >> 1)), t1 = (r & 1) * 4;  // latents 128 r ..: tiles t1 .. t1 + 3 of the lane's 9
            for (uint32_t i = 0; i < 8; ++i) noc_async_write_one_packet(q + i * 32, at(lane, dst + (t1 * 2 + i) * 256), 32);
            noc_semaphore_inc(at(lane, L + L_OWN + 16), 1);
        }
        if (r == 3) {
            for (uint32_t l = 0; l < 2; ++l) {
                for (uint32_t f = 0; f < 2; ++f) noc_async_write_one_packet(q + 256 + (l * 2 + f) * 32, at(arg(A_LXY + l), dst + (16 + f) * 256), 32);
                noc_semaphore_inc(at(arg(A_LXY + l), L + L_OWN + 16), 1);
            }
        }
        wait_for(WB + W_OL, 4 * (it + 1));
        st[1] = get_timestamp_32b();
        for (uint32_t i = 0; i < 1088; ++i) W(res + 1024 + it * 4352)[i] = W(WB + W_NUM)[i];  // keep for the check
    }
    noc_async_full_barrier();
}
