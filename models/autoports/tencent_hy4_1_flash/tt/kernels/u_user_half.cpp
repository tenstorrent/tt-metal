// user core, second data-movement RISC: the 16 best of the second half of the user's routing scores, as (value, id) lists
#if HAS_DSA == 2
#pragma GCC optimize("Os")  // the core's kernels must fit the kernel buffer (70,704 B)
#endif
#include "u_best.hpp"
#if HAS_DSA == 2
#include "u_att_dm.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_u.hpp"
#endif
using namespace d16;
void kernel_main() {
    U_ARGS;
    U_WHO(DM1);
    const uint32_t me = get_arg_val<uint32_t>(0);
    uint32_t& moe = cnt[0];
#if HAS_DSA == 2
    uint32_t& sparse = cnt[1];
#endif
#if HAS_DSA == 2
    reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
#endif
    for (uint32_t it = item0; it < item0 + items; ++it) {
        const uint32_t kind = entry(B, it, ntab)[T_KIND];
#if HAS_DSA == 2
        if (kind == DSA) {
            ++sparse;
            wait_for(B + S_X, it + 1);  // the header is this step's
            const uint32_t pos = L(B + HDR + 4 * H_POS)[me];
            if ((int32_t)pos < 0) continue;
            uint32_t sub = 0;  // number of the layer among the sparse ones
            for (uint32_t i = 0; i < it % ntab; ++i) sub += entry(B, i, ntab)[T_KIND] == DSA;
            const uint32_t lanes[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
            vs::item(U_SEL_JOB(sparse, sub));
            stamp(B, DM1, it, 0);
            const Attend a{B, me, chip, it, sparse, get_common_arg_val<uint32_t>(V_ARG0 + vs::A_END) + sub * get_common_arg_val<uint32_t>(V_ARG0 + vs::A_END + 1), 1, pos};
            Attend::Ahead h;
            a.run(h, RD_B, FR_B);
            stamp(B, DM1, it, 1);
            a.parts(lanes, FR_B);
            stamp(B, DM1, it, 2);
            a.gather(nullptr, RD_B);
            a.rows([](uint32_t h) { return get_arg_val<uint32_t>(4 + h); }, FR_B);
            stamp(B, DM1, it, 3);
        }
#endif
        if (kind != MOE) continue;
        wait_for(B + S_SC, ++moe);
        const uint32_t row = B + SCORES + me * 64;
        Best best;
        best.scan(row, 16, 32);
        volatile tt_l1_ptr uint32_t* o = L(B + THALF);
        for (uint32_t i = 0; i < TOPK; ++i) o[i] = L(row)[best.id[i] / 16 * 256 + best.id[i] % 16], o[TOPK + i] = best.id[i];
        (void)o[2 * TOPK - 1];
        *L(B + S_HALF) = moe;
    }
#if HAS_DSA == 2
    noc_async_full_barrier();
#endif
    cnt.save(items);
}
