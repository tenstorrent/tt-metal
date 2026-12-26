// K core, data movement B (NoC 1): announces the query to the unpacker, sends o of heads 8-15. Args: user
#include "u_k_dm.hpp"
#if HAS_DSA == 2
#include "u_give_up.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_b.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_kb.hpp"
#elif HAS_DSA
#include "d_b.hpp"
#endif
#ifndef K_SPARSE_ONLY
#define K_SPARSE_ONLY 0
#endif
using namespace d16;
void kernel_main() {
    U_ARGS;
    const uint32_t me = get_arg_val<uint32_t>(0);
    stuck_at = B + STUCK + 16 * DM0;
    uint32_t wcore[K_HEADS];
#if HAS_DSA == 1
    dsa::start();
#endif
    for (uint32_t h = 0; h < K_HEADS; ++h) wcore[h] = Tx::core(get_common_arg_val<uint32_t>(KA_W + h));
    k_layers(B, DM0, me, [] { invalidate_l1_cache(); }, [](uint32_t a, uint32_t v) { wait_for(a, v); }, [&](const KLayer& y) {
        if (K_SPARSE_ONLY) return;
        if (y.pos < 0) return skip_out(B, 8, y.seq);
        wait_for(B + S_KROT, y.seq * K_HEADS);
        for (uint32_t t = 16; t < KNQ; ++t) *L(B + KQ + t * KSLOT + 1024) = y.seq;
        wait_for(B + S_KQ, y.seq * WS);
        for (uint32_t t = 0; t < 16; ++t) *L(B + KQ + t * KSLOT + 1024) = y.seq;
        stamp(B, DM0, y.item, 0);
        for (uint32_t d = 0; d < 16; d += K_CT) {
            cb_wait_front(SIG_B, 1);
            if (d == 0) stamp(B, DM0, y.item, 2);
            send_out(B, wcore, me, 8, d, d + K_CT == 16);
            cb_pop_front(SIG_B, 1);
        }
        stamp(B, DM0, y.item, 3);
        noc_async_write_barrier();
    }, [&]([[maybe_unused]] const KJob& j) {
#if HAS_DSA == 2
        vs::item(U_SEL_JOB(j.seq, j.layer));
        vs::keys(U_SEL_JOB(j.seq, j.layer));
        noc_async_write_barrier();
#elif HAS_DSA
        dsa::item(dsa::Job{j.seq, (uint32_t)j.pos, j.slot, j.layer, 0});
        // Done means that nothing of this job can arrive any more: the window layers use the same space. A short text needs no selection, so
        // nobody has waited for the index query and the head weights
        for (uint32_t c : {dsa::C_W, dsa::C_ROW, dsa::C_QI, dsa::C_QI + 16, dsa::C_QV, dsa::C_QV + 16}) wait_for(B + DBLK + c, j.seq);
        noc_semaphore_inc(dsa::kat(0, B + S_KJ), 1);
        if (me == 0) {  // the next job's inputs may come when all cores are done: each has room for one
            wait_for(B + S_KJ, 2 * dsa::K * j.seq);
            for (uint32_t w = 0; w < WS; ++w) noc_semaphore_inc(at(dsa::arg(dsa::A_WXY + w), B + S_GO), 1);
            for (uint32_t k = 0; k < U; ++k) noc_semaphore_inc(dsa::kat(k, B + S_GO), 1);
        }
#endif
    });
#if HAS_DSA == 1
    dsa::finish();
#endif
    noc_async_full_barrier();
}
