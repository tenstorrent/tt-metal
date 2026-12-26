// K core, data movement B (NoC 1): announces the query and the exponentials to the unpacker, sends o of heads 8-15. Args: user
#include "u_k_dm.hpp"
using namespace d16;
void kernel_main() {
    U_ARGS;
    const uint32_t me = get_arg_val<uint32_t>(0);
    stuck_at = B + STUCK + 16 * DM0;
    uint32_t wcore[K_HEADS];
    for (uint32_t h = 0; h < K_HEADS; ++h) wcore[h] = Tx::core(get_common_arg_val<uint32_t>(KA_W + h));
    k_layers(B, DM0, me, [] { invalidate_l1_cache(); }, [](uint32_t a, uint32_t v) { wait_for(a, v); }, [&](const KLayer& y) {
        if (y.pos < 0) return skip_out(B, 8, y.seq);
        wait_for(B + S_KROT, y.seq * K_HEADS);
        for (uint32_t t = 16; t < KNQ; ++t) *L(B + KQ + t * KSLOT + 1024) = y.seq;
        wait_for(B + S_KQ, y.seq * WS);
        for (uint32_t t = 0; t < 16; ++t) *L(B + KQ + t * KSLOT + 1024) = y.seq;
        stamp(B, DM0, y.item, 0);
        for (uint32_t i = 0; i < K_UNITS; ++i) {
            cb_wait_front(SIG_B, 1);
            *L(B + KP + i * KSLOT + 1024) = y.seq;
            cb_pop_front(SIG_B, 1);
        }
        stamp(B, DM0, y.item, 1);
        for (uint32_t d = 0; d < 16; d += K_CT) {
            cb_wait_front(SIG_B, 1);
            if (d == 0) stamp(B, DM0, y.item, 2);
            send_out(B, wcore, me, 8, d, d + K_CT == 16);
            cb_pop_front(SIG_B, 1);
        }
        stamp(B, DM0, y.item, 3);
        noc_async_write_barrier();
    });
    noc_async_full_barrier();
}
