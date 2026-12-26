// the lanes of the DSA block alone (tests/test_dsa.py). SEND 1: to the other chips (NoC 1), 0: hands out what arrives (NoC 0)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/d_lane.hpp"
using namespace dsa;
void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), N = arg(A_N), L = arg(A_L);
#if SEND
    size_t a = 1;
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    LaneSend s{me, arg(A_CHIP), L, arg(A_B)};
    s.init();
    for (uint32_t it = 0; it < N; ++it) s.item(r, l);
    noc_async_writes_flushed();
    r.close();
    l.close();
#else
    LaneTake t{me, arg(A_CHIP), L, arg(A_B), arg(A_W), arg(A_WO)};
    for (uint32_t it = 0; it < N; ++it) t.item(W(L + L_STAMPS + (it & 7) * 16));
#endif
    noc_async_full_barrier();
}
