// all-reduce lane, NCRISC: packet counters -> CB pushes (the routers write straight into the CBs)
#include "fab_ring.hpp"
constexpr uint32_t PKT = get_compile_time_arg_val(0), NP = get_compile_time_arg_val(1), PT = get_compile_time_arg_val(2);
constexpr uint32_t K = get_compile_time_arg_val(3), NG = NP == 1 ? 1 : NP / (2 * K), GT = NP * PT / NG;
static_assert(NG * GT == NP * PT);
void kernel_main() {
    const uint32_t sync = get_arg_val<uint32_t>(0), me = get_arg_val<uint32_t>(1), iters = get_arg_val<uint32_t>(2);
    uint32_t c = 0;
    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t p = 0; p < NG; p++) {
            c++;
            for (uint32_t k = 1; k < 4; k++) {
                const uint32_t q = (me + (k == 2 ? 3 : k == 3 ? 2 : 1)) & 3;  // the 2-hop source last
                fr::wait_ge(sync + 16 * q, c);
                if constexpr (NP > 1) fr::wait_ge(sync + 16 * (q + 4), c);
                cb_reserve_back(q, GT);
                cb_push_back(q, GT);
                if (it + 1 == iters && p + 1 == NG) {
                    fr::W(sync + 176)[k] = (uint32_t)get_timestamp();
                }
            }
        }
    }
}
