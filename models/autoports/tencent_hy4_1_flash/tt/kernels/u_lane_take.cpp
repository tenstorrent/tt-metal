// fabric lane, the other RISC (NoC 0): hands out what the sparse layers' exchanges bring (d_lane.hpp), one job per user. Args: lane index
#include "u_dm.hpp"
#include "d_lane.hpp"
using namespace d16;
void kernel_main() {
    U_ARGS;
    U_WHO(DM1);
    dsa::LaneTake sparse{get_arg_val<uint32_t>(0), chip, dsa::arg(dsa::A_L), dsa::arg(dsa::A_B), dsa::arg(dsa::A_W), dsa::arg(dsa::A_WO)};
    sparse.init();
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (entry(B, it, ntab)[T_KIND] != DSA) continue;
        wait_for(B + S_X, it + 1);  // the header is this step's
        for (uint32_t u = 0; u < U; ++u) {
            if ((int32_t)L(B + HDR + 4 * H_POS)[u] < 0) continue;
            sparse.WB = dsa::arg(dsa::A_W) + u * OSUM1;  // every user has an area on the W cores
            sparse.item(L(dsa::arg(dsa::A_L) + dsa::L_STAMPS + (sparse.seq & 7) * 16));
        }
    }
    sparse.save();
    noc_async_full_barrier();
    cnt.save(items);
}
