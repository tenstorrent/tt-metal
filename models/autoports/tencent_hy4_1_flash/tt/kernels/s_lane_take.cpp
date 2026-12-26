// fabric lane, the other RISC (NoC 0): hands out what the sparse layers' exchanges bring (s_d_lane.hpp), a batch of rows at a time. Args: lane index
#include "s_dm.hpp"
#include "s_d_lane.hpp"
using namespace sv;
void kernel_main() {
    U_ARGS;
    U_WHO(DM1);
    dsa::LaneTake sparse[dsa::NB];
    for (uint32_t i = 0; i < dsa::NB; ++i) {
        dsa::LaneTake& s = sparse[i];
        s.me = get_arg_val<uint32_t>(0), s.chip = chip, s.L = dsa::arg(dsa::A_L) + i * dsa::L_SIZE, s.B = dsa::arg(dsa::A_B), s.WO = dsa::arg(dsa::A_WO), s.row = i;
        s.init();
    }
    uint32_t& batch = cnt[0];
    for (uint32_t it = item0; it < item0 + items; ++it) {
        if (!is_sparse(entry(B, it, tab0)[T_KIND])) continue;
        wait_for(B + S_X, it + 1);  // the header is this step's
        const volatile tt_l1_ptr uint32_t* pos = L(B + HDR + 4 * H_POS);
        for (uint32_t u = 0; u < U; u += dsa::NB) {
            if ((int32_t)pos[u] < 0) break;
            ++batch;
            for (uint32_t i = 0; i < dsa::NB; ++i)
                if ((int32_t)pos[u + i] >= 0) sparse[i].begin(batch, dsa::arg(dsa::A_W) + (u + i) * OSUM1);  // every row has an area on the W cores
            while (sparse[0].on() || sparse[1].on() || sparse[2].on() || sparse[3].on())
                for (dsa::LaneTake& s : sparse) if (s.on()) s.look();
        }
    }
    for (dsa::LaneTake& s : sparse) s.save();
    noc_async_full_barrier();
    cnt.save(items);
}
