// standalone (tests/test_v_sel.py)
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_lane.hpp"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_table.hpp"
void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    size_t a = 1;
    fr::Dir r, l;
    r.open(a);
    l.open(a);
    v_items([&](const vs::Job& j) { vs::item(j, me, r, l); });
    noc_async_writes_flushed();
    r.close();
    l.close();
    noc_async_full_barrier();
}
