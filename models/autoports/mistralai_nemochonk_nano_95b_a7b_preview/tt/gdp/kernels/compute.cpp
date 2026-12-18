// GDP decode stage, standalone compute: runtime arg 0 = items on this core. The math is in gdp_compute.h.
#include "gdp_compute.h"

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(gdp::cb_h, gdp::cb_hc, gdp::cb_c);
    gdp::wait_constants();
    for (uint32_t it = 0; it < items; ++it) {
        gdp::item();
    }
}
