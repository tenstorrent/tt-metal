// physical (NOC_NODE_ID) coordinates of this core per NoC + free L1 marker
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    for (uint32_t n = 0; n < 2; n++) {
        uint32_t id = NOC_CMD_BUF_READ_REG(n, 0, NOC_NODE_ID);
        o[2 * n] = id & 0x3f;
        o[2 * n + 1] = (id >> 6) & 0x3f;
    }
    o[4] = my_x[0]; o[5] = my_y[0]; o[6] = my_x[1]; o[7] = my_y[1];
    uint64_t t = get_timestamp();
    o[8] = (uint32_t)t;
    for (uint32_t b = 0; b < NUM_DRAM_BANKS; b++) {
        for (uint32_t n = 0; n < 2; n++) {
            uint64_t a = get_noc_addr_from_bank_id<true>(b, 0, n);
            o[16 + 4 * b + 2 * n] = NOC_UNICAST_ADDR_X(a);
            o[17 + 4 * b + 2 * n] = NOC_UNICAST_ADDR_Y(a);
        }
    }
}
