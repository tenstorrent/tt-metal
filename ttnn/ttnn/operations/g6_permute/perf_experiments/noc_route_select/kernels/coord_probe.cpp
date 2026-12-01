// Probe: per core, the raw NOC_NODE_ID of both NoCs and the DRAM bank coordinate table of both NoCs.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"

constexpr uint32_t num_banks = get_compile_time_arg_val(0);
constexpr auto out_args = TensorAccessorArgs<1>();

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t idx = get_arg_val<uint32_t>(0);
    const auto out = TensorAccessor(out_args, out_addr, 256);
    cb_reserve_back(0, 1);
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(0));
    rec[0] = NOC_CMD_BUF_READ_REG(0, 0, NOC_NODE_ID);
    rec[1] = NOC_CMD_BUF_READ_REG(1, 0, NOC_NODE_ID);
    rec[2] = my_x[0];
    rec[3] = my_y[0];
    rec[4] = my_x[1];
    rec[5] = my_y[1];
    for (uint32_t b = 0; b < num_banks; ++b) {
        rec[8 + b] = dram_bank_to_noc_xy[0][b];
        rec[24 + b] = dram_bank_to_noc_xy[1][b];
        const uint64_t a0 = get_noc_addr_from_bank_id<true>(b, 0, 0);
        const uint64_t a1 = get_noc_addr_from_bank_id<true>(b, 0, 1);
        rec[40 + b] = (NOC_UNICAST_ADDR_Y(a0) << 8) | NOC_UNICAST_ADDR_X(a0);
        rec[48 + b] = (NOC_UNICAST_ADDR_Y(a1) << 8) | NOC_UNICAST_ADDR_X(a1);
    }
    noc_async_write(get_write_ptr(0), out.get_noc_addr(idx), 256);
    noc_async_write_barrier();
}
