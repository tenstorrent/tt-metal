// SPDX-License-Identifier: Apache-2.0
// probe_mm_unpack sink (NCRISC): consumes NOUT output tiles one at a time; the last NLAST stay for the host.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

constexpr uint32_t cb_out = get_compile_time_arg_val(0);
constexpr uint32_t NOUT = get_compile_time_arg_val(1);
constexpr uint32_t TO = get_compile_time_arg_val(2);
constexpr uint32_t NLAST = get_compile_time_arg_val(3);

void kernel_main() {
    const uint32_t ao = get_arg_val<uint32_t>(0);
    constexpr auto args = TensorAccessorArgs<4>();
    const auto so = TensorAccessor(args, ao, TO);
    for (uint32_t i = 0; i < NOUT; ++i) {
        cb_wait_front(cb_out, 1);
        if (i + NLAST >= NOUT) {
            noc_async_write(get_read_ptr(cb_out), so.get_noc_addr(i + NLAST - NOUT), TO);
            noc_async_write_barrier();
        }
        cb_pop_front(cb_out, 1);
    }
}
