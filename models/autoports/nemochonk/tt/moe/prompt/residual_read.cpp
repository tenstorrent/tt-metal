// SPDX-License-Identifier: Apache-2.0
#include "../../terminal/prompt_residual.hpp"
#include "api/dataflow/dataflow_api.h"

// One producer for the two-row CB3. Each immutable residual is needed
// first by the shared-input mix and then by the final routed combine.
void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), helpers = get_compile_time_arg_val(1);
    static_assert(rows == 4096 && helpers == 16);
    const auto first = get_arg_val<uint32_t>(0);
    const auto src = TensorAccessor(TensorAccessorArgs<4>(), get_arg_val<uint32_t>(1), residual_bytes);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t row = first; row < rows; row += helpers) {
            cb_reserve_back(3, 9);
            for (uint32_t j = 0; j < 3; ++j) {
                noc_async_read(src.get_noc_addr(row * 3 + j), get_write_ptr(3) + j * residual_bytes, residual_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(3, 9);
        }
    }
}
