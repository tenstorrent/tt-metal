// SPDX-License-Identifier: Apache-2.0
#include "prompt_rows.hpp"
#include "projection_reader.hpp"
#ifdef NEMO_HIDDEN_READER
#include "hidden_io.hpp"
#endif
void kernel_main() {
    read_projection();
#ifdef NEMO_HIDDEN_READER
    // This RISC has finished loading shared W2 weights into CB26.
    // It can now fill the two CB27 stripes while BRISC stages W1.
    constexpr auto rows = get_compile_time_arg_val(2);
    static_assert(NEMO_SPLIT_SHARED == 2 && rows == prompt_rows::local && shared_pairs == 2);
    const uint32_t index = 2 * get_arg_val<uint32_t>(0) + get_arg_val<uint32_t>(1) / 2;
    for (uint32_t row = 0; row < rows; row += 32) {
        if (row % hidden_l1::panel == 0) {
            projection::wait_for_w1(row / hidden_l1::panel);
        }
        projection::read_hidden(row, index, [](uint32_t lane) { return get_arg_val<uint32_t>(11 + lane); });
    }
    // Each W2 output still depends on completed CB27 reads. BRISC
    // drains the whole output panel before staging the next W1 input.
#ifdef NEMO_SPLIT_EXPAND
    // Only now may this RISC wait for new space in CB26.
    read_projection(true);
#endif
#endif
}
