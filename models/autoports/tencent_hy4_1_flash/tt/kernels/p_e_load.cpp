// Prefill, engram layer: tables of its matmul and its inputs (rows of the host's lookup, bf16 tiles [R][12] per chip) to their homes
#include "p_load.hpp"
void kernel_main() {
    const uint32_t B = get_common_arg_val<uint32_t>(0), v = get_common_arg_val<uint32_t>(1), core = get_arg_val<uint32_t>(0), r0 = get_arg_val<uint32_t>(1), rows = get_arg_val<uint32_t>(2), step = get_arg_val<uint32_t>(3);
    for (uint32_t q = 0; q < rows; ++q)
        for (uint32_t k = 0; k < E_KB; ++k) {
            const uint32_t t = (r0 + q) * 12 + step * E_KB + k;
            noc_async_read(get_noc_addr_from_bank_id<true>(t / 8 & 7, v + (t / 64) * 16384 + t % 8 * 2048), B + E_HOME + (q * E_KB + k) * 2048, 2048);
        }
    load_images(B, core, 2);
}
