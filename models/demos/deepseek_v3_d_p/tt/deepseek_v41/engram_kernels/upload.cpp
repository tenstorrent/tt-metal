#SPDX - FileCopyrightText : © 2026 Tenstorrent AI ULC
#
#SPDX - License - Identifier : Apache - 2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
constexpr auto s_args = TensorAccessorArgs<0>();
constexpr auto d_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
void kernel_main() {
    const uint32_t src = get_arg_val<uint32_t>(0);
    const uint32_t dst = get_arg_val<uint32_t>(1);
    const uint32_t lo = get_arg_val<uint32_t>(2);
    const uint32_t hi = get_arg_val<uint32_t>(3);
    const uint32_t p0 = get_arg_val<uint32_t>(4);
    const auto S = TensorAccessor(s_args, src, ROW_PAGE);
    const auto D = TensorAccessor(d_args, dst, ROW_PAGE);
    cb_reserve_back(0, 1);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    for (uint32_t p = lo; p < hi; ++p) {
        noc_async_read(S.get_noc_addr(p), buf, ROW_PAGE);
        noc_async_read_barrier();
        noc_async_write(buf, D.get_noc_addr(p0 + p), ROW_PAGE);
        noc_async_write_barrier();
    }
}
