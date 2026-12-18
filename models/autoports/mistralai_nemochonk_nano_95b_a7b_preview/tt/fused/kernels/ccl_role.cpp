// SPDX-License-Identifier: Apache-2.0
// CCL role kernel: the line all-gather sender (ccl.hpp); BRISC forward, NCRISC backward.
#include "fused_common.hpp"
#include "ccl.hpp"

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC) || defined(COMPILE_FOR_BRISC)
    ncf::ccl::line_send<get_named_compile_time_arg_val("ccl_hdrs")>(ncf::ArgCursor{0, false}, tr);
#endif
}
