// SPDX-License-Identifier: Apache-2.0
// HUB role kernel (hub.hpp). Per-core runtime args: NCRISC hub reader args, BRISC hub writer args; TRISC common
// runtime args: the sublayer's coefficients.
#include "fused_common.hpp"
#include "hub.hpp"

void kernel_main() {
    ncf::Tracer tr;
    tr.init(get_named_compile_time_arg_val("trace_addr"));
#if defined(COMPILE_FOR_NCRISC)
    ncf::hub::reader(ncf::ArgCursor{0, false}, tr);
#elif defined(COMPILE_FOR_BRISC)
    ncf::hub::writer(ncf::ArgCursor{0, false}, tr);
#else
    ncf::hub::compute(ncf::ArgCursor{0, true}, tr);
#endif
}
