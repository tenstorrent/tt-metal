// Prefill, glue: clears `n` words
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    for (uint32_t i = 0; i < get_common_arg_val<uint32_t>(1); ++i) a[i] = 0;
}
