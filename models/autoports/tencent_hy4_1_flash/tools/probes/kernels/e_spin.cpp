// spins DUR cycles from its start and records start / end; PAD nops of never-executed code set the binary size
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t t0 = (uint32_t)get_timestamp();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    const uint32_t dur = get_arg_val<uint32_t>(1);
    if (dur == 0xffffffff) {
        asm volatile(".rept " PAD "\n nop\n .endr\n");
    }
    while ((uint32_t)get_timestamp() - t0 < dur) {}
    o[0] = t0;
    o[1] = (uint32_t)get_timestamp();
}
