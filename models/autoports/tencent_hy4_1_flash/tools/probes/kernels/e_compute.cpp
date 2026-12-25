#include <cstdint>
#include "api/compute/common.h"
void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0xffffffff) {
        asm volatile(".rept " PAD "\n nop\n .endr\n");
    }
}
