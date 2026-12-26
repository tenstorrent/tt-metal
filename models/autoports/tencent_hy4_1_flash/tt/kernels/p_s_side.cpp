// Prefill, shuffle, second data movement core of all but the lane cores: see p_side.hpp
#include "p_side.hpp"
void kernel_main() { side_work(get_common_arg_val<uint32_t>(0), get_arg_val<uint32_t>(0)); }
