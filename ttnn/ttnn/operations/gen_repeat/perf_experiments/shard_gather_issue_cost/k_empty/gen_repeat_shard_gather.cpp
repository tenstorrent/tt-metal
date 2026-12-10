// Floor probe (WRONG OUTPUT by design): the shard-gather kernel with no reads, to measure the launch floor.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t shard_count = get_arg_val<uint32_t>(2);
    (void)shard_count;
}
