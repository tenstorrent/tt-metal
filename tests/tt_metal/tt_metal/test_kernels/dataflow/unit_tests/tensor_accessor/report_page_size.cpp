// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 kernel. Constructs a TensorAccessor from each of its two tensor bindings ("input_tensor" and
// "second_tensor") without passing a page size, and writes the aligned page size each accessor reports to the L1
// address given by the runtime arg "result_addr", for host-side verification.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
#include "risc_common.h"
#endif

void kernel_main() {
    const uint32_t result_addr = get_arg(args::result_addr);

    // The page size is intentionally not given: it comes from the tensor binding.
    const auto input_accessor = TensorAccessor(tensor::input_tensor);
    const auto second_accessor = TensorAccessor(tensor::second_tensor);

    CoreLocalMem<uint32_t> result(result_addr);
    result[0] = input_accessor.get_aligned_page_size();
    result[1] = second_accessor.get_aligned_page_size();
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    // Quasar L1 is cacheable: flush so the host sees the values in node memory.
    flush_l2_cache_range(result_addr, 2 * sizeof(uint32_t));
#endif
}
