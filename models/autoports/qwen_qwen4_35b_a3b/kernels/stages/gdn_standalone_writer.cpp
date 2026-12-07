// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gdn_standalone_cfg.hpp"

void kernel_main() {
    GdnRt a = gdn_standalone_rt();
    for (uint32_t r = 0; r < GDN_REPS; r++) {
        a.xbase = r * a.nb;
        gdn_writer<GdnStandaloneCfg>(a);
    }
#if defined(GDN_TS)
    {  // timeline probe: the stamp page's first 512 B -> row of the probe tensor
        const auto ts = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), get_arg_val<uint32_t>(10), 512);
        noc_async_write(get_write_ptr(GdnStandaloneCfg::CB_TS), ts.get_noc_addr(get_arg_val<uint32_t>(11)), 512);
        noc_async_write_barrier();
    }
#endif
}
