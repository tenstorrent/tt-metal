// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Multicast half of a split injector on the Mcast helper channel (handshake per round): NC round classes, each from its
// staging CB (filled by mcs_*_reader.cpp on the other RISC) to the receivers' landing CB.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "mcs_stream.hpp"

using namespace dataflow_kernel_lib;

#define MCS_CLASS(K)                                                                                     \
    mcs::SendClass {                                                                                     \
        get_compile_time_arg_val(1 + 6 * (K)), get_compile_time_arg_val(2 + 6 * (K)),                    \
            get_write_ptr(get_compile_time_arg_val(3 + 6 * (K))), get_compile_time_arg_val(4 + 6 * (K)), \
            get_compile_time_arg_val(5 + 6 * (K)), get_compile_time_arg_val(6 + 6 * (K))                 \
    }

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
#ifdef MCS_CH_KW
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("kw_ct_offset"), get_named_compile_time_arg_val("kw_rt_offset")>();
#else
    constexpr auto mc =
        McastArgs<get_named_compile_time_arg_val("qr_ct_offset"), get_named_compile_time_arg_val("qr_rt_offset")>();
#endif
    Noc noc;
    auto pipe = mc.sender(noc);
    const mcs::SendClass all[4] = {MCS_CLASS(0), MCS_CLASS(1), MCS_CLASS(2), MCS_CLASS(3)};
    for (uint32_t k = 0; k < NC; ++k) {
        const mcs::SendClass& s = all[k];
        for (uint32_t c = 0; c < s.count; ++c) {
            cb_wait_front(s.stage_cb, s.stage_pages);
            pipe.send(get_read_ptr(s.stage_cb), s.land_base + (c % s.recv_depth) * s.slot_bytes, s.slot_bytes);
            cb_pop_front(s.stage_cb, s.stage_pages);
        }
    }
}
