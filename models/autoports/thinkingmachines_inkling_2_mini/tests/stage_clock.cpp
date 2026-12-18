// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const unsigned now = get_timestamp_32b();
    const auto logs = TensorAccessor(TensorAccessorArgs<0>(), get_arg_val<uint32_t>(0));
    const auto i = get_arg_val<uint32_t>(1);
    const auto l1 = DataflowBuffer(0).get_write_ptr();
    auto* record = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
    record[0] = now;
    record[1] = i;
    record[2] = now ^ i ^ 0x974d83ab;
    noc_async_write(l1, logs.get_noc_addr(i), 32);
    noc_async_write_barrier();
}
