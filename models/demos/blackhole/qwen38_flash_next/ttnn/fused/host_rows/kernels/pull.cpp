// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// host_rows: one message of an H2D socket (the host's pinned memory) into a tensor's pages, which it holds in order.
// Compile-time args: 0 cb, 1 socket config address, 2 pages, 3 page bytes, accessor.  Runtime args: 0 the tensor.

#include "api/dataflow/dataflow_api.h"
#include "api/socket_api.h"

constexpr uint32_t cb = get_compile_time_arg_val(0), config = get_compile_time_arg_val(1);
constexpr uint32_t pages = get_compile_time_arg_val(2), page_bytes = get_compile_time_arg_val(3);
constexpr auto out_args = TensorAccessorArgs<4>();

void kernel_main() {
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(0));
    const uint32_t base = get_write_ptr(cb);
    SocketReceiverInterface socket = create_receiver_socket_interface(config);
    set_receiver_socket_page_size(socket, pages * page_bytes);
    socket_wait_for_pages(socket, 1);
    uint64_t from = (static_cast<uint64_t>(socket.h2d.data_addr_hi) << 32 | socket.h2d.data_addr_lo) + socket.read_ptr -
                    socket.fifo_addr;
    for (uint32_t done = 0; done < pages * page_bytes;) {
        const uint32_t left = pages * page_bytes - done, chunk = left < NOC_MAX_BURST_SIZE ? left : NOC_MAX_BURST_SIZE;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            noc_index, socket.h2d.pcie_xy_enc, from + done, base + done, chunk);
        done += chunk;
    }
    noc_async_read_barrier();
    noc_async_read_clear_pcie_state(noc_index, read_cmd_buf);
    for (uint32_t page = 0; page < pages; ++page) {
        noc_async_write(base + page * page_bytes, out.get_noc_addr(page), page_bytes);
    }
    noc_async_write_barrier();
    socket_pop_pages(socket, 1);
    socket_notify_sender(socket);
    update_socket_config(socket);
    noc_async_write_barrier();
}
