// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"

void kernel_main() {
    Noc noc;

    uint32_t head_size = get_arg_val<uint32_t>(0);
    uint32_t num_q_heads = get_arg_val<uint32_t>(1);
    uint32_t num_q_heads_per_core = get_arg_val<uint32_t>(2);
    uint32_t remote_q_head_start_idx = get_arg_val<uint32_t>(3);
    uint32_t start_q_x = get_arg_val<uint32_t>(4);
    uint32_t start_q_y = get_arg_val<uint32_t>(5);
    uint32_t q_base_addr = get_arg_val<uint32_t>(6);
    uint32_t q_start_addr = get_arg_val<uint32_t>(7);
    uint32_t q_offset = get_arg_val<uint32_t>(8);
    constexpr uint32_t cb_id_q_out = get_compile_time_arg_val(0);

    bool read_kv_heads = get_arg_val<uint32_t>(9);

    uint32_t num_x = get_arg_val<uint32_t>(18);
    tt_l1_ptr uint32_t* in0_mcast_noc_x = (tt_l1_ptr uint32_t*)(get_arg_addr(19));
    tt_l1_ptr uint32_t* in0_mcast_noc_y = (tt_l1_ptr uint32_t*)(get_arg_addr(19 + num_x));

    CircularBuffer cb_q_out(cb_id_q_out);

    uint32_t q_x = start_q_x;
    uint32_t q_y = start_q_y;
    uint32_t remote_q_head_idx = remote_q_head_start_idx;
    // An instance with no Q heads to read is handed the coordinates the next instance starts from,
    // which on the last core lie one row past the coordinate tables; look them up only when used.
    uint32_t q_read_noc_x = 0;
    uint32_t q_read_noc_y = 0;
    if (num_q_heads > 0) {
        q_read_noc_x = in0_mcast_noc_x[q_x];
        q_read_noc_y = in0_mcast_noc_y[q_y];
    }
    uint32_t q_read_l1_addr = q_start_addr;
    uint32_t q_write_addr = cb_q_out.get_write_ptr() + q_offset;
    UnicastEndpoint q_ep;

    for (uint32_t q = 0; q < num_q_heads; ++q) {
        // Q
        noc.async_read(
            q_ep,
            CoreLocalMem<uint32_t>(q_write_addr),
            head_size,
            {.noc_x = q_read_noc_x, .noc_y = q_read_noc_y, .addr = q_read_l1_addr},
            {});
        q_read_l1_addr += head_size;
        q_write_addr += head_size;
        remote_q_head_idx++;
        // Advance to the next source core only while heads remain: after the last head the row wrap
        // would index the coordinate tables one row past their end.
        if (remote_q_head_idx == num_q_heads_per_core && q + 1 < num_q_heads) {
            remote_q_head_idx = 0;
            q_x++;
            if (q_x == num_x) {
                q_x = 0;
                q_y++;
            }
            // Every source-core change, not just a row wrap, moves to that core's shard base.
            q_read_noc_x = in0_mcast_noc_x[q_x];
            q_read_noc_y = in0_mcast_noc_y[q_y];
            q_read_l1_addr = q_base_addr;
        }
        noc.async_read_barrier();
    }

    if (read_kv_heads) {
        uint32_t num_kv_heads = get_arg_val<uint32_t>(10);
        uint32_t num_kv_heads_per_core = get_arg_val<uint32_t>(11);
        uint32_t remote_kv_head_start_idx = get_arg_val<uint32_t>(12);
        uint32_t start_kv_x = get_arg_val<uint32_t>(13);
        uint32_t start_kv_y = get_arg_val<uint32_t>(14);
        uint32_t kv_base_addr = get_arg_val<uint32_t>(15);
        uint32_t kv_start_addr = get_arg_val<uint32_t>(16);
        uint32_t num_kv_tiles = get_arg_val<uint32_t>(17);
        constexpr uint32_t cb_id_kv_out = get_compile_time_arg_val(1);

        CircularBuffer cb_kv_out(cb_id_kv_out);

        uint32_t kv_x = start_kv_x;
        uint32_t kv_y = start_kv_y;
        uint32_t remote_kv_head_idx = remote_kv_head_start_idx;
        uint32_t kv_read_noc_x = 0;
        uint32_t kv_read_noc_y = 0;
        if (num_kv_heads > 0) {
            kv_read_noc_x = in0_mcast_noc_x[kv_x];
            kv_read_noc_y = in0_mcast_noc_y[kv_y];
        }
        uint32_t kv_read_l1_addr = kv_start_addr;
        cb_kv_out.reserve_back(num_kv_tiles);
        uint32_t kv_write_addr = cb_kv_out.get_write_ptr();
        UnicastEndpoint kv_ep;

        // K or V
        for (uint32_t kv = 0; kv < num_kv_heads; ++kv) {
            noc.async_read(
                kv_ep,
                CoreLocalMem<uint32_t>(kv_write_addr),
                head_size,
                {.noc_x = kv_read_noc_x, .noc_y = kv_read_noc_y, .addr = kv_read_l1_addr},
                {});
            kv_read_l1_addr += head_size;
            kv_write_addr += head_size;
            remote_kv_head_idx++;
            // As above: no source-core advance after the last head.
            if (remote_kv_head_idx == num_kv_heads_per_core && kv + 1 < num_kv_heads) {
                remote_kv_head_idx = 0;
                kv_x++;
                if (kv_x == num_x) {
                    kv_x = 0;
                    kv_y++;
                }
                kv_read_noc_x = in0_mcast_noc_x[kv_x];
                kv_read_noc_y = in0_mcast_noc_y[kv_y];
                kv_read_l1_addr = kv_base_addr;
            }
            noc.async_read_barrier();
        }
        cb_kv_out.push_back(num_kv_tiles);
    }
}
