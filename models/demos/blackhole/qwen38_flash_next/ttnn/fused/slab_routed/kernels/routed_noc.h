// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Many small transactions that differ only in the target core (and source): the other registers of the command buffer
// are written once. While one of these is in use nothing else may use its command buffer (writes; atomics).
#pragma once
#include "api/dataflow/dataflow_api.h"

// noc_semaphore_inc of one address on any core
struct Adder {
    explicit Adder(uint32_t addr) {
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_LO, addr);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_CTRL,
            NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) | NOC_CMD_RESP_MARKED | NOC_CMD_AT);
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_at_cmd_buf,
            NOC_AT_LEN_BE,
            NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32((addr >> 2) & 0x3) |
                NOC_AT_IND_32_SRC(0));
    }
    FORCE_INLINE void operator()(uint32_t xy, uint32_t value) const {
        while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_TARG_ADDR_COORDINATE, xy);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_AT_DATA, value);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        noc_nonposted_atomics_acked[noc_index] += 1;
    }
};

// noc_async_write of `bytes` (one packet) to one address on any core
struct Sender {
    Sender(uint32_t addr, uint32_t bytes) {
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(
            noc_index,
            write_cmd_buf,
            NOC_CTRL,
            NOC_CMD_CPY | NOC_CMD_WR | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(NOC_UNICAST_WRITE_VC) |
                NOC_CMD_RESP_MARKED);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_LO, addr);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_AT_LEN_BE, bytes);
    }
    FORCE_INLINE void operator()(uint32_t src, uint32_t xy) const {
        while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {
        }
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_TARG_ADDR_LO, src);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, xy);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_CMD_CTRL, NOC_CTRL_SEND_REQ);
        noc_nonposted_writes_num_issued[noc_index] += 1;
        noc_nonposted_writes_acked[noc_index] += 1;
    }
};
