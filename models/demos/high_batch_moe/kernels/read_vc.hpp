// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// (scratch, WS_RVC) The DRAM read request VC. In dedicated-NoC mode noc_async_read ignores its read_req_vc (the
// read command buffer's NOC_CTRL is written once at init, VC 1); like the DRAM-sharded matmul, set it there. WS_RVC:
// 0 off (VC 1), 1 the target bank's (page % 8) & 3, 2 the reader's NoC column & 3, 3 round robin a read, 4 west /
// east banks on VC 0 / 2, 5 bank & 3 with VC 1 left free (bank & 3 == 1 on VC 0). WS_RVC_X / WS_RVC_W: x gather / own
// weights only (fk_writer).
#pragma once
#include "api/dataflow/dataflow_api.h"

#ifndef WS_RVC
#define WS_RVC 0
#endif

namespace ws_rvc {
inline uint32_t rr = 0;
FORCE_INLINE void set(uint32_t vc) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    NOC_CMD_BUF_WRITE_REG(
        noc_index,
        read_cmd_buf,
        NOC_CTRL,
        NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc & 3));
}
// before a read of interleaved page `page`
FORCE_INLINE void before(uint32_t page) {
    if constexpr (WS_RVC == 1) {
        set(page);
    } else if constexpr (WS_RVC == 2) {
        set(my_x[noc_index]);
    } else if constexpr (WS_RVC == 3) {
        set(rr++);
    } else if constexpr (WS_RVC == 4) {
        set((page >> 2) & 1 ? 2 : 0);  // (west banks 0-3 / east 4-7)
    } else if constexpr (WS_RVC == 5) {
        set((page & 3) == 1 ? 0 : page);  // (bank & 3, VC 1 left free)
    }
}
// at the kernel's end: back to the init default (VC 1)
FORCE_INLINE void restore() {
    if constexpr (WS_RVC != 0) {
        set(1);
    }
}
}  // namespace ws_rvc
