# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_CCL_FULL_GRID=1 (default off): CCLManager whose global semaphores (RS / AG ping-pong sets, barrier, and ccl_lean's own LeanSems which reuse ``ccl.ccl_cores``) are reserved on the WHOLE compute grid.

Port of Hy4 NAN49 / B51 (product-integ/RESULT_NAN49.md, patch ccl_full_grid.patch): gpt_oss ``CCLManager._init_subdevice`` reserves them on an 8x8 core range, but the Blackhole compute grid is 12x10 and the RS / AG worker
cores of a ring op with num_links=2 can lie outside it; on those cores the semaphore L1 address is not reserved and can collide with other buffers -> silently wrong all-reduce (size / address / ping-pong parity dependent).
The image's gpt_oss/tt/ccl.py is not modified: this is a subclass overriding only ``_init_subdevice``."""
import os

import ttnn
from models.demos.gpt_oss.tt.ccl import CCLManager


class FullGridCCLManager(CCLManager):
    def _init_subdevice(self):
        g = self.mesh_device.compute_with_storage_grid_size()
        self.ccl_cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))})
        _worker_sub_device = ttnn.SubDevice([self.ccl_cores])  # as the stock method: built, not installed
        self.ccl_sub_device_id = ttnn.SubDeviceId(0)


def make_ccl(mesh_device, num_links, topology):
    if os.environ.get("DSV41_CCL_FULL_GRID", "0") == "1":
        return FullGridCCLManager(mesh_device, num_links=num_links, topology=topology)
    return CCLManager(mesh_device, num_links=num_links, topology=topology)
