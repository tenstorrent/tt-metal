# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CCL topology of the TP group. GPT_OSS_LINE=1: the group's chips form a line (one ring link missing; fabric
FABRIC_1D, a 1x4 mesh graph descriptor): every CCL takes ttnn.Topology.Linear and the fused fabric senders multicast
n - 1 - d hops forward and d hops backward from device d (no wrap)."""
import os

import ttnn

LINE = os.environ.get("GPT_OSS_LINE", "0") == "1"


def ring_topology():
    return ttnn.Topology.Linear if LINE else ttnn.Topology.Ring


def hops(ring, d):
    """(forward, backward) multicast hops of device d of `ring` devices."""
    if LINE:
        return ring - 1 - d, d
    f = ring // 2
    return f, ring - 1 - f
