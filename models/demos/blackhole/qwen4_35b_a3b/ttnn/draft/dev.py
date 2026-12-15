# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Open / close the ONE device of a draft test or bench the way the other model benches do (a 1 x 1 mesh: the 1-chip ``chips.sh run`` environment is
TT_VISIBLE_DEVICES=<n> + TT_MESH_GRAPH_DESC_PATH=p150), falling back to a plain device where no mesh can be opened (the ttsim simulator)."""

import ttnn


def open_dev(trace_mb: int = 0):
    try:
        return ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=trace_mb << 20)
    except Exception as e:  # noqa: BLE001
        print(f"open_mesh_device failed ({e!r}); trying open_device", flush=True)
        return ttnn.open_device(device_id=0)


def close_dev(dev):
    (ttnn.close_mesh_device if isinstance(dev, ttnn.MeshDevice) else ttnn.close_device)(dev)
