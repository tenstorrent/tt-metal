# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host queries only (mock or board; nothing is launched): what X4's column stage puts on every fabric link. Every
chip's 7 column ops (program.py col_sequence "rot", col_planes at HY4_LINK2 >= 1) walked hop by hop along the control
plane's forwarding directions: which way the 4-hop op of each mesh row goes, the payloads every directed link of a
column carries on each plane, and the ops of each sender core. Lines start with HY4_X4L."""

import os
import types

import pytest
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.layer_attn import program as A
from models.experimental.hy4_preview.tt import prefill_bridge as pb

galaxy = pytest.mark.parametrize(
    "device_params, mesh_device", [(pb.device_params(), (8, 4))], indirect=True, ids=["8x4"]
)


@galaxy
def test_column_links(mesh_device):
    rows, cols = tuple(mesh_device.shape)
    node = lambda p: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*p))
    way = lambda a, b: ttnn.get_eth_forwarding_direction(node(a), node(b))
    shim = types.SimpleNamespace(
        link2=1,
        topo=types.SimpleNamespace(mesh_shape=(rows, cols)),
        mesh=mesh_device,
        col_order="rot",
        rows=A.L.ROWS,
        col_bal=int(os.environ.get("HY4_ATTN_COL_BAL", "0")),
    )
    for c in range(cols):
        step = {}  # (coord, direction) -> the neighbour that direction leads to
        for r in range(rows):
            for nb in ((r + 1) % rows, (r - 1) % rows):
                step[((r, c), str(way((r, c), (nb, c))))] = (nb, c)
        load, senders, ties = {}, {}, {}
        for r in range(rows):
            sequence = A.AttnLayer.col_sequence(shim, r)
            planes = A.AttnLayer.col_planes(shim, (r, c), sequence)
            senders[r] = [[g for g in sequence if planes[g] == p] for p in (0, 1)]
            for g in sequence:
                at, hops = (r, c), 0
                while at != (g, c):
                    d = str(way(at, (g, c)))
                    nxt = step[(at, d)]
                    key = (at[0], nxt[0], planes[g])
                    load[key] = load.get(key, 0) + 1
                    at, hops = nxt, hops + 1
                    assert hops <= rows, (r, g)
                if (g - r) % rows == rows // 2:
                    ties[r] = "+" if step[((r, c), str(way((r, c), (g, c))))][0] == (r + 1) % rows else "-"
        logger.info(f"HY4_X4L column {c}: the 4-hop op of mesh row r goes towards higher (+) / lower (-) rows: {ties}")
        # what every chip RECEIVES: per sender core the places (in that core's order of service) of the ops meant for it
        got = {
            r: [
                sorted(senders[s_][p].index(r) for s_ in range(rows) if s_ != r and r in senders[s_][p]) for p in (0, 1)
            ]
            for r in range(rows)
        }
        logger.info(
            f"HY4_X4L column {c} (HY4_ATTN_COL_BAL={shim.col_bal}): the places of a chip's incoming ops, by mesh row [sender core 0, sender core 1]: {got}"
        )
        logger.info(f"HY4_X4L column {c}: the groups of each sender core, in order, by mesh row: {senders}")
        for plane in (0, 1):
            up = [load.get((r, (r + 1) % rows, plane), 0) for r in range(rows)]
            down = [load.get((r, (r - 1) % rows, plane), 0) for r in range(rows)]
            logger.info(
                f"HY4_X4L column {c} plane {plane}: payloads on the link r -> r + 1 by r: {up}; on r -> r - 1: {down}; "
                f"busiest {max(up + down)}"
            )
