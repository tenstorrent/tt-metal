# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1D / G2 (2026-12-02): the first hop of a 2D multi-hop unicast as the fabric itself routes it.

``first_port(mesh, chips, src, dst)``: the port of chip ``src`` (a key of ``mesh_plan``'s ports, "X+" ..) whose neighbour
the fabric's first hop src -> dst goes to (ttnn.get_eth_forwarding_direction), not the one a mesh-view route() guesses.
G2 (relpf/G1P_G2.md): at 4x8 the mesh view is the 8x4 system mesh transposed, route()'s Y-first is the fabric's
X-first, and the 4 row-end window sends were injected on the wrong port (hang). At 8x4 both agree (0 of 8 differ).

On 1D fabrics this is not needed: a packet follows the line of the port it is injected on, so the mesh-view plan of
tt/route_1d.py is what happens (the connection goes to the view neighbour, wherever it sits physically)."""

from __future__ import annotations

import ttnn


def _node(mesh, ch):
    return mesh.get_fabric_node_id(ttnn.MeshCoordinate(*ch))


def first_port(mesh, chips: dict, src: tuple, dst: tuple) -> str:
    """The key of chips[src] whose neighbour the fabric's first hop src -> dst goes to."""
    want = ttnn.get_eth_forwarding_direction(mesh, _node(mesh, src), _node(mesh, dst))
    assert want is not None, f"fabric: no route {src} -> {dst}"
    hit = [
        d
        for d, p in chips[src].items()
        if ttnn.get_eth_forwarding_direction(mesh, _node(mesh, src), _node(mesh, tuple(p["peer"]))) == want
    ]
    assert len(hit) == 1, f"fabric: first hop {src} -> {dst} (direction {want}) matches ports {hit} of {chips[src]}"
    return hit[0]
