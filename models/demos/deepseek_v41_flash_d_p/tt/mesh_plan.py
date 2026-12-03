# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""The mesh's fabric ports and dimension-order routes, for the model's own fabric senders (owned_gather, packed_glued,
snapshot_send, tail_send, window_send, gather_engine; engram_device until CU.1).

CL.1 (OWNER 2026-12-01): moved here unchanged from ttnn/ttnn/bringup/combine_rf (sparse_all_gather_2d.mesh_plan and
sparse_combine_l1.route, deleted with the flat MoE path): mesh_plan = every chip's ports {coord: {dir: dict(peer,
links)}} with the neighbour function and the axes' wraps; route = a row's hops from its chip to its home, Y first, then
X, ties as the fabric's routing tables.
"""

import ttnn

DIRS = ("X+", "X-", "Y+", "Y-")
OPP = {"X+": "X-", "X-": "X+", "Y+": "Y-", "Y-": "Y+"}


_PLAN_CACHE = {}  # mesh_plan / manifest_spec by (mesh, its shape, options); the mesh kept alive so its id stays its own


def mesh_plan(mesh_device, num_links, torus=(False, False)):
    """Ports of every chip: {coord: {dir: dict(peer, links)}}; torus = (wrap X, wrap Y) where cabled. Memoized per mesh
    and options (the fabric's links do not change; ~120 us of host a call otherwise)."""
    key = ("plan", id(mesh_device), tuple(mesh_device.shape), num_links, tuple(torus))
    hit = _PLAN_CACHE.get(key)
    if hit is not None and hit[0] is mesh_device:
        return hit[1]
    out = _mesh_plan(mesh_device, num_links, torus)
    _PLAN_CACHE[key] = (mesh_device, out)
    return out


def _mesh_plan(mesh_device, num_links, torus):
    R, C = tuple(mesh_device.shape)
    node = lambda coord: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*coord))
    wrap_x = torus[0] and C > 2
    wrap_y = torus[1] and R > 2

    def nb(coord, d):
        r, c = coord
        if d[0] == "X":
            c2 = c + (1 if d[1] == "+" else -1)
            if wrap_x:
                c2 %= C
            return (r, c2) if 0 <= c2 < C else None
        r2 = r + (1 if d[1] == "+" else -1)
        if wrap_y:
            r2 %= R
        return (r2, c) if 0 <= r2 < R else None

    chips = {}
    for r in range(R):
        for c in range(C):
            ports = {}
            for d in DIRS:
                peer = nb((r, c), d)
                if peer is None:
                    continue
                if not ttnn.bringup.ds41.get_neighbor_eth_directions(mesh_device, node((r, c)), node(peer)):
                    raise ValueError(f"sparse_all_gather_2d: {(r, c)} -> {peer} is not a direct link")
                links = ttnn.get_forwarding_link_indices(mesh_device, node((r, c)), node(peer))
                if len(links) < num_links:
                    raise ValueError(f"sparse_all_gather_2d: {(r, c)} -> {peer} has {len(links)} links")
                ports[d] = dict(peer=peer, links=links[:num_links])
            chips[(r, c)] = ports
    return chips, nb, (wrap_x, wrap_y)


def route(src, home, R, C, wrap_x, wrap_y, link, ytie=False):
    """[(chip, direction)] hops from src to home: Y first, then X (lines: forced; rings: shorter way). Ties as the
    fabric's routing tables (routing_table_generator.cpp: the first of (N, S) / (E, W)): Y- (North, row - 1) and X+
    (East, column + 1) - a multi-hop unicast must leave through its route's first hop. ytie (the combine's SPC_YTIE,
    its senders re-encode these routes): a Y tie goes Y+ when the source's and home's columns differ in parity - half
    the opposite row's chips each way."""
    hops = []
    r, c = src

    def step(n, a, b, wrap, tie_plus):
        if wrap:
            f = (b - a) % n
            plus = f * 2 < n or (f * 2 == n and tie_plus)
            return (1 if plus else -1), (f if plus else n - f)
        return (1 if b > a else -1), abs(b - a)

    s, k = step(R, r, home[0], wrap_y, ytie and (c + home[1]) % 2 == 1)
    for _ in range(k):
        hops.append(((r, c), "Y+" if s > 0 else "Y-"))
        r = (r + s) % R
    s, k = step(C, c, home[1], wrap_x, True)
    for _ in range(k):
        hops.append(((r, c), "X+" if s > 0 else "X-"))
        c = (c + s) % C
    return hops
