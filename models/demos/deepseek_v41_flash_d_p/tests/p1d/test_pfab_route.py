# pfab: hypothesis test for the 4x8 window-send hang. tt/window_send.WindowSend sends chip q -> q+1 (row-major), injecting
# on the first hop of combine_rf.sparse_combine_l1.route (Y first, then X, in MESH-VIEW coordinates). The fabric routes
# in its own (system mesh 8x4) coordinates. Compare, for every q, the route's first hop with the fabric's forwarding
# direction to the destination (ttnn.get_eth_forwarding_direction) and with the direction toward that first-hop peer.
import os

import pytest

import ttnn

R, C = (int(v) for v in os.environ.get("PFAB_MESH", "8x4").split("x"))


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [pytest.param((R, C), {"fabric_config": ttnn.FabricConfig.FABRIC_2D_TORUS_XY}, id=f"{R}x{C}")],
    indirect=["mesh_device", "device_params"],
)
def test_pfab_route(mesh_device, device_params):
    from ttnn.bringup.combine_rf.sparse_all_gather_2d import mesh_plan
    from ttnn.bringup.combine_rf.sparse_combine_l1 import route

    chips, _, (wx, wy) = mesh_plan(mesh_device, 1, (True, True))
    node = lambda ch: mesh_device.get_fabric_node_id(ttnn.MeshCoordinate(*ch))  # noqa: E731
    n = R * C
    bad, multi = [], 0
    for q in range(n):
        src, dst = divmod(q, C), divmod((q + 1) % n, C)
        hops = route(src, dst, R, C, wx, wy, 0)
        if len(hops) < 2:
            continue
        multi += 1
        first = hops[0][1]
        peer = chips[src][first]["peer"]
        want = ttnn.get_eth_forwarding_direction(mesh_device, node(src), node(dst))
        toward_peer = ttnn.get_eth_forwarding_direction(mesh_device, node(src), node(peer))
        line = (
            f"q {q} {src}->{dst} route {[d for _, d in hops]} first {first} (peer {peer}, fabric dir {toward_peer})"
            f" | fabric dir to dst {want} | system ids {node(src)} -> {node(dst)}"
        )
        print("PFAB_ROUTE", line)
        if want != toward_peer:
            bad.append(line)
    print(f"PFAB_ROUTE_RESULT {R}x{C}: multi-hop sends {multi}, first-hop MISMATCHES {len(bad)}")
    for b in bad:
        print("PFAB_ROUTE_MISMATCH", b)
