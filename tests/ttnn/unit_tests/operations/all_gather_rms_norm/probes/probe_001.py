import ttnn, yaml, os
from ttnn.operations.examples.fabric_all_gather.program_descriptor_with_inline_kernels import (
    probe_ethernet_cores, eth_noc_coord, allowed_cores, _chip_maps)
cfg = ttnn.FabricRouterConfig(); cfg.max_packet_payload_size_bytes = 14400
ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D_TORUS_XY, ttnn.FabricReliabilityMode.RELAXED_INIT, None, ttnn.FabricTensixConfig.DISABLED, ttnn.FabricUDMMode.DISABLED, ttnn.FabricManagerMode.DEFAULT, cfg)
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
try:
    node = lambda c: mesh.get_fabric_node_id(ttnn.MeshCoordinate(*c))
    conns = {}
    for c in range(4):
        lst = []
        for pc in (c - 1, c + 1):
            if 0 <= pc < 4:
                links = ttnn.get_forwarding_link_indices(mesh, node((0, c)), node((0, pc)))
                print("chip", c, "->", pc, "links", links, "dir", ttnn.get_eth_forwarding_direction(mesh, node((0,c)), node((0,pc))))
                for l in links:
                    lst.append(((0, pc), l))
        conns[(0, c)] = lst
    res = probe_ethernet_cores(mesh, conns, allowed_cores(mesh))
    for (coord, peer, link), xy in sorted(res.items()):
        prog = ttnn.ProgramDescriptor()
        args = list(ttnn.setup_fabric_connection(mesh, node(coord), node(peer), link, prog, ttnn.CoreCoord(0, 0)))
        print(coord, "->", peer, "link", link, "probe", xy, "phys", eth_noc_coord(mesh, coord, xy), "args0..3", args[:4])
    eth_list, tr, t2p = _chip_maps(mesh, (0, 0))
    print("eth list chip0", eth_list, tr)
    g = mesh.compute_with_storage_grid_size(); print("grid", g.x, g.y, "dram banks", mesh.dram_grid_size().x * mesh.dram_grid_size().y)
finally:
    ttnn.close_mesh_device(mesh)
