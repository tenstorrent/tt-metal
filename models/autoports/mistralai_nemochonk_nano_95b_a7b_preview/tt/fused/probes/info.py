"""Device facts the fused framework depends on: grids, DRAM-bank worker cores, fabric line and links."""
import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.fused import mesh as fmesh

mesh = fmesh.open_mesh()
try:
  try:
    d = mesh
    print("RES grid", mesh.compute_with_storage_grid_size(), "dram_grid", mesh.dram_grid_size())
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        cores = d.get_optimal_dram_bank_to_logical_worker_assignment(noc)
        print("RES optimal", noc, [(c.x, c.y) for c in cores])
        print("RES optimal_phys", noc, [(d.worker_core_from_logical_core(c).x, d.worker_core_from_logical_core(c).y) for c in cores])
    g = mesh.compute_with_storage_grid_size()
    print("RES phys row0", [(d.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(g.x)])
    print("RES phys col0", [(d.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y) for y in range(g.y)])
    line = fmesh.line(mesh)
    print("RES line links", line.links, "fwd", line.forward_directions, "bwd", line.backward_directions)
    print("RES fabric max payload", ttnn.get_tt_fabric_max_payload_size_bytes(), "hdr", ttnn.get_tt_fabric_packet_header_size_bytes())
    print("RES l1", [a for a in dir(mesh) if "l1" in a.lower() or "dram" in a.lower()])
  except Exception as e:
    print('RES ERROR', repr(e))
finally:
    fmesh.close_mesh(mesh)
