import ttnn

mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
try:
    g = mesh.compute_with_storage_grid_size()
    print("grid", g.x, g.y, "dram", mesh.dram_grid_size().x)
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        for c in range(4):
            a = mesh.get_optimal_dram_bank_to_logical_worker_assignment(noc, ttnn.MeshCoordinate(0, c))
            print(
                noc, c, {int(b): (int(v.x), int(v.y)) for b, v in (a.items() if hasattr(a, "items") else enumerate(a))}
            )
    for c in range(4):
        d = mesh.get_device(c) if hasattr(mesh, "get_device") else None
    for x in range(g.x):
        w = mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, 0))
        print("logical x", x, "-> noc", w.x, w.y)
    for y in range(g.y):
        w = mesh.worker_core_from_logical_core(ttnn.CoreCoord(0, y))
        print("logical y", y, "-> noc", w.x, w.y)
    print([m for m in dir(mesh) if "dram" in m.lower() or "l1" in m.lower()])
finally:
    ttnn.close_mesh_device(mesh)
