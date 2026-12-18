import ttnn
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4))
try:
    print("RES attrs", [a for a in dir(mesh) if "l1" in a.lower() or "alloc" in a.lower()])
    try:
        print("RES devinfo", ttnn._ttnn.reports.get_device_info(mesh.get_devices()[0]))
    except Exception as e: print("devinfo err", e)
    for a in dir(mesh):
        if "l1" in a.lower() and callable(getattr(mesh, a)):
            try: print("RES", a, getattr(mesh, a)())
            except Exception as e: print("RES", a, "err", str(e)[:80])
    print("RES cluster_type", ttnn.cluster.get_cluster_type())
finally:
    ttnn.close_mesh_device(mesh)
