"""usage: python ccl_probe.py FABRIC(line|ring) variant,variant...  ; payload widths 3072 and 9216, M=32, bf16."""
import sys, os, torch, ttnn
from common import *
fab = sys.argv[1]; variants = sys.argv[2].split(",")
ttnn.set_fabric_config({"line": ttnn.FabricConfig.FABRIC_1D, "ring": ttnn.FabricConfig.FABRIC_1D_RING}[fab])
mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), l1_small_size=24576)
topo = {"line": ttnn.Topology.Linear, "ring": ttnn.Topology.Ring}[fab]
print("fabric", fab, flush=True)
try:
    grid = mesh.compute_with_storage_grid_size()
    n = 4
    for W in (3072, 3072 * 3):
        torch.manual_seed(0)
        parts = [torch.randn(1, 1, 32, W) for _ in range(n)]
        ref = sum(parts)
        def mk(mem, dt=ttnn.bfloat16):
            return ttnn.from_torch(torch.cat(parts, dim=0).reshape(n, 1, 32, W), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem,
                                   mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
        def check(out, tag):
            o = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
            o0 = o[0:1].reshape(ref.shape)
            pcc = torch.corrcoef(torch.stack([o0.flatten(), ref.flatten()]))[0, 1].item()
            print(f"  check {tag} W={W} pcc={pcc:.5f}", flush=True)
        for var in variants:
            try:
                links = int(os.environ.get("LINKS", "1"))
                if var.startswith("ar_"):   # ttnn.all_reduce, ar_dram / ar_l1
                    mem = ttnn.DRAM_MEMORY_CONFIG if var == "ar_dram" else ttnn.L1_MEMORY_CONFIG
                    x = mk(mem)
                    fn = lambda: ttnn.all_reduce(x, cluster_axis=1, memory_config=mem, topology=topo, num_links=links)
                elif var.startswith("ara_"):  # all_reduce_async persistent; ara_<cores>[_one]
                    cores = int(var.split("_")[1]); one = var.endswith("one")
                    sh = (W // 32 + cores - 1) // cores * 32
                    crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
                    mem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, [32, sh], ttnn.ShardOrientation.ROW_MAJOR))
                    imem = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(crs, [32, sh * n], ttnn.ShardOrientation.ROW_MAJOR))
                    x = mk(mem)
                    buf = ttnn.from_torch(torch.zeros(n, 1, 32, sh * cores * n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=imem,
                                          mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                    full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
                    sems = [ttnn.create_global_semaphore(mesh, full, 0) for _ in range(8)]
                    cnt = [0]
                    def fn():
                        s = sems[cnt[0] % 8]; cnt[0] += 1
                        return ttnn.experimental.all_reduce_async(x, buf, cluster_axis=1, mesh_device=mesh, multi_device_global_semaphore=s,
                                                                  memory_config=mem, topology=topo, num_links=links, one_shot=one)
                elif var == "rs_ag":   # reduce_scatter + all_gather_async
                    mem = ttnn.L1_MEMORY_CONFIG
                    x = mk(mem)
                    full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
                    sems = [ttnn.create_global_semaphore(mesh, full, 0) for _ in range(2)]
                    bar = ttnn.create_global_semaphore(mesh, full, 0)
                    def fn():
                        r = ttnn.reduce_scatter(x, dim=3, memory_config=mem, num_links=links, topology=topo)
                        return ttnn.experimental.all_gather_async(r, dim=3, multi_device_global_semaphore=sems, barrier_semaphore=bar,
                                                                  num_links=links, topology=topo, memory_config=mem)
                elif var == "ag":   # all_gather_async alone on the W/4 slice
                    mem = ttnn.L1_MEMORY_CONFIG
                    x = ttnn.from_torch(torch.randn(n, 1, 32, W // 4), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                    full = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
                    sems = [ttnn.create_global_semaphore(mesh, full, 0) for _ in range(2)]
                    bar = ttnn.create_global_semaphore(mesh, full, 0)
                    fn = lambda: ttnn.experimental.all_gather_async(x, dim=3, multi_device_global_semaphore=sems, barrier_semaphore=bar, num_links=links, topology=topo, memory_config=mem)
                elif var == "rs":
                    mem = ttnn.L1_MEMORY_CONFIG
                    x = mk(mem)
                    fn = lambda: ttnn.reduce_scatter(x, dim=3, memory_config=mem, num_links=links, topology=topo)
                else:
                    raise ValueError(var)
                out = fn(); ttnn.synchronize_device(mesh)
                if var.startswith("ar") : check(out, var)
                us = time_trace(mesh, fn, reps=10, iters=20)
                print(f"RES ccl fabric={fab} {var} links={links} W={W}: {us:.2f} us per call", flush=True)
            except Exception as e:
                print(f"ERR ccl fabric={fab} {var} W={W}: {str(e)[:300]!r}", flush=True)
finally:
    ttnn.close_mesh_device(mesh)
    ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
